"""Editing props through SproutDB: merge-updates, manual sets, pinning and unpinning."""

import warnings
from datetime import datetime
from uuid import uuid4

import pytest
from pydantic import ValidationError

from sproutdb import (
    AlreadyPinnedWarning,
    EdgeNotFoundError,
    NodeNotFoundError,
    PinsRemainingWarning,
    PropNotFoundError,
    PropNotPinnedError,
    PropPinnedError,
    SproutDB,
    SproutDBError,
    SproutDBWarning,
)
from tests.helpers import assert_index_consistent
from tests.test_restore import index_state, storage_state


@pytest.fixture
def db():
    return SproutDB()


@pytest.fixture
def follows(db):
    alice = db.add_node("Alice", "Person", {"age": 30})
    bob = db.add_node("Bob", "Person")
    db.add_edge(alice.id, bob.id, "follows", {"weight": 1})
    return db, alice, bob


@pytest.fixture
def acme(db):
    node = db.merge_node("Acme", "Org", {"founded": 2015, "address": {"city": "SF"}, "chunk_ids": [1]})
    return db, node


@pytest.fixture
def pinned(db):
    """founded set to 2015 by hand, then outvoted 3 times by 2016 while pinned."""
    node = db.merge_node("Acme", "Org", {"founded": 2016})
    db.set_node_prop(node.id, "founded", 2015)
    for _ in range(3):
        db.update_node_props(node.id, {"founded": 2016})
    return db, node


def pins(db, node_id):
    return db._store._node_pins[node_id]


# ---- update and set ----


class TestUpdateNodeProps:
    def test_returns_merged_node_props(self, follows):
        db, alice, _ = follows
        returned = db.update_node_props(alice.id, {"city": "Pune"})
        assert returned == db.get_node(alice.id)
        assert returned.props == {"age": 30, "city": "Pune"}

    def test_does_not_overwrite_on_a_single_conflict(self, follows):
        db, alice, _ = follows
        assert db.update_node_props(alice.id, {"age": 99}).props["age"] == 30

    def test_unknown_node_raises(self, db):
        with pytest.raises(NodeNotFoundError):
            db.update_node_props(uuid4(), {"x": 1})

    def test_invalid_props_raise_and_change_nothing(self, follows):
        db, alice, _ = follows
        with pytest.raises(ValidationError):
            db.update_node_props(alice.id, {"when": datetime(2026, 1, 1)})
        assert db.get_node(alice.id).props == {"age": 30}


class TestSetNodeProp:
    def test_pin_false_sets_without_pinning(self, follows):
        db, alice, _ = follows
        db.set_node_prop(alice.id, "age", 31, pin=False)
        assert db.get_node(alice.id).props["age"] == 31
        assert db._store._node_pins[alice.id] == set()
        for _ in range(2):
            db.update_node_props(alice.id, {"age": 30})  # votes can replace an unpinned set
        assert db.get_node(alice.id).props["age"] == 30

    def test_pin_false_on_an_edge(self, follows):
        db, alice, bob = follows
        db.set_edge_prop(alice.id, "follows", bob.id, "weight", 5, pin=False)
        assert db.get_edge(alice.id, "follows", bob.id).props["weight"] == 5
        assert db._store._edge_pins[(alice.id, "follows", bob.id)] == set()

    def test_string_path_sets_a_top_level_key(self, follows):
        db, alice, _ = follows
        assert db.set_node_prop(alice.id, "age", 40).props["age"] == 40

    def test_tuple_path_sets_a_nested_key(self, follows):
        db, alice, _ = follows
        db.set_node_prop(alice.id, ("address", "city"), "Pune")
        assert db.get_node(alice.id).props["address"] == {"city": "Pune"}

    def test_manual_set_beats_later_extractor_majority(self, follows):
        db, alice, _ = follows
        db.set_node_prop(alice.id, "age", 40)
        for _ in range(5):
            db.update_node_props(alice.id, {"age": 99})
        assert db.get_node(alice.id).props["age"] == 40

    @pytest.mark.parametrize("bad_path", [["age"], ("address", 1), 42])
    def test_bad_path_types_raise(self, follows, bad_path):
        db, alice, _ = follows
        with pytest.raises(TypeError):
            db.set_node_prop(alice.id, bad_path, 1)

    def test_unknown_node_raises(self, db):
        with pytest.raises(NodeNotFoundError):
            db.set_node_prop(uuid4(), "x", 1)

    def test_manual_set_does_not_vote(self, follows):
        db, alice, _ = follows  # age 30 seeded with one vote
        db.set_node_prop(alice.id, "age", 40)
        assert db._store._node_counts[alice.id][("age",)] == {"30": 1}

    def test_nested_path_creates_every_missing_level(self, follows):
        db, alice, _ = follows
        db.set_node_prop(alice.id, ("address", "geo", "lat"), 18.5)
        assert db.get_node(alice.id).props["address"] == {"geo": {"lat": 18.5}}

    def test_does_not_mutate_the_previous_props_objects(self, db):
        node = db.add_node("A", "P", {"address": {"city": "Pune"}})
        before_inner = db._store._nodes[node.id].props["address"]
        db.set_node_prop(node.id, ("address", "zip"), "411001")
        assert before_inner == {"city": "Pune"}  # copied along the path, not edited in place
        assert db.get_node(node.id).props["address"] == {"city": "Pune", "zip": "411001"}

    def test_path_through_a_non_dict_raises_and_changes_nothing(self, follows):
        db, alice, _ = follows
        with pytest.raises(TypeError):
            db.set_node_prop(alice.id, ("age", "x"), 1)
        assert db.get_node(alice.id).props == {"age": 30}
        assert pins(db, alice.id) == set()

    def test_invalid_value_raises_and_does_not_pin(self, follows):
        db, alice, _ = follows
        with pytest.raises(ValidationError):
            db.set_node_prop(alice.id, "when", datetime(2026, 1, 1))
        assert db.get_node(alice.id).props == {"age": 30}
        assert pins(db, alice.id) == set()


class TestEdgeProps:
    def test_update_merges_and_returns_current_edge(self, follows):
        db, alice, bob = follows
        returned = db.update_edge_props(alice.id, "follows", bob.id, {"since": 2020})
        assert returned == db.get_edge(alice.id, "follows", bob.id)
        assert returned.props == {"weight": 1, "since": 2020}

    def test_set_pins_and_is_visible_from_both_directions(self, follows):
        db, alice, bob = follows
        db.set_edge_prop(alice.id, "follows", bob.id, "weight", 9)
        for _ in range(3):
            db.update_edge_props(alice.id, "follows", bob.id, {"weight": 2})
        assert db.get_edge(alice.id, "follows", bob.id).props["weight"] == 9
        assert db._store._predecessors(bob.id)[alice.id]["follows"].props["weight"] == 9

    def test_missing_endpoint_names_the_missing_node(self, follows):
        db, alice, _ = follows
        ghost = uuid4()
        with pytest.raises(NodeNotFoundError) as exc:
            db.update_edge_props(alice.id, "follows", ghost, {"x": 1})
        assert exc.value.node_id == ghost

    def test_missing_relation_raises_edge_not_found(self, follows):
        db, alice, bob = follows
        with pytest.raises(EdgeNotFoundError):
            db.set_edge_prop(alice.id, "blocks", bob.id, "x", 1)


class TestSetOverPinnedChildren:
    @pytest.fixture
    def nested(self, db):
        node = db.add_node("Acme", "Org", {"address": {"city": "SF", "zip": "94105"}})
        db.set_node_prop(node.id, ("address", "city"), "SF")  # pin a child
        return db, node

    @pytest.mark.parametrize("value", ["flat string", {"street": "Main"}, None], ids=["scalar", "dict", "none"])
    @pytest.mark.parametrize("pin", [True, False])
    def test_replacing_a_parent_raises_and_changes_nothing(self, nested, value, pin):
        """Regression: set replaced the parent and left ('address', 'city') pinned to a path that no
        longer existed; unpin(revote=True) then failed with a raw TypeError."""
        db, node = nested
        before = storage_state(db._store), index_state(db._index)
        with pytest.raises(PropPinnedError) as exc:
            db.set_node_prop(node.id, "address", value, pin=pin)
        assert exc.value.path == ("address",)
        assert exc.value.pinned_below == [("address", "city")]
        assert (storage_state(db._store), index_state(db._index)) == before

    def test_error_types_and_message(self, nested):
        db, node = nested
        db.set_node_prop(node.id, ("address", "zip"), "94105")
        db.set_node_prop(node.id, ("address", "geo", "lat"), 37.7)
        with pytest.raises(PropPinnedError) as exc:
            db.set_node_prop(node.id, "address", "x")
        assert isinstance(exc.value, SproutDBError) and isinstance(exc.value, ValueError)
        assert str(exc.value) == (
            "Can't replace ('address',): Pinned below it: ('address', 'city'), ('address', 'geo', 'lat'), "
            "and 1 more; unpin these first."
        )

    def test_unpinning_the_children_first_allows_it(self, nested):
        db, node = nested
        db.unpin_node_prop(node.id, ("address", "city"))
        db.set_node_prop(node.id, "address", "flat string")
        assert db.get_node(node.id).props["address"] == "flat string"

    def test_setting_the_pinned_path_itself_still_works(self, nested):
        db, node = nested
        db.set_node_prop(node.id, ("address", "city"), "Oakland")
        assert db.get_node(node.id).props["address"]["city"] == "Oakland"

    def test_setting_a_sibling_still_works(self, nested):
        db, node = nested
        db.set_node_prop(node.id, ("address", "zip"), "94612")
        assert db.get_node(node.id).props["address"] == {"city": "SF", "zip": "94612"}

    def test_setting_inside_a_pinned_dict_still_works(self, db):
        node = db.add_node("Acme", "Org", {"address": {"city": "SF"}})
        db.pin_node_prop(node.id, "address")
        db.set_node_prop(node.id, ("address", "city"), "Oakland")
        assert db.get_node(node.id).props["address"] == {"city": "Oakland"}

    def test_a_sibling_with_a_shared_prefix_does_not_block(self, db):
        node = db.add_node("Acme", "Org")
        db.set_node_prop(node.id, "address2", "x")
        db.set_node_prop(node.id, "address", "y")
        assert db.get_node(node.id).props == {"address2": "x", "address": "y"}

    def test_edges_follow_the_same_rule(self, follows):
        db, alice, bob = follows
        db.set_edge_prop(alice.id, "follows", bob.id, ("meta", "source"), "hr")
        with pytest.raises(PropPinnedError):
            db.set_edge_prop(alice.id, "follows", bob.id, "meta", "flat")
        assert db.get_edge(alice.id, "follows", bob.id).props["meta"] == {"source": "hr"}


# ---- pin ----


class TestPinNode:
    def test_pins_without_changing_the_value(self, acme):
        db, node = acme
        returned = db.pin_node_prop(node.id, "founded")
        assert returned == db.get_node(node.id)
        assert returned.props["founded"] == 2015
        assert ("founded",) in pins(db, node.id)

    def test_pinned_value_survives_a_majority(self, acme):
        db, node = acme
        db.pin_node_prop(node.id, "founded")
        for _ in range(3):
            db.update_node_props(node.id, {"founded": 2016})
        assert db.get_node(node.id).props["founded"] == 2015

    def test_votes_are_still_counted_while_pinned(self, acme):
        db, node = acme
        db.pin_node_prop(node.id, "founded")
        for _ in range(3):
            db.update_node_props(node.id, {"founded": 2016})
        assert db._store._node_counts[node.id][("founded",)]["2016"] == 3
        db.unpin_node_prop(node.id, "founded", revote=True)
        assert db.get_node(node.id).props["founded"] == 2016

    def test_nested_path(self, acme):
        db, node = acme
        db.pin_node_prop(node.id, ("address", "city"))
        db.update_node_props(node.id, {"address": {"city": "NYC", "zip": "10001"}})
        assert db.get_node(node.id).props["address"] == {"city": "SF", "zip": "10001"}

    def test_string_and_tuple_paths_are_the_same(self, acme):
        db, node = acme
        db.pin_node_prop(node.id, "founded")
        with pytest.warns(AlreadyPinnedWarning):
            db.pin_node_prop(node.id, ("founded",))
        assert pins(db, node.id) == {("founded",)}

    def test_pinning_a_list_stops_it_growing(self, acme):
        """Allowed, but it means chunk_ids stops recording new sources."""
        db, node = acme
        db.pin_node_prop(node.id, "chunk_ids")
        db.update_node_props(node.id, {"chunk_ids": [2]})
        assert db.get_node(node.id).props["chunk_ids"] == [1]

    def test_pinning_a_dict_stops_new_keys(self, acme):
        db, node = acme
        db.pin_node_prop(node.id, "address")
        db.update_node_props(node.id, {"address": {"zip": "94105"}})
        assert db.get_node(node.id).props["address"] == {"city": "SF"}

    def test_pin_then_unpin_round_trip(self, acme):
        db, node = acme
        db.pin_node_prop(node.id, "founded")
        db.unpin_node_prop(node.id, "founded")
        assert pins(db, node.id) == set()

    def test_falsy_values_can_be_pinned(self, db):
        """get_prop_at returning 0, False, None or "" must not look like a missing path."""
        node = db.add_node("A", "P", {"zero": 0, "no": False, "none": None, "empty": ""})
        for key in ("zero", "no", "none", "empty"):
            db.pin_node_prop(node.id, key)
        assert pins(db, node.id) == {("zero",), ("no",), ("none",), ("empty",)}


class TestAlreadyPinned:
    def test_warns_and_changes_nothing(self, acme):
        db, node = acme
        db.pin_node_prop(node.id, "founded")
        before = storage_state(db._store)
        with pytest.warns(AlreadyPinnedWarning) as record:
            returned = db.pin_node_prop(node.id, "founded")
        assert storage_state(db._store) == before
        assert returned == db.get_node(node.id)
        warning = record[0].message
        assert isinstance(warning, SproutDBWarning)
        assert warning.path == ("founded",)
        assert str(warning) == "Prop path ('founded',) is already pinned; nothing changed."

    def test_warning_points_at_the_callers_line(self, acme):
        db, node = acme
        db.set_node_prop(node.id, "founded", 2015)  # set pins too
        with pytest.warns(AlreadyPinnedWarning) as record:
            db.pin_node_prop(node.id, "founded")
        assert record[0].filename == __file__

    def test_first_pin_does_not_warn(self, acme):
        db, node = acme
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            db.pin_node_prop(node.id, "founded")

    def test_can_be_silenced_by_category(self, acme):
        db, node = acme
        db.pin_node_prop(node.id, "founded")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            warnings.simplefilter("ignore", SproutDBWarning)
            db.pin_node_prop(node.id, "founded")


class TestPinMissingPath:
    @pytest.mark.parametrize(
        "path",
        [
            "foundde",  # typo
            ("address", "zip"),  # missing nested key
            ("founded", "year"),  # a level is a number
            ("chunk_ids", "0"),  # a level is a list
            ("address", "city", "x"),  # a level is a string
        ],
    )
    def test_raises_and_changes_nothing(self, acme, path):
        db, node = acme
        before = storage_state(db._store), index_state(db._index)
        with pytest.raises(PropNotFoundError) as exc:
            db.pin_node_prop(node.id, path)
        assert exc.value.path == ((path,) if isinstance(path, str) else path)
        assert (storage_state(db._store), index_state(db._index)) == before

    def test_error_types_and_message(self, acme):
        db, node = acme
        with pytest.raises(PropNotFoundError) as exc:
            db.pin_node_prop(node.id, "foundde")
        assert isinstance(exc.value, SproutDBError) and isinstance(exc.value, KeyError)
        assert str(exc.value) == "Prop path ('foundde',) doesn't exist, so it can't be pinned."

    def test_empty_path(self, acme):
        db, node = acme
        with pytest.raises(ValueError):
            db.pin_node_prop(node.id, ())

    def test_unknown_node(self, db):
        ghost = uuid4()
        with pytest.raises(NodeNotFoundError) as exc:
            db.pin_node_prop(ghost, "founded")
        assert exc.value.node_id == ghost


class TestPinEdge:
    @pytest.fixture
    def edge(self, db):
        a, b = db.add_node("A", "P"), db.add_node("B", "P")
        db.add_edge(a.id, b.id, "follows", {"since": 2019})
        return db, a, b

    def test_pins_and_returns_current_edge(self, edge):
        db, a, b = edge
        returned = db.pin_edge_prop(a.id, "follows", b.id, "since")
        assert returned == db.get_edge(a.id, "follows", b.id)
        for _ in range(3):
            db.update_edge_props(a.id, "follows", b.id, {"since": 2020})
        assert db.get_edge(a.id, "follows", b.id).props["since"] == 2019
        assert db._store._predecessors(b.id)[a.id]["follows"].props["since"] == 2019

    def test_already_pinned_warns(self, edge):
        db, a, b = edge
        db.pin_edge_prop(a.id, "follows", b.id, "since")
        with pytest.warns(AlreadyPinnedWarning):
            db.pin_edge_prop(a.id, "follows", b.id, "since")

    def test_missing_path(self, edge):
        db, a, b = edge
        with pytest.raises(PropNotFoundError):
            db.pin_edge_prop(a.id, "follows", b.id, "weight")

    @pytest.mark.parametrize("missing", ["src", "dst"])
    def test_missing_endpoint_is_named(self, edge, missing):
        db, a, b = edge
        ghost = uuid4()
        src, dst = (ghost, b.id) if missing == "src" else (a.id, ghost)
        with pytest.raises(NodeNotFoundError) as exc:
            db.pin_edge_prop(src, "follows", dst, "since")
        assert exc.value.node_id == ghost

    def test_missing_relation(self, edge):
        db, a, b = edge
        with pytest.raises(EdgeNotFoundError):
            db.pin_edge_prop(a.id, "blocks", b.id, "since")


class TestPinPersistence:
    def test_pin_survives_checkpoint_and_reopen(self, tmp_path):
        path = str(tmp_path / "kg")
        with SproutDB(path=path) as db:
            node = db.merge_node("Acme", "Org", {"founded": 2015})
            db.pin_node_prop(node.id, "founded")

        reopened = SproutDB(path=path)
        assert reopened._store._node_pins[node.id] == {("founded",)}
        for _ in range(3):
            reopened.update_node_props(node.id, {"founded": 2016})
        assert reopened.get_node(node.id).props["founded"] == 2015


# ---- unpin ----


class TestUnpinNode:
    def test_removes_the_pin_and_keeps_the_value(self, pinned):
        db, node = pinned
        returned = db.unpin_node_prop(node.id, "founded")
        assert ("founded",) not in pins(db, node.id)
        assert returned == db.get_node(node.id)
        assert returned.props["founded"] == 2015

    def test_next_merge_revotes_with_votes_cast_while_pinned(self, pinned):
        db, node = pinned
        db.unpin_node_prop(node.id, "founded")
        db.update_node_props(node.id, {"founded": 2015})  # 2015 now has 1, 2016 has 4
        assert db.get_node(node.id).props["founded"] == 2016

    def test_merges_change_the_value_again_after_unpinning(self, db):
        node = db.merge_node("Acme", "Org", {"founded": 2016})
        db.set_node_prop(node.id, "founded", 2015)
        db.unpin_node_prop(node.id, "founded")
        db.update_node_props(node.id, {"founded": 2016})  # 2016: 2 votes, current 2015 counts as 1
        assert db.get_node(node.id).props["founded"] == 2016

    def test_string_and_tuple_paths_are_the_same(self, db):
        node = db.add_node("Acme", "Org")
        db.set_node_prop(node.id, ("address", "city"), "SF")
        db.set_node_prop(node.id, "founded", 2015)
        db.unpin_node_prop(node.id, ("address", "city"))
        db.unpin_node_prop(node.id, "founded")
        assert pins(db, node.id) == set()

    def test_unpinning_twice_raises(self, pinned):
        db, node = pinned
        db.unpin_node_prop(node.id, "founded")
        with pytest.raises(PropNotPinnedError):
            db.unpin_node_prop(node.id, "founded")


class TestRevote:
    def test_revote_applies_the_majority_now(self, pinned):
        db, node = pinned
        returned = db.unpin_node_prop(node.id, "founded", revote=True)
        assert returned.props["founded"] == 2016

    def test_revote_tie_keeps_the_current_value(self, db):
        node = db.merge_node("Acme", "Org", {"founded": 2016})  # 2016: 1 vote
        db.set_node_prop(node.id, "founded", 2015)  # 2015: no votes, counts as 1 when deciding
        db.unpin_node_prop(node.id, "founded", revote=True)
        assert db.get_node(node.id).props["founded"] == 2015

    def test_revote_without_any_votes_keeps_the_value(self, db):
        node = db.add_node("Acme", "Org")
        db.set_node_prop(node.id, "founded", 2015)  # only ever set, never voted
        db.unpin_node_prop(node.id, "founded", revote=True)
        assert db.get_node(node.id).props["founded"] == 2015

    def test_revote_on_a_list_path_keeps_the_list(self, db):
        node = db.add_node("Acme", "Org", {"chunk_ids": [1]})
        db.set_node_prop(node.id, "chunk_ids", [1, 2])
        db.update_node_props(node.id, {"chunk_ids": [3]})  # lists aren't voted on
        db.unpin_node_prop(node.id, "chunk_ids", revote=True)
        assert db.get_node(node.id).props["chunk_ids"] == [1, 2]

    def test_revote_on_a_nested_path(self, db):
        node = db.add_node("Acme", "Org", {"address": {"city": "NYC"}})
        db.set_node_prop(node.id, ("address", "city"), "SF")
        for _ in range(2):
            db.update_node_props(node.id, {"address": {"city": "NYC"}})
        db.unpin_node_prop(node.id, ("address", "city"), revote=True)
        assert db.get_node(node.id).props == {"address": {"city": "NYC"}}

    def test_revote_does_not_add_votes(self, pinned):
        db, node = pinned
        before = {p: dict(c) for p, c in db._store._node_counts[node.id].items()}
        db.unpin_node_prop(node.id, "founded", revote=True)
        assert {p: dict(c) for p, c in db._store._node_counts[node.id].items()} == before


class TestNotPinned:
    def test_unpinned_path_raises_with_the_path(self, db):
        node = db.add_node("Acme", "Org", {"founded": 2015})
        with pytest.raises(PropNotPinnedError) as exc:
            db.unpin_node_prop(node.id, "founded")
        assert exc.value.path == ("founded",)
        assert exc.value.pinned_below == []
        assert str(exc.value) == "Prop path ('founded',) is not pinned."

    def test_is_a_sproutdb_error_and_a_key_error(self, db):
        node = db.add_node("Acme", "Org")
        with pytest.raises(SproutDBError):
            db.unpin_node_prop(node.id, "missing")
        with pytest.raises(KeyError):
            db.unpin_node_prop(node.id, "missing")

    def test_parent_of_pinned_children_names_them(self, db):
        node = db.add_node("Acme", "Org")
        db.set_node_prop(node.id, ("address", "zip"), "94105")
        db.set_node_prop(node.id, ("address", "city"), "SF")
        with pytest.raises(PropNotPinnedError) as exc:
            db.unpin_node_prop(node.id, "address")
        assert exc.value.pinned_below == [("address", "city"), ("address", "zip")]  # sorted
        assert "pinned below it: ('address', 'city'), ('address', 'zip')" in str(exc.value)

    def test_more_than_two_children_are_summarized(self, db):
        node = db.add_node("Acme", "Org")
        for key in ("a", "b", "c", "d"):
            db.set_node_prop(node.id, ("address", key), key)
        with pytest.raises(PropNotPinnedError) as exc:
            db.unpin_node_prop(node.id, "address")
        assert str(exc.value).endswith("('address', 'a'), ('address', 'b'), and 2 more")

    def test_a_sibling_with_a_shared_prefix_is_not_below(self, db):
        """('address2',) starts with the same letters but isn't under ('address',)."""
        node = db.add_node("Acme", "Org")
        db.set_node_prop(node.id, "address2", "x")
        with pytest.raises(PropNotPinnedError) as exc:
            db.unpin_node_prop(node.id, "address")
        assert exc.value.pinned_below == []

    def test_failed_unpin_changes_nothing(self, pinned):
        db, node = pinned
        db.set_node_prop(node.id, ("address", "city"), "SF")
        before = storage_state(db._store), index_state(db._index)
        with pytest.raises(PropNotPinnedError):
            db.unpin_node_prop(node.id, "address")
        with pytest.raises(NodeNotFoundError):
            db.unpin_node_prop(uuid4(), "founded")
        assert (storage_state(db._store), index_state(db._index)) == before

    def test_unknown_node(self, db):
        ghost = uuid4()
        with pytest.raises(NodeNotFoundError) as exc:
            db.unpin_node_prop(ghost, "founded")
        assert exc.value.node_id == ghost


class TestPinsRemainWarning:
    @pytest.fixture
    def nested(self, db):
        node = db.add_node("Acme", "Org")
        db.set_node_prop(node.id, "address", {"city": "SF", "zip": "94105"})
        db.set_node_prop(node.id, ("address", "city"), "SF")
        return db, node

    def test_warns_and_still_unpins(self, nested):
        db, node = nested
        with pytest.warns(PinsRemainingWarning) as record:
            db.unpin_node_prop(node.id, "address")
        assert ("address",) not in pins(db, node.id)
        assert ("address", "city") in pins(db, node.id)
        assert len(record) == 1
        warning = record[0].message
        assert isinstance(warning, SproutDBWarning)
        assert warning.pinned_below == [("address", "city")]

    def test_warning_names_the_path_as_a_tuple(self, nested):
        """The facade should pass the converted path, matching PropNotPinnedError."""
        db, node = nested
        with pytest.warns(PinsRemainingWarning) as record:
            db.unpin_node_prop(node.id, "address")
        assert record[0].message.path == ("address",)

    def test_warning_points_at_the_callers_line(self, nested):
        db, node = nested
        with pytest.warns(PinsRemainingWarning) as record:
            db.unpin_node_prop(node.id, "address")
        assert record[0].filename == __file__

    def test_child_pin_still_blocks_replacing_the_parent(self, nested):
        db, node = nested
        with pytest.warns(PinsRemainingWarning):
            db.unpin_node_prop(node.id, "address")
        db.update_node_props(node.id, {"address": "gone"})
        assert db.get_node(node.id).props["address"] == {"city": "SF", "zip": "94105"}

    def test_no_warning_without_pinned_children(self, pinned):
        db, node = pinned
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            db.unpin_node_prop(node.id, "founded")

    def test_can_be_silenced_by_category(self, nested):
        db, node = nested
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            warnings.simplefilter("ignore", SproutDBWarning)
            db.unpin_node_prop(node.id, "address")


class TestUnpinEdge:
    @pytest.fixture
    def edge(self, db):
        a, b = db.add_node("A", "P"), db.add_node("B", "P")
        db.add_edge(a.id, b.id, "follows", {"since": 2019})
        db.set_edge_prop(a.id, "follows", b.id, "since", 2020)
        for _ in range(2):
            db.update_edge_props(a.id, "follows", b.id, {"since": 2019})
        return db, a, b

    def test_removes_the_pin_and_returns_current_edge(self, edge):
        db, a, b = edge
        returned = db.unpin_edge_prop(a.id, "follows", b.id, "since")
        assert returned == db.get_edge(a.id, "follows", b.id)
        assert returned.props["since"] == 2020
        assert db._store._edge_pins[(a.id, "follows", b.id)] == set()

    def test_pin_is_gone_from_both_directions(self, edge):
        db, a, b = edge
        db.unpin_edge_prop(a.id, "follows", b.id, "since", revote=True)
        assert db._store._predecessors(b.id)[a.id]["follows"].props["since"] == 2019

    def test_not_pinned(self, edge):
        db, a, b = edge
        with pytest.raises(PropNotPinnedError):
            db.unpin_edge_prop(a.id, "follows", b.id, "weight")

    @pytest.mark.parametrize("missing", ["src", "dst"])
    def test_missing_endpoint_is_named(self, edge, missing):
        db, a, b = edge
        ghost = uuid4()
        src, dst = (ghost, b.id) if missing == "src" else (a.id, ghost)
        with pytest.raises(NodeNotFoundError) as exc:
            db.unpin_edge_prop(src, "follows", dst, "since")
        assert exc.value.node_id == ghost

    def test_missing_relation(self, edge):
        db, a, b = edge
        with pytest.raises(EdgeNotFoundError):
            db.unpin_edge_prop(a.id, "blocks", b.id, "since")

    def test_warns_for_pinned_children(self, db):
        a, b = db.add_node("A", "P"), db.add_node("B", "P")
        db.add_edge(a.id, b.id, "r")
        db.set_edge_prop(a.id, "r", b.id, "meta", {"src": "x"})
        db.set_edge_prop(a.id, "r", b.id, ("meta", "src"), "y")
        with pytest.warns(PinsRemainingWarning):
            db.unpin_edge_prop(a.id, "r", b.id, "meta")


class TestUnpinPersistence:
    def test_unpin_survives_checkpoint_and_reopen(self, tmp_path):
        path = str(tmp_path / "kg")
        with SproutDB(path=path) as db:
            node = db.merge_node("Acme", "Org", {"founded": 2016})
            db.set_node_prop(node.id, "founded", 2015)
            db.set_node_prop(node.id, "hq", "SF")
            db.update_node_props(node.id, {"founded": 2016})
            db.unpin_node_prop(node.id, "founded")

        reopened = SproutDB(path=path)
        assert reopened._store._node_pins[node.id] == {("hq",)}
        reopened.update_node_props(node.id, {"founded": 2015})  # 2015: 1 + 1 = 2, 2016: 2, tie keeps 2015
        assert reopened.get_node(node.id).props["founded"] == 2015
        reopened.update_node_props(node.id, {"founded": 2016})
        assert reopened.get_node(node.id).props["founded"] == 2016
        assert_index_consistent(reopened._index)

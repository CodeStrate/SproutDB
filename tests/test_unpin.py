import copy
import warnings
from uuid import uuid4

import pytest
from pydantic import TypeAdapter

from sproutdb import (
    EdgeNotFoundError,
    NodeNotFoundError,
    PinsRemainingWarning,
    PropNotPinnedError,
    SproutDB,
    SproutDBError,
    SproutDBWarning,
)
from sproutdb.engine.mutations import AnyOperation, EdgeReference, NodeReference, UnpinProp
from tests.helpers import assert_index_consistent
from tests.test_restore import index_state, storage_state


@pytest.fixture
def db():
    return SproutDB()


@pytest.fixture
def pinned(db):
    """founded set to 2015 by hand, then outvoted 3 times by 2016 while pinned."""
    node = db.merge_node("Acme", "Org", {"founded": 2016})
    db.set_node_prop(node.id, "founded", 2015)
    for _ in range(3):
        db.update_node_props(node.id, {"founded": 2016})
    return db, node


def node_pins(db, node_id):
    return db.store._node_pins[node_id]


class TestUnpinNode:
    def test_removes_the_pin_and_keeps_the_value(self, pinned):
        db, node = pinned
        returned = db.unpin_node_prop(node.id, "founded")
        assert ("founded",) not in node_pins(db, node.id)
        assert returned is db.get_node(node.id)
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
        assert node_pins(db, node.id) == set()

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
        before = {p: dict(c) for p, c in db.store._node_counts[node.id].items()}
        db.unpin_node_prop(node.id, "founded", revote=True)
        assert {p: dict(c) for p, c in db.store._node_counts[node.id].items()} == before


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
        before = storage_state(db.store), index_state(db.index)
        with pytest.raises(PropNotPinnedError):
            db.unpin_node_prop(node.id, "address")
        with pytest.raises(NodeNotFoundError):
            db.unpin_node_prop(uuid4(), "founded")
        assert (storage_state(db.store), index_state(db.index)) == before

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
        assert ("address",) not in node_pins(db, node.id)
        assert ("address", "city") in node_pins(db, node.id)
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

    def test_removes_the_pin_and_returns_the_stored_edge(self, edge):
        db, a, b = edge
        returned = db.unpin_edge_prop(a.id, "follows", b.id, "since")
        assert returned is db.get_edge(a.id, "follows", b.id)
        assert returned.props["since"] == 2020
        assert db.store._edge_pins[(a.id, "follows", b.id)] == set()

    def test_pin_is_gone_from_both_directions(self, edge):
        db, a, b = edge
        db.unpin_edge_prop(a.id, "follows", b.id, "since", revote=True)
        assert db.store._predecessors(b.id)[a.id]["follows"].props["since"] == 2019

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


class TestPersistence:
    def test_unpin_survives_checkpoint_and_reopen(self, tmp_path):
        path = str(tmp_path / "kg")
        with SproutDB(path=path) as db:
            node = db.merge_node("Acme", "Org", {"founded": 2016})
            db.set_node_prop(node.id, "founded", 2015)
            db.set_node_prop(node.id, "hq", "SF")
            db.update_node_props(node.id, {"founded": 2016})
            db.unpin_node_prop(node.id, "founded")

        reopened = SproutDB(path=path)
        assert reopened.store._node_pins[node.id] == {("hq",)}
        reopened.update_node_props(node.id, {"founded": 2015})  # 2015: 1 + 1 = 2, 2016: 2, tie keeps 2015
        assert reopened.get_node(node.id).props["founded"] == 2015
        reopened.update_node_props(node.id, {"founded": 2016})
        assert reopened.get_node(node.id).props["founded"] == 2016
        assert_index_consistent(reopened.index)


class TestOperationRecord:
    adapter = TypeAdapter(AnyOperation)

    @pytest.mark.parametrize(
        "op",
        [
            UnpinProp(target=NodeReference(node_id=uuid4()), path=("address", "city"), revote=True),
            UnpinProp(target=EdgeReference(src_id=uuid4(), relation_type="follows", dst_id=uuid4()), path=("since",)),
        ],
    )
    def test_json_round_trip(self, op):
        line = op.model_dump_json()
        back = self.adapter.validate_json(line)
        assert back == op
        assert isinstance(back.path, tuple)

    def test_record_shows_the_op_and_target_kind(self):
        op = UnpinProp(target=NodeReference(node_id=uuid4()), path=("founded",))
        data = op.model_dump(mode="json")
        assert data["op"] == "unpin_prop"
        assert data["target"]["kind"] == "node"
        assert data["path"] == ["founded"]

    def test_replaying_a_record_gives_the_same_state(self, pinned):
        """Same check + apply from a decoded record must match the facade call."""
        db, node = pinned
        twin = SproutDB()
        twin.store._restore(*copy.deepcopy(db.store._export()))  # independent copy of every object
        twin.index.rebuild()

        db.unpin_node_prop(node.id, "founded", revote=True)
        record = UnpinProp(target=NodeReference(node_id=node.id), path=("founded",), revote=True).model_dump_json()
        twin._run(self.adapter.validate_json(record))

        assert storage_state(twin.store) == storage_state(db.store)

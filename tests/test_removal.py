from uuid import uuid4

import pytest

from sproutdb import EdgeNotFoundError, NodeNotFoundError, SproutDB
from tests.helpers import assert_index_consistent
from tests.test_restore import index_state, storage_state


@pytest.fixture
def db():
    return SproutDB()


@pytest.fixture
def team(db):
    """alice -follows-> bob, alice -manages-> bob, carol -follows-> alice, alice -self-> alice."""
    alice = db.add_node("Alice", "Person")
    bob = db.add_node("Bob", "Person")
    carol = db.add_node("Carol", "Person")
    acme = db.add_node("Acme", "Org")
    db.add_edge(alice.id, bob.id, "follows")
    db.add_edge(alice.id, bob.id, "manages")
    db.add_edge(carol.id, alice.id, "follows")
    db.add_edge(alice.id, alice.id, "self")
    db.add_edge(bob.id, acme.id, "works_at")
    return db, alice, bob, carol, acme


def state(db: SproutDB):
    return storage_state(db.store), index_state(db.index)


class TestRemoveNode:
    def test_node_is_gone(self, team):
        db, alice, *_ = team
        db.remove_node(alice.id)
        assert not db.has_node(alice.id)
        with pytest.raises(NodeNotFoundError):
            db.get_node(alice.id)
        assert_index_consistent(db.index)

    def test_cascades_to_outgoing_incoming_and_self_loop_edges(self, team):
        db, alice, bob, carol, acme = team
        db.remove_node(alice.id)
        assert db.get_predecessors(bob.id) == {}
        assert db.get_neighbors(carol.id) == {}
        assert db.get_edges_by_relation_type("follows") == []
        assert db.get_edges_by_relation_type("manages") == []
        assert db.get_edges_by_relation_type("self") == []
        assert_index_consistent(db.index)

    def test_unrelated_edges_survive(self, team):
        db, alice, bob, _, acme = team
        db.remove_node(alice.id)
        assert db.get_edge(bob.id, "works_at", acme.id).dst_id == acme.id

    def test_name_and_label_lookups_forget_it(self, team):
        db, alice, *_ = team
        db.remove_node(alice.id)
        assert db.find_nodes("alice") == []
        assert alice.id not in {n.id for n in db.get_nodes_by_label("Person")}
        with pytest.raises(NodeNotFoundError):
            db.get_node_label(alice.id)

    def test_last_node_of_a_label_empties_the_label(self, team):
        db, *_, acme = team
        db.remove_node(acme.id)
        assert db.get_nodes_by_label("Org") == []
        assert_index_consistent(db.index)

    def test_merge_after_removal_creates_a_fresh_node(self, team):
        db, alice, *_ = team
        db.remove_node(alice.id)
        again = db.merge_node("Alice", "Person")
        assert again.id != alice.id
        assert db.find_node("alice") is again

    def test_unknown_node_raises_and_changes_nothing(self, team):
        db, *_ = team
        before = state(db)
        ghost = uuid4()
        with pytest.raises(NodeNotFoundError) as exc:
            db.remove_node(ghost)
        assert exc.value.node_id == ghost
        assert state(db) == before

    def test_removing_twice_raises(self, team):
        db, alice, *_ = team
        db.remove_node(alice.id)
        with pytest.raises(NodeNotFoundError):
            db.remove_node(alice.id)


class TestRemoveEdge:
    def test_edge_is_gone_from_storage_and_index(self, team):
        db, alice, bob, *_ = team
        db.remove_edge(alice.id, "follows", bob.id)
        with pytest.raises(EdgeNotFoundError):
            db.get_edge(alice.id, "follows", bob.id)
        assert bob.id not in db.get_neighbors_by_relation_type(alice.id, "follows")
        assert alice.id not in db.get_predecessors_by_relation_type(bob.id, "follows")
        assert_index_consistent(db.index)

    def test_regression_relation_lookup_after_remove(self, team):
        """Regression: remove_edge skipped the index, so relation_index kept the
        edge and get_edges_by_relation_type raised KeyError."""
        db, alice, bob, carol, _ = team
        db.remove_edge(alice.id, "follows", bob.id)
        remaining = db.get_edges_by_relation_type("follows")
        assert [(e.src_id, e.dst_id) for e in remaining] == [(carol.id, alice.id)]

    def test_parallel_relation_between_the_same_pair_survives(self, team):
        db, alice, bob, *_ = team
        db.remove_edge(alice.id, "follows", bob.id)
        assert db.get_edge(alice.id, "manages", bob.id).relation_type == "manages"
        assert bob.id in db.get_neighbors(alice.id)

    def test_last_relation_between_a_pair_drops_the_neighbor(self, team):
        db, alice, bob, *_ = team
        db.remove_edge(alice.id, "follows", bob.id)
        db.remove_edge(alice.id, "manages", bob.id)
        assert bob.id not in db.get_neighbors(alice.id)
        assert alice.id not in db.get_predecessors(bob.id)
        assert_index_consistent(db.index)

    def test_self_loop(self, team):
        db, alice, *_ = team
        db.remove_edge(alice.id, "self", alice.id)
        assert alice.id not in db.get_neighbors(alice.id)
        assert_index_consistent(db.index)

    def test_endpoints_are_kept(self, team):
        db, alice, bob, *_ = team
        db.remove_edge(alice.id, "follows", bob.id)
        assert db.has_node(alice.id) and db.has_node(bob.id)

    def test_re_added_edge_starts_with_fresh_votes_and_no_pins(self, team):
        db, alice, bob, *_ = team
        db.set_edge_prop(alice.id, "follows", bob.id, "since", 2023)  # pinned
        db.remove_edge(alice.id, "follows", bob.id)
        db.add_edge(alice.id, bob.id, "follows", {"since": 1999})
        for _ in range(2):
            db.update_edge_props(alice.id, "follows", bob.id, {"since": 2000})
        assert db.get_edge(alice.id, "follows", bob.id).props["since"] == 2000

    @pytest.mark.parametrize("missing", ["src", "dst"])
    def test_missing_endpoint_names_the_node_and_changes_nothing(self, team, missing):
        db, alice, bob, *_ = team
        before = state(db)
        ghost = uuid4()
        src, dst = (ghost, bob.id) if missing == "src" else (alice.id, ghost)
        with pytest.raises(NodeNotFoundError) as exc:
            db.remove_edge(src, "follows", dst)
        assert exc.value.node_id == ghost
        assert state(db) == before

    def test_missing_relation_raises_and_changes_nothing(self, team):
        db, alice, bob, *_ = team
        before = state(db)
        with pytest.raises(EdgeNotFoundError):
            db.remove_edge(alice.id, "blocks", bob.id)
        assert state(db) == before

    def test_wrong_direction_raises(self, team):
        db, alice, bob, *_ = team
        with pytest.raises(EdgeNotFoundError):
            db.remove_edge(bob.id, "follows", alice.id)

    def test_removing_twice_raises(self, team):
        db, alice, bob, *_ = team
        db.remove_edge(alice.id, "follows", bob.id)
        with pytest.raises(EdgeNotFoundError):
            db.remove_edge(alice.id, "follows", bob.id)


class TestPredecessorFacades:
    def test_get_predecessors_returns_incoming_edges_by_source(self, team):
        db, alice, bob, *_ = team
        preds = db.get_predecessors(bob.id)
        assert set(preds) == {alice.id}
        assert set(preds[alice.id]) == {"follows", "manages"}

    def test_by_relation_type_filters(self, team):
        db, alice, bob, carol, _ = team
        assert db.get_predecessors_by_relation_type(alice.id, "follows") == [carol.id]
        assert db.get_predecessors_by_relation_type(bob.id, "works_at") == []

    def test_unknown_node_has_no_predecessors(self, db):
        assert db.get_predecessors(uuid4()) == {}


class TestRemovalPersists:
    def test_removed_node_and_edge_stay_gone_after_reopen(self, tmp_path):
        path = str(tmp_path / "kg")
        with SproutDB(path=path) as db:
            a, b, c = db.add_node("A", "P"), db.add_node("B", "P"), db.add_node("C", "P")
            db.add_edge(a.id, b.id, "r")
            db.add_edge(b.id, c.id, "r")
            db.add_edge(b.id, c.id, "s")
            db.remove_node(a.id)
            db.remove_edge(b.id, "r", c.id)
            expected = state(db)

        reopened = SproutDB(path=path)
        assert state(reopened) == expected
        assert not reopened.has_node(a.id)
        assert [e.relation_type for e in reopened.get_edges_by_relation_type("s")] == ["s"]
        assert reopened.get_edges_by_relation_type("r") == []
        assert_index_consistent(reopened.index)

    def test_failed_removal_inside_with_does_not_save(self, tmp_path):
        path = str(tmp_path / "kg")
        with SproutDB(path=path) as db:
            a = db.add_node("A", "P")

        with pytest.raises(NodeNotFoundError), SproutDB(path=path) as db:
            db.remove_node(a.id)
            db.remove_node(uuid4())

        assert SproutDB(path=path).has_node(a.id)

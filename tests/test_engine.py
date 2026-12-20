from datetime import datetime
from uuid import uuid4

import pytest
from pydantic import ValidationError

from sproutdb import AmbiguousNodeNameError, EdgeNotFoundError, NodeNotFoundError, SproutDB
from tests.helpers import assert_index_consistent


@pytest.fixture
def db():
    return SproutDB()


@pytest.fixture
def follows(db):
    alice = db.add_node("Alice", "Person", {"age": 30})
    bob = db.add_node("Bob", "Person")
    db.add_edge(alice.id, bob.id, "follows", {"weight": 1})
    return db, alice, bob


class TestMergeNode:
    def test_creates_then_reuses_across_case_and_whitespace(self, db):
        first = db.merge_node("OpenAI", "Org", {"founded": 2015})
        again = db.merge_node("  openai ", "Org", {"hq": "SF"})
        assert again.id == first.id
        assert db.get_node(first.id).props == {"founded": 2015, "hq": "SF"}
        assert_index_consistent(db.index)

    def test_conflicting_scalar_resolves_by_majority(self, db):
        node = db.merge_node("OpenAI", "Org", {"founded": 2015})
        db.merge_node("openai", "Org", {"founded": 2016})
        assert db.get_node(node.id).props["founded"] == 2015  # 1-1 tie keeps current
        db.merge_node("openai", "Org", {"founded": 2016})
        assert db.get_node(node.id).props["founded"] == 2016  # 2-1 flips

    def test_lists_accumulate_across_mentions(self, db):
        node = db.merge_node("OpenAI", "Org", {"chunk_ids": [1]})
        db.merge_node("openai", "Org", {"chunk_ids": [7, 1]})
        assert db.get_node(node.id).props["chunk_ids"] == [1, 7]

    def test_ambiguous_raises(self, db):
        db.add_node("Apple", "Company")
        db.add_node("apple", "Company")
        with pytest.raises(AmbiguousNodeNameError):
            db.merge_node("APPLE", "Company")


class TestUpdateNodeProps:
    def test_returns_the_stored_node_with_merged_props(self, follows):
        db, alice, _ = follows
        returned = db.update_node_props(alice.id, {"city": "Pune"})
        assert returned is db.get_node(alice.id)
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


class TestAddEdgeReturn:
    def test_new_edge_returns_the_stored_edge(self, db):
        a, b = db.add_node("A", "P"), db.add_node("B", "P")
        returned = db.add_edge(a.id, b.id, "follows", {"chunks": [1]})
        assert returned is db.get_edge(a.id, "follows", b.id)

    def test_duplicate_returns_the_stored_edge_with_merged_props(self, db):
        """Regression: the duplicate path returned the discarded incoming Edge,
        so callers saw only the incoming props, not the merged result."""
        a, b = db.add_node("A", "P"), db.add_node("B", "P")
        db.add_edge(a.id, b.id, "follows", {"chunks": [1]})
        returned = db.add_edge(a.id, b.id, "follows", {"chunks": [2]})
        assert returned is db.get_edge(a.id, "follows", b.id)
        assert returned.props == {"chunks": [1, 2]}


class TestEdgeProps:
    def test_update_merges_and_returns_the_stored_edge(self, follows):
        db, alice, bob = follows
        returned = db.update_edge_props(alice.id, "follows", bob.id, {"since": 2020})
        assert returned is db.get_edge(alice.id, "follows", bob.id)
        assert returned.props == {"weight": 1, "since": 2020}

    def test_set_pins_and_is_visible_from_both_directions(self, follows):
        db, alice, bob = follows
        db.set_edge_prop(alice.id, "follows", bob.id, "weight", 9)
        for _ in range(3):
            db.update_edge_props(alice.id, "follows", bob.id, {"weight": 2})
        assert db.get_edge(alice.id, "follows", bob.id).props["weight"] == 9
        assert db.store._predecessors(bob.id)[alice.id]["follows"].props["weight"] == 9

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


class TestSubgraphFacade:
    def test_defaults_match_traversal(self, follows):
        db, alice, bob = follows
        sg = db.subgraph([bob.id])  # depth=1, direction="both", no cap
        assert set(sg.nodes) == {alice.id, bob.id}
        assert sg.to_triples() == ["Alice (Person) -[follows]-> Bob (Person)"]

    def test_accepts_keyword_arguments(self, follows):
        db, alice, bob = follows
        sg = db.subgraph(seeds=[alice.id], depth=1, direction="out", max_nodes=5)
        assert set(sg.nodes) == {alice.id, bob.id}

    def test_unknown_seed_raises(self, db):
        with pytest.raises(NodeNotFoundError):
            db.subgraph([uuid4()])


class TestListAll:
    def test_empty_graph(self, db):
        assert db.list_nodes() == []
        assert db.list_edges() == []

    def test_returns_the_stored_objects(self, follows):
        db, alice, bob = follows
        assert {n.id for n in db.list_nodes()} == {alice.id, bob.id}
        assert all(n is db.get_node(n.id) for n in db.list_nodes())
        (edge,) = db.list_edges()
        assert edge is db.get_edge(alice.id, "follows", bob.id)

    def test_parallel_relations_and_self_loops_are_each_listed(self, follows):
        db, alice, bob = follows
        db.add_edge(alice.id, bob.id, "likes")
        db.add_edge(alice.id, alice.id, "self")
        triples = {(e.src_id, e.relation_type, e.dst_id) for e in db.list_edges()}
        assert triples == {(alice.id, "follows", bob.id), (alice.id, "likes", bob.id), (alice.id, "self", alice.id)}

    def test_reflect_removals(self, follows):
        db, alice, bob = follows
        carol = db.add_node("Carol", "Person")
        db.add_edge(carol.id, alice.id, "follows")
        db.remove_node(bob.id)
        assert {n.id for n in db.list_nodes()} == {alice.id, carol.id}
        assert [(e.src_id, e.dst_id) for e in db.list_edges()] == [(carol.id, alice.id)]

    def test_returns_a_new_list_each_call(self, follows):
        db, *_ = follows
        db.list_nodes().clear()
        db.list_edges().clear()
        assert len(db.list_nodes()) == 2 and len(db.list_edges()) == 1


class TestSubgraphRelationFilterFacade:
    def test_passes_relation_type_through(self, follows):
        db, alice, bob = follows
        db.add_edge(bob.id, alice.id, "blocks")
        sg = db.subgraph([alice.id], relation_type="blocks")
        assert sg.to_triples() == ["Bob (Person) -[blocks]-> Alice (Person)"]

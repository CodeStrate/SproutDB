from uuid import uuid4

import pytest
from pydantic import ValidationError

from sproutdb import AmbiguousNodeNameError, EdgeNotFoundError, NodeNotFoundError, SproutDB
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


class TestMergeNode:
    def test_creates_then_reuses_across_case_and_whitespace(self, db):
        first = db.merge_node("OpenAI", "Org", {"founded": 2015})
        again = db.merge_node("  openai ", "Org", {"hq": "SF"})
        assert again.id == first.id
        assert db.get_node(first.id).props == {"founded": 2015, "hq": "SF"}
        assert_index_consistent(db._index)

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

    def test_keeps_first_seen_display_name(self, db):
        db.merge_node("Acme Corp", "Org")
        assert db.merge_node("acme corp ", "Org").name == "Acme Corp"

    def test_existing_node_without_props_is_a_no_op(self, db):
        """Regression: props=None reached dict.update(None) -> TypeError."""
        first = db.merge_node("Acme", "Org", {"founded": 2015})
        before = dict(db._store._node_counts[first.id])
        again = db.merge_node("acme", "Org")
        assert again == first and again.props == {"founded": 2015}
        assert db._store._node_counts[first.id] == before  # no extra votes

    def test_new_node_without_props(self, db):
        node = db.merge_node("Acme", "Org")
        assert node.props == {} and db.get_node(node.id) == node

    def test_returns_current_node(self, db):
        first = db.merge_node("Acme", "Org")
        assert first == db.get_node(first.id)
        merged = db.merge_node("acme", "Org", {"x": 1})
        assert merged.id == first.id
        assert merged == db.get_node(first.id)
        assert merged.props == {"x": 1}

    def test_same_name_different_label_are_separate_entities(self, db):
        company = db.merge_node("Apple", "Company")
        fruit = db.merge_node("apple", "Fruit")
        assert company.id != fruit.id
        assert db.merge_node("APPLE", "Company").id == company.id

    def test_ambiguous_reports_only_same_label_candidates(self, db):
        """Regression: the error carried every node with the name, any label."""
        db.add_node("Apple", "Company")
        db.add_node("apple", "Company")
        db.add_node("Apple", "Fruit")
        with pytest.raises(AmbiguousNodeNameError) as exc:
            db.merge_node("apple", "Company", {"x": 1})
        assert {n.label for n in exc.value.matches} == {"Company"}
        assert len(exc.value.matches) == 2

    def test_ambiguous_creates_and_changes_nothing(self, db):
        db.add_node("Apple", "Company")
        db.add_node("apple", "Company")
        before = storage_state(db._store), index_state(db._index)
        with pytest.raises(AmbiguousNodeNameError):
            db.merge_node("apple", "Company", {"x": 1})
        assert (storage_state(db._store), index_state(db._index)) == before

    def test_blank_name_is_rejected_and_creates_nothing(self, db):
        with pytest.raises(ValidationError):
            db.merge_node("   ", "Org")
        assert db.list_nodes() == []


class TestFindNode:
    def test_ignores_case_and_whitespace(self, db):
        node = db.add_node("Acme Corp", "Org")
        assert db.find_node("  acme   corp ") == node

    def test_miss_reports_the_queried_name(self, db):
        with pytest.raises(NodeNotFoundError) as exc:
            db.find_node("Nobody")
        assert exc.value.name == "Nobody"

    def test_ambiguous_across_variants(self, db):
        db.add_node("Acme", "Org")
        db.add_node("acme", "Org")
        with pytest.raises(AmbiguousNodeNameError) as exc:
            db.find_node("ACME")
        assert len(exc.value.matches) == 2


class TestAddEdgeReturn:
    def test_new_edge_returns_current_edge(self, db):
        a, b = db.add_node("A", "P"), db.add_node("B", "P")
        returned = db.add_edge(a.id, b.id, "follows", {"chunks": [1]})
        assert returned == db.get_edge(a.id, "follows", b.id)

    def test_duplicate_returns_merged_edge_props(self, db):
        """Regression: the duplicate path returned the discarded incoming Edge,
        so callers saw only the incoming props, not the merged result."""
        a, b = db.add_node("A", "P"), db.add_node("B", "P")
        db.add_edge(a.id, b.id, "follows", {"chunks": [1]})
        returned = db.add_edge(a.id, b.id, "follows", {"chunks": [2]})
        assert returned == db.get_edge(a.id, "follows", b.id)
        assert returned.props == {"chunks": [1, 2]}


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

    def test_returns_current_nodes_and_edges(self, follows):
        db, alice, bob = follows
        assert {n.id for n in db.list_nodes()} == {alice.id, bob.id}
        assert all(n == db.get_node(n.id) for n in db.list_nodes())
        (edge,) = db.list_edges()
        assert edge == db.get_edge(alice.id, "follows", bob.id)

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
    return storage_state(db._store), index_state(db._index)


class TestRemoveNode:
    def test_node_is_gone(self, team):
        db, alice, *_ = team
        db.remove_node(alice.id)
        assert not db.has_node(alice.id)
        with pytest.raises(NodeNotFoundError):
            db.get_node(alice.id)
        assert_index_consistent(db._index)

    def test_cascades_to_outgoing_incoming_and_self_loop_edges(self, team):
        db, alice, bob, carol, acme = team
        db.remove_node(alice.id)
        assert db.get_predecessors(bob.id) == {}
        assert db.get_neighbors(carol.id) == {}
        assert db.get_edges_by_relation_type("follows") == []
        assert db.get_edges_by_relation_type("manages") == []
        assert db.get_edges_by_relation_type("self") == []
        assert_index_consistent(db._index)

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
        assert_index_consistent(db._index)

    def test_merge_after_removal_creates_a_fresh_node(self, team):
        db, alice, *_ = team
        db.remove_node(alice.id)
        again = db.merge_node("Alice", "Person")
        assert again.id != alice.id
        assert db.find_node("alice") == again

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
        assert_index_consistent(db._index)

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
        assert_index_consistent(db._index)

    def test_self_loop(self, team):
        db, alice, *_ = team
        db.remove_edge(alice.id, "self", alice.id)
        assert alice.id not in db.get_neighbors(alice.id)
        assert_index_consistent(db._index)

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
        assert_index_consistent(reopened._index)

    def test_failed_removal_inside_with_does_not_save(self, tmp_path):
        path = str(tmp_path / "kg")
        with SproutDB(path=path) as db:
            a = db.add_node("A", "P")

        with pytest.raises(NodeNotFoundError), SproutDB(path=path) as db:
            db.remove_node(a.id)
            db.remove_node(uuid4())

        assert SproutDB(path=path).has_node(a.id)

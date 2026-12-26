from uuid import uuid4

import pytest

from sproutdb import InvalidWeightError, NegativeWeightError, NodeNotFoundError, SproutDB
from sproutdb.graph import Edge, GraphIndex, GraphStorage, Node
from sproutdb.traversal import GraphTraversal
from tests.helpers import add_edge, add_node, remove_edge, remove_node


@pytest.fixture
def db():
    return SproutDB()


@pytest.fixture
def linear_graph(db):
    """Alice -> Bob -> Carol -> Dave, all via 'follows'."""
    alice = db.add_node("Alice", "Person")
    bob = db.add_node("Bob", "Person")
    carol = db.add_node("Carol", "Robot")
    dave = db.add_node("Dave", "Person")

    db.add_edge(alice.id, bob.id, "follows")
    db.add_edge(bob.id, carol.id, "follows")
    db.add_edge(carol.id, dave.id, "follows")

    return db, alice, bob, carol, dave


class TestBFS:
    def test_bfs_visits_every_reachable_node_with_depth(self, linear_graph):
        db, alice, bob, carol, dave = linear_graph
        result = db.bfs(alice.id)
        assert result == [(alice.id, 0), (bob.id, 1), (carol.id, 2), (dave.id, 3)]

    def test_bfs_unknown_start_raises(self, db):
        missing = uuid4()
        with pytest.raises(NodeNotFoundError) as exc:
            db.bfs(missing)
        assert exc.value.node_id == missing

    def test_bfs_respects_max_depth(self, linear_graph):
        db, alice, bob, carol, dave = linear_graph
        result = db.bfs(alice.id, max_depth=1)
        assert result == [(alice.id, 0), (bob.id, 1)]

    def test_bfs_label_filter_excludes_from_result_but_still_traverses_through(self, linear_graph):
        db, alice, bob, carol, dave = linear_graph
        result = db.bfs(alice.id, node_label="Person")
        node_ids = [n for n, _ in result]
        assert carol.id not in node_ids  # Robot, filtered out of the result
        assert dave.id in node_ids  # still reached by traversing through Carol

    def test_bfs_relation_type_filter(self, db):
        alice = db.add_node("Alice", "Person")
        bob = db.add_node("Bob", "Person")
        carol = db.add_node("Carol", "Person")
        db.add_edge(alice.id, bob.id, "follows")
        db.add_edge(alice.id, carol.id, "blocked_by")

        result = db.bfs(alice.id, relation_type="follows")
        node_ids = [n for n, _ in result]
        assert bob.id in node_ids
        assert carol.id not in node_ids


class TestShortestPathUnweighted:
    def test_bfs_shortest_path_returns_full_hop_sequence(self, linear_graph):
        db, alice, bob, carol, dave = linear_graph
        path = db.shortest_path(alice.id, dave.id)
        assert path == [alice.id, bob.id, carol.id, dave.id]

    def test_shortest_path_same_start_and_end(self, linear_graph):
        db, alice, *_ = linear_graph
        assert db.shortest_path(alice.id, alice.id) == [alice.id]

    def test_shortest_path_no_path_returns_empty(self, db):
        alice = db.add_node("Alice", "Person")
        bob = db.add_node("Bob", "Person")
        assert db.shortest_path(alice.id, bob.id) == []

    def test_shortest_path_unknown_end_raises_naming_end(self, db):
        alice = db.add_node("Alice", "Person")
        missing = uuid4()
        with pytest.raises(NodeNotFoundError) as exc:
            db.shortest_path(alice.id, missing)
        assert exc.value.node_id == missing

    def test_shortest_path_unknown_start_raises_naming_start(self, db):
        alice = db.add_node("Alice", "Person")
        missing = uuid4()
        with pytest.raises(NodeNotFoundError) as exc:
            db.shortest_path(missing, alice.id)
        assert exc.value.node_id == missing

    def test_shortest_path_unknown_start_equal_to_end_raises(self, db):
        """start == end must not short-circuit to [start] for a node that doesn't exist."""
        missing = uuid4()
        with pytest.raises(NodeNotFoundError):
            db.shortest_path(missing, missing)

    def test_weighted_shortest_path_unknown_node_raises(self, db):
        alice = db.add_node("Alice", "Person")
        with pytest.raises(NodeNotFoundError):
            db.shortest_path(alice.id, uuid4(), weight_key="weight")


class TestShortestPathWeighted:
    def test_dijkstra_prefers_lower_weight_parallel_edge(self, db):
        """Regression-shape test: Alice->Dave has two parallel edges of different
        relation types; the multigraph must relax both independently rather than
        collapsing them to one edge per neighbor (see Neo4j/Kuzu parallel-edge
        semantics — each relationship stays its own candidate)."""
        alice = db.add_node("Alice", "Person")
        dave = db.add_node("Dave", "Person")
        db.add_edge(alice.id, dave.id, "shortcut", props={"weight": 1})
        db.add_edge(alice.id, dave.id, "longway", props={"weight": 50})

        path = db.shortest_path(alice.id, dave.id, weight_key="weight")
        assert path == [alice.id, dave.id]

    def test_dijkstra_takes_cheaper_multi_hop_over_pricier_direct_edge(self, db):
        alice = db.add_node("Alice", "Person")
        bob = db.add_node("Bob", "Person")
        dave = db.add_node("Dave", "Person")
        db.add_edge(alice.id, bob.id, "follows", props={"weight": 1})
        db.add_edge(bob.id, dave.id, "follows", props={"weight": 1})
        db.add_edge(alice.id, dave.id, "shortcut", props={"weight": 10})

        path = db.shortest_path(alice.id, dave.id, weight_key="weight")
        assert path == [alice.id, bob.id, dave.id]

    def test_missing_weight_defaults_to_one(self, linear_graph):
        db, alice, bob, carol, dave = linear_graph
        path = db.shortest_path(alice.id, dave.id, weight_key="weight")
        assert path == [alice.id, bob.id, carol.id, dave.id]

    def test_relation_type_filter_ignores_cheaper_edge_of_other_relation(self, db):
        alice = db.add_node("Alice", "Person")
        bob = db.add_node("Bob", "Person")
        carol = db.add_node("Carol", "Person")
        dave = db.add_node("Dave", "Person")
        db.add_edge(alice.id, bob.id, "follows", props={"weight": 1})
        db.add_edge(bob.id, carol.id, "follows", props={"weight": 1})
        db.add_edge(carol.id, dave.id, "follows", props={"weight": 1})
        db.add_edge(alice.id, dave.id, "shortcut", props={"weight": 1})

        path = db.shortest_path(alice.id, dave.id, weight_key="weight", relation_type="follows")
        assert path == [alice.id, bob.id, carol.id, dave.id]

    def test_negative_weight_raises(self, db):
        alice = db.add_node("Alice", "Person")
        bob = db.add_node("Bob", "Person")
        db.add_edge(alice.id, bob.id, "follows", props={"weight": -1})

        with pytest.raises(NegativeWeightError):
            db.shortest_path(alice.id, bob.id, weight_key="weight")

    def test_cheaper_indirect_route_overrides_earlier_direct_relaxation(self, db):
        """Regression-shape test: a node first reached via a pricier direct edge
        must be re-relaxed to the cheaper route found afterward, and the stale
        heap entry for the pricier route must not corrupt the final path."""
        alice = db.add_node("Alice", "Person")
        bob = db.add_node("Bob", "Person")
        carol = db.add_node("Carol", "Person")
        dave = db.add_node("Dave", "Person")
        db.add_edge(alice.id, bob.id, "follows", props={"weight": 5})
        db.add_edge(alice.id, carol.id, "follows", props={"weight": 1})
        db.add_edge(carol.id, bob.id, "follows", props={"weight": 1})
        db.add_edge(bob.id, dave.id, "follows", props={"weight": 1})

        path = db.shortest_path(alice.id, dave.id, weight_key="weight")
        assert path == [alice.id, carol.id, bob.id, dave.id]


class TestInvalidWeight:
    @pytest.fixture
    def pair(self, db):
        alice = db.add_node("Alice", "Person")
        bob = db.add_node("Bob", "Person")
        return db, alice, bob

    @pytest.mark.parametrize(
        "weight",
        ["1", "heavy", True, False, None, {"value": 1}, [1]],
        ids=["numeric-str", "str", "true", "false", "none", "dict", "list"],
    )
    def test_non_numeric_weight_raises(self, pair, weight):
        db, alice, bob = pair
        db.add_edge(alice.id, bob.id, "follows", props={"weight": weight})

        with pytest.raises(InvalidWeightError):
            db.shortest_path(alice.id, bob.id, weight_key="weight")

    def test_is_a_value_error(self, pair):
        db, alice, bob = pair
        db.add_edge(alice.id, bob.id, "follows", props={"weight": "x"})

        with pytest.raises(ValueError):
            db.shortest_path(alice.id, bob.id, weight_key="weight")

    def test_error_carries_edge_and_weight(self, pair):
        db, alice, bob = pair
        db.add_edge(alice.id, bob.id, "follows", props={"weight": "heavy"})

        with pytest.raises(InvalidWeightError) as exc:
            db.shortest_path(alice.id, bob.id, weight_key="weight")

        err = exc.value
        assert (err.src_id, err.relation_type, err.dst_id, err.weight) == (alice.id, "follows", bob.id, "heavy")
        message = str(err)
        assert str(alice.id) in message and str(bob.id) in message
        assert "follows" in message and "'heavy'" in message and "str" in message

    def test_float_and_zero_weights_are_valid(self, db):
        alice = db.add_node("Alice", "Person")
        bob = db.add_node("Bob", "Person")
        carol = db.add_node("Carol", "Person")
        db.add_edge(alice.id, bob.id, "follows", props={"weight": 0})
        db.add_edge(bob.id, carol.id, "follows", props={"weight": 0.5})
        db.add_edge(alice.id, carol.id, "shortcut", props={"weight": 1})

        assert db.shortest_path(alice.id, carol.id, weight_key="weight") == [alice.id, bob.id, carol.id]

    def test_missing_weight_still_counts_as_one(self, db):
        """Only a present, non-numeric weight is invalid; an absent key defaults to 1."""
        alice = db.add_node("Alice", "Person")
        bob = db.add_node("Bob", "Person")
        carol = db.add_node("Carol", "Person")
        db.add_edge(alice.id, bob.id, "follows")
        db.add_edge(bob.id, carol.id, "follows")
        db.add_edge(alice.id, carol.id, "shortcut", props={"weight": 3})

        assert db.shortest_path(alice.id, carol.id, weight_key="weight") == [alice.id, bob.id, carol.id]

    def test_bad_weight_beyond_the_end_is_not_reached(self, pair):
        """The search stops at end, so an edge leaving end is never relaxed."""
        db, alice, bob = pair
        carol = db.add_node("Carol", "Person")
        db.add_edge(alice.id, bob.id, "follows", props={"weight": 1})
        db.add_edge(bob.id, carol.id, "follows", props={"weight": "bad"})

        assert db.shortest_path(alice.id, bob.id, weight_key="weight") == [alice.id, bob.id]

    def test_bad_weight_in_another_component_is_ignored(self, pair):
        db, alice, bob = pair
        x = db.add_node("X", "Person")
        y = db.add_node("Y", "Person")
        db.add_edge(alice.id, bob.id, "follows", props={"weight": 1})
        db.add_edge(x.id, y.id, "follows", props={"weight": None})

        assert db.shortest_path(alice.id, bob.id, weight_key="weight") == [alice.id, bob.id]

    def test_bad_weight_on_filtered_out_relation_is_ignored(self, pair):
        db, alice, bob = pair
        db.add_edge(alice.id, bob.id, "follows", props={"weight": 1})
        db.add_edge(alice.id, bob.id, "blocked_by", props={"weight": "bad"})

        path = db.shortest_path(alice.id, bob.id, weight_key="weight", relation_type="follows")
        assert path == [alice.id, bob.id]

    def test_bad_weight_on_relation_filtered_search_raises(self, pair):
        db, alice, bob = pair
        db.add_edge(alice.id, bob.id, "follows", props={"weight": [2]})

        with pytest.raises(InvalidWeightError):
            db.shortest_path(alice.id, bob.id, weight_key="weight", relation_type="follows")

    def test_unweighted_search_ignores_bad_weights(self, pair):
        db, alice, bob = pair
        db.add_edge(alice.id, bob.id, "follows", props={"weight": "bad"})

        assert db.shortest_path(alice.id, bob.id) == [alice.id, bob.id]

    def test_other_weight_key_is_not_checked(self, pair):
        db, alice, bob = pair
        db.add_edge(alice.id, bob.id, "follows", props={"weight": "bad", "cost": 2})

        assert db.shortest_path(alice.id, bob.id, weight_key="cost") == [alice.id, bob.id]


@pytest.fixture
def diamond():
    """a -follows-> b -follows-> d (weights 1, 1) and a -follows-> c -follows-> d (weights 5, 5).
    Built through operations on a bare GraphIndex, below the SproutDB facade."""
    index = GraphIndex(GraphStorage())
    a, b, c, d = (Node(name=n, label="Person") for n in "abcd")
    for n in (a, b, c, d):
        add_node(index, n)
    for src, dst, w in [(a, b, 1), (b, d, 1), (a, c, 5), (c, d, 5)]:
        add_edge(index, Edge(src_id=src.id, dst_id=dst.id, relation_type="follows", props={"weight": w}))
    return index, GraphTraversal(index._store, index), a, b, c, d


class TestTraversalAfterRemoval:
    def test_unfiltered_bfs_does_not_visit_removed_edge_target(self, diamond):
        index, trav, a, b, c, d = diamond
        remove_edge(index, (a.id, "follows", b.id))
        remove_edge(index, (b.id, "follows", d.id))

        assert b.id not in [n for n, _ in trav.bfs(a.id)]

    def test_relation_filtered_bfs_after_edge_removal(self, diamond):
        index, trav, a, b, c, d = diamond
        remove_edge(index, (a.id, "follows", b.id))

        reached = [n for n, _ in trav.bfs(a.id, relation_type="follows")]
        assert b.id not in reached and d.id in reached

    def test_relation_filtered_dijkstra_routes_around_removed_node(self, diamond):
        """Regression: before GraphIndex removal existed, relation_index kept the
        removed node and filtered Dijkstra raised KeyError from get_edge."""
        index, trav, a, b, c, d = diamond
        assert trav.shortest_path(a.id, d.id, weight_key="weight", relation_type="follows") == [a.id, b.id, d.id]

        remove_node(index, b.id)

        assert trav.shortest_path(a.id, d.id, weight_key="weight", relation_type="follows") == [a.id, c.id, d.id]
        assert trav.shortest_path(a.id, d.id, weight_key="weight") == [a.id, c.id, d.id]

    def test_removed_node_is_not_a_valid_start(self, diamond):
        index, trav, a, b, c, d = diamond
        remove_node(index, a.id)
        with pytest.raises(NodeNotFoundError):
            trav.bfs(a.id)
        with pytest.raises(NodeNotFoundError):
            trav.shortest_path(a.id, d.id)
        with pytest.raises(NodeNotFoundError):
            trav.shortest_path(d.id, a.id)

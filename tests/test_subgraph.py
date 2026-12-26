from uuid import uuid4

import pytest

from sproutdb.exceptions import NodeNotFoundError
from sproutdb.graph import Edge, GraphIndex, GraphStorage, Node
from sproutdb.traversal import GraphTraversal
from tests.helpers import add_edge, add_node


@pytest.fixture
def graph():
    """Returns (index, traversal, add_node, add_edge) helpers over a fresh graph."""
    index = GraphIndex(GraphStorage())
    traversal = GraphTraversal(index._store, index)

    def node(name, label="Person"):
        n = Node(name=name, label=label)
        add_node(index, n)
        return n

    def edge(src, dst, rel="follows"):
        add_edge(index, Edge(src_id=src.id, dst_id=dst.id, relation_type=rel))

    return index, traversal, node, edge


def ids(sg):
    return set(sg.nodes)


def triples(sg):
    return {(e.src_id, e.relation_type, e.dst_id) for e in sg.edges}


class TestDirection:
    @pytest.fixture
    def star(self, graph):
        # in1 -> a -> out1
        index, trav, node, edge = graph
        a, in1, out1 = node("A"), node("In1"), node("Out1")
        edge(in1, a)
        edge(a, out1)
        return trav, a, in1, out1

    def test_out_follows_outgoing_edges_only(self, star):
        trav, a, in1, out1 = star
        assert ids(trav.subgraph([a.id], depth=1, direction="out")) == {a.id, out1.id}

    def test_in_follows_incoming_edges_only(self, star):
        trav, a, in1, out1 = star
        assert ids(trav.subgraph([a.id], depth=1, direction="in")) == {a.id, in1.id}

    def test_both_follows_either_direction(self, star):
        trav, a, in1, out1 = star
        assert ids(trav.subgraph([a.id], depth=1, direction="both")) == {a.id, in1.id, out1.id}

    def test_default_direction_is_both(self, star):
        trav, a, in1, out1 = star
        assert ids(trav.subgraph([a.id])) == {a.id, in1.id, out1.id}


class TestDepth:
    @pytest.fixture
    def chain(self, graph):
        index, trav, node, edge = graph
        a, b, c, d = node("A"), node("B"), node("C"), node("D")
        edge(a, b)
        edge(b, c)
        edge(c, d)
        return trav, a, b, c, d

    def test_depth_zero_returns_only_the_seeds(self, chain):
        trav, a, b, c, d = chain
        sg = trav.subgraph([a.id], depth=0)
        assert ids(sg) == {a.id}
        assert sg.edges == []

    def test_depth_limits_how_far_the_walk_goes(self, chain):
        trav, a, b, c, d = chain
        assert ids(trav.subgraph([a.id], depth=2, direction="out")) == {a.id, b.id, c.id}

    def test_nodes_are_ordered_seeds_first_then_by_distance(self, chain):
        trav, a, b, c, d = chain
        assert list(trav.subgraph([a.id], depth=3, direction="out").nodes) == [a.id, b.id, c.id, d.id]


class TestSeeds:
    def test_multiple_seeds_expand_together(self, graph):
        index, trav, node, edge = graph
        a, b, x, y = node("A"), node("B"), node("X"), node("Y")
        edge(a, x)
        edge(b, y)
        assert ids(trav.subgraph([a.id, b.id], depth=1, direction="out")) == {a.id, b.id, x.id, y.id}

    def test_duplicate_seeds_are_collapsed(self, graph):
        index, trav, node, edge = graph
        a = node("A")
        sg = trav.subgraph([a.id, a.id, a.id], depth=1)
        assert list(sg.nodes) == [a.id]

    def test_empty_seed_list_gives_an_empty_subgraph(self, graph):
        index, trav, node, edge = graph
        node("A")
        sg = trav.subgraph([], depth=2)
        assert sg.nodes == {} and sg.edges == []

    def test_unknown_seed_names_the_missing_id(self, graph):
        index, trav, node, edge = graph
        a, ghost = node("A"), uuid4()
        with pytest.raises(NodeNotFoundError) as exc:
            trav.subgraph([a.id, ghost])
        assert exc.value.node_id == ghost


class TestMaxNodes:
    @pytest.fixture
    def hub(self, graph):
        # hub -> x1..x5 (distance 1), x1 -> far (distance 2)
        index, trav, node, edge = graph
        hub = node("Hub")
        near = [node(f"X{i}") for i in range(1, 6)]
        far = node("Far")
        for x in near:
            edge(hub, x)
        edge(near[0], far)
        return trav, hub, near, far

    def test_cap_limits_the_node_count(self, hub):
        trav, hub_node, near, far = hub
        assert len(trav.subgraph([hub_node.id], depth=2, direction="out", max_nodes=4).nodes) == 4

    def test_cap_keeps_the_nearest_nodes(self, hub):
        trav, hub_node, near, far = hub
        sg = trav.subgraph([hub_node.id], depth=2, direction="out", max_nodes=6)
        assert ids(sg) == {hub_node.id, *(x.id for x in near)}  # all distance-1 kept, distance-2 dropped

    def test_cap_prefers_near_nodes_across_seeds(self, graph):
        """s1 -> p1 and s2 -> q1 -> q2. A depth-first walk dives s2 -> q1 -> q2 and
        hits the cap before reaching p1; breadth-first keeps every distance-1 node."""
        index, trav, node, edge = graph
        s1, s2, p1, q1, q2 = node("S1"), node("S2"), node("P1"), node("Q1"), node("Q2")
        edge(s1, p1)
        edge(s2, q1)
        edge(q1, q2)
        sg = trav.subgraph([s1.id, s2.id], depth=3, direction="out", max_nodes=4)
        assert ids(sg) == {s1.id, s2.id, p1.id, q1.id}

    def test_seeds_are_kept_even_beyond_the_cap(self, graph):
        index, trav, node, edge = graph
        seeds = [node("A"), node("B"), node("C")]
        sg = trav.subgraph([s.id for s in seeds], depth=1, max_nodes=1)
        assert ids(sg) == {s.id for s in seeds}

    def test_no_cap_by_default(self, hub):
        trav, hub_node, near, far = hub
        assert len(trav.subgraph([hub_node.id], depth=2, direction="out").nodes) == 7


class TestInducedEdges:
    def test_only_edges_between_collected_nodes(self, graph):
        index, trav, node, edge = graph
        a, b, c = node("A"), node("B"), node("C")
        edge(a, b)
        edge(b, c)
        assert triples(trav.subgraph([a.id], depth=1, direction="out")) == {(a.id, "follows", b.id)}

    def test_reverse_edge_included_even_with_direction_out(self, graph):
        index, trav, node, edge = graph
        a, b = node("A"), node("B")
        edge(a, b)
        edge(b, a, "blocks")
        sg = trav.subgraph([a.id], depth=1, direction="out")
        assert triples(sg) == {(a.id, "follows", b.id), (b.id, "blocks", a.id)}

    def test_parallel_relations_between_a_pair_are_all_included(self, graph):
        index, trav, node, edge = graph
        a, b = node("A"), node("B")
        edge(a, b, "follows")
        edge(a, b, "likes")
        assert len(trav.subgraph([a.id], depth=1).edges) == 2

    def test_self_loop_appears_once(self, graph):
        index, trav, node, edge = graph
        a = node("A")
        edge(a, a, "self")
        sg = trav.subgraph([a.id], depth=1, direction="both")
        assert triples(sg) == {(a.id, "self", a.id)}
        assert len(sg.edges) == 1

    def test_holds_the_live_stored_objects(self, graph):
        index, trav, node, edge = graph
        a, b = node("A"), node("B")
        edge(a, b)
        sg = trav.subgraph([a.id], depth=1)
        assert sg.nodes[a.id] is index._store._nodes[a.id]
        assert sg.edges[0] is index._store._succ[a.id][b.id]["follows"]


class TestValidation:
    @pytest.mark.parametrize(
        "kwargs",
        [{"depth": -1}, {"direction": "sideways"}, {"max_nodes": 0}, {"max_nodes": -3}],
    )
    def test_bad_arguments_raise_value_error(self, graph, kwargs):
        index, trav, node, edge = graph
        a = node("A")
        with pytest.raises(ValueError):
            trav.subgraph([a.id], **kwargs)


class TestToTriples:
    def test_edge_lines_include_names_labels_and_direction(self, graph):
        index, trav, node, edge = graph
        sam, openai = node("Sam Altman", "Person"), node("OpenAI", "Org")
        edge(sam, openai, "ceo_of")
        assert trav.subgraph([openai.id], depth=1).to_triples() == ["Sam Altman (Person) -[ceo_of]-> OpenAI (Org)"]

    def test_edgeless_seed_still_gets_a_line(self, graph):
        index, trav, node, edge = graph
        ilya = node("Ilya Sutskever", "Person")
        assert trav.subgraph([ilya.id], depth=1).to_triples() == ["Ilya Sutskever (Person)"]

    def test_edge_lines_come_before_edgeless_nodes(self, graph):
        index, trav, node, edge = graph
        loner, a, b = node("Loner"), node("A"), node("B")
        edge(a, b)
        lines = trav.subgraph([loner.id, a.id], depth=1, direction="out").to_triples()
        assert lines == ["A (Person) -[follows]-> B (Person)", "Loner (Person)"]

    def test_same_name_nodes_are_told_apart_by_label(self, graph):
        index, trav, node, edge = graph
        company, fruit, tim = node("Apple", "Company"), node("Apple", "Fruit"), node("Tim", "Person")
        edge(tim, company, "ceo_of")
        edge(tim, fruit, "eats")
        lines = set(trav.subgraph([tim.id], depth=1).to_triples())
        assert lines == {"Tim (Person) -[ceo_of]-> Apple (Company)", "Tim (Person) -[eats]-> Apple (Fruit)"}


class TestWalkRelationFilterIncoming:
    def test_in_direction_respects_relation_type(self, graph):
        """_walk_graph's incoming relation filter (get_predecessors_by_relation_type) isn't
        reachable through bfs, which only walks outgoing edges, so it's checked directly."""
        index, trav, node, edge = graph
        a, follower, blocker = node("A"), node("Follower"), node("Blocker")
        edge(follower, a, "follows")
        edge(blocker, a, "blocks")
        visited = trav._walk_graph([a.id], max_depth=1, direction="in", relation_type="follows")
        assert set(visited) == {a.id, follower.id}


class TestRelationFilter:
    @pytest.fixture
    def org(self, graph):
        """alice -works_at-> acme, alice -follows-> bob, bob -works_at-> acme, acme -owns-> widget."""
        index, trav, node, edge = graph
        alice, bob, acme, widget = node("Alice"), node("Bob"), node("Acme", "Org"), node("Widget", "Product")
        edge(alice, acme, "works_at")
        edge(alice, bob, "follows")
        edge(bob, acme, "works_at")
        edge(acme, widget, "owns")
        return trav, alice, bob, acme, widget

    def test_walk_follows_only_the_given_relation(self, org):
        trav, alice, bob, acme, widget = org
        sg = trav.subgraph([alice.id], depth=2, direction="out", relation_type="works_at")
        assert ids(sg) == {alice.id, acme.id}  # follows -> bob and owns -> widget are not walked

    def test_edges_are_only_the_given_relation(self, org):
        """Bob is reached through works_at, but alice -follows-> bob must not come back."""
        trav, alice, bob, acme, widget = org
        sg = trav.subgraph([acme.id], depth=1, direction="in", relation_type="works_at")
        assert ids(sg) == {acme.id, alice.id, bob.id}
        assert triples(sg) == {(alice.id, "works_at", acme.id), (bob.id, "works_at", acme.id)}

    def test_each_matching_edge_appears_once(self, org):
        trav, alice, bob, acme, widget = org
        sg = trav.subgraph([acme.id], depth=1, direction="in", relation_type="works_at")
        assert len(sg.edges) == 2
        assert all(isinstance(e, Edge) for e in sg.edges)

    @pytest.mark.parametrize("direction", ["out", "in", "both"])
    def test_filter_applies_in_every_direction(self, org, direction):
        trav, alice, bob, acme, widget = org
        sg = trav.subgraph([bob.id], depth=2, direction=direction, relation_type="works_at")
        assert {e.relation_type for e in sg.edges} <= {"works_at"}

    def test_both_directions_reach_coworkers(self, org):
        trav, alice, bob, acme, widget = org
        sg = trav.subgraph([bob.id], depth=2, direction="both", relation_type="works_at")
        assert ids(sg) == {bob.id, acme.id, alice.id}
        assert triples(sg) == {(bob.id, "works_at", acme.id), (alice.id, "works_at", acme.id)}

    def test_pair_with_other_relations_only_is_skipped(self, graph):
        """Regression guard: by_rel.get() is None for a visited pair that only has other relations."""
        index, trav, node, edge = graph
        a, b, c = node("A"), node("B"), node("C")
        edge(a, b, "r")
        edge(b, a, "other")  # both ends visited, wrong relation
        edge(a, c, "r")
        sg = trav.subgraph([a.id], depth=1, direction="out", relation_type="r")
        assert triples(sg) == {(a.id, "r", b.id), (a.id, "r", c.id)}

    def test_parallel_relations_keep_only_the_match(self, graph):
        index, trav, node, edge = graph
        a, b = node("A"), node("B")
        edge(a, b, "follows")
        edge(a, b, "likes")
        sg = trav.subgraph([a.id], depth=1, relation_type="likes")
        assert triples(sg) == {(a.id, "likes", b.id)}

    def test_unknown_relation_returns_only_the_seeds(self, org):
        trav, alice, *_ = org
        sg = trav.subgraph([alice.id], depth=3, relation_type="nope")
        assert ids(sg) == {alice.id}
        assert sg.edges == []
        assert sg.to_triples() == ["Alice (Person)"]

    def test_triples_leave_out_other_relations(self, org):
        trav, alice, bob, acme, widget = org
        lines = trav.subgraph([acme.id], depth=1, relation_type="owns").to_triples()
        assert lines == ["Acme (Org) -[owns]-> Widget (Product)"]

    def test_none_means_every_relation(self, org):
        trav, alice, bob, acme, widget = org
        assert trav.subgraph([alice.id], depth=2, relation_type=None) == trav.subgraph([alice.id], depth=2)


class TestChunkIds:
    """SubGraph.chunk_ids() links retrieved facts back to the chunks they came from."""

    @pytest.fixture
    def db(self):
        from sproutdb import SproutDB

        return SproutDB()

    def test_nodes_nearest_first_then_edges(self, db):
        # seed -> near -> far, edges carry their own chunks
        seed = db.add_node("Seed", "P", {"chunk_ids": [1]})
        near = db.add_node("Near", "P", {"chunk_ids": [2]})
        far = db.add_node("Far", "P", {"chunk_ids": [3]})
        db.add_edge(seed.id, near.id, "r", {"chunk_ids": [10]})
        db.add_edge(near.id, far.id, "r", {"chunk_ids": [11]})
        sg = db.subgraph([seed.id], depth=2, direction="out")
        assert sg.chunk_ids()[:3] == [1, 2, 3]  # nodes by distance from the seed
        assert set(sg.chunk_ids()[3:]) == {10, 11}  # then edges

    def test_duplicates_across_nodes_and_edges_appear_once_at_first_sighting(self, db):
        a = db.add_node("A", "P", {"chunk_ids": [1, 2]})
        b = db.add_node("B", "P", {"chunk_ids": [2, 3]})
        db.add_edge(a.id, b.id, "r", {"chunk_ids": [3, 1, 4]})
        assert db.subgraph([a.id]).chunk_ids() == [1, 2, 3, 4]

    def test_string_ids(self, db):
        a = db.add_node("A", "P", {"chunk_ids": ["doc1#0", "doc1#1"]})
        assert db.subgraph([a.id]).chunk_ids() == ["doc1#0", "doc1#1"]

    def test_ids_accumulated_by_merging(self, db):
        db.merge_node("Acme", "Org", {"chunk_ids": [1]})
        node = db.merge_node("acme", "Org", {"chunk_ids": [7]})
        assert db.subgraph([node.id]).chunk_ids() == [1, 7]

    def test_items_without_the_key_are_skipped(self, db):
        a = db.add_node("A", "P")
        b = db.add_node("B", "P", {"chunk_ids": [5]})
        db.add_edge(a.id, b.id, "r", {"weight": 1})
        assert db.subgraph([a.id]).chunk_ids() == [5]

    @pytest.mark.parametrize("value", [7, "7", None, {"id": 7}])
    def test_non_list_values_are_skipped(self, db, value):
        a = db.add_node("A", "P", {"chunk_ids": value})
        assert db.subgraph([a.id]).chunk_ids() == []

    def test_bools_are_not_ids(self, db):
        """isinstance(True, int) is True, so bool needs its own check."""
        a = db.add_node("A", "P", {"chunk_ids": [True, 1, False]})
        assert db.subgraph([a.id]).chunk_ids() == [1]

    def test_unhashable_and_non_id_values_are_skipped_not_raised(self, db):
        """Regression: a nested list or dict reached the seen-set and raised TypeError."""
        a = db.add_node("A", "P", {"chunk_ids": [[1, 2], {"id": 3}, 4]})
        assert db.subgraph([a.id]).chunk_ids() == [4]

    def test_floats_and_none_are_not_ids(self, db):
        a = db.add_node("A", "P", {"chunk_ids": [1.5, None, 2]})
        assert db.subgraph([a.id]).chunk_ids() == [2]

    def test_custom_key(self, db):
        a = db.add_node("A", "P", {"source_ids": ["s1"], "chunk_ids": [1]})
        sg = db.subgraph([a.id])
        assert sg.chunk_ids(key="source_ids") == ["s1"]
        assert sg.chunk_ids() == [1]

    def test_only_items_inside_the_subgraph_count(self, db):
        a = db.add_node("A", "P", {"chunk_ids": [1]})
        b = db.add_node("B", "P", {"chunk_ids": [2]})
        c = db.add_node("C", "P", {"chunk_ids": [3]})
        db.add_edge(a.id, b.id, "r", {"chunk_ids": [10]})
        db.add_edge(b.id, c.id, "r", {"chunk_ids": [11]})
        assert db.subgraph([a.id], depth=1, direction="out").chunk_ids() == [1, 2, 10]

    def test_respects_the_relation_filter(self, db):
        a = db.add_node("A", "P")
        b = db.add_node("B", "P")
        db.add_edge(a.id, b.id, "keep", {"chunk_ids": [1]})
        db.add_edge(a.id, b.id, "drop", {"chunk_ids": [2]})
        assert db.subgraph([a.id], relation_type="keep").chunk_ids() == [1]

    def test_empty_subgraph(self):
        from sproutdb.graph import SubGraph

        assert SubGraph().chunk_ids() == []

    def test_returns_a_new_list(self, db):
        a = db.add_node("A", "P", {"chunk_ids": [1]})
        sg = db.subgraph([a.id])
        sg.chunk_ids().append(99)
        assert sg.chunk_ids() == [1]
        assert db.get_node(a.id).props["chunk_ids"] == [1]

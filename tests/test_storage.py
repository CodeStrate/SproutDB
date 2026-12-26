from uuid import uuid4

import pytest

from sproutdb.exceptions import EdgeNotFoundError, NodeNotFoundError
from sproutdb.graph.schemas import Edge, Node
from sproutdb.graph.storage import GraphStorage
from tests.helpers import (
    add_edge,
    add_node,
    assert_storage_consistent,
    remove_edge,
    remove_node,
    update_edge_props,
    update_node_props,
)


@pytest.fixture
def storage():
    return GraphStorage()


@pytest.fixture
def alice():
    return Node(name="Alice", label="Person", props={"age": 30})


@pytest.fixture
def bob():
    return Node(name="Bob", label="Person", props={"age": 25})


class TestAddNode:
    def test_add_registers_node(self, storage, alice):
        add_node(storage, alice)
        assert storage._nodes[alice.id] == alice

    def test_add_registers_name_index(self, storage, alice):
        add_node(storage, alice)
        assert alice.id in storage._ids_for_name("Alice")

    def test_add_initializes_empty_succ_entry(self, storage, alice):
        add_node(storage, alice)
        assert storage._succ[alice.id] == {}

    def test_duplicate_name_creates_two_distinct_nodes(self, storage):
        alice1 = Node(name="Alice", label="Person")
        alice2 = Node(name="Alice", label="Person")
        add_node(storage, alice1)
        add_node(storage, alice2)

        assert alice1.id != alice2.id
        assert set(storage._ids_for_name("Alice")) == {alice1.id, alice2.id}


class TestNameNormalization:
    @pytest.mark.parametrize("query", ["OpenAI", "openai", "  OPENAI ", "OpenAI\t"])
    def test_case_and_outer_whitespace_variants_find_the_same_node(self, storage, query):
        node = Node(name="OpenAI", label="Org")
        add_node(storage, node)
        assert storage._ids_for_name(query) == [node.id]

    def test_internal_whitespace_runs_collapse(self, storage):
        node = Node(name="Open  AI", label="Org")
        add_node(storage, node)
        assert storage._ids_for_name("open ai") == [node.id]

    def test_original_display_name_is_kept(self, storage):
        node = Node(name="OpenAI", label="Org")
        add_node(storage, node)
        assert storage._nodes[node.id].name == "OpenAI"

    def test_variants_share_one_index_entry(self, storage):
        n1 = Node(name="OpenAI", label="Org")
        n2 = Node(name="openai ", label="Org")
        add_node(storage, n1)
        add_node(storage, n2)
        assert set(storage._ids_for_name("OPENAI")) == {n1.id, n2.id}
        assert len(storage._name_idx) == 1
        assert_storage_consistent(storage)

    def test_removing_one_variant_keeps_the_other(self, storage):
        n1 = Node(name="OpenAI", label="Org")
        n2 = Node(name="openai", label="Org")
        add_node(storage, n1)
        add_node(storage, n2)
        remove_node(storage, n1.id)
        assert storage._ids_for_name("OpenAI") == [n2.id]
        assert_storage_consistent(storage)

    def test_removing_last_node_with_non_normalized_name_fully_removes_it(self, storage):
        """Regression: the name key was deleted by raw name ("OpenAI") after the
        node was already gone from _nodes/_succ/_pred, raising KeyError mid-removal."""
        node = Node(name="OpenAI", label="Org")
        add_node(storage, node)
        remove_node(storage, node.id)
        assert storage._ids_for_name("openai") == []
        assert len(storage._name_idx) == 0
        assert_storage_consistent(storage)

    def test_returned_ids_are_not_the_internal_list(self, storage, alice):
        add_node(storage, alice)
        storage._ids_for_name("Alice").clear()
        assert storage._ids_for_name("Alice") == [alice.id]

    @pytest.mark.parametrize("blank", ["", "   ", "\t\n"])
    def test_blank_names_are_rejected(self, blank):
        with pytest.raises(ValueError):
            Node(name=blank, label="Person")

    def test_readding_same_node_id_raises(self, storage, alice):
        add_node(storage, alice)
        with pytest.raises(ValueError):
            add_node(storage, alice)


class TestAddEdge:
    def test_add_edge_requires_existing_src(self, storage, alice, bob):
        add_node(storage, bob)
        edge = Edge(src_id=alice.id, dst_id=bob.id, relation_type="follows")
        with pytest.raises(KeyError):
            add_edge(storage, edge)

    def test_add_edge_requires_existing_dst(self, storage, alice, bob):
        add_node(storage, alice)
        edge = Edge(src_id=alice.id, dst_id=bob.id, relation_type="follows")
        with pytest.raises(KeyError):
            add_edge(storage, edge)

    def test_add_edge_then_neighbors_round_trips(self, storage, alice, bob):
        add_node(storage, alice)
        add_node(storage, bob)
        edge = Edge(src_id=alice.id, dst_id=bob.id, relation_type="follows", props={"since": 2020})
        add_edge(storage, edge)

        fetched = storage._neighbors(alice.id)[bob.id]["follows"]
        assert fetched.relation_type == "follows"
        assert fetched.props == {"since": 2020}

    def test_readding_same_triple_merges_props(self, storage, alice, bob):
        add_node(storage, alice)
        add_node(storage, bob)
        add_edge(storage, Edge(src_id=alice.id, dst_id=bob.id, relation_type="follows", props={"since": 2020}))
        add_edge(storage, Edge(src_id=alice.id, dst_id=bob.id, relation_type="follows", props={"weight": 5}))

        fetched = storage._neighbors(alice.id)[bob.id]["follows"]
        assert fetched.props == {"since": 2020, "weight": 5}

    def test_readding_same_triple_resolves_conflicts_by_majority(self, storage, alice, bob):
        add_node(storage, alice)
        add_node(storage, bob)
        follows = dict(src_id=alice.id, dst_id=bob.id, relation_type="follows")
        add_edge(storage, Edge(**follows, props={"weight": 1}))

        add_edge(storage, Edge(**follows, props={"weight": 2}))
        assert storage._neighbors(alice.id)[bob.id]["follows"].props == {"weight": 1}  # 1-1 tie keeps current

        add_edge(storage, Edge(**follows, props={"weight": 2}))
        assert storage._neighbors(alice.id)[bob.id]["follows"].props == {"weight": 2}  # 2-1 majority flips

    def test_multiple_relation_types_between_same_pair_coexist(self, storage, alice, bob):
        add_node(storage, alice)
        add_node(storage, bob)
        add_edge(storage, Edge(src_id=alice.id, dst_id=bob.id, relation_type="follows"))
        add_edge(storage, Edge(src_id=alice.id, dst_id=bob.id, relation_type="blocked_by"))

        edges = storage._neighbors(alice.id)[bob.id]
        assert set(edges.keys()) == {"follows", "blocked_by"}
        assert edges["follows"].id != edges["blocked_by"].id

    def test_edge_is_directed(self, storage, alice, bob):
        add_node(storage, alice)
        add_node(storage, bob)
        add_edge(storage, Edge(src_id=alice.id, dst_id=bob.id, relation_type="follows"))

        assert storage._neighbors(bob.id) == {}


class TestNeighbors:
    def test_neighbors_empty_for_isolated_node(self, storage, alice):
        add_node(storage, alice)
        assert storage._neighbors(alice.id) == {}

    def test_neighbors_empty_for_unknown_node(self, storage):
        from uuid import uuid4

        assert storage._neighbors(uuid4()) == {}

    def test_neighbors_groups_by_dst_then_relation_type(self, storage, alice, bob):
        add_node(storage, alice)
        add_node(storage, bob)
        add_edge(storage, Edge(src_id=alice.id, dst_id=bob.id, relation_type="follows"))
        add_edge(storage, Edge(src_id=alice.id, dst_id=bob.id, relation_type="blocked_by"))

        neighbors = storage._neighbors(alice.id)
        assert set(neighbors.keys()) == {bob.id}
        assert set(neighbors[bob.id].keys()) == {"follows", "blocked_by"}

    def test_neighbors_does_not_include_incoming_edges(self, storage, alice, bob):
        add_node(storage, alice)
        add_node(storage, bob)
        add_edge(storage, Edge(src_id=alice.id, dst_id=bob.id, relation_type="follows"))

        assert storage._neighbors(bob.id) == {}


class TestEdgeIdentity:
    def test_edge_id_is_deterministic_on_endpoints_and_relation(self, alice, bob):
        e1 = Edge(src_id=alice.id, dst_id=bob.id, relation_type="follows")
        e2 = Edge(src_id=alice.id, dst_id=bob.id, relation_type="follows")
        assert e1.id == e2.id

    def test_edge_id_differs_by_relation_type(self, alice, bob):
        e1 = Edge(src_id=alice.id, dst_id=bob.id, relation_type="follows")
        e2 = Edge(src_id=alice.id, dst_id=bob.id, relation_type="blocked_by")
        assert e1.id != e2.id

    def test_two_distinct_same_named_nodes_do_not_collide_edge_ids(self, bob):
        alice1 = Node(name="Alice", label="Person")
        alice2 = Node(name="Alice", label="Person")
        e1 = Edge(src_id=alice1.id, dst_id=bob.id, relation_type="follows")
        e2 = Edge(src_id=alice2.id, dst_id=bob.id, relation_type="follows")
        assert e1.id != e2.id


@pytest.fixture
def pair(storage, alice, bob):
    """Alice and Bob with one Alice -follows-> Bob edge."""
    add_node(storage, alice)
    add_node(storage, bob)
    add_edge(storage, Edge(src_id=alice.id, dst_id=bob.id, relation_type="follows", props={"since": 2020}))
    return storage, alice, bob


def succ_snapshot(storage):
    return {s: {d: dict(r) for d, r in by_dst.items()} for s, by_dst in storage._succ.items()}


class TestPredecessors:
    def test_pred_holds_the_same_edge_object_as_succ(self, pair):
        storage, alice, bob = pair
        assert storage._pred[bob.id][alice.id]["follows"] is storage._succ[alice.id][bob.id]["follows"]
        assert_storage_consistent(storage)

    def test_duplicate_add_merge_is_visible_through_pred(self, pair):
        storage, alice, bob = pair
        add_edge(storage, Edge(src_id=alice.id, dst_id=bob.id, relation_type="follows", props={"weight": 5}))
        assert storage._predecessors(bob.id)[alice.id]["follows"].props == {"since": 2020, "weight": 5}
        assert_storage_consistent(storage)

    def test_predecessors_unknown_node_is_empty_and_creates_nothing(self, storage):
        ghost = uuid4()
        assert storage._predecessors(ghost) == {}
        assert ghost not in storage._pred


class TestUpdateNodeProps:
    def test_adds_new_keys_and_resolves_conflicts_by_majority(self, storage, alice):
        add_node(storage, alice)  # age 30, seeded with one vote

        update_node_props(storage, alice.id, {"age": 31, "city": "Pune"})
        assert storage._nodes[alice.id].props == {"age": 30, "city": "Pune"}  # 1-1 tie keeps current

        update_node_props(storage, alice.id, {"age": 31})
        assert storage._nodes[alice.id].props["age"] == 31  # 2-1 majority flips

    def test_unknown_node_raises(self, storage):
        with pytest.raises(NodeNotFoundError):
            update_node_props(storage, uuid4(), {"x": 1})


class TestUpdateEdgeProps:
    def test_merges_and_is_visible_from_both_sides(self, pair):
        storage, alice, bob = pair
        edge_id = storage._succ[alice.id][bob.id]["follows"].id
        update_edge_props(storage, (alice.id, "follows", bob.id), {"since": 2021, "weight": 5})
        update_edge_props(storage, (alice.id, "follows", bob.id), {"since": 2021})

        edge = storage._succ[alice.id][bob.id]["follows"]
        assert edge.props == {"since": 2021, "weight": 5}  # 2021 won 2-1, weight was new
        assert storage._pred[bob.id][alice.id]["follows"] is edge
        assert edge.id == edge_id  # id comes from (src, rel, dst), not props
        assert_storage_consistent(storage)

    @pytest.mark.parametrize(
        "which, error",
        [("src", NodeNotFoundError), ("dst", NodeNotFoundError), ("rel", EdgeNotFoundError)],
    )
    def test_miss_raises_without_phantom_entries(self, pair, which, error):
        """A missing endpoint is named before a missing relation, and a miss plants nothing."""
        storage, alice, bob = pair
        key = {
            "src": (uuid4(), "follows", bob.id),
            "dst": (alice.id, "follows", uuid4()),
            "rel": (alice.id, "nope", bob.id),
        }[which]
        before = succ_snapshot(storage)
        with pytest.raises(error):
            update_edge_props(storage, key, {"x": 1})
        assert succ_snapshot(storage) == before


class TestRemoveEdge:
    def test_removes_from_both_sides_and_prunes(self, pair):
        storage, alice, bob = pair
        remove_edge(storage, (alice.id, "follows", bob.id))

        assert storage._neighbors(alice.id) == {}
        assert storage._predecessors(bob.id) == {}
        assert alice.id in storage._succ and bob.id in storage._pred  # level 1 stays
        assert_storage_consistent(storage)

    def test_sibling_relation_on_same_pair_survives(self, pair):
        storage, alice, bob = pair
        add_edge(storage, Edge(src_id=alice.id, dst_id=bob.id, relation_type="blocked_by"))
        remove_edge(storage, (alice.id, "follows", bob.id))

        assert set(storage._neighbors(alice.id)[bob.id]) == {"blocked_by"}
        assert set(storage._predecessors(bob.id)[alice.id]) == {"blocked_by"}
        assert_storage_consistent(storage)

    def test_removed_dst_is_no_longer_a_neighbor(self, pair):
        """Regression: without level-2 pruning, _neighbors still listed bob
        with an empty dict, so BFS would walk a deleted edge."""
        storage, alice, bob = pair
        remove_edge(storage, (alice.id, "follows", bob.id))
        assert bob.id not in storage._neighbors(alice.id)

    @pytest.mark.parametrize(
        "which, error",
        [("src", NodeNotFoundError), ("dst", NodeNotFoundError), ("rel", EdgeNotFoundError)],
    )
    def test_miss_raises_without_phantom_entries(self, pair, which, error):
        """A missing endpoint is named before a missing relation, and a miss plants nothing."""
        storage, alice, bob = pair
        key = {
            "src": (uuid4(), "follows", bob.id),
            "dst": (alice.id, "follows", uuid4()),
            "rel": (alice.id, "nope", bob.id),
        }[which]
        before = succ_snapshot(storage)
        with pytest.raises(error):
            remove_edge(storage, key)
        assert succ_snapshot(storage) == before
        assert_storage_consistent(storage)

    def test_edge_not_found_is_also_a_key_error(self, storage):
        with pytest.raises(KeyError):
            remove_edge(storage, (uuid4(), "follows", uuid4()))


class TestRemoveNode:
    def test_cascades_outgoing_incoming_and_self_loop(self, storage, alice, bob):
        carol = Node(name="Carol", label="Robot")
        for n in (alice, bob, carol):
            add_node(storage, n)
        add_edge(storage, Edge(src_id=alice.id, dst_id=bob.id, relation_type="follows"))
        add_edge(storage, Edge(src_id=carol.id, dst_id=alice.id, relation_type="follows"))
        add_edge(storage, Edge(src_id=alice.id, dst_id=alice.id, relation_type="self"))
        add_edge(storage, Edge(src_id=bob.id, dst_id=carol.id, relation_type="follows"))

        remove_node(storage, alice.id)

        for key in [(alice.id, "follows", bob.id), (carol.id, "follows", alice.id), (alice.id, "self", alice.id)]:
            assert storage._get_edge(key) is None
            assert key not in storage._edge_counts and key not in storage._edge_pins
        assert alice.id not in storage._nodes
        assert alice.id not in storage._predecessors(bob.id)
        assert alice.id not in storage._neighbors(carol.id)
        assert set(storage._neighbors(bob.id)) == {carol.id}  # unrelated edge untouched
        assert_storage_consistent(storage)

    def test_duplicate_named_sibling_survives_in_name_index(self, storage):
        """Regression: deleting the whole name key orphaned every other node
        with the same name from find_node/find_nodes."""
        alice1 = Node(name="Alice", label="Person")
        alice2 = Node(name="Alice", label="Person")
        add_node(storage, alice1)
        add_node(storage, alice2)

        remove_node(storage, alice1.id)

        assert alice2.id in storage._nodes
        assert [i for ids in storage._name_idx.values() for i in ids] == [alice2.id]
        assert_storage_consistent(storage)

    def test_last_node_with_a_name_prunes_the_name_key(self, storage, alice):
        add_node(storage, alice)
        remove_node(storage, alice.id)
        assert not any(storage._name_idx.values()) and len(storage._name_idx) == 0
        assert_storage_consistent(storage)

    def test_isolated_node_is_removed_with_its_counts_and_pins(self, storage, alice):
        add_node(storage, alice)
        remove_node(storage, alice.id)
        assert alice.id not in storage._nodes
        assert alice.id not in storage._node_counts and alice.id not in storage._node_pins
        assert_storage_consistent(storage)

    def test_unknown_node_raises(self, storage):
        with pytest.raises(NodeNotFoundError):
            remove_node(storage, uuid4())


class TestFindEdge:
    @pytest.fixture
    def carol(self):
        return Node(name="Carol", label="Person")

    def test_returns_the_stored_edge(self, storage, alice, bob):
        add_node(storage, alice)
        add_node(storage, bob)
        stored = add_edge(storage, Edge(src_id=alice.id, dst_id=bob.id, relation_type="follows", props={"since": 2020}))
        assert storage._find_edge((alice.id, "follows", bob.id)) is stored

    def test_missing_relation_names_the_edge(self, storage, alice, bob):
        add_node(storage, alice)
        add_node(storage, bob)
        with pytest.raises(EdgeNotFoundError) as exc:
            storage._find_edge((alice.id, "follows", bob.id))
        assert (exc.value.src_id, exc.value.relation_type, exc.value.dst_id) == (alice.id, "follows", bob.id)

    def test_missing_dst(self, storage, alice, bob, carol):
        for n in (alice, bob, carol):
            add_node(storage, n)
        add_edge(storage, Edge(src_id=alice.id, dst_id=carol.id, relation_type="follows"))
        with pytest.raises(EdgeNotFoundError):
            storage._find_edge((alice.id, "follows", bob.id))

    def test_unknown_src(self, storage, bob):
        add_node(storage, bob)
        with pytest.raises(EdgeNotFoundError):
            storage._find_edge((uuid4(), "follows", bob.id))

    def test_a_miss_plants_no_entries(self, storage, alice, bob):
        """_succ is a defaultdict, so a lookup with [] instead of .get() would create entries."""
        add_node(storage, alice)
        add_node(storage, bob)
        ghost = uuid4()
        for key in ((alice.id, "follows", bob.id), (ghost, "follows", bob.id)):
            with pytest.raises(EdgeNotFoundError):
                storage._find_edge(key)
        assert storage._neighbors(alice.id) == {}
        assert ghost not in storage._succ
        assert_storage_consistent(storage)

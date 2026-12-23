from uuid import uuid4

import pytest

from sproutdb.exceptions import EdgeNotFoundError, NodeNotFoundError
from sproutdb.graph.schemas import Edge, Node
from sproutdb.graph.storage import GraphStorage
from tests.helpers import assert_storage_consistent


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
        storage._add_node(alice)
        assert storage._nodes[alice.id] == alice

    def test_add_registers_name_index(self, storage, alice):
        storage._add_node(alice)
        assert alice.id in storage._ids_for_name("Alice")

    def test_add_initializes_empty_succ_entry(self, storage, alice):
        storage._add_node(alice)
        assert storage._succ[alice.id] == {}

    def test_duplicate_name_creates_two_distinct_nodes(self, storage):
        alice1 = Node(name="Alice", label="Person")
        alice2 = Node(name="Alice", label="Person")
        storage._add_node(alice1)
        storage._add_node(alice2)

        assert alice1.id != alice2.id
        assert set(storage._ids_for_name("Alice")) == {alice1.id, alice2.id}


class TestNameNormalization:
    @pytest.mark.parametrize("query", ["OpenAI", "openai", "  OPENAI ", "OpenAI\t"])
    def test_case_and_outer_whitespace_variants_find_the_same_node(self, storage, query):
        node = Node(name="OpenAI", label="Org")
        storage._add_node(node)
        assert storage._ids_for_name(query) == [node.id]

    def test_internal_whitespace_runs_collapse(self, storage):
        node = Node(name="Open  AI", label="Org")
        storage._add_node(node)
        assert storage._ids_for_name("open ai") == [node.id]

    def test_original_display_name_is_kept(self, storage):
        node = Node(name="OpenAI", label="Org")
        storage._add_node(node)
        assert storage._nodes[node.id].name == "OpenAI"

    def test_variants_share_one_index_entry(self, storage):
        n1 = Node(name="OpenAI", label="Org")
        n2 = Node(name="openai ", label="Org")
        storage._add_node(n1)
        storage._add_node(n2)
        assert set(storage._ids_for_name("OPENAI")) == {n1.id, n2.id}
        assert len(storage._name_idx) == 1
        assert_storage_consistent(storage)

    def test_removing_one_variant_keeps_the_other(self, storage):
        n1 = Node(name="OpenAI", label="Org")
        n2 = Node(name="openai", label="Org")
        storage._add_node(n1)
        storage._add_node(n2)
        storage._remove_node(n1.id)
        assert storage._ids_for_name("OpenAI") == [n2.id]
        assert_storage_consistent(storage)

    def test_removing_last_node_with_non_normalized_name_fully_removes_it(self, storage):
        """Regression: the name key was deleted by raw name ("OpenAI") after the
        node was already gone from _nodes/_succ/_pred, raising KeyError mid-removal."""
        node = Node(name="OpenAI", label="Org")
        storage._add_node(node)
        storage._remove_node(node.id)
        assert storage._ids_for_name("openai") == []
        assert len(storage._name_idx) == 0
        assert_storage_consistent(storage)

    def test_returned_ids_are_not_the_internal_list(self, storage, alice):
        storage._add_node(alice)
        storage._ids_for_name("Alice").clear()
        assert storage._ids_for_name("Alice") == [alice.id]

    @pytest.mark.parametrize("blank", ["", "   ", "\t\n"])
    def test_blank_names_are_rejected(self, blank):
        with pytest.raises(ValueError):
            Node(name=blank, label="Person")

    def test_readding_same_node_id_raises(self, storage, alice):
        storage._add_node(alice)
        with pytest.raises(ValueError):
            storage._add_node(alice)


class TestAddEdge:
    def test_add_edge_requires_existing_src(self, storage, alice, bob):
        storage._add_node(bob)
        edge = Edge(src_id=alice.id, dst_id=bob.id, relation_type="follows")
        with pytest.raises(KeyError):
            storage._add_edge(edge)

    def test_add_edge_requires_existing_dst(self, storage, alice, bob):
        storage._add_node(alice)
        edge = Edge(src_id=alice.id, dst_id=bob.id, relation_type="follows")
        with pytest.raises(KeyError):
            storage._add_edge(edge)

    def test_add_edge_then_neighbors_round_trips(self, storage, alice, bob):
        storage._add_node(alice)
        storage._add_node(bob)
        edge = Edge(src_id=alice.id, dst_id=bob.id, relation_type="follows", props={"since": 2020})
        storage._add_edge(edge)

        fetched = storage._neighbors(alice.id)[bob.id]["follows"]
        assert fetched.relation_type == "follows"
        assert fetched.props == {"since": 2020}

    def test_readding_same_triple_merges_props(self, storage, alice, bob):
        storage._add_node(alice)
        storage._add_node(bob)
        storage._add_edge(Edge(src_id=alice.id, dst_id=bob.id, relation_type="follows", props={"since": 2020}))
        storage._add_edge(Edge(src_id=alice.id, dst_id=bob.id, relation_type="follows", props={"weight": 5}))

        fetched = storage._neighbors(alice.id)[bob.id]["follows"]
        assert fetched.props == {"since": 2020, "weight": 5}

    def test_readding_same_triple_resolves_conflicts_by_majority(self, storage, alice, bob):
        storage._add_node(alice)
        storage._add_node(bob)
        follows = dict(src_id=alice.id, dst_id=bob.id, relation_type="follows")
        storage._add_edge(Edge(**follows, props={"weight": 1}))

        storage._add_edge(Edge(**follows, props={"weight": 2}))
        assert storage._neighbors(alice.id)[bob.id]["follows"].props == {"weight": 1}  # 1-1 tie keeps current

        storage._add_edge(Edge(**follows, props={"weight": 2}))
        assert storage._neighbors(alice.id)[bob.id]["follows"].props == {"weight": 2}  # 2-1 majority flips

    def test_multiple_relation_types_between_same_pair_coexist(self, storage, alice, bob):
        storage._add_node(alice)
        storage._add_node(bob)
        storage._add_edge(Edge(src_id=alice.id, dst_id=bob.id, relation_type="follows"))
        storage._add_edge(Edge(src_id=alice.id, dst_id=bob.id, relation_type="blocked_by"))

        edges = storage._neighbors(alice.id)[bob.id]
        assert set(edges.keys()) == {"follows", "blocked_by"}
        assert edges["follows"].id != edges["blocked_by"].id

    def test_edge_is_directed(self, storage, alice, bob):
        storage._add_node(alice)
        storage._add_node(bob)
        storage._add_edge(Edge(src_id=alice.id, dst_id=bob.id, relation_type="follows"))

        assert storage._neighbors(bob.id) == {}


class TestNeighbors:
    def test_neighbors_empty_for_isolated_node(self, storage, alice):
        storage._add_node(alice)
        assert storage._neighbors(alice.id) == {}

    def test_neighbors_empty_for_unknown_node(self, storage):
        from uuid import uuid4

        assert storage._neighbors(uuid4()) == {}

    def test_neighbors_groups_by_dst_then_relation_type(self, storage, alice, bob):
        storage._add_node(alice)
        storage._add_node(bob)
        storage._add_edge(Edge(src_id=alice.id, dst_id=bob.id, relation_type="follows"))
        storage._add_edge(Edge(src_id=alice.id, dst_id=bob.id, relation_type="blocked_by"))

        neighbors = storage._neighbors(alice.id)
        assert set(neighbors.keys()) == {bob.id}
        assert set(neighbors[bob.id].keys()) == {"follows", "blocked_by"}

    def test_neighbors_does_not_include_incoming_edges(self, storage, alice, bob):
        storage._add_node(alice)
        storage._add_node(bob)
        storage._add_edge(Edge(src_id=alice.id, dst_id=bob.id, relation_type="follows"))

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
    storage._add_node(alice)
    storage._add_node(bob)
    storage._add_edge(Edge(src_id=alice.id, dst_id=bob.id, relation_type="follows", props={"since": 2020}))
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
        storage._add_edge(Edge(src_id=alice.id, dst_id=bob.id, relation_type="follows", props={"weight": 5}))
        assert storage._predecessors(bob.id)[alice.id]["follows"].props == {"since": 2020, "weight": 5}
        assert_storage_consistent(storage)

    def test_predecessors_unknown_node_is_empty_and_creates_nothing(self, storage):
        ghost = uuid4()
        assert storage._predecessors(ghost) == {}
        assert ghost not in storage._pred


class TestUpdateNodeProps:
    def test_adds_new_keys_and_resolves_conflicts_by_majority(self, storage, alice):
        storage._add_node(alice)  # age 30, seeded with one vote

        storage._update_node_props(alice.id, {"age": 31, "city": "Pune"})
        assert storage._nodes[alice.id].props == {"age": 30, "city": "Pune"}  # 1-1 tie keeps current

        storage._update_node_props(alice.id, {"age": 31})
        assert storage._nodes[alice.id].props["age"] == 31  # 2-1 majority flips

    def test_unknown_node_raises(self, storage):
        with pytest.raises(NodeNotFoundError):
            storage._update_node_props(uuid4(), {"x": 1})


class TestUpdateEdgeProps:
    def test_merges_and_is_visible_from_both_sides(self, pair):
        storage, alice, bob = pair
        edge_id = storage._succ[alice.id][bob.id]["follows"].id
        storage._update_edge_props((alice.id, "follows", bob.id), {"since": 2021, "weight": 5})
        storage._update_edge_props((alice.id, "follows", bob.id), {"since": 2021})

        edge = storage._succ[alice.id][bob.id]["follows"]
        assert edge.props == {"since": 2021, "weight": 5}  # 2021 won 2-1, weight was new
        assert storage._pred[bob.id][alice.id]["follows"] is edge
        assert edge.id == edge_id  # id comes from (src, rel, dst), not props
        assert_storage_consistent(storage)

    @pytest.mark.parametrize("which", ["src", "dst", "rel"])
    def test_miss_raises_without_phantom_entries(self, pair, which):
        storage, alice, bob = pair
        key = {
            "src": (uuid4(), "follows", bob.id),
            "dst": (alice.id, "follows", uuid4()),
            "rel": (alice.id, "nope", bob.id),
        }[which]
        before = succ_snapshot(storage)
        with pytest.raises(EdgeNotFoundError):
            storage._update_edge_props(key, {"x": 1})
        assert succ_snapshot(storage) == before


class TestRemoveEdge:
    def test_removes_from_both_sides_and_prunes(self, pair):
        storage, alice, bob = pair
        storage._remove_edge((alice.id, "follows", bob.id))

        assert storage._neighbors(alice.id) == {}
        assert storage._predecessors(bob.id) == {}
        assert alice.id in storage._succ and bob.id in storage._pred  # level 1 stays
        assert_storage_consistent(storage)

    def test_sibling_relation_on_same_pair_survives(self, pair):
        storage, alice, bob = pair
        storage._add_edge(Edge(src_id=alice.id, dst_id=bob.id, relation_type="blocked_by"))
        storage._remove_edge((alice.id, "follows", bob.id))

        assert set(storage._neighbors(alice.id)[bob.id]) == {"blocked_by"}
        assert set(storage._predecessors(bob.id)[alice.id]) == {"blocked_by"}
        assert_storage_consistent(storage)

    def test_removed_dst_is_no_longer_a_neighbor(self, pair):
        """Regression: without level-2 pruning, _neighbors still listed bob
        with an empty dict, so BFS would walk a deleted edge."""
        storage, alice, bob = pair
        storage._remove_edge((alice.id, "follows", bob.id))
        assert bob.id not in storage._neighbors(alice.id)

    @pytest.mark.parametrize("which", ["src", "dst", "rel"])
    def test_miss_raises_without_phantom_entries(self, pair, which):
        storage, alice, bob = pair
        key = {
            "src": (uuid4(), "follows", bob.id),
            "dst": (alice.id, "follows", uuid4()),
            "rel": (alice.id, "nope", bob.id),
        }[which]
        before = succ_snapshot(storage)
        with pytest.raises(EdgeNotFoundError):
            storage._remove_edge(key)
        assert succ_snapshot(storage) == before
        assert_storage_consistent(storage)

    def test_edge_not_found_is_also_a_key_error(self, storage):
        with pytest.raises(KeyError):
            storage._remove_edge((uuid4(), "follows", uuid4()))


class TestRemoveNode:
    def test_cascades_outgoing_incoming_and_self_loop(self, storage, alice, bob):
        carol = Node(name="Carol", label="Robot")
        for n in (alice, bob, carol):
            storage._add_node(n)
        storage._add_edge(Edge(src_id=alice.id, dst_id=bob.id, relation_type="follows"))
        storage._add_edge(Edge(src_id=carol.id, dst_id=alice.id, relation_type="follows"))
        storage._add_edge(Edge(src_id=alice.id, dst_id=alice.id, relation_type="self"))
        storage._add_edge(Edge(src_id=bob.id, dst_id=carol.id, relation_type="follows"))

        removed = storage._remove_node(alice.id)

        assert removed == {
            (alice.id, "follows", bob.id),
            (carol.id, "follows", alice.id),
            (alice.id, "self", alice.id),
        }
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
        storage._add_node(alice1)
        storage._add_node(alice2)

        storage._remove_node(alice1.id)

        assert alice2.id in storage._nodes
        assert [i for ids in storage._name_idx.values() for i in ids] == [alice2.id]
        assert_storage_consistent(storage)

    def test_last_node_with_a_name_prunes_the_name_key(self, storage, alice):
        storage._add_node(alice)
        storage._remove_node(alice.id)
        assert not any(storage._name_idx.values()) and len(storage._name_idx) == 0
        assert_storage_consistent(storage)

    def test_isolated_node_returns_no_keys(self, storage, alice):
        storage._add_node(alice)
        assert storage._remove_node(alice.id) == set()

    def test_unknown_node_raises(self, storage):
        with pytest.raises(NodeNotFoundError):
            storage._remove_node(uuid4())


class TestSetProp:
    def test_sets_and_pins_a_top_level_key(self, storage, alice):
        storage._add_node(alice)
        storage._set_node_prop(alice.id, ("age",), 40)
        assert storage._nodes[alice.id].props["age"] == 40
        assert ("age",) in storage._node_pins[alice.id]

    def test_pinned_value_survives_a_majority_of_updates(self, storage, alice):
        storage._add_node(alice)
        storage._set_node_prop(alice.id, ("age",), 40)
        for _ in range(5):
            storage._update_node_props(alice.id, {"age": 99})
        assert storage._nodes[alice.id].props["age"] == 40

    def test_manual_set_does_not_vote(self, storage, alice):
        storage._add_node(alice)  # age 30 seeded with one vote
        storage._set_node_prop(alice.id, ("age",), 40)
        assert storage._node_counts[alice.id][("age",)] == {"30": 1}

    def test_nested_path_creates_missing_levels(self, storage, alice):
        storage._add_node(alice)
        storage._set_node_prop(alice.id, ("address", "geo", "lat"), 18.5)
        assert storage._nodes[alice.id].props["address"] == {"geo": {"lat": 18.5}}

    def test_does_not_mutate_the_previous_props_objects(self, storage):
        node = Node(name="A", label="P", props={"address": {"city": "Pune"}})
        storage._add_node(node)
        before = storage._nodes[node.id].props
        before_inner = before["address"]
        storage._set_node_prop(node.id, ("address", "zip"), "411001")
        assert before_inner == {"city": "Pune"}  # copied along the path, not edited in place
        assert storage._nodes[node.id].props["address"] == {"city": "Pune", "zip": "411001"}

    def test_path_through_a_non_dict_raises_and_changes_nothing(self, storage, alice):
        storage._add_node(alice)
        before = dict(storage._nodes[alice.id].props)
        with pytest.raises(TypeError):
            storage._set_node_prop(alice.id, ("age", "x"), 1)
        assert storage._nodes[alice.id].props == before
        assert storage._node_pins[alice.id] == set()

    def test_invalid_value_raises_and_does_not_pin(self, storage, alice):
        from datetime import datetime

        from pydantic import ValidationError

        storage._add_node(alice)
        before = dict(storage._nodes[alice.id].props)
        with pytest.raises(ValidationError):
            storage._set_node_prop(alice.id, ("when",), datetime(2026, 1, 1))
        assert storage._nodes[alice.id].props == before
        assert storage._node_pins[alice.id] == set()

    def test_empty_path_raises(self, storage, alice):
        storage._add_node(alice)
        with pytest.raises(ValueError):
            storage._set_node_prop(alice.id, (), 1)

    def test_unknown_node_raises(self, storage):
        with pytest.raises(NodeNotFoundError):
            storage._set_node_prop(uuid4(), ("x",), 1)

    def test_edge_set_is_pinned_and_visible_through_pred(self, pair):
        storage, alice, bob = pair
        key = (alice.id, "follows", bob.id)
        storage._set_edge_prop(key, ("weight",), 7)
        assert storage._pred[bob.id][alice.id]["follows"].props["weight"] == 7
        assert ("weight",) in storage._edge_pins[key]
        assert_storage_consistent(storage)

    def test_unknown_edge_raises(self, pair):
        storage, alice, bob = pair
        with pytest.raises(EdgeNotFoundError):
            storage._set_edge_prop((alice.id, "nope", bob.id), ("x",), 1)


class TestFindEdge:
    @pytest.fixture
    def carol(self):
        return Node(name="Carol", label="Person")

    def test_returns_the_stored_edge(self, storage, alice, bob):
        storage._add_node(alice)
        storage._add_node(bob)
        stored = storage._add_edge(Edge(src_id=alice.id, dst_id=bob.id, relation_type="follows", props={"since": 2020}))
        assert storage._find_edge((alice.id, "follows", bob.id)) is stored

    def test_missing_relation_names_the_edge(self, storage, alice, bob):
        storage._add_node(alice)
        storage._add_node(bob)
        with pytest.raises(EdgeNotFoundError) as exc:
            storage._find_edge((alice.id, "follows", bob.id))
        assert (exc.value.src_id, exc.value.relation_type, exc.value.dst_id) == (alice.id, "follows", bob.id)

    def test_missing_dst(self, storage, alice, bob, carol):
        for n in (alice, bob, carol):
            storage._add_node(n)
        storage._add_edge(Edge(src_id=alice.id, dst_id=carol.id, relation_type="follows"))
        with pytest.raises(EdgeNotFoundError):
            storage._find_edge((alice.id, "follows", bob.id))

    def test_unknown_src(self, storage, bob):
        storage._add_node(bob)
        with pytest.raises(EdgeNotFoundError):
            storage._find_edge((uuid4(), "follows", bob.id))

    def test_a_miss_plants_no_entries(self, storage, alice, bob):
        """_succ is a defaultdict, so a lookup with [] instead of .get() would create entries."""
        storage._add_node(alice)
        storage._add_node(bob)
        ghost = uuid4()
        for key in ((alice.id, "follows", bob.id), (ghost, "follows", bob.id)):
            with pytest.raises(EdgeNotFoundError):
                storage._find_edge(key)
        assert storage._neighbors(alice.id) == {}
        assert ghost not in storage._succ
        assert_storage_consistent(storage)

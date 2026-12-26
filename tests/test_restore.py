from uuid import uuid4

import pytest

from sproutdb import Edge, Node, SproutDB
from sproutdb.exceptions import DuplicateEdgeError, DuplicateNodeError, NodeNotFoundError, StorageNotEmptyError
from sproutdb.graph import GraphIndex, GraphStorage
from sproutdb.persistence.snapshot import read_snapshot, write_snapshot
from tests.helpers import (
    add_edge,
    add_node,
    assert_index_consistent,
    assert_storage_consistent,
    remove_edge,
    remove_node,
    update_edge_props,
    update_node_props,
)
from tests.test_snapshot import build_snapshot


def node_tuples(store: GraphStorage):
    return [(n, store._node_counts[i], store._node_pins[i]) for i, n in store._nodes.items()]


def edge_tuples(store: GraphStorage):
    out = []
    for by_dst in store._succ.values():
        for by_rel in by_dst.values():
            for e in by_rel.values():
                key = (e.src_id, e.relation_type, e.dst_id)
                out.append((e, store._edge_counts[key], store._edge_pins[key]))
    return out


def restored_from(store: GraphStorage) -> GraphIndex:
    fresh = GraphIndex(GraphStorage())
    fresh._store._restore(node_tuples(store), edge_tuples(store))
    fresh.rebuild()
    return fresh


def storage_state(store: GraphStorage):
    """Everything storage holds, in a form that compares by value and ignores list order."""
    return {
        "nodes": dict(store._nodes),
        "names": {k: sorted(map(str, v)) for k, v in store._name_idx.items()},
        "succ": {s: {d: dict(r) for d, r in by.items()} for s, by in store._succ.items()},
        "pred": {d: {s: dict(r) for s, r in by.items()} for d, by in store._pred.items()},
        "node_counts": store._node_counts,
        "node_pins": store._node_pins,
        "edge_counts": store._edge_counts,
        "edge_pins": store._edge_pins,
    }


def index_state(index: GraphIndex):
    return {
        "relations": {r: {s: sorted(map(str, d)) for s, d in by.items()} for r, by in index.relation_index.items()},
        "label_to_nodes": {lbl: sorted(map(str, ids)) for lbl, ids in index.label_to_node_index.items()},
        "node_to_label": dict(index.node_to_label_index),
    }


@pytest.fixture
def populated():
    db = SproutDB()
    openai = db.add_node("OpenAI", "Org", {"type": "Org", "address": {"city": "SF"}, "chunk_ids": [1]})
    db.add_node("openai", "Org")  # duplicate normalized name
    sam = db.add_node("Sam", "Person", {"age": 38})
    db.merge_node("Sam", "Person", {"age": 39})  # 1-1 tie, votes recorded
    db.set_node_prop(openai.id, ("address", "city"), "San Francisco")  # pinned
    db.add_edge(sam.id, openai.id, "ceo_of", {"since": 2019})
    db.add_edge(sam.id, openai.id, "founded")  # parallel relation
    db.add_edge(openai.id, openai.id, "self")  # self-loop
    db.set_edge_prop(sam.id, "ceo_of", openai.id, "since", 2023)  # pinned edge prop
    return db, openai, sam


class TestRoundTrip:
    def test_storage_comes_back_identical(self, populated):
        db, *_ = populated
        assert storage_state(restored_from(db._store)._store) == storage_state(db._store)

    def test_indexes_come_back_identical(self, populated):
        db, *_ = populated
        assert index_state(restored_from(db._store)) == index_state(db._index)

    def test_restored_graph_passes_every_consistency_check(self, populated):
        db, *_ = populated
        restored = restored_from(db._store)
        assert_storage_consistent(restored._store)
        assert_index_consistent(restored)

    def test_through_a_real_snapshot_file(self, populated, tmp_path):
        db, *_ = populated
        write_snapshot(str(tmp_path), build_snapshot(db))
        snap = read_snapshot(str(tmp_path))

        index = GraphIndex(GraphStorage())
        index._store._restore(
            ((r.node, r.counts, r.pins) for r in snap.nodes),
            ((r.edge, r.counts, r.pins) for r in snap.edges),
        )
        index.rebuild()

        assert storage_state(index._store) == storage_state(db._store)
        assert index_state(index) == index_state(db._index)

    def test_empty_graph(self):
        restored = restored_from(GraphStorage())
        assert restored._store._nodes == {}
        assert index_state(restored) == {"relations": {}, "label_to_nodes": {}, "node_to_label": {}}


class TestRestoredGraphKeepsWorking:
    """The restored state must behave exactly like the original, not just look like it."""

    def test_votes_continue_from_the_saved_counts(self, populated):
        db, _, sam = populated  # age: 38 vs 39 tied 1-1, current 38
        store = restored_from(db._store)._store
        update_node_props(store, sam.id, {"age": 39})  # 2-1 only if the saved votes came back
        assert store._nodes[sam.id].props["age"] == 39

    def test_pins_still_block_merges(self, populated):
        db, openai, _ = populated
        store = restored_from(db._store)._store
        for _ in range(3):
            update_node_props(store, openai.id, {"address": {"city": "NYC"}})
        assert store._nodes[openai.id].props["address"]["city"] == "San Francisco"

    def test_edge_pins_survive(self, populated):
        db, openai, sam = populated
        store = restored_from(db._store)._store
        key = (sam.id, "ceo_of", openai.id)
        for _ in range(3):
            update_edge_props(store, key, {"since": 1999})
        assert store._find_edge(key).props["since"] == 2023

    def test_names_resolve_case_insensitively(self, populated):
        db, *_ = populated
        store = restored_from(db._store)._store
        assert len(store._ids_for_name("  OPENAI ")) == 2

    def test_removal_still_keeps_everything_consistent(self, populated):
        db, openai, _ = populated
        index = restored_from(db._store)
        remove_node(index, openai.id)
        assert_index_consistent(index)

    def test_new_edges_can_be_added(self, populated):
        db, openai, sam = populated
        index = restored_from(db._store)
        add_edge(index, Edge(src_id=openai.id, dst_id=sam.id, relation_type="employs"))
        assert_index_consistent(index)


class TestRestoreRejectsBadInput:
    def test_refuses_to_restore_into_non_empty_storage(self, populated):
        db, *_ = populated
        target = GraphStorage()
        add_node(target, Node(name="Existing", label="X"))
        with pytest.raises(StorageNotEmptyError) as exc:
            target._restore(node_tuples(db._store), edge_tuples(db._store))
        assert exc.value.count == 1

    def test_duplicate_node_id(self, populated):
        db, *_ = populated
        nodes = node_tuples(db._store)
        with pytest.raises(DuplicateNodeError):
            GraphStorage()._restore(nodes + nodes[:1], [])

    def test_edge_with_a_missing_endpoint_names_it(self, populated):
        db, openai, _ = populated
        ghost = uuid4()
        orphan = (Edge(src_id=openai.id, dst_id=ghost, relation_type="r"), {}, set())
        with pytest.raises(NodeNotFoundError) as exc:
            GraphStorage()._restore(node_tuples(db._store), [orphan])
        assert exc.value.node_id == ghost

    def test_duplicate_edge_triple(self, populated):
        db, *_ = populated
        edges = edge_tuples(db._store)
        with pytest.raises(DuplicateEdgeError):
            GraphStorage()._restore(node_tuples(db._store), edges + edges[:1])


class TestRebuild:
    def test_matches_an_index_built_incrementally_through_adds_and_removes(self):
        index = GraphIndex(GraphStorage())
        nodes = [Node(name=f"N{i}", label="Even" if i % 2 == 0 else "Odd") for i in range(8)]
        for n in nodes:
            add_node(index, n)
        for i in range(8):
            for j in (i + 1, i + 3):
                if j < 8:
                    add_edge(index, Edge(src_id=nodes[i].id, dst_id=nodes[j].id, relation_type=f"r{(i + j) % 3}"))
        remove_edge(index, (nodes[0].id, "r1", nodes[1].id))
        remove_node(index, nodes[4].id)

        incremental = index_state(index)
        index.rebuild()
        assert index_state(index) == incremental

    def test_clears_stale_entries(self, populated):
        db, openai, _ = populated
        clean = index_state(db._index)
        db._index.relation_index["phantom"][openai.id].append(uuid4())
        db._index.label_to_node_index["Ghost"].append(uuid4())
        db._index.rebuild()
        assert index_state(db._index) == clean

    def test_is_idempotent(self, populated):
        db, *_ = populated
        db._index.rebuild()
        once = index_state(db._index)
        db._index.rebuild()
        assert index_state(db._index) == once

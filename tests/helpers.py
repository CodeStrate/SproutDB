import weakref
from collections import Counter

from sproutdb.engine.mutations import (
    AddEdge,
    AddNode,
    EdgeReference,
    NodeReference,
    RemoveEdge,
    RemoveNode,
    UpdateProps,
)
from sproutdb.graph.index import GraphIndex
from sproutdb.graph.schemas import Edge, EdgeKey, Node
from sproutdb.graph.storage import GraphStorage


def assert_storage_consistent(store: GraphStorage) -> None:
    """Every edge lives in both _succ and _pred as the same object, there are
    no empty inner dicts left behind by removals, and every node has a
    level-1 entry in both maps and exactly one entry in _name_idx."""
    node_ids = set(store._nodes)
    assert set(store._succ) == node_ids, "_succ level-1 keys differ from _nodes"
    assert set(store._pred) == node_ids, "_pred level-1 keys differ from _nodes"

    succ_count = 0
    for src_id, by_dst in store._succ.items():
        for dst_id, by_rel in by_dst.items():
            assert by_rel, f"empty _succ[{src_id}][{dst_id}] not pruned"
            for rel, edge in by_rel.items():
                succ_count += 1
                assert (edge.src_id, edge.relation_type, edge.dst_id) == (src_id, rel, dst_id)
                assert dst_id in node_ids, f"edge points at missing node {dst_id}"
                assert store._pred[dst_id][src_id][rel] is edge, "_pred holds a different object than _succ"

    pred_count = 0
    for dst_id, by_src in store._pred.items():
        for src_id, by_rel in by_src.items():
            assert by_rel, f"empty _pred[{dst_id}][{src_id}] not pruned"
            pred_count += len(by_rel)
    assert pred_count == succ_count, "_pred has edges that _succ does not"

    name_ids = Counter(i for ids in store._name_idx.values() for i in ids)
    assert all(store._name_idx.values()), "empty _name_idx list not pruned"
    assert set(name_ids) == node_ids and all(c == 1 for c in name_ids.values()), "_name_idx out of sync with _nodes"


def assert_index_consistent(index: GraphIndex) -> None:
    """Label and relation indexes match exactly what storage holds."""
    store = index._store
    assert_storage_consistent(store)

    assert index.node_to_label_index == {i: n.label for i, n in store._nodes.items()}
    expected_labels: dict[str, set] = {}
    for node in store._nodes.values():
        expected_labels.setdefault(node.label, set()).add(node.id)
    actual_labels = {label: ids for label, ids in index.label_to_node_index.items()}
    assert all(actual_labels.values()), "empty label_to_node_index list not pruned"
    assert {k: set(v) for k, v in actual_labels.items()} == expected_labels

    expected_rel = {
        (rel, src_id, dst_id)
        for src_id, by_dst in store._succ.items()
        for dst_id, by_rel in by_dst.items()
        for rel in by_rel
    }
    actual_rel = []
    for rel, by_src in index.relation_index.items():
        assert by_src, f"empty relation_index[{rel!r}] not pruned"
        for src_id, dsts in by_src.items():
            assert dsts, f"empty relation_index[{rel!r}][{src_id}] not pruned"
            actual_rel.extend((rel, src_id, d) for d in dsts)
    assert len(actual_rel) == len(set(actual_rel)), "duplicate dst in relation_index"
    assert set(actual_rel) == expected_rel, "relation_index out of sync with _succ"


# -- building graphs through operations --
# Storage and the index have no add/remove methods of their own; every write is an operation.
# These helpers run one the way SproutDB._run does, so fixtures build graphs with the real rules.
# A bare GraphStorage gets one GraphIndex, kept for its lifetime, so storage-only tests can
# write through operations too.

_indexes: "weakref.WeakKeyDictionary[GraphStorage, GraphIndex]" = weakref.WeakKeyDictionary()


def _graph(target: GraphStorage | GraphIndex) -> tuple[GraphStorage, GraphIndex]:
    if isinstance(target, GraphIndex):
        return target._store, target
    index = _indexes.get(target)
    if index is None:
        index = _indexes[target] = GraphIndex(target)
    return target, index


def run(target: GraphStorage | GraphIndex, op):
    """check, then apply, like SproutDB._run (without a WAL)."""
    store, index = _graph(target)
    return op.apply(store, index, op.check(store, index))


def add_node(target, node: Node) -> Node:
    return run(target, AddNode(node=node))


def add_edge(target, edge: Edge) -> Edge:
    return run(target, AddEdge(edge=edge))


def remove_node(target, node_id) -> None:
    run(target, RemoveNode(target=NodeReference(node_id=node_id)))


def remove_edge(target, key: EdgeKey) -> None:
    src_id, relation_type, dst_id = key
    run(target, RemoveEdge(target=EdgeReference(src_id=src_id, relation_type=relation_type, dst_id=dst_id)))


def update_node_props(target, node_id, props: dict) -> None:
    run(target, UpdateProps(target=NodeReference(node_id=node_id), props=props))


def update_edge_props(target, key: EdgeKey, props: dict) -> None:
    src_id, relation_type, dst_id = key
    reference = EdgeReference(src_id=src_id, relation_type=relation_type, dst_id=dst_id)
    run(target, UpdateProps(target=reference, props=props))


def stop(db) -> None:
    """Leave a database the way a dead process does: no checkpoint, log file closed, folder unlocked.
    Lets a test reopen the folder while still reading the old object's in-memory state."""
    db._wal.close()
    db._lock.release()

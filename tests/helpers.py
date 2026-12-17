from collections import Counter

from sproutdb.graph.storage import GraphStorage
from sproutdb.graph.index import GraphIndex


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
    store = index.store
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

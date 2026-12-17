from collections import defaultdict
from uuid import UUID

from sproutdb.exceptions import DuplicateNodeError, EdgeNotFoundError, NodeNotFoundError
from sproutdb.utils import normalize_name

from .schemas import Edge, EdgeKey, Node


class GraphStorage:
    def __init__(self):
        self._nodes: dict[UUID, Node] = {}  # node_id -> Node object , stays plain dict
        self._pred: defaultdict[UUID, defaultdict[UUID, dict[str, Edge]]] = defaultdict(
            lambda: defaultdict(dict)
        )  # dst_id -> src_id (reverse: keyed from dst)
        self._succ: defaultdict[UUID, defaultdict[UUID, dict[str, Edge]]] = defaultdict(
            lambda: defaultdict(dict)
        )  # src_id -> dst_id (keyed from src)
        self._name_idx: defaultdict[str, list[UUID]] = defaultdict(
            list
        )  # name -> [node_id, ...] can support duplicate names (i.e. Bob can be 2 diff nodes)

    def _add_node(self, node: Node) -> None:
        if node.id in self._nodes:
            raise DuplicateNodeError(node.id)

        self._nodes[node.id] = node
        normalized_name = normalize_name(node.name)
        self._name_idx[normalized_name].append(node.id)
        self._pred[node.id]
        self._succ[
            node.id
        ]  # merely accessing node.id in _succ will fetch the record or create the record {} if not already there. its not dead code.

    def _add_edge(self, edge: Edge) -> None:
        if edge.src_id not in self._nodes or edge.dst_id not in self._nodes:
            raise KeyError("Both edge endpoints must exist in the graph.")

        edge_by_dst = self._succ[edge.src_id]
        edge_by_relation = edge_by_dst[edge.dst_id]

        # duplicate edge relation is prop update
        if edge.relation_type in edge_by_relation:
            edge_by_relation[edge.relation_type].props.update(edge.props)
            return

        edge_by_relation[edge.relation_type] = (
            edge  # edge by relation type gets assigned here so never should need a default
        )
        self._pred[edge.dst_id][edge.src_id][edge.relation_type] = (
            edge  # pred is storing backwards; not a copy its a shared ref with _succ.
        )

    def _neighbors(self, node_id: UUID) -> dict[UUID, dict[str, Edge]]:
        return self._succ.get(node_id, {})

    def _predecessors(self, node_id: UUID) -> dict[UUID, dict[str, Edge]]:
        return self._pred.get(node_id, {})

    def _remove_edge(self, key: EdgeKey) -> None:
        src_id, relation_type, dst_id = key
        # find the edge
        edge = self._succ.get(src_id, {}).get(dst_id, {}).get(relation_type)
        if edge is None:
            raise EdgeNotFoundError(src_id, relation_type, dst_id)

        # delete the edge
        del self._succ[src_id][dst_id][relation_type]

        # prune
        if not self._succ[src_id][dst_id]:
            del self._succ[src_id][dst_id]
        # delete from pred
        del self._pred[dst_id][src_id][relation_type]

        # prune
        if not self._pred[dst_id][src_id]:
            del self._pred[dst_id][src_id]

    def _remove_node(self, node_id: UUID) -> set[EdgeKey]:
        node = self._nodes.get(node_id)
        if node is None:
            raise NodeNotFoundError(node_id=node_id)
        node_edge_keys = set()

        for dst_id, by_rel in self._neighbors(node_id).items():
            for rel in by_rel:
                node_edge_keys.add((node_id, rel, dst_id))
        for src_id, by_rel in self._predecessors(node_id).items():
            for rel in by_rel:
                node_edge_keys.add((src_id, rel, node_id))

        for key in node_edge_keys:
            self._remove_edge(key)

        del self._succ[node_id]
        del self._pred[node_id]
        del self._nodes[node_id]

        normalized_name = normalize_name(node.name)
        node_ids = self._name_idx[normalized_name]  # same list
        node_ids.remove(node_id)
        if not node_ids:
            del self._name_idx[normalized_name]

        return node_edge_keys

    def _update_node_props(self, node_id: UUID, props: dict) -> None:
        node = self._nodes.get(node_id)
        if node is None:
            raise NodeNotFoundError(node_id=node_id)

        node.props.update(props)

    def _update_edge_props(self, key: EdgeKey, props: dict) -> None:
        # same shape as remove edge

        src_id, relation_type, dst_id = key
        # find the edge
        edge = self._succ.get(src_id, {}).get(dst_id, {}).get(relation_type)
        if edge is None:
            raise EdgeNotFoundError(src_id, relation_type, dst_id)

        edge.props.update(props)

    def _ids_for_name(self, name: str) -> list[UUID]:
        ids = self._name_idx.get(normalize_name(name), [])
        return list(ids)

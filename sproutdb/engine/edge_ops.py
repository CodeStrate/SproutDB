from typing import Any
from uuid import UUID, uuid5

from sproutdb.graph import Edge, GraphIndex, GraphStorage
from sproutdb.utils import PropPath, as_prop_path

from ..exceptions import EdgeNotFoundError, NodeNotFoundError


class EdgeOperations:
    def __init__(self, store: GraphStorage, index: GraphIndex, namespace: UUID):
        self.store = store
        self.index = index
        self.namespace = namespace

    def _require_endpoints(self, src_id: UUID, dst_id: UUID) -> None:
        # name the exact missing node instead of reporting a generic missing edge
        if src_id not in self.store._nodes:
            raise NodeNotFoundError(node_id=src_id)
        if dst_id not in self.store._nodes:
            raise NodeNotFoundError(node_id=dst_id)

    def add_edge(self, src_id: UUID, dst_id: UUID, relation_type: str, props: dict | None = None) -> Edge:
        self._require_endpoints(src_id, dst_id)
        edge_ns = uuid5(self.namespace, f"{src_id}:{relation_type}:{dst_id}")
        new_edge = Edge(id=edge_ns, src_id=src_id, dst_id=dst_id, relation_type=relation_type, props=props or {})
        return self.index.add_edge(new_edge)

    def get_edge(self, src_id: UUID, relation_type: str, dst_id: UUID) -> Edge:
        self._require_endpoints(src_id, dst_id)
        try:
            return self.index.get_edge((src_id, relation_type, dst_id))
        except KeyError:
            raise EdgeNotFoundError(src_id, relation_type, dst_id) from None

    def get_neighbors(self, node_id: UUID) -> dict[UUID, dict[str, Edge]]:
        return self.index.get_neighbors(node_id)

    def get_neighbors_by_relation_type(self, node_id: UUID, relation_type: str) -> list[UUID]:
        return self.index.get_neighbors_by_relation_type(node_id, relation_type)

    def get_neighbor_edges_by_relation_type(self, node_id: UUID, relation_type: str) -> dict[UUID, Edge]:
        return self.index.get_neighbor_edges_by_relation_type(node_id, relation_type)

    def get_edges_by_relation_type(self, relation_type: str) -> list[Edge]:
        edges = []
        for src_id, dst_ids in self.index.relation_index.get(relation_type, {}).items():
            for dst_id in dst_ids:
                edges.append(self.index.get_edge((src_id, relation_type, dst_id)))
        return edges

    def update_edge_props(self, src_id: UUID, relation_type: str, dst_id: UUID, props: dict) -> Edge:
        self._require_endpoints(src_id, dst_id)
        key = (src_id, relation_type, dst_id)
        self.store._update_edge_props(key, props)
        return self.store._find_edge(key)

    def set_edge_prop(self, src_id: UUID, relation_type: str, dst_id: UUID, path: str | PropPath, value: Any) -> Edge:
        self._require_endpoints(src_id, dst_id)
        key = (src_id, relation_type, dst_id)
        self.store._set_edge_prop(key, as_prop_path(path), value)
        return self.store._find_edge(key)

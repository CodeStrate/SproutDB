import os
from typing import Any, Literal
from uuid import UUID, uuid4

from sproutdb.graph import Edge, GraphIndex, GraphStorage, Node, SubGraph
from sproutdb.traversal import GraphTraversal
from sproutdb.utils import NAMESPACE_FILE, SPROUTDB_DIR, PropPath

from .edge_ops import EdgeOperations
from .node_ops import NodeOperations


class SproutDB:
    def __init__(self):
        self._generate_namespace_uuid()
        self.store = GraphStorage()
        self.index = GraphIndex(self.store)
        self._node_ops = NodeOperations(self.store, self.index)
        self._edge_ops = EdgeOperations(self.store, self.index)
        self._traversal = GraphTraversal(self.index)

    def _generate_namespace_uuid(self):
        os.makedirs(SPROUTDB_DIR, exist_ok=True)
        try:
            with open(NAMESPACE_FILE, "x", encoding="utf-8") as f:
                f.write(str(uuid4()))
        except FileExistsError:
            pass

    # -- node operations --
    def add_node(self, name: str, label: str, props: dict | None = None) -> Node:
        return self._node_ops.add_node(name, label, props)

    def get_node(self, node_id: UUID) -> Node:
        return self._node_ops.get_node(node_id)

    def has_node(self, node_id: UUID) -> bool:
        return self._node_ops.has_node(node_id)

    def find_node(self, node_name: str) -> Node:
        return self._node_ops.find_node(node_name)

    def find_nodes(self, node_name: str) -> list[Node]:
        return self._node_ops.find_nodes(node_name)

    def get_nodes_by_label(self, label: str) -> list[Node]:
        return self._node_ops.get_nodes_by_label(label)

    def get_node_label(self, node_id: UUID) -> str:
        return self._node_ops.get_node_label(node_id)

    def merge_node(self, name: str, label: str, props: dict | None = None) -> Node:
        return self._node_ops.merge_node(name, label, props)

    def update_node_props(self, node_id: UUID, props: dict) -> Node:
        return self._node_ops.update_node_props(node_id, props)

    def set_node_prop(self, node_id: UUID, path: str | PropPath, value: Any) -> Node:
        return self._node_ops.set_node_prop(node_id, path, value)

    # -- edge operations --
    def add_edge(self, src_id: UUID, dst_id: UUID, relation_type: str, props: dict | None = None) -> Edge:
        return self._edge_ops.add_edge(src_id, dst_id, relation_type, props)

    def get_edge(self, src_id: UUID, relation_type: str, dst_id: UUID) -> Edge:
        return self._edge_ops.get_edge(src_id, relation_type, dst_id)

    def get_neighbors(self, node_id: UUID) -> dict[UUID, dict[str, Edge]]:
        return self._edge_ops.get_neighbors(node_id)

    def get_neighbors_by_relation_type(self, node_id: UUID, relation_type: str) -> list[UUID]:
        return self._edge_ops.get_neighbors_by_relation_type(node_id, relation_type)

    def get_neighbor_edges_by_relation_type(self, node_id: UUID, relation_type: str) -> dict[UUID, Edge]:
        return self._edge_ops.get_neighbor_edges_by_relation_type(node_id, relation_type)

    def get_edges_by_relation_type(self, relation_type: str) -> list[Edge]:
        return self._edge_ops.get_edges_by_relation_type(relation_type)

    def update_edge_props(self, src_id: UUID, relation_type: str, dst_id: UUID, props: dict) -> Edge:
        return self._edge_ops.update_edge_props(src_id, relation_type, dst_id, props)

    def set_edge_prop(self, src_id: UUID, relation_type: str, dst_id: UUID, path: str | PropPath, value: Any) -> Edge:
        return self._edge_ops.set_edge_prop(src_id, relation_type, dst_id, path, value)

    # -- traversal --
    def bfs(
        self, start: UUID, relation_type: str | None = None, node_label: str | None = None, max_depth: int | None = None
    ) -> list[tuple[UUID, int]]:
        return self._traversal.bfs(start, relation_type, node_label, max_depth)

    def shortest_path(
        self, start: UUID, end: UUID, weight_key: str | None = None, relation_type: str | None = None
    ) -> list[UUID]:
        return self._traversal.shortest_path(start, end, weight_key, relation_type)

    def subgraph(
        self,
        seeds: list[UUID],
        depth: int = 1,
        direction: Literal["in", "out", "both"] = "both",
        max_nodes: int | None = None,
    ) -> SubGraph:
        return self._traversal.subgraph(seeds=seeds, depth=depth, direction=direction, max_nodes=max_nodes)

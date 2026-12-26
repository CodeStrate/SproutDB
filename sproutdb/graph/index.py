from collections import defaultdict
from uuid import UUID

from sproutdb.exceptions import IndexOutOfSyncError

from .schemas import Edge, EdgeKey, Node
from .storage import GraphStorage


class GraphIndex:
    def __init__(self, store: GraphStorage):
        self.relation_index: defaultdict[str, defaultdict[UUID, list[UUID]]] = defaultdict(lambda: defaultdict(list))
        self.label_to_node_index: dict[str, list[UUID]] = defaultdict(list)  # label : [node_ids...]
        self.node_to_label_index: dict[UUID, str] = {}  # node_id : label
        self.store = store

    def _index_node(self, node: Node) -> None:
        """Add a node to the label indexes."""
        self.node_to_label_index[node.id] = node.label
        self.label_to_node_index[node.label].append(node.id)

    def _unindex_node(self, node_id: UUID) -> None:
        """Remove a node from the label indexes."""
        label = self.node_to_label_index.pop(node_id)
        ids = self.label_to_node_index[label]
        ids.remove(node_id)
        if not ids:
            del self.label_to_node_index[label]

    def _index_edge(self, edge: Edge) -> None:
        """Add an edge to the relation index if not already there."""
        if edge.dst_id not in self.relation_index[edge.relation_type][edge.src_id]:
            self.relation_index[edge.relation_type][edge.src_id].append(edge.dst_id)


    def _unindex_edge(self, key: EdgeKey) -> None:
        """Remove one edge from relation_index, pruning emptied lists and relation keys.

        Raises IndexOutOfSyncError if the index doesn't hold that edge.
        """
        src_id, relation_type, dst_id = key
        dst_list = self.relation_index.get(relation_type, {}).get(src_id)
        if dst_list is None or dst_id not in dst_list:
            raise IndexOutOfSyncError(key)

        dst_list.remove(dst_id)
        if len(dst_list) == 0:
            del self.relation_index[relation_type][src_id]
            if len(self.relation_index[relation_type]) == 0:
                del self.relation_index[relation_type]

    def add_node(self, node: Node) -> None:
        self.store._add_node(node)
        self._index_node(node)

    def remove_node(self, node_id: UUID) -> None:
        """Remove a node and its edges from storage, then drop them from the relation and label
        indexes. Storage raises first if the node is missing, so the indexes stay untouched.
        """
        removed_keys = self.store._remove_node(node_id)
        for key in removed_keys:
            self._unindex_edge(key)

        self._unindex_node(node_id)

    def add_edge(self, edge: Edge) -> Edge:
        """Add an edge to storage (or merge into the existing one), then record it in
        relation_index once. Returns the stored edge.
        """
        new_edge = self.store._add_edge(edge)
        self._index_edge(edge)
        return new_edge

    def remove_edge(self, key: EdgeKey) -> None:
        """Remove an edge from storage first (which raises if it's missing), then from relation_index."""
        self.store._remove_edge(key)
        self._unindex_edge(key)

    def get_node_label(self, node_id: UUID) -> str:
        """Label of a node. Raises KeyError if the node is unknown."""
        label = self.node_to_label_index.get(node_id)
        if label is None:
            raise KeyError(f"Label for {node_id} not Found.")
        return label

    def get_nodes_by_label(self, node_label: str) -> list[UUID]:
        return self.label_to_node_index.get(node_label, [])

    def get_neighbors(self, node_id: UUID):
        return self.store._neighbors(node_id)

    def get_predecessors(self, node_id: UUID):
        return self.store._predecessors(node_id)

    def get_neighbors_by_relation_type(self, node_id: UUID, relation_type: str):
        """Destination ids of node_id's outgoing edges of relation_type.
        Returns the index's own list, so don't modify it.
        """
        relation_edges = self.relation_index.get(relation_type, {})
        neighbors = relation_edges.get(node_id, [])
        return neighbors

    def get_predecessors_by_relation_type(self, node_id: UUID, relation_type: str):
        """Source ids of node_id's incoming edges of relation_type."""
        preds = self.get_predecessors(node_id)
        return [src for src, by_rel in preds.items() if relation_type in by_rel]

    def get_neighbor_edges_by_relation_type(self, node_id: UUID, relation_type: str):
        """{dst_id: Edge} for node_id's outgoing edges of relation_type."""
        neighbor_edges: dict[UUID, Edge] = {}
        relation_neighbors = self.get_neighbors_by_relation_type(node_id, relation_type)
        for neighbor in relation_neighbors:
            edge_key = (node_id, relation_type, neighbor)
            neighbor_edges[neighbor] = self.store._find_edge(edge_key)

        return neighbor_edges

    # Rebuild Index from restored snapshot
    def rebuild(self) -> None:
        """Rebuild every index from storage from scratch, e.g. after GraphStorage._restore.
        Safe to call repeatedly.
        """
        # reset all indexes
        self.relation_index = defaultdict(lambda: defaultdict(list))
        self.label_to_node_index = defaultdict(list)
        self.node_to_label_index = {}

        # rebuild each index
        for node in self.store._nodes.values():
            self.node_to_label_index[node.id] = node.label
            self.label_to_node_index[node.label].append(node.id)

        for src, by_dst in self.store._succ.items():
            for dst, by_rel in by_dst.items():
                for relation_type in by_rel:
                    self.relation_index[relation_type][src].append(dst)

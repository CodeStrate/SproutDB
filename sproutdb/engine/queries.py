# Small helper module for smaller engine operations
from uuid import UUID

from sproutdb.exceptions import AmbiguousNodeNameError, NodeNotFoundError
from sproutdb.graph import Edge, GraphIndex, GraphStorage, Node
from sproutdb.utils import copy_obj


class GraphQueries:
    """Read only lookups over storage and the indexes. Every write is owned by engine/mutations."""

    def __init__(self, index: GraphIndex, store: GraphStorage):
        self.index = index
        self.store = store

    def find_nodes(self, node_name: str) -> list[Node]:
        """Every node whose name matches, ignoring case and extra spaces, of any label."""
        node_ids = self.store._ids_for_name(node_name)
        return [self.store._nodes[node_id] for node_id in node_ids]

    def find_node(self, node_name: str) -> Node:
        """The single node whose name matches.

        Raises NodeNotFoundError if none match and AmbiguousNodeNameError if several do.
        """
        matches = self.find_nodes(node_name)
        if not matches:
            raise NodeNotFoundError(name=node_name)
        if len(matches) > 1:
            raise AmbiguousNodeNameError(node_name, [copy_obj(m) for m in matches])

        return matches[0]

    def get_node_label(self, node_id: UUID) -> str:
        """Label of a node, or NodeNotFoundError."""
        try:
            return self.index.get_node_label(node_id)
        except KeyError:
            raise NodeNotFoundError(node_id=node_id) from None

    def get_nodes_by_label(self, label: str) -> list[Node]:
        node_ids = self.index.get_nodes_by_label(label)
        return [self.store._nodes[node_id] for node_id in node_ids]

    def get_edges_by_relation_type(self, relation_type: str) -> list[Edge]:
        """Every stored edge of relation_type, found through the relation index."""
        edges = []
        for src_id, dst_ids in self.index.relation_index.get(relation_type, {}).items():
            for dst_id in dst_ids:
                edges.append(self.store._find_edge((src_id, relation_type, dst_id)))
        return edges

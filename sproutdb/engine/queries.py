# Small helper module for smaller engine operations
import pickle
from typing import TypeVar
from uuid import UUID

from pydantic import BaseModel

from sproutdb.exceptions import AmbiguousNodeNameError, NodeNotFoundError
from sproutdb.graph import Edge, GraphIndex, GraphStorage, Node, SubGraph

# a generic type so basemodel doesn't make users lose typehints.
T = TypeVar("T", bound=BaseModel)


def copy_obj(obj: T) -> T:
    """
    Returns a copy of pydantic models. `props` is the only mutable field so far so we copy that using pickle to
    save ingestion/process times. If more mutable fields are added, this needs to update as well.
    Used to protect direct storage mutations.
    """
    if isinstance(obj, SubGraph):
        return obj.model_construct(
            nodes={id: copy_obj(node) for id, node in obj.nodes.items()},
            edges=[copy_obj(edge) for edge in obj.edges],
        )
    
    return obj.model_copy(update={"props": pickle.loads(pickle.dumps(obj.props, pickle.HIGHEST_PROTOCOL))})


class GraphQueries:
    """Read only lookups over storage and the indexes. Every write is owned by engine/mutations."""

    def __init__(self, index: GraphIndex, store: GraphStorage):
        self._index = index
        self._store = store

    def find_nodes(self, node_name: str) -> list[Node]:
        """Every node whose name matches, ignoring case and extra spaces, of any label."""
        node_ids = self._store._ids_for_name(node_name)
        return [self._store._nodes[node_id] for node_id in node_ids]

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
            return self._index.get_node_label(node_id)
        except KeyError:
            raise NodeNotFoundError(node_id=node_id) from None

    def get_nodes_by_label(self, label: str) -> list[Node]:
        node_ids = self._index.get_nodes_by_label(label)
        return [self._store._nodes[node_id] for node_id in node_ids]

    def get_edges_by_relation_type(self, relation_type: str) -> list[Edge]:
        """Every stored edge of relation_type, found through the relation index."""
        edges = []
        for src_id, dst_ids in self._index.relation_index.get(relation_type, {}).items():
            for dst_id in dst_ids:
                edges.append(self._store._find_edge((src_id, relation_type, dst_id)))
        return edges

from typing import Any
from uuid import UUID

from sproutdb.exceptions import AmbiguousNodeNameError, NodeNotFoundError
from sproutdb.graph import GraphIndex, GraphStorage, Node
from sproutdb.utils import PropPath, as_prop_path


class NodeOperations:
    def __init__(self, store: GraphStorage, index: GraphIndex):
        self.store = store
        self.index = index

    def add_node(self, name: str, label: str, props: dict | None = None) -> Node:
        """Create a node with a new random id and store it."""
        new_node = Node(name=name, label=label, props=props or {})
        self.index.add_node(new_node)
        return new_node

    def get_node(self, node_id: UUID) -> Node:
        """Stored node by id, or NodeNotFoundError."""
        node = self.store._nodes.get(node_id)
        if node is None:
            raise NodeNotFoundError(node_id=node_id)
        return node

    def get_all_nodes(self) -> list[Node]:
        return [node for node in self.store._nodes.values()]

    def has_node(self, node_id: UUID) -> bool:
        return node_id in self.store._nodes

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
            raise AmbiguousNodeNameError(node_name, matches)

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

    def merge_node(self, name: str, label: str, props: dict | None = None) -> Node:
        """Find the node with this name (ignoring case and extra spaces) and label and merge props
        into it, or create it if there's none. Returns the stored node; the first-seen display
        name is kept.

        Raises AmbiguousNodeNameError, creating nothing, if several same-label nodes match.
        """
        node_candidates = list(filter(lambda n: n.label == label, self.find_nodes(name)))
        if len(node_candidates) == 0:
            return self.add_node(name, label, props)
        elif len(node_candidates) == 1:
            if props is not None:
                self.store._update_node_props(node_id=node_candidates[0].id, props=props)
            return node_candidates[0]
        else:
            raise AmbiguousNodeNameError(name, node_candidates)

    def update_node_props(self, node_id: UUID, props: dict) -> Node:
        """Merge props into the node by the usual rules and return the stored node."""
        self.store._update_node_props(node_id, props)
        return self.store._find_node(node_id)

    def set_node_prop(self, node_id: UUID, path: str | PropPath, value: Any) -> Node:
        """Replace and pin the value at path, then return the stored node."""
        self.store._set_node_prop(node_id, as_prop_path(path), value)
        return self.store._find_node(node_id)

    def remove_node(self, node_id: UUID) -> None:
        self.index.remove_node(node_id)

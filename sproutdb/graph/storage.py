from collections import defaultdict
from typing import Any, Iterable
from uuid import UUID

from sproutdb.exceptions import (
    DuplicateEdgeError,
    DuplicateNodeError,
    EdgeNotFoundError,
    NodeNotFoundError,
    StorageNotEmptyError,
)
from sproutdb.utils import PropPath, VoteCounts, merge_props, normalize_name, set_prop_at

from .schemas import Edge, EdgeKey, Node, props_adapter


class GraphStorage:
    def __init__(self):
        # node_id -> Node object, stays plain dict
        self._nodes: dict[UUID, Node] = {}
        # dst_id -> src_id -> relation_type -> Edge (reverse: keyed from dst)
        self._pred: defaultdict[UUID, defaultdict[UUID, dict[str, Edge]]] = defaultdict(lambda: defaultdict(dict))
        # src_id -> dst_id -> relation_type -> Edge (keyed from src)
        self._succ: defaultdict[UUID, defaultdict[UUID, dict[str, Edge]]] = defaultdict(lambda: defaultdict(dict))
        # normalized name -> [node_id, ...]; duplicate names allowed (Bob can be 2 different nodes)
        self._name_idx: defaultdict[str, list[UUID]] = defaultdict(list)

        # new dicts for prop merging
        self._node_counts: dict[UUID, VoteCounts] = {}
        self._node_pins: dict[UUID, set[PropPath]] = {}
        self._edge_counts: dict[EdgeKey, VoteCounts] = {}
        self._edge_pins: dict[EdgeKey, set[PropPath]] = {}

    def _add_node(self, node: Node) -> None:
        """Insert a new node and seed its vote counts from its initial props.

        Raises DuplicateNodeError if the id already exists.
        """
        if node.id in self._nodes:
            raise DuplicateNodeError(node.id)

        # seed node props
        self._node_counts[node.id] = {}
        self._node_pins[node.id] = set()
        node.props = merge_props({}, node.props, self._node_counts[node.id], self._node_pins[node.id])

        self._nodes[node.id] = node
        normalized_name = normalize_name(node.name)
        self._name_idx[normalized_name].append(node.id)
        self._pred[node.id]
        # merely accessing node.id in _succ will fetch the record or create the record {} if not already there. its not dead code.
        self._succ[node.id]

    def _add_edge(self, edge: Edge) -> Edge:
        """Insert an edge into _succ and _pred (one shared object), or merge its props into the
        existing (src, relation, dst) edge. Returns the stored edge.

        Raises KeyError if either endpoint is missing.
        """
        if edge.src_id not in self._nodes or edge.dst_id not in self._nodes:
            raise KeyError("Both edge endpoints must exist in the graph.")

        edge_by_dst = self._succ[edge.src_id]
        edge_by_relation = edge_by_dst[edge.dst_id]

        key: EdgeKey = (edge.src_id, edge.relation_type, edge.dst_id)

        # duplicate edge relation is prop update
        if edge.relation_type in edge_by_relation:
            existing_edge = edge_by_relation[edge.relation_type]
            existing_edge.props = merge_props(
                existing_edge.props, edge.props, self._edge_counts[key], self._edge_pins[key]
            )
            return existing_edge

        # seed edge props
        self._edge_counts[key] = {}
        self._edge_pins[key] = set()
        edge.props = merge_props({}, edge.props, self._edge_counts[key], self._edge_pins[key])

        # edge by relation type gets assigned here so never should need a default
        edge_by_relation[edge.relation_type] = edge
        # pred is stored backwards; not a copy, it's a shared ref with _succ
        self._pred[edge.dst_id][edge.src_id][edge.relation_type] = edge

        return edge

    def _neighbors(self, node_id: UUID) -> dict[UUID, dict[str, Edge]]:
        return self._succ.get(node_id, {})

    def _predecessors(self, node_id: UUID) -> dict[UUID, dict[str, Edge]]:
        return self._pred.get(node_id, {})

    def _require_endpoints(self, src_id: UUID, dst_id: UUID) -> None:
        """Raise NodeNotFoundError naming the first missing endpoint."""
        # name the exact missing node instead of reporting a generic missing edge
        if src_id not in self._nodes:
            raise NodeNotFoundError(node_id=src_id)
        if dst_id not in self._nodes:
            raise NodeNotFoundError(node_id=dst_id)

    def _find_node(self, node_id: UUID) -> Node:
        """Return the stored node, or raise NodeNotFoundError."""
        node = self._nodes.get(node_id)
        if node is None:
            raise NodeNotFoundError(node_id)
        return node

    def _find_edge(self, key: EdgeKey) -> Edge:
        """Return the stored edge for key, or raise EdgeNotFoundError. Never creates entries."""
        src_id, relation_type, dst_id = key
        edge = self._succ.get(src_id, {}).get(dst_id, {}).get(relation_type)
        if edge is None:
            raise EdgeNotFoundError(src_id, relation_type, dst_id)
        return edge

    def _remove_edge(self, key: EdgeKey) -> None:
        """Delete an edge from both maps with its counts and pins, pruning emptied inner dicts.

        Raises EdgeNotFoundError before changing anything.
        """
        src_id, relation_type, dst_id = key
        # find the edge
        self._find_edge(key)

        # delete the edge
        del self._succ[src_id][dst_id][relation_type]

        # prune
        if not self._succ[src_id][dst_id]:
            del self._succ[src_id][dst_id]
        # delete from pred
        del self._pred[dst_id][src_id][relation_type]

        # clean counts and pins
        del self._edge_counts[key]
        del self._edge_pins[key]

        # prune
        if not self._pred[dst_id][src_id]:
            del self._pred[dst_id][src_id]

    def _remove_node(self, node_id: UUID) -> set[EdgeKey]:
        """Delete a node, every edge touching it (both directions, self-loops once), its counts,
        pins and name entry. Returns the removed edge keys so the index can drop them too.

        Raises NodeNotFoundError before changing anything.
        """
        node = self._find_node(node_id)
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
        del self._node_counts[node_id]
        del self._node_pins[node_id]

        normalized_name = normalize_name(node.name)
        node_ids = self._name_idx[normalized_name]  # same list
        node_ids.remove(node_id)
        if not node_ids:
            del self._name_idx[normalized_name]

        return node_edge_keys

    def _update_node_props(self, node_id: UUID, props: dict) -> None:
        """Validate props and merge them into the node: lists gain new items, dicts merge by key,
        other values go to a majority vote. Pinned paths are left alone.
        """
        node = self._find_node(node_id)

        props = props_adapter.validate_python(props)
        node.props = merge_props(node.props, props, self._node_counts[node_id], self._node_pins[node_id])

    def _update_edge_props(self, key: EdgeKey, props: dict) -> None:
        """Validate props and merge them into the edge, with the same rules as _update_node_props."""
        # same shape as remove edge
        edge = self._find_edge(key)

        props = props_adapter.validate_python(props)
        edge.props = merge_props(edge.props, props, self._edge_counts[key], self._edge_pins[key])

    def _set_node_prop(self, node_id: UUID, path: PropPath, value: Any):
        """Replace the value at path, validate the result, then pin the path.

        Raises before changing anything if the node is missing, a level isn't a dict, or the
        result isn't valid JSON props.
        """
        node = self._find_node(node_id)
        new_props = set_prop_at(node.props, path, value)
        props_adapter.validate_python(new_props)
        node.props = new_props
        self._node_pins[node_id].add(path)

    def _set_edge_prop(self, key: EdgeKey, path: PropPath, value: Any):
        """Replace the value at path on an edge, validate the result, then pin the path.
        Same failure rules as _set_node_prop.
        """
        edge = self._find_edge(key)
        new_props = set_prop_at(edge.props, path, value)
        props_adapter.validate_python(new_props)
        edge.props = new_props
        self._edge_pins[key].add(path)

    def _ids_for_name(self, name: str) -> list[UUID]:
        """Ids of nodes whose normalized name matches, as a copy that's safe to modify."""
        ids = self._name_idx.get(normalize_name(name), [])
        return list(ids)

    # helper to get all graph edges
    def _iter_edges(self) -> list[tuple[EdgeKey, Edge]]:
        """Every stored edge with its key, walking _succ so each edge appears once."""
        all_edges = []
        for by_dst in self._succ.values():
            for by_rel in by_dst.values():
                for edge in by_rel.values():
                    key: EdgeKey = (edge.src_id, edge.relation_type, edge.dst_id)
                    all_edges.append((key, edge))
        return all_edges

    # export storage to snapshot: helper
    def _export(
        self,
    ) -> tuple[list[tuple[Node, VoteCounts, set[PropPath]]], list[tuple[Edge, VoteCounts, set[PropPath]]]]:
        """Nodes and edges with their vote counts and pins, for writing a snapshot.
        Returns the live objects, not copies.
        """
        node_record: list[tuple[Node, VoteCounts, set[PropPath]]] = []
        for node_id, node in self._nodes.items():
            node_record.append((node, self._node_counts[node_id], self._node_pins[node_id]))

        edge_record: list[tuple[Edge, VoteCounts, set[PropPath]]] = []
        all_edges = self._iter_edges()
        for key, edge in all_edges:
            edge_record.append((edge, self._edge_counts[key], self._edge_pins[key]))

        return node_record, edge_record

    # restore from snapshot: already validated from read_snapshot
    def _restore(
        self,
        nodes: Iterable[tuple[Node, VoteCounts, set[PropPath]]],
        edges: Iterable[tuple[Edge, VoteCounts, set[PropPath]]],
    ) -> None:
        """Bulk-load an already validated snapshot into empty storage, keeping its counts and pins
        as saved (nothing is re-voted). Rebuild the indexes afterwards.

        Raises StorageNotEmptyError, DuplicateNodeError, DuplicateEdgeError, or NodeNotFoundError
        for an edge whose endpoint is missing.
        """
        if self._nodes != {}:
            raise StorageNotEmptyError(count=len(self._nodes))

        for node, node_counts, node_pins in nodes:
            if node.id in self._nodes:
                raise DuplicateNodeError(node.id)
            self._nodes[node.id] = node
            self._name_idx[normalize_name(node.name)].append(node.id)
            self._succ[node.id]
            self._pred[node.id]
            self._node_counts[node.id] = node_counts
            self._node_pins[node.id] = node_pins

        for edge, edge_counts, edge_pins in edges:
            key: EdgeKey = (edge.src_id, edge.relation_type, edge.dst_id)
            self._require_endpoints(edge.src_id, edge.dst_id)
            if edge.relation_type in self._succ[edge.src_id][edge.dst_id]:
                raise DuplicateEdgeError(src_id=edge.src_id, relation_type=edge.relation_type, dst_id=edge.dst_id)
            self._succ[edge.src_id][edge.dst_id][edge.relation_type] = edge
            self._pred[edge.dst_id][edge.src_id][edge.relation_type] = edge
            self._edge_counts[key] = edge_counts
            self._edge_pins[key] = edge_pins

from collections import defaultdict
from typing import Iterable
from uuid import UUID

from sproutdb.exceptions import (
    DuplicateEdgeError,
    DuplicateNodeError,
    EdgeNotFoundError,
    NodeNotFoundError,
    StorageNotEmptyError,
)
from sproutdb.utils import PropPath, VoteCounts, merge_props, normalize_name

from .schemas import Edge, EdgeKey, Node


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

        self._insert_node(node, self._node_counts[node.id], self._node_pins[node.id])


    def _insert_node(self, node: Node, counts: VoteCounts, pins: set[PropPath]) -> None:
        """Store a new node with already prepared counts and pins. Doesn't check for duplicates; the caller must."""
        # add to storage dicts; validation and prop merging is owned by mutations.

        self._node_counts[node.id] = counts
        self._node_pins[node.id] = pins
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

        key: EdgeKey = (edge.src_id, edge.relation_type, edge.dst_id)
        edge_by_dst = self._succ[edge.src_id]
        edge_by_relation = edge_by_dst[edge.dst_id]


        # duplicate edge relation is prop update
        if edge.relation_type in edge_by_relation:
            existing_edge = edge_by_relation[edge.relation_type]
            existing_edge.props = merge_props(
                existing_edge.props, edge.props, self._edge_counts[key], self._edge_pins[key]
            )
            return existing_edge

        self._edge_counts[key] = {}
        self._edge_pins[key] = set()
        edge.props = merge_props({}, edge.props, self._edge_counts[key], self._edge_pins[key])


        return self._insert_edge(edge, self._edge_counts[key], self._edge_pins[key])

    def _insert_edge(self, edge: Edge, counts: VoteCounts, pins: set[PropPath]) -> Edge:
        """Insert an edge into storage and it doesn't check or validate, it's caller must."""
        key: EdgeKey = (edge.src_id, edge.relation_type, edge.dst_id)
        edge_by_dst = self._succ[edge.src_id]
        edge_by_relation = edge_by_dst[edge.dst_id]

        # edge by relation type gets assigned here so never should need a default
        edge_by_relation[edge.relation_type] = edge
        # pred is stored backwards; not a copy, it's a shared ref with _succ
        self._pred[edge.dst_id][edge.src_id][edge.relation_type] = edge
        self._edge_counts[key] = counts
        self._edge_pins[key] = pins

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
        edge = self._get_edge(key)
        if edge is None:
            raise EdgeNotFoundError(src_id, relation_type, dst_id)
        return edge

    def _get_edge(self, key: EdgeKey) -> Edge | None:
        """Returns the edge or None if not found. Never creates entries."""
        src_id, relation_type, dst_id = key
        edge = self._succ.get(src_id, {}).get(dst_id, {}).get(relation_type)
        return edge

    def _remove_edge(self, key: EdgeKey) -> None:
        # find the edge
        self._find_edge(key)
        self._delete_edge(key)

    def _delete_edge(self, key: EdgeKey) -> None:
        """Delete an edge from both maps with its counts and pins, pruning emptied inner dicts."""

        src_id, relation_type, dst_id = key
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

        self._find_node(node_id)
        node_edge_keys = set()

        for dst_id, by_rel in self._neighbors(node_id).items():
            for rel in by_rel:
                node_edge_keys.add((node_id, rel, dst_id))
        for src_id, by_rel in self._predecessors(node_id).items():
            for rel in by_rel:
                node_edge_keys.add((src_id, rel, node_id))

        for key in node_edge_keys:
            self._remove_edge(key)

        self._delete_node(node_id)

        return node_edge_keys

    def _delete_node(self, node_id: UUID):
        """Delete a node (assuming its connected edges are removed too) its counts,
        pins and name entry.
        """
        node = self._nodes.pop(node_id)
        del self._succ[node_id]
        del self._pred[node_id]
        del self._node_counts[node_id]
        del self._node_pins[node_id]

        normalized_name = normalize_name(node.name)
        node_ids = self._name_idx[normalized_name]  # same list
        node_ids.remove(node_id)
        if not node_ids:
            del self._name_idx[normalized_name]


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
            self._insert_node(node, node_counts, node_pins)

        for edge, edge_counts, edge_pins in edges:
            key: EdgeKey = (edge.src_id, edge.relation_type, edge.dst_id)
            self._require_endpoints(edge.src_id, edge.dst_id)
            if self._get_edge(key) is not None:
                raise DuplicateEdgeError(src_id=edge.src_id, relation_type=edge.relation_type, dst_id=edge.dst_id)
            self._insert_edge(edge, edge_counts, edge_pins)

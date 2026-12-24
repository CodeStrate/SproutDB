import os
import warnings
from typing import Literal
from uuid import UUID, uuid4

from sproutdb.exceptions import (
    AlreadyPinnedWarning,
    AmbiguousNodeNameError,
    DuplicateEdgeError,
    DuplicateNodeError,
    NodeNotFoundError,
    PinsRemainingWarning,
    SnapshotError,
    SproutDBWarning,
)
from sproutdb.graph import Edge, GraphIndex, GraphStorage, Node, StrictJson, SubGraph, edge_id
from sproutdb.persistence import EdgeRecord, NodeRecord, Snapshot, read_snapshot, write_snapshot
from sproutdb.traversal import GraphTraversal
from sproutdb.utils import PropPath, as_prop_path, load_or_create_namespace

from .mutations import (
    AddEdge,
    AddNode,
    EdgeReference,
    MergeNode,
    NodeReference,
    Operation,
    PinProp,
    RemoveEdge,
    RemoveNode,
    SetProp,
    UnpinProp,
    UpdateProps,
)
from .queries import GraphQueries, copy_obj


class SproutDB:
    def __init__(self, path: str | os.PathLike | None = None):
        """Open a database. With path=None everything stays in memory. With a path, that folder
        is created if needed and its snapshot loaded; ~ expands and the path is resolved once.

        Raises SnapshotError if the folder's snapshot is damaged or belongs to another database.
        """
        # expands ~ to user dir (/User/username/path)
        self._path = None if path is None else os.path.abspath(os.path.expanduser(path))
        self._namespace = uuid4() if path is None else load_or_create_namespace(self._path)
        self._seq = 0  # last WAL record; 0 until WAL is added
        self._store = GraphStorage()
        self._index = GraphIndex(self._store)
        self._queries = GraphQueries(self._index, self._store)
        self._traversal = GraphTraversal(self._index)
        if path is not None:
            snapshot = read_snapshot(self._path)
            if snapshot is not None:
                self._load(snapshot)

    # Peristence operations

    # Load from a snapshot
    def _load(self, snapshot: Snapshot) -> None:
        """Restore a snapshot into empty storage and rebuild the indexes.

        Raises SnapshotError if the snapshot belongs to another database or is inconsistent.
        """
        file = os.path.join(self._path, "snapshot.json")
        # instance don't have the same ns, its from a different instance, can't be loaded
        if snapshot.namespace != self._namespace:
            raise SnapshotError(
                path=file, reason=f"namespace {snapshot.namespace} doesn't match namespace.uuid {self._namespace}"
            )
        try:
            self._store._restore(
                ((r.node, r.counts, r.pins) for r in snapshot.nodes),
                ((r.edge, r.counts, r.pins) for r in snapshot.edges),
            )
        except (DuplicateNodeError, DuplicateEdgeError, NodeNotFoundError) as e:
            raise SnapshotError(file, str(e)) from e
        self._index.rebuild()
        self._seq = snapshot.seq

    # build a snapshot checkpoint
    def checkpoint(self) -> None:
        """Write the whole graph to path/snapshot.json atomically.

        Raises ValueError for an in-memory database.
        """
        if self._path is None:
            raise ValueError("this SproutDB instance is in-memory; open it with SproutDB(path=...) to persist.")
        nodes, edges = self._store._export()
        snapshot = Snapshot(
            format="sproutdb-snapshot",
            version=1,
            namespace=self._namespace,
            seq=self._seq,
            nodes=[NodeRecord(node=n, counts=c, pins=p) for n, c, p in nodes],
            edges=[EdgeRecord(edge=e, counts=c, pins=p) for e, c, p in edges],
        )
        write_snapshot(self._path, snapshot)

    # close connection
    def close(self):
        """Checkpoint if the database has a path. Does nothing in memory."""
        if self._path is not None:
            self.checkpoint()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        """Save only on a clean exit, so a failed block leaves the last snapshot untouched."""
        if exc_type is None:
            self.close()

    # run mutations helper
    def _run(self, operation: Operation):
        prepared_op = operation.check(self._index)
        # TODO: WAL append (seq, op) here.
        # No failed checks are logged; neither apply must raise once the WAL record is written
        return operation.apply(self._index, prepared_op)

    # -- node operations --
    def add_node(self, name: str, label: str, props: dict | None = None) -> Node:
        node = Node(name=name, label=label, props=props or {})
        return copy_obj(self._run(AddNode(node=node)))

    def get_node(self, node_id: UUID) -> Node:
        return copy_obj(self._store._find_node(node_id))

    def list_nodes(self) -> list[Node]:
        return [copy_obj(node) for node in self._store._nodes.values()]

    def has_node(self, node_id: UUID) -> bool:
        return node_id in self._store._nodes

    def find_node(self, node_name: str) -> Node:
        return copy_obj(self._queries.find_node(node_name))

    def find_nodes(self, node_name: str) -> list[Node]:
        return [copy_obj(n) for n in self._queries.find_nodes(node_name)]

    def get_nodes_by_label(self, label: str) -> list[Node]:
        return [copy_obj(n) for n in self._queries.get_nodes_by_label(label)]

    def get_node_label(self, node_id: UUID) -> str:
        return self._queries.get_node_label(node_id)

    def merge_node(self, name: str, label: str, props: dict | None = None) -> Node:
        candidates = list(filter(lambda n: n.label == label, self._queries.find_nodes(name)))
        if len(candidates) > 1:
            raise AmbiguousNodeNameError(name, [copy_obj(c) for c in candidates])
        node_id = candidates[0].id if candidates else uuid4()
        return copy_obj(self._run(MergeNode(node=Node(id=node_id, name=name, label=label, props=props or {}))))

    def update_node_props(self, node_id: UUID, props: dict) -> Node:
        self._run(UpdateProps(target=NodeReference(node_id=node_id), props=props))
        return self.get_node(node_id)

    def set_node_prop(self, node_id: UUID, path: str | PropPath, value: StrictJson, pin: bool = True) -> Node:
        prop_path = as_prop_path(path)
        self._run(SetProp(target=NodeReference(node_id=node_id), path=prop_path, value=value, pin=pin))
        return self.get_node(node_id)

    def pin_node_prop(self, node_id: UUID, path: str | PropPath) -> Node:
        prop_path = as_prop_path(path)
        already_pinned = self._run(PinProp(target=NodeReference(node_id=node_id), path=prop_path))
        if already_pinned:
            warnings.warn(AlreadyPinnedWarning(prop_path), stacklevel=2)
        return self.get_node(node_id)

    def unpin_node_prop(self, node_id: UUID, path: str | PropPath, revote: bool = False) -> Node:
        prop_path = as_prop_path(path)
        below = self._run(UnpinProp(target=NodeReference(node_id=node_id), path=prop_path, revote=revote))
        if below:
            warnings.warn(PinsRemainingWarning(prop_path, below), SproutDBWarning, stacklevel=2)
        return self.get_node(node_id)

    def remove_node(self, node_id: UUID) -> None:
        self._run(RemoveNode(target=NodeReference(node_id=node_id)))

    # -- edge operations --
    def add_edge(self, src_id: UUID, dst_id: UUID, relation_type: str, props: dict | None = None) -> Edge:
        e_id = edge_id(self._namespace, src_id, relation_type, dst_id)
        edge = Edge(id=e_id, src_id=src_id, dst_id=dst_id, relation_type=relation_type, props=props or {})
        return copy_obj(self._run(AddEdge(edge=edge)))

    def get_edge(self, src_id: UUID, relation_type: str, dst_id: UUID) -> Edge:
        self._store._require_endpoints(src_id, dst_id)
        return copy_obj(self._store._find_edge((src_id, relation_type, dst_id)))

    def list_edges(self) -> list[Edge]:
        return [copy_obj(edge) for _, edge in self._store._iter_edges()]

    def get_neighbors(self, node_id: UUID) -> dict[UUID, dict[str, Edge]]:
        return {
            other: {rel: copy_obj(e) for rel, e in by_rel.items()}
            for other, by_rel in self._index.get_neighbors(node_id).items()
        }

    def get_neighbors_by_relation_type(self, node_id: UUID, relation_type: str) -> list[UUID]:
        return list(self._index.get_neighbors_by_relation_type(node_id, relation_type))

    def get_neighbor_edges_by_relation_type(self, node_id: UUID, relation_type: str) -> dict[UUID, Edge]:
        return {
            dst: copy_obj(edge)
            for dst, edge in self._index.get_neighbor_edges_by_relation_type(node_id, relation_type).items()
        }

    def get_predecessors(self, node_id: UUID) -> dict[UUID, dict[str, Edge]]:
        return {
            other: {rel: copy_obj(e) for rel, e in by_rel.items()}
            for other, by_rel in self._index.get_predecessors(node_id).items()
        }

    def get_predecessors_by_relation_type(self, node_id: UUID, relation_type: str) -> list[UUID]:
        return list(self._index.get_predecessors_by_relation_type(node_id, relation_type))

    def get_edges_by_relation_type(self, relation_type: str) -> list[Edge]:
        return [copy_obj(e) for e in self._queries.get_edges_by_relation_type(relation_type)]

    def update_edge_props(self, src_id: UUID, relation_type: str, dst_id: UUID, props: dict) -> Edge:
        target = EdgeReference(src_id=src_id, relation_type=relation_type, dst_id=dst_id)
        self._run(UpdateProps(target=target, props=props))
        return self.get_edge(src_id, relation_type, dst_id)

    def pin_edge_prop(self, src_id: UUID, relation_type: str, dst_id: UUID, path: str | PropPath) -> Edge:
        prop_path = as_prop_path(path)
        target = EdgeReference(src_id=src_id, relation_type=relation_type, dst_id=dst_id)
        already_pinned = self._run(PinProp(target=target, path=prop_path))
        if already_pinned:
            warnings.warn(AlreadyPinnedWarning(prop_path), stacklevel=2)
        return self.get_edge(src_id, relation_type, dst_id)

    def unpin_edge_prop(
        self, src_id: UUID, relation_type: str, dst_id: UUID, path: str | PropPath, revote: bool = False
    ) -> Edge:
        prop_path = as_prop_path(path)
        below = self._run(
            UnpinProp(
                target=EdgeReference(src_id=src_id, relation_type=relation_type, dst_id=dst_id),
                path=prop_path,
                revote=revote,
            )
        )
        if below:
            warnings.warn(PinsRemainingWarning(prop_path, below), SproutDBWarning, stacklevel=2)
        return self.get_edge(src_id, relation_type, dst_id)

    def set_edge_prop(
        self, src_id: UUID, relation_type: str, dst_id: UUID, path: str | PropPath, value: StrictJson, pin: bool = True
    ) -> Edge:
        prop_path = as_prop_path(path)
        target = EdgeReference(src_id=src_id, relation_type=relation_type, dst_id=dst_id)
        self._run(SetProp(target=target, path=prop_path, value=value, pin=pin))
        return self.get_edge(src_id, relation_type, dst_id)

    def remove_edge(self, src_id: UUID, relation_type: str, dst_id: UUID) -> None:
        self._run(RemoveEdge(target=EdgeReference(src_id=src_id, relation_type=relation_type, dst_id=dst_id)))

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
        relation_type: str | None = None,
    ) -> SubGraph:
        return copy_obj(
            self._traversal.subgraph(
                seeds=seeds, depth=depth, direction=direction, max_nodes=max_nodes, relation_type=relation_type
            )
        )

import os
import warnings
from typing import Literal
from uuid import UUID, uuid4

from filelock import FileLock, Timeout
from pydantic import TypeAdapter

from sproutdb.exceptions import (
    AlreadyPinnedWarning,
    AmbiguousNodeNameError,
    CheckpointFailedWarning,
    ChunkIdsConflictError,
    DatabaseLockedError,
    DuplicateEdgeError,
    DuplicateNodeError,
    KeyConflictError,
    NodeNotFoundError,
    NoCSVFileError,
    PinsRemainingWarning,
    SnapshotError,
    SproutDBError,
    UnknownKeyError,
    WALError,
)
from sproutdb.graph import Edge, GraphIndex, GraphStorage, Node, StrictJson, SubGraph, edge_id
from sproutdb.ingest import Entity, IngestResult, Relation
from sproutdb.ingest.readers import read_csv
from sproutdb.persistence import (
    LOG_FILE,
    WAL,
    EdgeRecord,
    NodeRecord,
    Snapshot,
    read_snapshot,
    read_wal,
    write_snapshot,
)
from sproutdb.traversal import GraphTraversal
from sproutdb.utils import PropPath, as_prop_path, load_or_create_namespace, merge_props, normalize_name

from .mutations import (
    AddEdge,
    AddNode,
    AnyOperation,
    BatchIngestion,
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

DECODER = TypeAdapter(AnyOperation).validate_python


def _with_chunk_ids(owner, props, chunk_ids):
    if not chunk_ids:
        return dict(props)
    existing = props.get("chunk_ids", [])
    if not isinstance(existing, list):
        raise ChunkIdsConflictError(owner, existing)
    new_props = merge_props(props, {"chunk_ids": chunk_ids}, {}, set())
    return new_props


class SproutDB:
    def __init__(
        self,
        path: str | os.PathLike | None = None,
        durability: Literal["normal", "full"] = "normal",
        checkpoint_every: int | None = None,
    ):
        """Open a database. With path=None everything stays in memory. With a path, that folder
        is created if needed and its snapshot loaded; ~ expands and the path is resolved once.

        Raises SnapshotError if the folder's snapshot is damaged or belongs to another database.
        """

        if checkpoint_every is not None:
            if not isinstance(checkpoint_every, int) or isinstance(checkpoint_every, bool) or checkpoint_every < 0:
                raise ValueError(
                    f"Checkpoint every should be an int and >= 0; found {checkpoint_every} ({type(checkpoint_every).__name__})"
                )
            self._checkpoint_every = checkpoint_every
        else:
            self._checkpoint_every = 50_000

        # expands ~ to user dir (/User/username/path)
        self._path = None if path is None else os.path.abspath(os.path.expanduser(path))
        self._closed = False
        self._lock = None
        self._wal = None
        self._mark = None  # tells if SproutDB() is in a with block.
        self._reset_db_state()

        if path is None:
            self._namespace = uuid4()
            return

        self._db_lock()
        try:
            self._namespace = load_or_create_namespace(self._path)
            self._load_from_disk()
            self._wal = WAL(self._path, durability=durability)
        except BaseException:
            self._lock.release()
            raise

    def _db_lock(self):
        path = os.path.join(self._path, "lockFile")
        os.makedirs(self._path, exist_ok=True)
        # take lock without waiting.
        self._lock = FileLock(path, timeout=0)
        try:
            self._lock.acquire()
        except Timeout:
            raise DatabaseLockedError(self._path) from None

    def _reset_db_state(self):
        self._seq = 0  # last WAL record;
        self._checkpoint_seq = 0  # last snapshot seq
        self._next_checkpoint_at = self._checkpoint_seq + self._checkpoint_every
        self._store = GraphStorage()
        self._index = GraphIndex(self._store)
        self._queries = GraphQueries(self._index, self._store)
        self._traversal = GraphTraversal(self._store, self._index)

    def _load_from_disk(self):
        """Load the db  from disk and replay a snapshot if there's one."""
        self._reset_db_state()
        snapshot = read_snapshot(self._path)
        if snapshot is not None:
            self._load(snapshot)
        self._replay()

    # Peristence operations
    def _replay(self):
        wal_path = os.path.join(self._path, LOG_FILE)
        for seq, op in read_wal(self._path, DECODER):
            if seq <= self._seq:
                continue  # skip records already in snapshot.
            if seq != self._seq + 1:
                raise WALError(
                    path=wal_path, seq=seq, reason=f"expected sequence as {self._seq + 1}; found sequence: {seq}"
                )
            try:
                prepared = op.check(self._store, self._index)
            except SproutDBError as e:
                raise WALError(path=wal_path, seq=seq, reason=f"Not an expected operation: {e}") from e
            op.apply(self._store, self._index, prepared)
            self._seq = seq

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
        self._checkpoint_seq = snapshot.seq
        self._next_checkpoint_at = self._checkpoint_seq + self._checkpoint_every

    # build a snapshot checkpoint
    def checkpoint(self) -> None:
        """Write the whole graph to path/snapshot.json atomically.

        Raises ValueError for an in-memory database.
        """
        if self._closed:
            raise ValueError("DB Engine was closed.")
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
        self._wal.truncate()
        if self._mark is not None:
            # make checkpoint the new start point, mark isn't None means we're in a with block
            self._mark = (0, self._seq)
        self._checkpoint_seq = self._seq
        self._next_checkpoint_at = self._checkpoint_seq + self._checkpoint_every

    # close connection
    def close(self):
        """Checkpoint if the database has a path and close the log. Does nothing in memory."""
        if self._closed:
            return
        try:
            if self._path is not None:
                self.checkpoint()
        finally:
            if self._path is not None:
                self._wal.close()
                self._lock.release()
            self._closed = True

    def __enter__(self):
        """Use as `with SproutDB(path) as db:`; see __exit__ for when it saves."""
        if self._wal is not None:
            self._mark = (self._wal.offset(), self._seq)
        return self

    def __exit__(self, exc_type, exc, tb):
        """
        Save on a clean exit. On an exception, remove the block's writes from the log,
        reload memory from disk and close without saving. In-memory databases keep their writes.
        """
        if exc_type is None:
            self._mark = None
            self.close()
        if exc_type is not None and self._wal is not None:
            offset, _ = self._mark
            self._wal.truncate(offset)
            self._load_from_disk()
            self._wal.close()
            self._lock.release()
            self._closed = True
            self._mark = None
            return

    # run mutations helper
    def _run(self, operation: Operation):
        """Run one write: op.check (may raise, changes nothing), then op.apply (must not raise).

        The WAL record will be written between the two, so a failed check is never logged.
        """
        if self._closed:
            raise ValueError("DB Engine was closed.")
        prepared_op = operation.check(self._store, self._index)
        seq = self._seq + 1
        if self._wal is not None:
            self._wal.append(seq, operation)
            self._seq = seq
        # No failed checks are logged; neither apply must raise once the WAL record is written
        applied_op = operation.apply(self._store, self._index, prepared_op)
        if (
            self._wal is not None
            and self._checkpoint_every > 0
            and self._mark is None
            and self._seq >= self._next_checkpoint_at
        ):
            try:
                self.checkpoint()
            except OSError as e:
                self._next_checkpoint_at = self._seq + self._checkpoint_every
                warnings.warn(CheckpointFailedWarning(e, checkpoint_n=self._checkpoint_every), stacklevel=3)
        return applied_op

    # --- Ingestion functions ---

    def _ingest(self, entities: list[Entity], relations: list[Relation]) -> IngestResult:
        by_key: dict[tuple[str, str], UUID] = {}  # entity key -> id
        by_name: dict[tuple[str, str], UUID] = {}  # normalized name, label -> id
        key_names: dict[
            tuple[str, str], tuple[str, str]
        ] = {}  # ent key -> name, label. two diff names/labels can't claim the same key

        node_ops, edge_ops = [], []

        # node ops
        for ent in entities:
            name_key = (normalize_name(ent.name), ent.label)
            if ent.key in by_key:
                first_name = key_names[ent.key][0]
                first_label = key_names[ent.key][1]
                if normalize_name(first_name) != normalize_name(ent.name):
                    raise KeyConflictError(key=ent.key, field="name", first=first_name, second=ent.name)
                if first_label != ent.label:
                    raise KeyConflictError(key=ent.key, field="label", first=first_label, second=ent.label)

                node_id = by_key[ent.key]
            elif name_key in by_name:
                node_id = by_name[name_key]
            else:
                matches = [node for node in self._queries.find_nodes(ent.name) if node.label == ent.label]
                if len(matches) > 1:
                    raise AmbiguousNodeNameError(ent.name, [copy_obj(n) for n in matches])
                node_id = matches[0].id if matches else uuid4()
            by_key[ent.key] = node_id
            key_names.setdefault(ent.key, (ent.name, ent.label))  # keep first, ignore later ones.
            by_name[name_key] = node_id

            props = dict(ent.props)
            if ent.chunk_ids:
                props = _with_chunk_ids(ent.key, props, ent.chunk_ids)
            node_ops.append(MergeNode(node=Node(id=node_id, name=ent.name, label=ent.label, props=props)))

        for rel in relations:
            if rel.src_key not in by_key:
                raise UnknownKeyError(key=rel.src_key, relation_type=rel.relation_type, end="src")
            if rel.dst_key not in by_key:
                raise UnknownKeyError(key=rel.dst_key, relation_type=rel.relation_type, end="dst")

            src, dst = by_key[rel.src_key], by_key[rel.dst_key]
            props = dict(rel.props)
            if rel.chunk_ids:
                props = _with_chunk_ids((rel.src_key, rel.relation_type, rel.dst_key), props, rel.chunk_ids)
            e_id = edge_id(self._namespace, src, rel.relation_type, dst)
            edge_ops.append(
                AddEdge(edge=Edge(id=e_id, src_id=src, dst_id=dst, relation_type=rel.relation_type, props=props))
            )

        # batch ingest
        if not node_ops and not edge_ops:
            return IngestResult(ids={})
        counts = self._run(BatchIngestion(ops=node_ops + edge_ops))
        return IngestResult(
            nodes_created=counts["nodes"]["created"],
            nodes_merged=counts["nodes"]["merged"],
            edges_created=counts["edges"]["created"],
            edges_merged=counts["edges"]["merged"],
            ids=by_key,
        )

    def ingest_csv(self, *paths: str | os.PathLike, name_column: str = "name") -> IngestResult:
        """
        Ingest csv file(s) into the database. Atomic in nature (all or no files load)
        Args:
            *paths: a list of (variable length) paths either strings or Path objects.
            name_column: a name column for entities. (default: name)
        Returns:
            IngestResult: a Pydantic Model with all counts of nodes and edges created/merged in the database graph.
        
        Raises:
            - NoCSVFileError: no paths were given
            - IngestFileError: a file has a bad header or row (gives the path, and the line when known)
            - UnknownKeyError: a relation uses an ID that none of the files define
            - KeyConflictError: the same ID has two different names or labels
            - AmbiguousNodeNameError: several stored nodes match a name and label
            - FileNotFoundError: a path doesn't exist
        """

        
        if not paths:
            raise NoCSVFileError()
        entities, relations = [], []
        for path in paths:
            path = os.fspath(path)
            e, r = read_csv(path, name_column)
            entities.extend(e)
            relations.extend(r)

        return self._ingest(entities, relations)

    # -- node operations --
    def add_node(self, name: str, label: str, props: dict | None = None) -> Node:
        """Create a node with a new random id and return a copy of it.

        Always creates a new node, even if one with the same name exists; use merge_node to reuse
        an existing one. Raises ValidationError for a blank name or props that aren't JSON.
        """
        node = Node(name=name, label=label, props=props or {})
        return copy_obj(self._run(AddNode(node=node)))

    def get_node(self, node_id: UUID) -> Node:
        """Return a copy of the node, or raise NodeNotFoundError."""
        return copy_obj(self._store._find_node(node_id))

    def list_nodes(self) -> list[Node]:
        """Copies of every node. Each call copies the whole graph's nodes, so prefer narrower reads on
        large graphs.
        """
        return [copy_obj(node) for node in self._store._nodes.values()]

    def has_node(self, node_id: UUID) -> bool:
        """Whether a node with this id exists."""
        return node_id in self._store._nodes

    def find_node(self, node_name: str) -> Node:
        """Return a copy of the one node whose name matches, ignoring case and extra spaces.

        Raises NodeNotFoundError if none match and AmbiguousNodeNameError (with .matches) if
        several do, of any label.
        """
        return copy_obj(self._queries.find_node(node_name))

    def find_nodes(self, node_name: str) -> list[Node]:
        """Copies of every node whose name matches, ignoring case and extra spaces, of any label.
        Never raises; returns [] when nothing matches.
        """
        return [copy_obj(n) for n in self._queries.find_nodes(node_name)]

    def get_nodes_by_label(self, label: str) -> list[Node]:
        """Copies of every node with exactly this label ([] if none)."""
        return [copy_obj(n) for n in self._queries.get_nodes_by_label(label)]

    def get_node_label(self, node_id: UUID) -> str:
        """Label of the node, or NodeNotFoundError."""
        return self._queries.get_node_label(node_id)

    def merge_node(self, name: str, label: str, props: dict | None = None) -> Node:
        """Find the node with this name and label and merge props into it, or create it.

        Names match ignoring case and extra spaces; labels must match exactly, so the same name
        under two labels stays two nodes. The first spelling seen stays the display name. Props merge
        by type: lists gain new items, dicts merge by key, other values go to a majority vote (ties
        keep the current value), and pinned paths never change. Returns a copy of the stored node.

        Raises AmbiguousNodeNameError, creating nothing, if several nodes with this label match.
        """
        candidates = list(filter(lambda n: n.label == label, self._queries.find_nodes(name)))
        if len(candidates) > 1:
            raise AmbiguousNodeNameError(name, [copy_obj(c) for c in candidates])
        node_id = candidates[0].id if candidates else uuid4()
        return copy_obj(self._run(MergeNode(node=Node(id=node_id, name=name, label=label, props=props or {}))))

    def update_node_props(self, node_id: UUID, props: dict) -> Node:
        """Merge props into the node by the same rules as merge_node and return a copy of it.

        Raises NodeNotFoundError, or ValidationError for props that aren't JSON.
        """
        self._run(UpdateProps(target=NodeReference(node_id=node_id), props=props))
        return self.get_node(node_id)

    def set_node_prop(self, node_id: UUID, path: str | PropPath, value: StrictJson, pin: bool = True) -> Node:
        """Replace the value at path (a key, or a tuple for a nested key) and return a copy of the node.

        With pin=True (the default) the path is pinned, so later merges can't change it. With
        pin=False the value can be outvoted by later merges. pin=False doesn't remove an
        existing pin; use unpin_node_prop for that.

        Raises PropPinnedError if a path inside the one being replaced is pinned, TypeError if a
        level on the path isn't a dict, and NodeNotFoundError if the node doesn't exist.
        """
        prop_path = as_prop_path(path)
        self._run(SetProp(target=NodeReference(node_id=node_id), path=prop_path, value=value, pin=pin))
        return self.get_node(node_id)

    def pin_node_prop(self, node_id: UUID, path: str | PropPath) -> Node:
        """Pin the current value at path so later merges can't change it, and return a copy of the node.

        Votes are still counted while pinned. Lists and dicts can be pinned too, which stops them
        growing (a pinned chunk_ids stops recording new sources). Warns with AlreadyPinnedWarning if
        the path is already pinned. Raises PropNotFoundError if the path doesn't exist.
        """
        prop_path = as_prop_path(path)
        already_pinned = self._run(PinProp(target=NodeReference(node_id=node_id), path=prop_path))
        if already_pinned:
            warnings.warn(AlreadyPinnedWarning(prop_path), stacklevel=2)
        return self.get_node(node_id)

    def unpin_node_prop(self, node_id: UUID, path: str | PropPath, revote: bool = False) -> Node:
        """Remove the pin on exactly this path and return a copy of the node.

        The value stays as it is and is re-voted on the next merge, using every vote counted while it
        was pinned; pass revote=True to apply the majority now instead. Warns with
        PinsRemainingWarning if paths inside it are still pinned. Raises PropNotPinnedError if the
        path isn't pinned (the error lists pinned paths below it, if any).
        """
        prop_path = as_prop_path(path)
        below = self._run(UnpinProp(target=NodeReference(node_id=node_id), path=prop_path, revote=revote))
        if below:
            warnings.warn(PinsRemainingWarning(prop_path, below), stacklevel=2)
        return self.get_node(node_id)

    def remove_node(self, node_id: UUID) -> None:
        """Delete the node and every edge touching it, in both directions. Raises NodeNotFoundError."""
        self._run(RemoveNode(target=NodeReference(node_id=node_id)))

    # -- edge operations --
    def add_edge(self, src_id: UUID, dst_id: UUID, relation_type: str, props: dict | None = None) -> Edge:
        """Add an edge, or merge props into the existing (src, relation, dst) edge, and return a copy.

        Two nodes can share several relation types. The edge id is derived from the database
        namespace and the triple, so it stays the same across saves. Raises NodeNotFoundError naming
        a missing endpoint.
        """
        e_id = edge_id(self._namespace, src_id, relation_type, dst_id)
        edge = Edge(id=e_id, src_id=src_id, dst_id=dst_id, relation_type=relation_type, props=props or {})
        return copy_obj(self._run(AddEdge(edge=edge)))

    def get_edge(self, src_id: UUID, relation_type: str, dst_id: UUID) -> Edge:
        """Return a copy of the edge. Raises NodeNotFoundError naming a missing endpoint, then
        EdgeNotFoundError if the nodes exist but the edge doesn't.
        """
        self._store._require_endpoints(src_id, dst_id)
        return copy_obj(self._store._find_edge((src_id, relation_type, dst_id)))

    def list_edges(self) -> list[Edge]:
        """Copies of every edge. Each call copies all edges, so prefer narrower reads on large graphs."""
        return [copy_obj(edge) for _, edge in self._store._iter_edges()]

    def get_neighbors(self, node_id: UUID) -> dict[UUID, dict[str, Edge]]:
        """Outgoing edges of the node as {dst_id: {relation_type: edge}}, all copies.
        An unknown node gives {}.
        """
        return {
            other: {rel: copy_obj(e) for rel, e in by_rel.items()}
            for other, by_rel in self._index.get_neighbors(node_id).items()
        }

    def get_neighbors_by_relation_type(self, node_id: UUID, relation_type: str) -> list[UUID]:
        """Ids of nodes this node points to through relation_type ([] if none)."""
        return list(self._index.get_neighbors_by_relation_type(node_id, relation_type))

    def get_neighbor_edges_by_relation_type(self, node_id: UUID, relation_type: str) -> dict[UUID, Edge]:
        """Outgoing edges of relation_type as {dst_id: edge}, all copies."""
        return {
            dst: copy_obj(edge)
            for dst, edge in self._index.get_neighbor_edges_by_relation_type(node_id, relation_type).items()
        }

    def get_predecessors(self, node_id: UUID) -> dict[UUID, dict[str, Edge]]:
        """Incoming edges of the node as {src_id: {relation_type: edge}}, all copies.
        An unknown node gives {}.
        """
        return {
            other: {rel: copy_obj(e) for rel, e in by_rel.items()}
            for other, by_rel in self._index.get_predecessors(node_id).items()
        }

    def get_predecessors_by_relation_type(self, node_id: UUID, relation_type: str) -> list[UUID]:
        """Ids of nodes pointing at this node through relation_type ([] if none)."""
        return list(self._index.get_predecessors_by_relation_type(node_id, relation_type))

    def get_edges_by_relation_type(self, relation_type: str) -> list[Edge]:
        """Copies of every edge with this relation type ([] if none)."""
        return [copy_obj(e) for e in self._queries.get_edges_by_relation_type(relation_type)]

    def update_edge_props(self, src_id: UUID, relation_type: str, dst_id: UUID, props: dict) -> Edge:
        """Merge props into the edge by the same rules as merge_node and return a copy of it.

        Raises NodeNotFoundError naming a missing endpoint, EdgeNotFoundError, or ValidationError
        for props that aren't JSON.
        """
        target = EdgeReference(src_id=src_id, relation_type=relation_type, dst_id=dst_id)
        self._run(UpdateProps(target=target, props=props))
        return self.get_edge(src_id, relation_type, dst_id)

    def pin_edge_prop(self, src_id: UUID, relation_type: str, dst_id: UUID, path: str | PropPath) -> Edge:
        """Pin the current value at path on the edge; same rules as pin_node_prop."""
        prop_path = as_prop_path(path)
        target = EdgeReference(src_id=src_id, relation_type=relation_type, dst_id=dst_id)
        already_pinned = self._run(PinProp(target=target, path=prop_path))
        if already_pinned:
            warnings.warn(AlreadyPinnedWarning(prop_path), stacklevel=2)
        return self.get_edge(src_id, relation_type, dst_id)

    def unpin_edge_prop(
        self, src_id: UUID, relation_type: str, dst_id: UUID, path: str | PropPath, revote: bool = False
    ) -> Edge:
        """Remove the pin on exactly this path on the edge; same rules as unpin_node_prop."""
        prop_path = as_prop_path(path)
        below = self._run(
            UnpinProp(
                target=EdgeReference(src_id=src_id, relation_type=relation_type, dst_id=dst_id),
                path=prop_path,
                revote=revote,
            )
        )
        if below:
            warnings.warn(PinsRemainingWarning(prop_path, below), stacklevel=2)
        return self.get_edge(src_id, relation_type, dst_id)

    def set_edge_prop(
        self, src_id: UUID, relation_type: str, dst_id: UUID, path: str | PropPath, value: StrictJson, pin: bool = True
    ) -> Edge:
        """Replace the value at path on an edge and return a copy of the edge.

        Same rules as set_node_prop: pin=True pins the path, pin=False leaves it open to later
        merges and doesn't remove an existing pin (use unpin_edge_prop for that).

        Raises PropPinnedError if a path inside the one being replaced is pinned, TypeError if a
        level on the path isn't a dict, NodeNotFoundError naming a missing endpoint, and
        EdgeNotFoundError if the edge doesn't exist.
        """
        prop_path = as_prop_path(path)
        target = EdgeReference(src_id=src_id, relation_type=relation_type, dst_id=dst_id)
        self._run(SetProp(target=target, path=prop_path, value=value, pin=pin))
        return self.get_edge(src_id, relation_type, dst_id)

    def remove_edge(self, src_id: UUID, relation_type: str, dst_id: UUID) -> None:
        """Delete one edge; its endpoints stay. Raises NodeNotFoundError naming a missing endpoint,
        then EdgeNotFoundError.
        """
        self._run(RemoveEdge(target=EdgeReference(src_id=src_id, relation_type=relation_type, dst_id=dst_id)))

    # -- traversal --
    def bfs(
        self, start: UUID, relation_type: str | None = None, node_label: str | None = None, max_depth: int | None = None
    ) -> list[tuple[UUID, int]]:
        """Nodes reachable from start along outgoing edges, as (node_id, depth) in visit order.

        relation_type limits which edges are followed. node_label filters the result only: nodes of
        other labels are still walked through. max_depth limits the number of hops. Raises
        NodeNotFoundError if start doesn't exist.
        """
        return self._traversal.bfs(start, relation_type, node_label, max_depth)

    def shortest_path(
        self, start: UUID, end: UUID, weight_key: str | None = None, relation_type: str | None = None
    ) -> list[UUID]:
        """Node ids from start to end along outgoing edges, or [] if there's no path.

        Without weight_key: the fewest hops. With weight_key: Dijkstra on that edge prop, where a
        missing weight counts as 1. Raises NodeNotFoundError naming a missing start or end,
        NegativeWeightError for a negative weight, and InvalidWeightError for a weight that isn't a
        number (only for edges the search reaches).
        """
        return self._traversal.shortest_path(start, end, weight_key, relation_type)

    def subgraph(
        self,
        seeds: list[UUID],
        depth: int = 1,
        direction: Literal["in", "out", "both"] = "both",
        max_nodes: int | None = None,
        relation_type: str | None = None,
    ) -> SubGraph:
        """The neighborhood of the seeds: nodes within depth hops plus every edge between them, as a copy.

        direction is "out", "in" or "both". The walk is breadth-first, so max_nodes keeps the nearest
        nodes; seeds are always kept. relation_type walks and returns only that relation. Use
        .to_triples() for prompt text and .chunk_ids() for the source chunks. Raises ValueError for
        bad arguments and NodeNotFoundError for an unknown seed.
        """
        return copy_obj(
            self._traversal.subgraph(
                seeds=seeds, depth=depth, direction=direction, max_nodes=max_nodes, relation_type=relation_type
            )
        )

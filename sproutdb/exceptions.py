from __future__ import annotations

from typing import TYPE_CHECKING, Literal
from uuid import UUID

# Type-hint-only import: graph imports this module, so a runtime import here would be circular.
if TYPE_CHECKING:
    from sproutdb.graph.schemas import EdgeKey, Node
    from sproutdb.utils import PropPath


def _clip_preview(items: list[str], limit: int = 2):
    preview = ", ".join(items[:limit])
    remaining = len(items) - limit
    suffix = f", and {remaining} more" if remaining > 0 else ""
    return preview + suffix


class SproutDBWarning(UserWarning):
    """Base Class for SproutDB Warnings. Filter them through `warnings`."""

    ...


class PinsRemainingWarning(SproutDBWarning):
    def __init__(self, path: PropPath, pinned_below: list[PropPath]):
        self.path = path
        self.pinned_below = pinned_below
        preview = _clip_preview([repr(p) for p in self.pinned_below])
        message = f"Unpinned path {path!r} but still pinned below it: {preview}; merges can't replace {path!r} until those paths are unpinned too."
        super().__init__(message)


class AlreadyPinnedWarning(SproutDBWarning):
    def __init__(self, path: PropPath):
        self.path = path
        super().__init__(f"Prop path {path!r} is already pinned; nothing changed.")


class CheckpointFailedWarning(SproutDBWarning):
    def __init__(self, error: OSError, checkpoint_n: int):
        self.error = error
        self.checkpoint_n = checkpoint_n
        super().__init__(
            f"Automatic checkpoint failed ({error}); your writes are safe in the WAL. Next checkpoint in {checkpoint_n} writes later."
        )


class SproutDBError(Exception):
    # KeyError.__str__ repr-quotes its message; keep plain text for every subclass.
    def __str__(self) -> str:
        return str(self.args[0]) if self.args else ""


class IngestError(SproutDBError):
    """Base class for all Ingestion based Errors."""

    ...


class IngestFileError(IngestError, ValueError):
    def __init__(self, path: str, line: int | None, reason: str):
        self.path = path
        self.line = line
        self.reason = reason
        where = f"on line {line} at {path!r}" if line is not None else f"at {path!r}"
        super().__init__(f"There was a problem with ingesting {where}: {reason}")

class NoCSVFileError(IngestError, ValueError):
    def __init__(self):
        super().__init__("CSV ingest needs at least one file, but no paths were given.")

class UnknownKeyError(IngestError, KeyError):
    def __init__(self, key: tuple[str, str], relation_type: str, end: Literal["src", "dst"]):
        self.key = key
        self.relation_type = relation_type
        self.end = end
        end_name = "source" if end == "src" else "destination"
        super().__init__(f"relation {relation_type!r} points at {end_name} key {key!r}; doesn't match any entity.")


class KeyConflictError(IngestError, ValueError):
    def __init__(self, key: tuple[str, str], field: Literal["name", "label"], first, second):
        self.key = key
        self.field = field
        self.first = first
        self.second = second
        super().__init__(f"Key {key!r} is used for two different {field}s: {first!r} and {second!r}")


class ChunkIdsConflictError(IngestError, ValueError):
    def __init__(self, owner, value):
        self.owner = owner
        self.value = value
        super().__init__(f"{owner} has field chunk_ids={value} in its props, which isn't a list; can't combine them")


class NodeNotFoundError(SproutDBError, KeyError):
    def __init__(self, node_id: UUID | None = None, name: str | None = None):
        self.node_id = node_id
        self.name = name
        identifier = f"id={node_id}" if node_id is not None else f"name={name!r}"
        super().__init__(f"No node found with {identifier}")


class LabelMismatchError(SproutDBError, ValueError):
    def __init__(self, node_id: UUID, expected_label: str, found_label: str):
        self.node_id = node_id
        self.expected_label = expected_label
        self.found_label = found_label
        super().__init__(f"Node {node_id} has label {found_label!r}, expected label from record: {expected_label!r}")


class EdgeNotFoundError(SproutDBError, KeyError):
    def __init__(self, src_id: UUID | None, relation_type: str | None, dst_id: UUID | None):
        self.src_id = src_id
        self.dst_id = dst_id
        self.relation_type = relation_type
        super().__init__(f"No Edge ({src_id} -> {relation_type} -> {dst_id}) found.")


class AmbiguousNodeNameError(SproutDBError):
    def __init__(self, name: str, matches: list[Node]):
        self.name = name
        self.matches = matches
        # create a small preview so performance doesn't slog on large Node numbers
        preview = _clip_preview([str(n.id) for n in matches], limit=2)
        # !r includes quotes via repr(), so "'Alice'" instead of just "Alice"
        super().__init__(f"{len(matches)} nodes named {name!r}: {preview}")


class DuplicateNodeError(SproutDBError, ValueError):
    def __init__(self, node_id: UUID):
        self.node_id = node_id
        super().__init__(f"Node with id={node_id} already exists.")


class DuplicateEdgeError(SproutDBError, ValueError):
    def __init__(self, src_id: UUID | None, relation_type: str | None, dst_id: UUID | None):
        self.src_id = src_id
        self.dst_id = dst_id
        self.relation_type = relation_type
        super().__init__(f"Edge ({src_id} -> {relation_type} -> {dst_id}) already exists.")


class DatabaseLockedError(SproutDBError):
    def __init__(self, path):
        self.path = path
        super().__init__(f"SproutDB is locked: couldn't acquire the lock at: {path!r}.")


class NegativeWeightError(SproutDBError, ValueError):
    def __init__(self, src_id: UUID, dst_id: UUID, weight: float):
        self.src_id = src_id
        self.dst_id = dst_id
        self.weight = weight
        super().__init__(
            f"Negative edge weight ({weight}) between {src_id} and {dst_id} is not supported by Dijkstra's algorithm."
        )


class InvalidWeightError(SproutDBError, ValueError):
    def __init__(self, src_id: UUID, relation_type: str, dst_id: UUID, weight):
        self.src_id = src_id
        self.relation_type = relation_type
        self.dst_id = dst_id
        self.weight = weight
        super().__init__(
            f"Edge ({src_id} -> {relation_type} -> {dst_id}) has weight {weight!r} ({type(weight).__name__}); weights must be numerical"
        )


class IndexOutOfSyncError(SproutDBError, RuntimeError):
    def __init__(self, key: EdgeKey):
        self.key = key
        super().__init__(f"Relation Index out of sync with storage for {key}.")


class SnapshotError(SproutDBError):
    def __init__(self, path: str, reason: str):
        self.path = path
        self.reason = reason
        super().__init__(f"There was an issue with the snapshot at {path}: {reason}")


class WALError(SproutDBError):
    def __init__(self, path: str, reason: str, line: int | None = None, seq: int | None = None):
        self.path = path
        self.line = line
        self.reason = reason
        self.seq = seq
        if self.seq is None and self.line is not None:
            message = f"There was a problem with WAL at {path} on line {line}: {reason}."
        elif self.seq is not None and self.line is None:
            message = f"There was a problem with WAL at {path} at record {seq}: {reason}."
        elif self.seq is None and self.line is None:
            message = f"There was a problem with WAL at {path}: {reason}."
        else:
            message = f"There was a problem with WAL at {path} on line {line} at record {seq}: {reason}."
        super().__init__(message)


class StorageNotEmptyError(SproutDBError, RuntimeError):
    def __init__(self, count: int | None = None):
        self.count = count
        super().__init__(f"Snapshot cannot be restored. Storage is not empty: {count} Nodes in storage.")


class PropPinnedError(SproutDBError, ValueError):
    def __init__(self, path: PropPath, pinned_below: list[PropPath]):
        self.path = path
        self.pinned_below = pinned_below or []
        preview = _clip_preview([repr(p) for p in self.pinned_below])
        message = f"Can't replace {path!r}: Pinned below it: {preview}; unpin these first."
        super().__init__(message)


class PropNotPinnedError(SproutDBError, KeyError):
    def __init__(self, path: PropPath, pinned_below: list[PropPath] | None = None):
        self.path = path
        self.pinned_below = pinned_below or []
        # same idea as AmbiguousNode
        message = f"Prop path {path!r} is not pinned."
        if self.pinned_below:
            preview = _clip_preview([repr(p) for p in self.pinned_below])
            message = f"Prop path {path!r} is not pinned; pinned below it: {preview}"
        super().__init__(message)


class PropNotFoundError(SproutDBError, KeyError):
    def __init__(self, path: PropPath):
        self.path = path
        super().__init__(f"Prop path {path!r} doesn't exist, so it can't be pinned.")

from collections import Counter
from typing import Annotated, List, Literal
from uuid import UUID

from pydantic import BaseModel, BeforeValidator, PlainSerializer

from sproutdb.graph import Edge, Node
from sproutdb.utils import PropPath, VoteCounts

# helpers to adapt VoteCounts


def counts_to_json(counts: VoteCounts) -> list:
    return [[list(path), dict(votes)] for path, votes in counts.items()]


def counts_from_json(value):
    if isinstance(value, list):
        return {tuple(path): Counter(votes) for path, votes in value}
    return value


# Schemas for persistence layer
JsonVoteCounts = Annotated[VoteCounts, BeforeValidator(counts_from_json), PlainSerializer(counts_to_json)]


class NodeRecord(BaseModel):
    node: Node
    counts: JsonVoteCounts
    pins: set[PropPath]


class EdgeRecord(BaseModel):
    edge: Edge
    counts: JsonVoteCounts
    pins: set[PropPath]


class Snapshot(BaseModel):
    format: Literal["sproutdb-snapshot"]
    version: Literal[1]
    namespace: UUID
    seq: int = 0  # last WAL record included; 0 till WAL is added
    nodes: List[NodeRecord]
    edges: List[EdgeRecord]

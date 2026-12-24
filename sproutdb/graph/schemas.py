from typing import Annotated
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

from pydantic import (
    AllowInfNan,
    BaseModel,
    Field,
    Strict,
    StrictBool,
    StrictInt,
    StrictStr,
    TypeAdapter,
    field_validator,
    model_validator,
)
from typing_extensions import TypeAliasType

from sproutdb.utils import normalize_name

# props validation
StrictJson = TypeAliasType(
    "StrictJson",
    Annotated[dict[StrictStr, "StrictJson"], Strict()]
    | Annotated[list["StrictJson"], Strict()]
    | StrictStr
    | StrictInt
    | Annotated[float, Strict(), AllowInfNan(False)]
    | StrictBool
    | None,
)

# A defined props type
Props = Annotated[dict[StrictStr, StrictJson], Strict()]

props_adapter = TypeAdapter(Props)

DEFAULT_EDGE_NAMESPACE = uuid5(NAMESPACE_URL, "sproutdb")  # constant


# small edge id helper
def edge_id(namespace: UUID, src_id: UUID, relation_type: str, dst_id):
    """Deterministic edge id from the namespace and (src, relation, dst), so an edge keeps
    its id across saves and reloads.
    """
    return uuid5(namespace, f"{src_id}:{relation_type}:{dst_id}")


class Node(BaseModel):
    id: UUID = Field(default_factory=uuid4)  # random
    name: str
    label: str
    props: Props = Field(default_factory=dict)

    @field_validator("name")
    @classmethod
    def _check_empty_name(cls, value: str) -> str:
        """Reject names that are empty after normalization (blank or only whitespace)."""
        n = normalize_name(value)
        if n == "":
            raise ValueError("Node name cannot be empty string")
        return value


class Edge(BaseModel):
    id: UUID | None = None  # random but deterministic, for serialization cycles and deduplication
    src_id: UUID
    dst_id: UUID
    relation_type: str
    props: Props = Field(default_factory=dict)

    @model_validator(mode="after")
    def _set_id(self):
        """Fill in a missing id from the default namespace. SproutDB passes its own namespaced id."""
        if self.id is None:
            self.id = edge_id(DEFAULT_EDGE_NAMESPACE, self.src_id, self.relation_type, self.dst_id)
        return self


EdgeKey = tuple[UUID, str, UUID]  # src , rel type , dst


class SubGraph(BaseModel):
    nodes: dict[UUID, Node] = Field(default_factory=dict)
    edges: list[Edge] = Field(default_factory=list)

    # turn a subgraph into plain text lines, to be read by LLMs
    def to_triples(self) -> list[str]:
        """One line per edge, "Name (Label) -[relation]-> Name (Label)", then one line per node
        with no edges here, so seeds never drop out of a prompt.
        """
        lines = []
        seen = set()

        for edge in self.edges:
            src = self.nodes[edge.src_id]
            dst = self.nodes[edge.dst_id]
            line = f"{src.name} ({src.label}) -[{edge.relation_type}]-> {dst.name} ({dst.label})"
            lines.append(line)
            seen.add(edge.src_id)
            seen.add(edge.dst_id)

        # gather nodes with no edges seen in lines
        for id, node in self.nodes.items():
            if id not in seen:
                lines.append(f"{node.name} ({node.label})")

        return lines

    def chunk_ids(self, key: str = "chunk_ids") -> list[str | int]:
        """Chunk ids from the props under key: nodes first in walk order (seeds, then nearest),
        then edges, each id once at its first sighting.

        Only str and int ids count; bools, floats, None and nested values are skipped, and a
        non-list prop is ignored.
        """
        ids: list[str | int] = []
        seen = set()

        for item in [*self.nodes.values(), *self.edges]:
            value = item.props.get(key) if item.props.get(key) is not None else None

            if not isinstance(value, list):
                continue
            for cid in value:
                if isinstance(cid, bool) or not isinstance(cid, (str, int)):
                    continue
                if cid in seen:
                    continue
                seen.add(cid)
                ids.append(cid)
        return ids

from uuid import UUID

from pydantic import BaseModel, Field, StrictInt, StrictStr, field_validator

from sproutdb.graph import Props
from sproutdb.utils import normalize_name


class Entity(BaseModel):  # schema matching node's
    key: tuple[str, str]
    name: str
    label: str
    props: Props = Field(default_factory=dict)
    chunk_ids: list[StrictStr | StrictInt] = Field(default_factory=list)

    @field_validator("name")
    @classmethod
    def _check_empty_name(cls, value) -> str:
        """Reject names on Entity that are empty after normalization (blank or only whitespace)."""
        n = normalize_name(value)
        if n == "":
            raise ValueError("Entity name cannot be empty or blank")
        return value

    @field_validator("label")
    @classmethod
    def _check_empty_label(cls, value) -> str:
        """Reject empty labels on Entity"""
        if not value.strip():
            raise ValueError("Entity label cannot be empty or blank")
        return value


class Relation(BaseModel):  # schema matching edge's
    src_key: tuple[str, str]
    relation_type: str
    dst_key: tuple[str, str]
    props: Props = Field(default_factory=dict)
    chunk_ids: list[StrictStr | StrictInt] = Field(default_factory=list)

    @field_validator("relation_type")
    @classmethod
    def _check_empty(cls, value) -> str:
        """Reject empty relation_type on Relation"""
        if not value.strip():
            raise ValueError("Relation type cannot be empty or blank")
        return value


class IngestResult(BaseModel):
    nodes_created: int = 0
    nodes_merged: int = 0
    edges_created: int = 0
    edges_merged: int = 0
    ids: dict[tuple[str, str], UUID]  # key -> node ids; by_key map

import math
from csv import Error, reader
from re import compile
from typing import NamedTuple

from pydantic import ValidationError

from sproutdb.exceptions import IngestFileError
from sproutdb.graph import StrictJson
from sproutdb.ingest.schemas import Entity, Relation

# Following the neo4j csv schema style.
_HEADER_RE = compile(r"(?P<name>[^:]*)(?::(?P<type>[^:()]+)(?:\((?P<space>[^()]+)\))?)?")
SPECIAL_TYPES = {"ID", "LABEL", "START_ID", "END_ID", "TYPE"}
KNOWN_DATATYPES = {"int", "string", "long", "float", "double", "ID", "boolean"}


class Column(NamedTuple):
    name: str
    type: str | None
    space: str


class EntityHeader(NamedTuple):
    key: int  # position of the :ID column
    label: int
    name: int
    props: list[tuple[int, Column]]  # position and Column for each prop
    space: str


class RelationHeader(NamedTuple):
    src: int
    dst: int
    relation_type: int  # or TYPE
    src_space: str
    dst_space: str
    props: list[tuple[int, Column]]


def parse_header(cell: str) -> Column:
    match = _HEADER_RE.fullmatch(cell.strip())
    if match is None:
        raise ValueError(f"Can't read the column header {cell!r}.")
    return Column(name=match["name"], type=match["type"], space=(match["space"] or "").strip())


def check_header(cells: list[str], name_column) -> EntityHeader | RelationHeader:
    columns: list[Column] = [parse_header(cell) for cell in cells]
    # check for repeated column names
    col_names = [col.name for col in columns if col.name]
    if len(col_names) != len(set(col_names)):
        repeated = [name for name in dict.fromkeys(col_names) if col_names.count(name) > 1]
        raise ValueError(f"Repeated column names found: {repeated}")

    relation_cols = ["START_ID", "END_ID", "TYPE"]
    special: dict[str, int] = {}  # a dict for type->position for SPECIAL_TYPES
    props = []

    for i, col in enumerate(columns):
        if col.type in SPECIAL_TYPES:
            if col.type in special:
                raise ValueError(f"{col.type} column appeared more than once in the file; should be one for each type.")
            special.setdefault(col.type, i)
            if col.type == "ID" and col.name:
                # there's ID type but name already exists; eg. personId, employeeId should be a prop
                props.append((i, col))

        elif not col.name:
            raise ValueError(f"Column {i + 1} has no name.")
        else:
            if col.type is not None:
                if col.type.removesuffix("[]") not in KNOWN_DATATYPES:
                    raise ValueError(
                        f"Unexpected column type found {col.type!r}; supported types: {', '.join(sorted(KNOWN_DATATYPES))}"
                    )
            props.append((i, col))

    is_entity = "ID" in special
    is_relation = "START_ID" in special or "END_ID" in special

    if is_entity and is_relation:
        raise ValueError("Header has both :ID and :START_ID/:END_ID; use one file for entities and one for relations.")

    if not is_entity and not is_relation:
        raise ValueError("Header needs an :ID column for entities or :START_ID and :END_ID for relations.")

    if is_entity:
        if "LABEL" not in special:
            raise ValueError("Column LABEL is missing for entity.")

        if "TYPE" in special:
            raise ValueError(":TYPE belongs in a relation file; entities use :LABEL")

        key = special["ID"]
        space = columns[key].space

        # find and store the position of the name_column
        name_pos = None
        for i, col in enumerate(columns):
            if col.name == name_column:
                name_pos = i
        if name_pos is None:
            raise ValueError(
                f"Name column {name_column!r} not found in parsed columns {', '.join(col_names)}. Set a name column as 'name_column='"
            )
        if name_pos != key:  # its a named ID column
            # remove it from props
            props = [(i, col) for i, col in props if i != name_pos]

        return EntityHeader(key=key, label=special["LABEL"], name=name_pos, props=props, space=space)

    if is_relation:
        missing = [t for t in relation_cols if t not in special]
        if missing:
            raise ValueError(f"Missing column(s) for relation: {', '.join(':' + t for t in missing)}")
        if "LABEL" in special:
            raise ValueError(":LABEL belongs in a entity file; relations use :TYPE")

        src_key = special["START_ID"]
        dst_key = special["END_ID"]

        rel_type_key = special["TYPE"]
        src_space = columns[src_key].space
        dst_space = columns[dst_key].space

        return RelationHeader(
            src=src_key, dst=dst_key, relation_type=rel_type_key, src_space=src_space, dst_space=dst_space, props=props
        )


def convert_cell_to_prop(text: str, cell_type: str) -> StrictJson:
    if cell_type in (None, "string", "ID"):
        return text
    if cell_type in ("int", "long"):
        return int(text)
    if cell_type in ("float", "double"):
        value = float(text)
        if not math.isfinite(value):  # reject inf or NaN
            raise ValueError(f"{text!r} isn't a valid finite number; cannot be stored.")
        return value
    if cell_type == "boolean":
        value = text.strip().lower()
        if value == "true":
            return True
        if value == "false":
            return False
        raise ValueError(f"{text!r} isn't a valid boolean value; please use true or false.")
    if cell_type.endswith("[]"):
        return [convert_cell_to_prop(item, cell_type[:-2]) for item in text.split(";")]

    # no valid type found

    raise ValueError(f"Unknown type: {cell_type!r}")


def read_csv(path: str, name_column="name") -> tuple[list[Entity], list[Relation]]:
    entities, relations = [], []

    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = reader(f, strict=True)

        try:
            cells = next(rows, None)
            if cells is None:
                raise ValueError("the file is empty.")
            header = check_header(cells, name_column)
            for row in rows:
                if not row:
                    continue

                if len(row) != len(cells):
                    raise ValueError(f"Expected {len(cells)} cells, found {len(row)} instead.")
                props = {col.name: convert_cell_to_prop(row[i], col.type) for i, col in header.props if row[i] != ""}
                if isinstance(header, EntityHeader):
                    if not row[header.key].strip():
                        raise ValueError("entity: the :ID cell is empty")
                    entities.append(
                        Entity(
                            key=(header.space, row[header.key]),
                            name=row[header.name],
                            label=row[header.label],
                            props=props,
                        )
                    )
                else:
                    if not row[header.src].strip():
                        raise ValueError("relation: the :START_ID cell is empty")
                    if not row[header.dst].strip():
                        raise ValueError("relation: the :END_ID cell is empty")
                    relations.append(
                        Relation(
                            src_key=(header.src_space, row[header.src]),
                            relation_type=row[header.relation_type],
                            dst_key=(header.dst_space, row[header.dst]),
                            props=props,
                        )
                    )
        except UnicodeDecodeError as e:
            raise IngestFileError(path, None, "the file isn't UTF-8; save it as 'CSV UTF-8' and try again") from e
        except (ValueError, Error) as e:
            reason = e.errors()[0]["msg"] if isinstance(e, ValidationError) else str(e)
            raise IngestFileError(path, max(rows.line_num, 1), reason) from e

    return entities, relations

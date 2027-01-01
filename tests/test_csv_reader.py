"""The CSV reader: files with Neo4j import headers become entities and relations.

The helpers raise plain ValueError saying what is wrong; read_csv adds the file and the line as
IngestFileError. Nothing here touches a database except the last test, which feeds _ingest.
"""

import codecs

import pytest

from sproutdb import IngestError, IngestFileError, SproutDB
from sproutdb.ingest import Entity, Relation
from sproutdb.ingest.readers.csv_reader import (
    Column,
    EntityHeader,
    RelationHeader,
    check_header,
    convert_cell_to_prop,
    parse_header,
    read_csv,
)

PEOPLE = "personId:ID(Person),name,age:int,:LABEL\n"
WORKS = ":START_ID(Person),:END_ID(Org),:TYPE,since:int\n"


@pytest.fixture
def write(tmp_path):
    def _write(data: str | bytes, name: str = "f.csv") -> str:
        path = tmp_path / name
        path.write_bytes(data if isinstance(data, bytes) else data.encode())
        return str(path)

    return _write


def header(text: str, name_column: str = "name"):
    return check_header(text.split(","), name_column)


class TestParseHeader:
    @pytest.mark.parametrize(
        "cell, expected",
        [
            ("name", Column("name", None, "")),
            (" age:int ", Column("age", "int", "")),
            ("tags:string[]", Column("tags", "string[]", "")),
            ("personId:ID(Person)", Column("personId", "ID", "Person")),
            ("id:ID", Column("id", "ID", "")),
            (":START_ID(Person)", Column("", "START_ID", "Person")),  # no name, but a space
            (":ID( Person )", Column("", "ID", "Person")),
            (":LABEL", Column("", "LABEL", "")),
        ],
    )
    def test_cells(self, cell, expected):
        assert parse_header(cell) == expected

    @pytest.mark.parametrize("cell", ["age:", "x:ID(", "a:b:c", ":ID()"])
    def test_unreadable_cells(self, cell):
        with pytest.raises(ValueError, match="column header"):
            parse_header(cell)


class TestEntityHeader:
    def test_positions(self):
        assert header("personId:ID(Person),name,age:int,:LABEL") == EntityHeader(
            key=0,
            label=3,
            name=1,
            props=[(0, Column("personId", "ID", "Person")), (2, Column("age", "int", ""))],
            space="Person",
        )

    def test_columns_in_any_order(self):
        h = header(":LABEL,age,name,:ID")
        assert (h.key, h.label, h.name, [i for i, _ in h.props], h.space) == (3, 0, 2, [1], "")

    def test_chosen_name_column_leaves_name_as_a_prop(self):
        h = header(":ID,title:string,name,:LABEL", "title")
        assert (h.name, [c.name for _, c in h.props]) == (1, ["name"])

    def test_id_column_can_be_the_name_and_stays_a_prop(self):
        h = header("code:ID,pop:int,:LABEL", "code")
        assert (h.key, h.name, [c.name for _, c in h.props]) == (0, 0, ["code", "pop"])


class TestRelationHeader:
    def test_positions_and_both_spaces(self):
        assert header(":START_ID(Person),:END_ID(Org),:TYPE,since:int") == RelationHeader(
            src=0,
            dst=1,
            relation_type=2,
            src_space="Person",
            dst_space="Org",
            props=[(3, Column("since", "int", ""))],
        )


class TestBadHeaders:
    @pytest.mark.parametrize(
        "text, reason",
        [
            ("name,age", "needs an :ID"),
            (":ID,:START_ID,:LABEL,name", "both :ID and"),
            (":ID,name", "LABEL is missing"),
            (":START_ID,:TYPE", ":END_ID"),
            (":END_ID,name", ":START_ID, :TYPE"),
            (":ID,name,:LABEL,:TYPE", ":TYPE belongs"),
            (":START_ID,:END_ID,:TYPE,:LABEL", ":LABEL belongs"),
            (":ID,:ID,:LABEL,name", "more than once"),
            (":ID,,:LABEL,name", "Column 2"),
            (":ID,age,age:int,:LABEL,name", "Repeated"),
            (":ID,name,name:int,:LABEL", "Repeated"),
            ("age:ID,age:int,name,:LABEL", "Repeated"),
            (":ID,name,:LABEL,age:integer", "integer"),
            (":ID,name,:LABEL,age:int[][]", r"int\[\]\[\]"),
            (":ID,title,:LABEL", "'name'.*title"),
        ],
    )
    def test_reason(self, text, reason):
        with pytest.raises(ValueError, match=reason):
            header(text)

    def test_repeated_names_lists_only_the_repeated_one(self):
        with pytest.raises(ValueError) as err:
            header(":ID,age,age:int,:LABEL,name")
        assert "age" in str(err.value) and "'name'" not in str(err.value)


class TestConvertCell:
    @pytest.mark.parametrize(
        "text, cell_type, expected",
        [
            ("Al", None, "Al"),
            ("30", None, "30"),  # untyped columns stay text
            ("7", "ID", "7"),
            (" x ", "string", " x "),
            ("30", "int", 30),
            ("-9", "long", -9),
            ("3.5", "float", 3.5),
            ("2", "double", 2.0),
            ("TRUE", "boolean", True),
            (" false ", "boolean", False),
            ("1;2;3", "int[]", [1, 2, 3]),
            ("1.5;2", "float[]", [1.5, 2.0]),
            ("true;false", "boolean[]", [True, False]),
            ("a;b", "string[]", ["a", "b"]),
        ],
    )
    def test_values(self, text, cell_type, expected):
        value = convert_cell_to_prop(text, cell_type)
        assert value == expected and type(value) is type(expected)

    @pytest.mark.parametrize(
        "text, cell_type",
        [
            ("abc", "int"),
            ("3.5", "int"),
            ("x", "float"),
            ("nan", "float"),  # StrictJson can't store these
            ("-inf", "double"),
            ("yes", "boolean"),
            ("1", "boolean"),
            ("1;x", "int[]"),
            ("1", "integer"),
        ],
    )
    def test_bad_values(self, text, cell_type):
        with pytest.raises(ValueError):
            convert_cell_to_prop(text, cell_type)


class TestReadCsv:
    def test_entities(self, write):
        entities, relations = read_csv(write(PEOPLE + "1,Alice,30,Person\n2,Bob,41,Person\n"))
        assert relations == []
        assert entities == [
            Entity(key=("Person", "1"), name="Alice", label="Person", props={"personId": "1", "age": 30}),
            Entity(key=("Person", "2"), name="Bob", label="Person", props={"personId": "2", "age": 41}),
        ]

    def test_relations(self, write):
        entities, relations = read_csv(write(WORKS + "1,9,works_at,2019\n"))
        assert entities == []
        assert relations == [
            Relation(src_key=("Person", "1"), relation_type="works_at", dst_key=("Org", "9"), props={"since": 2019})
        ]

    def test_empty_cells_leave_the_prop_out(self, write):
        """A stored None would vote against real values from other files."""
        entities, _ = read_csv(write(PEOPLE + "1,Alice,,Person\n"))
        assert entities[0].props == {"personId": "1"}

    def test_name_column(self, write):
        entities, _ = read_csv(write(":ID,title,:LABEL\n1,Up,Film\n"), name_column="title")
        assert (entities[0].name, entities[0].props) == ("Up", {})

    def test_excel_byte_order_mark(self, write):
        """Excel starts its files with one; left in, the first column would be '\\ufeffname'."""
        entities, _ = read_csv(write(codecs.BOM_UTF8 + "name,:ID,:LABEL\nZoë,1,Person\n".encode()))
        assert entities[0].name == "Zoë"

    def test_blank_lines_and_windows_line_endings(self, write):
        entities, _ = read_csv(write((PEOPLE + "1,A,3,P\n\n2,B,4,P\n\n").replace("\n", "\r\n")))
        assert [e.name for e in entities] == ["A", "B"]

    def test_header_without_rows(self, write):
        assert read_csv(write(PEOPLE)) == ([], [])

    def test_quoted_commas_and_newlines(self, write):
        entities, _ = read_csv(write(PEOPLE + '1,"Acme, Inc\nLondon",3,Org\n'))
        assert entities[0].name == "Acme, Inc\nLondon"


class TestFileErrors:
    def error(self, path: str) -> IngestFileError:
        with pytest.raises(IngestFileError) as err:
            read_csv(path)
        assert err.value.path == path and path in str(err.value)
        return err.value

    @pytest.mark.parametrize(
        "data, line, reason",
        [
            ("", 1, "empty"),
            ("name,age\n1,2\n", 1, ":ID"),
            (PEOPLE + "1,A,3,P\n2,B,old,P\n", 3, "old"),
            (PEOPLE + "1,A\n", 2, "2"),
            (PEOPLE + "1,A,3,P,x\n", 2, "5"),
            (PEOPLE + ",A,3,P\n", 2, ":ID"),
            (PEOPLE + "  ,A,3,P\n", 2, ":ID"),
            (PEOPLE + "1,,3,P\n", 2, "name"),
            (PEOPLE + "1,A,3,\n", 2, "label"),
            (WORKS + ",1,r,1\n", 2, ":START_ID"),
            (WORKS + "1,,r,1\n", 2, ":END_ID"),
            (WORKS + "1,1,,1\n", 2, "type"),
        ],
    )
    def test_line_and_reason(self, write, data, line, reason):
        err = self.error(write(data))
        assert err.line == line
        assert reason in err.reason
        assert "\n" not in str(err)  # one line, also for pydantic's errors

    def test_line_counts_newlines_inside_quotes(self, write):
        err = self.error(write(PEOPLE + '1,"A\nB",3,P\n2,C,old,P\n'))
        assert err.line == 4

    @pytest.mark.parametrize("row", ['1,"A,3,P\n', '1,A,3,"P\n'], ids=["middle-cell", "last-cell"])
    def test_unclosed_quote(self, write, row):
        """In the last cell the count still matches, so without strict parsing the rest of the file
        would silently become that row's label."""
        err = self.error(write(PEOPLE + row + "2,B,3,P\n"))
        assert "unexpected end" in err.reason

    def test_not_utf8(self, write):
        path = write(PEOPLE.encode() + b"1,Zo\xeb,3,P\n")
        err = self.error(path)
        assert (err.path, err.line) == (path, None)  # decoded in blocks, so the line isn't known
        assert "UTF-8" in err.reason
        assert path in str(err) and "line" not in str(err).replace(path, "")

    def test_missing_file(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            read_csv(str(tmp_path / "nope.csv"))

    def test_type(self):
        assert issubclass(IngestFileError, IngestError) and issubclass(IngestFileError, ValueError)


def test_files_link_up_in_one_ingest(write):
    """Person 1 and org 1 share an id; the id spaces keep them apart across three files."""
    people, _ = read_csv(write(PEOPLE + "1,Alice,30,Person\n", "people.csv"))
    orgs, _ = read_csv(write(":ID(Org),name,:LABEL\n1,Acme,Org\n", "orgs.csv"))
    _, works = read_csv(write(WORKS + "1,1,works_at,2019\n", "works.csv"))

    db = SproutDB()
    result = db._ingest(people + orgs, works)

    assert (result.nodes_created, result.edges_created) == (2, 1)
    assert db.subgraph([db.find_node("Acme").id]).to_triples() == ["Alice (Person) -[works_at]-> Acme (Org)"]

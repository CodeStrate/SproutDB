"""SproutDB.ingest_csv: several CSV files loaded as one batch.

What a single file may contain is covered in test_csv_reader.py, and how keys become nodes in
test_ingest.py. These tests cover joining the files together and the all-or-nothing promise.
"""

import pytest

from sproutdb import (
    IngestError,
    IngestFileError,
    KeyConflictError,
    NoCSVFileError,
    SproutDB,
    UnknownKeyError,
)
from sproutdb.engine.engine import DECODER
from sproutdb.engine.mutations import BatchIngestion
from sproutdb.ingest import IngestResult
from sproutdb.persistence import read_wal
from tests.helpers import assert_index_consistent, stop
from tests.test_restore import index_state, storage_state

PEOPLE = "personId:ID(Person),name,age:int,:LABEL\n1,Alice,30,Person\n2,Bob,,Person\n"
ORGS = "orgId:ID(Org),name,:LABEL\n1,Acme,Org\n"  # same id as Alice, in another id space
WORKS = ":START_ID(Person),:END_ID(Org),:TYPE,since:int\n1,1,works_at,2020\n2,1,works_at,2021\n"


@pytest.fixture
def files(tmp_path):
    """Write name=text pairs as CSV files and return their paths in the same order."""
    folder = tmp_path / "csv"
    folder.mkdir()

    def _files(**texts: str):
        paths = []
        for name, text in texts.items():
            path = folder / f"{name}.csv"
            path.write_text(text, encoding="utf-8")
            paths.append(path)
        return paths

    return _files


@pytest.fixture
def db():
    return SproutDB()


def state(db: SproutDB):
    return storage_state(db._store), index_state(db._index)


def counts(result: IngestResult):
    return result.nodes_created, result.nodes_merged, result.edges_created, result.edges_merged


class TestLoading:
    def test_files_are_joined_by_key(self, db, files):
        result = db.ingest_csv(*files(people=PEOPLE, orgs=ORGS, works=WORKS))

        assert counts(result) == (3, 0, 2, 0)
        alice, bob, acme = (result.ids[key] for key in [("Person", "1"), ("Person", "2"), ("Org", "1")])
        assert db.get_node(alice).props == {"personId": "1", "age": 30}
        assert db.get_node(bob).props == {"personId": "2"}  # the empty age is left out
        assert db.get_node(acme).name == "Acme"
        assert db.get_edge(alice, "works_at", acme).props == {"since": 2020}
        assert db.get_edge(bob, "works_at", acme).props == {"since": 2021}
        assert_index_consistent(db._index)

    def test_file_order_does_not_matter(self, db, files):
        people, orgs, works = files(people=PEOPLE, orgs=ORGS, works=WORKS)
        result = db.ingest_csv(works, orgs, people)

        assert counts(result) == (3, 0, 2, 0)
        db.get_edge(result.ids["Person", "1"], "works_at", result.ids["Org", "1"])

    @pytest.mark.parametrize("convert", [str, lambda p: p], ids=["str", "Path"])
    def test_one_path_of_either_type(self, db, files, convert):
        (people,) = files(people=PEOPLE)
        assert counts(db.ingest_csv(convert(people))) == (2, 0, 0, 0)

    def test_name_column(self, db, files):
        (films,) = files(films="id:ID,title,:LABEL\n1,Heat,Film\n")
        result = db.ingest_csv(films, name_column="title")
        assert db.get_node(result.ids["", "1"]).name == "Heat"

    def test_name_column_applies_to_every_entity_file(self, db, files):
        films, orgs = files(films="id:ID,title,:LABEL\n1,Heat,Film\n", orgs=ORGS)
        with pytest.raises(IngestFileError, match="title") as e:
            db.ingest_csv(films, orgs, name_column="title")
        assert e.value.path == str(orgs)
        assert len(db.list_nodes()) == 0

    def test_same_name_and_label_across_files_is_one_node(self, db, files):
        paths = files(a="id:ID(A),name,:LABEL\n1,Alice,Person\n", b="id:ID(B),name,:LABEL\n9,ALICE,Person\n")
        result = db.ingest_csv(*paths)
        assert len(db.list_nodes()) == 1
        assert result.ids["A", "1"] == result.ids["B", "9"]

    def test_loading_again_merges(self, db, files):
        paths = files(people=PEOPLE, orgs=ORGS, works=WORKS)
        first = db.ingest_csv(*paths)
        before = (len(db.list_nodes()), len(db.list_edges()))
        second = db.ingest_csv(*paths)

        assert counts(second) == (0, 3, 0, 2)
        assert second.ids == first.ids
        assert (len(db.list_nodes()), len(db.list_edges())) == before

    def test_header_only_files_load_nothing(self, db, files):
        result = db.ingest_csv(*files(people=PEOPLE.splitlines()[0] + "\n"))
        assert counts(result) == (0, 0, 0, 0)
        assert result.ids == {}


class TestAllOrNothing:
    """A failure in any file leaves the graph as it was, including what was there before."""

    @pytest.fixture
    def db(self):
        db = SproutDB()
        db.add_node("Alice", "Person", {"kept": True})  # a partial load would merge into this
        return db

    def test_bad_row_in_a_later_file(self, db, files):
        before = state(db)
        people, orgs = files(people=PEOPLE, orgs=ORGS + "2,,Org\n")
        with pytest.raises(IngestFileError) as e:
            db.ingest_csv(people, orgs)
        assert (e.value.path, e.value.line) == (str(orgs), 3)
        assert state(db) == before

    def test_missing_later_file(self, db, files, tmp_path):
        before = state(db)
        with pytest.raises(FileNotFoundError):
            db.ingest_csv(*files(people=PEOPLE), tmp_path / "missing.csv")
        assert state(db) == before

    def test_relation_to_a_key_in_no_file(self, db, files):
        before = state(db)
        with pytest.raises(UnknownKeyError):
            db.ingest_csv(*files(people=PEOPLE, works=WORKS))  # the orgs file was forgotten
        assert state(db) == before

    def test_files_that_disagree_about_a_key(self, db, files):
        before = state(db)
        with pytest.raises(KeyConflictError):
            db.ingest_csv(*files(people=PEOPLE, more="id:ID(Person),name,:LABEL\n1,Carol,Person\n"))
        assert state(db) == before

    def test_relations_need_their_entities_in_the_same_call(self, db, files):
        people, orgs, works = files(people=PEOPLE, orgs=ORGS, works=WORKS)
        db.ingest_csv(people, orgs)
        with pytest.raises(UnknownKeyError):
            db.ingest_csv(works)
        assert len(db.list_edges()) == 0


def test_no_paths(db):
    with pytest.raises(NoCSVFileError) as e:
        db.ingest_csv()
    assert isinstance(e.value, IngestError)
    assert isinstance(e.value, ValueError)


class TestOnDisk:
    def test_one_log_record_that_replays(self, tmp_path, files):
        path = str(tmp_path / "db")
        db = SproutDB(path)
        result = db.ingest_csv(*files(people=PEOPLE, orgs=ORGS, works=WORKS))
        before = state(db)
        stop(db)  # no checkpoint, so reopening has only the log

        records = list(read_wal(path, DECODER))
        assert len(records) == 1
        assert isinstance(records[0][1], BatchIngestion)

        with SproutDB(path) as again:
            assert state(again) == before
            assert again.get_node(result.ids["Person", "1"]).name == "Alice"

    def test_failed_load_logs_nothing(self, tmp_path, files):
        path = str(tmp_path / "db")
        db = SproutDB(path)
        with pytest.raises(UnknownKeyError):
            db.ingest_csv(*files(people=PEOPLE, works=WORKS))
        stop(db)
        assert list(read_wal(path, DECODER)) == []

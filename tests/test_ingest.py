"""Ingestion below the file readers: the input models, SproutDB._ingest and the BatchIngestion record.

Readers turn a file into entities and relations that refer to each other by key. _ingest resolves the
keys to nodes and writes everything as one batch: one log record, all or nothing.
"""

from uuid import uuid4

import pytest
from pydantic import ValidationError

from sproutdb import (
    AmbiguousNodeNameError,
    ChunkIdsConflictError,
    IngestError,
    KeyConflictError,
    LabelMismatchError,
    NodeNotFoundError,
    SproutDB,
    SproutDBError,
    UnknownKeyError,
)
from sproutdb.engine.engine import DECODER
from sproutdb.engine.mutations import AddEdge, BatchIngestion, MergeNode
from sproutdb.graph import Edge, Node
from sproutdb.ingest import Entity, IngestResult, Relation
from sproutdb.persistence import read_wal
from tests.helpers import assert_index_consistent, stop
from tests.test_restore import index_state, storage_state

ALICE = ("Person", "1")
ACME = ("Org", "1")  # same id as Alice, in another id space


def person(key=ALICE, name="Alice", **fields) -> Entity:
    return Entity(key=key, name=name, label="Person", **fields)


def org(key=ACME, name="Acme", **fields) -> Entity:
    return Entity(key=key, name=name, label="Org", **fields)


def relation(src=ALICE, dst=ACME, relation_type="works_at", **fields) -> Relation:
    return Relation(src_key=src, relation_type=relation_type, dst_key=dst, **fields)


def state(db: SproutDB):
    return storage_state(db._store), index_state(db._index)


def counts(result: IngestResult) -> tuple[int, int, int, int]:
    return result.nodes_created, result.nodes_merged, result.edges_created, result.edges_merged


@pytest.fixture
def db():
    return SproutDB()


@pytest.fixture
def db_path(tmp_path):
    return str(tmp_path / "kg")


class TestModels:
    @pytest.mark.parametrize("name", ["", "   ", "...", '""'])
    def test_blank_names_are_rejected(self, name):
        with pytest.raises(ValidationError):
            person(name=name)

    @pytest.mark.parametrize("blank", ["", "  ", "\t"])
    def test_blank_labels_and_relation_types_are_rejected(self, blank):
        with pytest.raises(ValidationError):
            Entity(key=ALICE, name="Alice", label=blank)
        with pytest.raises(ValidationError):
            relation(relation_type=blank)

    @pytest.mark.parametrize("bad", [True, 1.0, None])
    def test_chunk_ids_are_strict(self, bad):
        """Without strict types True and 1.0 would quietly become chunk 1."""
        with pytest.raises(ValidationError):
            person(chunk_ids=[bad])
        with pytest.raises(ValidationError):
            relation(chunk_ids=[bad])

    def test_chunk_ids_keep_str_and_int_apart(self):
        assert person(chunk_ids=[1, "1"]).chunk_ids == [1, "1"]

    def test_props_must_be_json(self):
        with pytest.raises(ValidationError):
            person(props={"tags": {1, 2}})


class TestResolution:
    def test_creates_nodes_and_edges_and_returns_their_ids(self, db):
        result = db._ingest([person(props={"age": 30}), org()], [relation(props={"since": 2019})])

        assert counts(result) == (2, 0, 1, 0)
        alice, acme = db.find_node("Alice"), db.find_node("Acme")
        assert result.ids == {ALICE: alice.id, ACME: acme.id}
        assert alice.props == {"age": 30}
        assert db.get_edge(alice.id, "works_at", acme.id).props == {"since": 2019}
        assert_index_consistent(db._index)

    def test_same_id_in_two_id_spaces_is_two_nodes(self, db):
        result = db._ingest([person(), org()], [])
        assert result.ids[ALICE] != result.ids[ACME]

    def test_merges_into_a_stored_node(self, db):
        stored = db.merge_node("Acme", "Org", {"founded": 2015})
        result = db._ingest([org(name=" ACME. ", props={"founded": 2016})], [])

        assert counts(result) == (0, 1, 0, 0)
        assert result.ids == {ACME: stored.id}
        assert db.get_node(stored.id).name == "Acme"
        assert db._store._node_counts[stored.id][("founded",)] == {"2015": 1, "2016": 1}

    def test_stored_node_with_another_label_is_not_reused(self, db):
        fruit = db.add_node("Acme", "Fruit")
        assert db._ingest([org()], []).ids[ACME] != fruit.id

    def test_two_keys_with_one_name_share_a_node(self, db):
        result = db._ingest([person(), person(key=("Person", "7"), name="ALICE ")], [])
        assert counts(result) == (1, 1, 0, 0)
        assert result.ids[ALICE] == result.ids[("Person", "7")]

    def test_repeated_entity_votes_like_separate_merges(self, db):
        db._ingest([person(props={"age": a}) for a in (30, 31, 31)], [])
        assert db.find_node("Alice").props["age"] == 31

    def test_repeated_relation_merges_into_one_edge(self, db):
        result = db._ingest(
            [person(), org()], [relation(props={"since": 2019}), relation(props={"role": "eng"}), relation()]
        )
        assert counts(result) == (2, 0, 1, 2)
        assert [e.props for e in db.list_edges()] == [{"since": 2019, "role": "eng"}]

    def test_edge_ids_match_add_edge(self, db):
        """The same triple must be the same edge however it arrives."""
        ids = db._ingest([person(), org()], [relation()]).ids
        edge = db.list_edges()[0]
        assert db.add_edge(ids[ALICE], ids[ACME], "works_at").id == edge.id

    def test_empty_input_writes_nothing(self, db_path):
        db = SproutDB(path=db_path)
        assert db._ingest([], []) == IngestResult(ids={})
        assert db._seq == 0
        db.close()

    def test_input_models_are_not_changed(self, db):
        entity = person(props={"chunk_ids": [1]}, chunk_ids=[2])
        before = entity.model_dump()
        db._ingest([entity], [])
        assert entity.model_dump() == before


class TestChunkIds:
    @pytest.mark.parametrize(
        "props, field, expected",
        [
            ({}, [1, "c2"], [1, "c2"]),
            ({"chunk_ids": [1]}, [], [1]),
            ({"chunk_ids": [1, 2]}, [2, 3], [1, 2, 3]),
        ],
        ids=["field-only", "prop-only", "both"],
    )
    def test_props_and_field_are_combined(self, db, props, field, expected):
        db._ingest([person(props=props, chunk_ids=field), org()], [relation(props=props, chunk_ids=field)])
        assert db.find_node("Alice").props["chunk_ids"] == expected
        assert db.list_edges()[0].props["chunk_ids"] == expected

    def test_other_props_are_kept(self, db):
        db._ingest([person(props={"age": 30, "chunk_ids": [1]}, chunk_ids=[2])], [])
        assert db.find_node("Alice").props == {"age": 30, "chunk_ids": [1, 2]}

    def test_accumulate_across_ingests(self, db):
        db._ingest([person(chunk_ids=[1])], [])
        db._ingest([person(chunk_ids=[2])], [])
        assert db.find_node("Alice").props["chunk_ids"] == [1, 2]


class TestBadInput:
    """Every bad input raises before anything is logged or stored."""

    def assert_rejected(self, db_path, error, entities, relations=()):
        db = SproutDB(path=db_path)
        db.merge_node("Stored", "Person", {"age": 1})
        before, seq = state(db), db._seq
        with pytest.raises(error) as err:
            db._ingest([person(name="Stored", key=("Person", "s"), props={"age": 2}), *entities], list(relations))
        assert state(db) == before and db._seq == seq
        db.close()
        return err.value

    @pytest.mark.parametrize("end, word", [("src", "source"), ("dst", "destination")])
    def test_unknown_relation_key(self, db_path, end, word):
        ghost = ("Org", "9")
        bad = relation(**{end: ghost})
        err = self.assert_rejected(db_path, UnknownKeyError, [person(), org()], [bad])
        assert (err.key, err.relation_type, err.end) == (ghost, "works_at", end)
        assert word in str(err) and repr(ghost) in str(err)

    def test_one_key_with_two_names(self, db_path):
        err = self.assert_rejected(db_path, KeyConflictError, [person(), person(name="Bob")])
        assert (err.key, err.field, err.first, err.second) == (ALICE, "name", "Alice", "Bob")

    def test_one_key_with_two_labels(self, db_path):
        err = self.assert_rejected(
            db_path, KeyConflictError, [person(), Entity(key=ALICE, name="Alice", label="Robot")]
        )
        assert (err.field, err.first, err.second) == ("label", "Person", "Robot")

    def test_spelling_variants_of_one_name_are_not_a_conflict(self, db):
        assert counts(db._ingest([person(), person(name=" alice ")], [])) == (1, 1, 0, 0)

    def test_chunk_ids_prop_that_is_not_a_list(self, db_path):
        err = self.assert_rejected(db_path, ChunkIdsConflictError, [person(props={"chunk_ids": 7}, chunk_ids=[1])])
        assert (err.owner, err.value) == (ALICE, 7)

    def test_chunk_ids_prop_that_is_not_a_list_on_a_relation(self, db_path):
        bad = relation(props={"chunk_ids": "c1"}, chunk_ids=[1])
        err = self.assert_rejected(db_path, ChunkIdsConflictError, [person(), org()], [bad])
        assert (err.owner, err.value) == ((ALICE, "works_at", ACME), "c1")

    def test_ambiguous_stored_name(self, db):
        db.add_node("Alice", "Person")
        db.add_node("Alice", "Person")
        before = state(db)
        with pytest.raises(AmbiguousNodeNameError):
            db._ingest([org(), person()], [])
        assert state(db) == before

    @pytest.mark.parametrize(
        "error, builtin",
        [(UnknownKeyError, KeyError), (KeyConflictError, ValueError), (ChunkIdsConflictError, ValueError)],
    )
    def test_error_types(self, error, builtin):
        assert issubclass(error, IngestError) and issubclass(error, builtin)
        assert issubclass(IngestError, SproutDBError)


class TestBatchRecord:
    def test_one_ingest_is_one_log_record(self, db_path):
        db = SproutDB(path=db_path)
        db._ingest([person(), org()], [relation()])
        assert [(seq, op.op) for seq, op in read_wal(db_path, DECODER)] == [(1, "batch_ingest")]
        db.close()

    def test_replayed_after_a_crash(self, db_path):
        db = SproutDB(path=db_path)
        db.merge_node("Acme", "Org", {"founded": 2015})
        db._ingest([person(chunk_ids=[1]), org(props={"founded": 2016})], [relation(chunk_ids=[1])])
        before = state(db)
        stop(db)

        reopened = SproutDB(path=db_path)

        assert state(reopened) == before
        assert_index_consistent(reopened._index)
        reopened.close()

    def test_a_torn_batch_is_dropped_whole(self, db_path):
        db = SproutDB(path=db_path)
        db.add_node("Before", "Person")
        size = db._wal.offset()
        db._ingest([person(), org()], [relation()])
        stop(db)
        with open(f"{db_path}/wal.jsonl", "r+b") as f:
            f.truncate(size + 150)  # the crash cut the batch's line short

        reopened = SproutDB(path=db_path)

        assert [n.name for n in reopened.list_nodes()] == ["Before"]
        reopened.close()

    def test_undone_by_a_failed_with_block(self, db_path):
        with pytest.raises(RuntimeError):
            with SproutDB(path=db_path) as db:
                db._ingest([person(), org()], [relation()])
                raise RuntimeError
        reopened = SproutDB(path=db_path)
        assert reopened.list_nodes() == []
        reopened.close()


class TestBatchCheck:
    """BatchIngestion validates against storage plus what the batch itself creates, changing nothing."""

    def merge(self, node: Node) -> MergeNode:
        return MergeNode(node=node)

    def edge(self, src: Node, dst: Node) -> AddEdge:
        return AddEdge(edge=Edge(src_id=src.id, dst_id=dst.id, relation_type="r"))

    def test_counts_and_changes_nothing(self, db):
        stored = db.add_node("Stored", "P")
        a, b = Node(name="A", label="P"), Node(name="B", label="P")
        batch = BatchIngestion(
            ops=[
                self.merge(a),
                self.merge(b),
                self.merge(a),
                self.merge(stored),
                self.edge(a, b),
                self.edge(a, b),
                self.edge(a, stored),
            ]
        )
        before = state(db)
        expected = {"nodes": {"created": 2, "merged": 2}, "edges": {"created": 2, "merged": 1}}

        assert batch.check(db._store, db._index) == expected
        assert state(db) == before
        assert db._run(batch) == expected
        assert len(db.list_nodes()) == 3 and len(db.list_edges()) == 2

    def test_edge_already_stored_counts_as_merged(self, db):
        a, b = db.add_node("A", "P"), db.add_node("B", "P")
        db.add_edge(a.id, b.id, "r")
        assert BatchIngestion(ops=[self.edge(a, b)]).check(db._store, db._index)["edges"] == {"created": 0, "merged": 1}

    @pytest.mark.parametrize("missing", ["src", "dst"])
    def test_endpoint_neither_stored_nor_in_the_batch(self, db, missing):
        a, ghost = Node(name="A", label="P"), Node(name="Ghost", label="P")
        edge = self.edge(ghost, a) if missing == "src" else self.edge(a, ghost)
        with pytest.raises(NodeNotFoundError) as err:
            db._run(BatchIngestion(ops=[self.merge(a), edge]))
        assert err.value.node_id == ghost.id
        assert db.list_nodes() == []

    def test_label_mismatch_with_a_stored_node(self, db):
        stored = db.add_node("A", "P")
        with pytest.raises(LabelMismatchError):
            db._run(BatchIngestion(ops=[self.merge(Node(id=stored.id, name="A", label="Q"))]))

    def test_label_mismatch_inside_the_batch(self, db):
        node_id = uuid4()
        ops = [self.merge(Node(id=node_id, name="A", label=label)) for label in ("P", "Q")]
        with pytest.raises(LabelMismatchError) as err:
            db._run(BatchIngestion(ops=ops))
        assert (err.value.expected_label, err.value.found_label) == ("Q", "P")
        assert db.list_nodes() == []

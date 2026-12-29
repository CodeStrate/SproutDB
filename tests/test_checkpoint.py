import json
import os

import pytest

from sproutdb import SnapshotError, SproutDB
from sproutdb.exceptions import DuplicateNodeError, NodeNotFoundError
from sproutdb.graph import GraphStorage
from tests.helpers import assert_index_consistent, stop
from tests.test_restore import index_state, storage_state


@pytest.fixture
def db_path(tmp_path):
    return str(tmp_path / "kg")


def populate(db: SproutDB):
    openai = db.add_node("OpenAI", "Org", {"type": "Org", "address": {"city": "SF"}, "chunk_ids": [1]})
    sam = db.add_node("Sam", "Person", {"age": 38})
    db.merge_node("sam", "Person", {"age": 39})  # 1-1 tie
    db.set_node_prop(openai.id, ("address", "city"), "San Francisco")  # pinned
    db.add_edge(sam.id, openai.id, "ceo_of", {"since": 2019, "chunk_ids": [1]})
    db.add_edge(sam.id, openai.id, "founded")
    db.add_edge(openai.id, openai.id, "self")
    db.set_edge_prop(sam.id, "ceo_of", openai.id, "since", 2023)  # pinned edge prop
    return openai, sam


def snapshot_path(path: str) -> str:
    return os.path.join(path, "snapshot.json")


class TestOpen:
    def test_new_directory_opens_empty(self, db_path):
        db = SproutDB(path=db_path)
        assert db._store._nodes == {}

    def test_opening_does_not_write_a_snapshot(self, db_path):
        SproutDB(path=db_path)
        assert not os.path.exists(snapshot_path(db_path))

    def test_unsaved_changes_survive_through_the_log(self, db_path):
        """Writes since the last checkpoint are replayed from wal.jsonl (see test_recovery.py)."""
        db = SproutDB(path=db_path)
        node = db.add_node("A", "P")
        stop(db)  # stop without a checkpoint
        assert SproutDB(path=db_path).has_node(node.id)


class TestCheckpointRoundTrip:
    def test_reopened_storage_and_indexes_are_identical(self, db_path):
        db = SproutDB(path=db_path)
        populate(db)
        db.checkpoint()
        stop(db)
        reopened = SproutDB(path=db_path)
        assert storage_state(reopened._store) == storage_state(db._store)
        assert index_state(reopened._index) == index_state(db._index)
        assert_index_consistent(reopened._index)

    def test_readding_a_known_edge_merges_into_the_stored_one(self, db_path):
        """Proves namespace and restore agree: the same triple must map to the same
        edge id after reopening, or a duplicate would be created."""
        db = SproutDB(path=db_path)
        openai, sam = populate(db)
        original_id = db.get_edge(sam.id, "ceo_of", openai.id).id
        db.checkpoint()
        stop(db)

        reopened = SproutDB(path=db_path)
        edge = reopened.add_edge(sam.id, openai.id, "ceo_of", {"chunk_ids": [9]})
        assert edge.id == original_id
        assert edge.props["chunk_ids"] == [1, 9]
        assert len(reopened._store._succ[sam.id][openai.id]) == 2  # ceo_of + founded, no duplicate

    def test_votes_continue_after_reopen(self, db_path):
        db = SproutDB(path=db_path)
        _, sam = populate(db)
        db.checkpoint()
        stop(db)
        reopened = SproutDB(path=db_path)
        assert reopened.update_node_props(sam.id, {"age": 39}).props["age"] == 39  # 2-1 with restored votes

    def test_pins_survive_reopen(self, db_path):
        db = SproutDB(path=db_path)
        openai, sam = populate(db)
        db.checkpoint()
        stop(db)
        reopened = SproutDB(path=db_path)
        for _ in range(3):
            reopened.update_node_props(openai.id, {"address": {"city": "NYC"}})
            reopened.update_edge_props(sam.id, "ceo_of", openai.id, {"since": 1999})
        assert reopened.get_node(openai.id).props["address"]["city"] == "San Francisco"
        assert reopened.get_edge(sam.id, "ceo_of", openai.id).props["since"] == 2023

    def test_retrieval_is_identical_after_reopen(self, db_path):
        db = SproutDB(path=db_path)
        openai, _ = populate(db)
        db.checkpoint()
        stop(db)
        reopened = SproutDB(path=db_path)
        assert reopened.find_node("  openai ").id == openai.id
        assert sorted(reopened.subgraph([openai.id]).to_triples()) == sorted(db.subgraph([openai.id]).to_triples())

    def test_second_checkpoint_replaces_the_first(self, db_path):
        db = SproutDB(path=db_path)
        db.add_node("A", "P")
        db.checkpoint()
        db.add_node("B", "P")
        db.checkpoint()
        stop(db)
        assert {n.name for n in SproutDB(path=db_path)._store._nodes.values()} == {"A", "B"}

    def test_seq_is_kept(self, db_path):
        db = SproutDB(path=db_path)
        db._seq = 41
        db.checkpoint()
        stop(db)
        assert SproutDB(path=db_path)._seq == 41

    def test_export_feeds_restore(self, db_path):
        db = SproutDB(path=db_path)
        populate(db)
        fresh = GraphStorage()
        fresh._restore(*db._store._export())
        assert storage_state(fresh) == storage_state(db._store)


class TestInMemory:
    def test_checkpoint_raises(self):
        with pytest.raises(ValueError):
            SproutDB().checkpoint()

    def test_close_and_with_write_nothing(self, tmp_path):
        before = set(os.listdir(tmp_path))  # conftest makes tmp_path the cwd
        with SproutDB() as db:
            db.add_node("A", "P")
        db.close()
        assert set(os.listdir(tmp_path)) == before


class TestContextManager:
    def test_returns_the_database(self, db_path):
        with SproutDB(path=db_path) as db:
            assert isinstance(db, SproutDB)

    def test_clean_exit_saves(self, db_path):
        with SproutDB(path=db_path) as db:
            db.add_node("A", "P")
        assert [n.name for n in SproutDB(path=db_path)._store._nodes.values()] == ["A"]

    def test_exception_does_not_save_and_propagates(self, db_path):
        with SproutDB(path=db_path) as db:
            db.add_node("Saved", "P")
        with pytest.raises(RuntimeError, match="ingest crashed"):
            with SproutDB(path=db_path) as db:
                db.add_node("Half-ingested", "P")
                raise RuntimeError("ingest crashed")
        assert [n.name for n in SproutDB(path=db_path)._store._nodes.values()] == ["Saved"]

    def test_close_saves(self, db_path):
        db = SproutDB(path=db_path)
        db.add_node("A", "P")
        db.close()
        assert len(SproutDB(path=db_path)._store._nodes) == 1


class TestBadDirectories:
    def saved(self, db_path) -> dict:
        db = SproutDB(path=db_path)
        populate(db)
        db.checkpoint()
        with open(snapshot_path(db_path)) as f:
            return json.load(f)

    def write(self, db_path, data):
        with open(snapshot_path(db_path), "w") as f:
            f.write(data if isinstance(data, str) else json.dumps(data))

    def test_snapshot_from_another_database_is_rejected(self, tmp_path):
        a, b = str(tmp_path / "a"), str(tmp_path / "b")
        db = SproutDB(path=a)
        populate(db)
        db.checkpoint()
        SproutDB(path=b)  # b gets its own namespace.uuid
        os.replace(snapshot_path(a), snapshot_path(b))
        with pytest.raises(SnapshotError, match="namespace"):
            SproutDB(path=b)

    def test_corrupt_snapshot_raises_on_open(self, db_path):
        self.saved(db_path)
        self.write(db_path, '{"format": "sproutdb-snapsh')
        with pytest.raises(SnapshotError):
            SproutDB(path=db_path)

    def test_duplicate_node_in_snapshot(self, db_path):
        data = self.saved(db_path)
        data["nodes"].append(data["nodes"][0])
        self.write(db_path, data)
        with pytest.raises(SnapshotError) as exc:
            SproutDB(path=db_path)
        assert isinstance(exc.value.__cause__, DuplicateNodeError)

    def test_edge_pointing_at_a_missing_node(self, db_path):
        data = self.saved(db_path)
        data["nodes"] = [r for r in data["nodes"] if r["node"]["name"] != "Sam"]
        self.write(db_path, data)
        with pytest.raises(SnapshotError) as exc:
            SproutDB(path=db_path)
        assert isinstance(exc.value.__cause__, NodeNotFoundError)


class TestExportEdges:
    def test_every_edge_with_its_counts_and_pins_survives_reopen(self, db_path):
        """Regression: _export unpacked _iter_edges() as (edge, key) instead of (key, edge)."""
        with SproutDB(path=db_path) as db:
            a, b = db.add_node("A", "P"), db.add_node("B", "P")
            db.add_edge(a.id, b.id, "r", {"w": 1})
            db.add_edge(a.id, b.id, "s")
            db.add_edge(a.id, a.id, "self")
            db.update_edge_props(a.id, "r", b.id, {"w": 2})  # 1-1 tie, counts recorded
            db.set_edge_prop(a.id, "s", b.id, "pinned", True)
            expected = storage_state(db._store)

        reopened = SproutDB(path=db_path)
        assert storage_state(reopened._store) == expected
        assert len(reopened.list_edges()) == 3

"""Crash recovery through the write-ahead log, and rollback of failed `with` blocks.

A "crash" here stops the database without a checkpoint: the log file is closed (every record was
already flushed to the OS by append), the snapshot is not written, and the object is abandoned.
Reopening the folder must then give exactly the state the database had before it stopped.
"""

import os
import shutil
from uuid import uuid4

import pytest

from sproutdb import NodeNotFoundError, SproutDB, WALError
from sproutdb.engine.engine import DECODER
from sproutdb.engine.mutations import NodeReference, RemoveNode
from sproutdb.persistence import LOG_FILE, WAL, read_wal
from tests.helpers import assert_index_consistent, stop
from tests.test_checkpoint import populate
from tests.test_restore import index_state, storage_state


@pytest.fixture
def db_path(tmp_path):
    return str(tmp_path / "kg")


def crash(db: SproutDB) -> None:
    """Stop without a checkpoint, as if the process died after its last write: the log file is
    closed and the OS has released the folder lock."""
    stop(db)


def state(db: SproutDB):
    return storage_state(db._store), index_state(db._index)


def log_path(path: str) -> str:
    return os.path.join(path, LOG_FILE)


def log_bytes(path: str) -> bytes:
    with open(log_path(path), "rb") as f:
        return f.read()


def seqs(path: str) -> list[int]:
    return [seq for seq, _ in read_wal(path, DECODER)]


def names(db: SproutDB) -> set[str]:
    return {n.name for n in db.list_nodes()}


class TestReplay:
    def test_reopen_after_a_crash_gives_the_same_state(self, db_path):
        db = SproutDB(path=db_path)
        populate(db)  # merges, votes, pins, edges and a self-loop
        before = state(db)
        crash(db)

        reopened = SproutDB(path=db_path)

        assert state(reopened) == before
        assert reopened._seq == db._seq
        assert_index_consistent(reopened._index)

    def test_two_crashes_in_a_row(self, db_path):
        """Regression: before replay was wired up, the next write after a reopen reused seq 1 and
        the log could no longer be read."""
        db = SproutDB(path=db_path)
        db.add_node("A", "P")
        crash(db)
        db = SproutDB(path=db_path)
        db.add_node("B", "P")
        crash(db)

        reopened = SproutDB(path=db_path)

        assert names(reopened) == {"A", "B"}
        assert seqs(db_path) == [1, 2]

    def test_snapshot_plus_log(self, db_path):
        db = SproutDB(path=db_path)
        db.add_node("A", "P")
        db.checkpoint()
        db.add_node("B", "P")
        before = state(db)
        crash(db)

        reopened = SproutDB(path=db_path)

        assert state(reopened) == before
        assert seqs(db_path) == [2]  # the checkpoint emptied the log; only B was logged after it

    def test_records_already_in_the_snapshot_are_skipped(self, db_path):
        """If a checkpoint's truncate never reached disk, the log still holds records the snapshot
        already contains. Replay must skip them, not apply them twice or call them a gap."""
        db = SproutDB(path=db_path)
        node = db.merge_node("Acme", "Org", {"founded": 2015})
        db.merge_node("Acme", "Org", {"founded": 2016})
        stale = log_bytes(db_path)  # records 1 and 2, also in the snapshot below
        db.checkpoint()
        db.merge_node("Acme", "Org", {"founded": 2016})  # record 3, only in the log
        before = state(db)
        crash(db)
        fresh = log_bytes(db_path)
        with open(log_path(db_path), "wb") as f:
            f.write(stale + fresh)  # as if the truncate had been lost
        assert seqs(db_path) == [1, 2, 3]

        reopened = SproutDB(path=db_path)

        assert state(reopened) == before
        assert reopened._store._node_counts[node.id][("founded",)] == {"2015": 1, "2016": 2}

    def test_writes_continue_the_sequence_after_reopen(self, db_path):
        db = SproutDB(path=db_path)
        db.add_node("A", "P")
        db.add_node("B", "P")
        crash(db)

        db = SproutDB(path=db_path)
        db.add_node("C", "P")
        crash(db)

        assert seqs(db_path) == [1, 2, 3]

    def test_replay_does_not_log_again(self, db_path):
        db = SproutDB(path=db_path)
        populate(db)
        crash(db)
        size = len(log_bytes(db_path))

        SproutDB(path=db_path)

        assert len(log_bytes(db_path)) == size

    def test_torn_tail_after_a_crash(self, db_path):
        db = SproutDB(path=db_path)
        db.add_node("A", "P")
        crash(db)
        with open(log_path(db_path), "ab") as f:
            f.write(b'{"seq":2,"op":{"op":"add_no')  # died mid-write

        db = SproutDB(path=db_path)
        db.add_node("B", "P")
        crash(db)

        assert names(SproutDB(path=db_path)) == {"A", "B"}
        assert seqs(db_path) == [1, 2]


class TestReplayErrors:
    def test_gap_between_the_snapshot_and_the_log_raises(self, db_path):
        db = SproutDB(path=db_path)
        db.add_node("A", "P")
        db.add_node("B", "P")
        crash(db)
        lines = log_bytes(db_path).splitlines(keepends=True)
        with open(log_path(db_path), "wb") as f:
            f.write(lines[1])  # record 1 is lost; the log starts at 2 with no snapshot

        with pytest.raises(WALError) as err:
            SproutDB(path=db_path)

        assert err.value.seq == 2
        assert "expected sequence as 1" in err.value.reason

    def test_log_that_does_not_match_the_snapshot_raises(self, db_path):
        """A record whose check fails during replay means the log and snapshot disagree. That is
        corruption, reported as WALError with the original error attached."""
        os.makedirs(db_path)
        SproutDB(path=db_path).close()  # creates namespace.uuid and an empty snapshot
        wal = WAL(db_path)
        wal.append(1, RemoveNode(target=NodeReference(node_id=uuid4())))
        wal.close()

        with pytest.raises(WALError) as err:
            SproutDB(path=db_path)

        assert err.value.seq == 1
        assert isinstance(err.value.__cause__, NodeNotFoundError)

    def test_corrupt_log_raises_with_the_line(self, db_path):
        db = SproutDB(path=db_path)
        db.add_node("A", "P")
        db.add_node("B", "P")
        crash(db)
        lines = log_bytes(db_path).splitlines(keepends=True)
        with open(log_path(db_path), "wb") as f:
            f.write(lines[0] + b"{broken\n" + lines[1])

        with pytest.raises(WALError) as err:
            SproutDB(path=db_path)

        assert err.value.line == 2


class TestCheckpointEmptiesTheLog:
    def test_checkpoint(self, db_path):
        """Regression: the truncate once ran only inside a with block, so the log never shrank."""
        db = SproutDB(path=db_path)
        db.add_node("A", "P")
        db.checkpoint()
        assert log_bytes(db_path) == b""

    def test_close(self, db_path):
        db = SproutDB(path=db_path)
        node = db.add_node("A", "P")
        db.close()

        assert log_bytes(db_path) == b""
        assert SproutDB(path=db_path).has_node(node.id)

    def test_clean_with_block(self, db_path):
        with SproutDB(path=db_path) as db:
            db.add_node("A", "P")
        assert log_bytes(db_path) == b""


class TestRollback:
    def test_failed_block_is_undone_in_memory_and_on_disk(self, db_path):
        with SproutDB(path=db_path) as db:
            db.add_node("Saved", "P")

        db = SproutDB(path=db_path)
        with pytest.raises(RuntimeError, match="ingest crashed"):
            with db:
                db.add_node("Half-ingested", "P")
                raise RuntimeError("ingest crashed")

        assert names(db) == {"Saved"}  # reads after the block see the rollback
        assert names(SproutDB(path=db_path)) == {"Saved"}

    def test_the_original_exception_reaches_the_caller(self, db_path):
        class IngestError(Exception):
            pass

        with pytest.raises(IngestError) as err:
            with SproutDB(path=db_path) as db:
                db.add_node("A", "P")
                raise IngestError("chunk 7")
        assert str(err.value) == "chunk 7"
        assert err.value.__context__ is None  # nothing in __exit__ raised on top of it

    def test_rerunning_a_failed_ingest_does_not_count_votes_twice(self, db_path):
        with SproutDB(path=db_path) as db:
            node = db.merge_node("Acme", "Org", {"founded": 2015})

        def ingest(fail: bool):
            with SproutDB(path=db_path) as db:
                db.merge_node("Acme", "Org", {"founded": 2016})
                db.merge_node("Acme", "Org", {"founded": 2016})
                if fail:
                    raise RuntimeError("extractor timed out")

        with pytest.raises(RuntimeError):
            ingest(fail=True)
        ingest(fail=False)

        db = SproutDB(path=db_path)
        assert db._store._node_counts[node.id][("founded",)] == {"2015": 1, "2016": 2}
        assert db.get_node(node.id).props["founded"] == 2016

    def test_writes_before_the_block_are_kept(self, db_path):
        """Only the block is undone, not unsaved writes made before it."""
        db = SproutDB(path=db_path)
        db.add_node("Before", "P")  # logged, not checkpointed
        with pytest.raises(RuntimeError):
            with db:
                db.add_node("Inside", "P")
                raise RuntimeError

        assert names(db) == {"Before"}
        assert names(SproutDB(path=db_path)) == {"Before"}

    def test_checkpoint_inside_a_failed_block_is_a_commit_point(self, db_path):
        """Writes before the checkpoint are in the snapshot and stay; only later ones are undone.
        The log is non-empty when the block starts, so a mark left at that old offset would point
        past the end of the shorter log after the checkpoint."""
        db = SproutDB(path=db_path)
        for i in range(5):
            db.add_node(f"Before{i}", "P")  # logged before the block
        with pytest.raises(RuntimeError):
            with db:
                db.add_node("Committed", "P")
                db.checkpoint()
                db.add_node("Undone", "P")
                raise RuntimeError

        expected = {f"Before{i}" for i in range(5)} | {"Committed"}
        assert b"\x00" not in log_bytes(db_path)  # an old offset would pad the log with zeros
        assert names(db) == expected
        assert names(SproutDB(path=db_path)) == expected

    def test_failed_block_without_writes(self, db_path):
        with SproutDB(path=db_path) as db:
            db.add_node("A", "P")
        with pytest.raises(RuntimeError):
            with SproutDB(path=db_path) as db:
                raise RuntimeError
        assert names(SproutDB(path=db_path)) == {"A"}

    def test_database_is_closed_after_a_failed_block(self, db_path):
        with pytest.raises(RuntimeError):
            with SproutDB(path=db_path) as db:
                db.add_node("A", "P")
                raise RuntimeError

        with pytest.raises(ValueError, match="closed"):
            db.add_node("B", "P")
        db.close()  # harmless

    def test_in_memory_failed_block_keeps_its_writes(self):
        """No snapshot or log to go back to, so there is nothing to roll back to."""
        with pytest.raises(RuntimeError, match="boom"):
            with SproutDB() as db:
                db.add_node("A", "P")
                raise RuntimeError("boom")
        assert names(db) == {"A"}


class TestClosed:
    def test_close_twice(self, db_path):
        db = SproutDB(path=db_path)
        db.close()
        db.close()

    def test_close_inside_a_clean_with_block(self, db_path):
        with SproutDB(path=db_path) as db:
            db.add_node("A", "P")
            db.close()
        assert names(SproutDB(path=db_path)) == {"A"}

    @pytest.mark.parametrize("path", [True, False], ids=["on-disk", "in-memory"])
    def test_writes_after_close_raise(self, db_path, path):
        db = SproutDB(path=db_path if path else None)
        db.close()
        with pytest.raises(ValueError, match="closed"):
            db.add_node("A", "P")

    def test_checkpoint_after_close_raises(self, db_path):
        db = SproutDB(path=db_path)
        db.close()
        with pytest.raises(ValueError, match="closed"):
            db.checkpoint()

    def test_reads_after_close_still_work(self, db_path):
        db = SproutDB(path=db_path)
        node = db.add_node("A", "P")
        db.close()
        assert db.get_node(node.id).name == "A"


class TestDurability:
    def test_full_durability_fsyncs_every_write(self, db_path, monkeypatch):
        import sproutdb.persistence.wal as wal_module

        calls = []
        real = os.fsync
        monkeypatch.setattr(wal_module.os, "fsync", lambda fd: (calls.append(fd), real(fd)))
        db = SproutDB(path=db_path, durability="full")
        calls.clear()

        for i in range(5):
            db.add_node(f"N{i}", "P")

        assert len(calls) == 5

    def test_unknown_durability_raises(self, db_path):
        with pytest.raises(ValueError):
            SproutDB(path=db_path, durability="fast")


def test_folder_can_be_copied_while_closed(tmp_path):
    """A closed database is just its folder: copying it gives an identical database."""
    src, dst = str(tmp_path / "a"), str(tmp_path / "b")
    db = SproutDB(path=src)
    populate(db)
    before = state(db)
    crash(db)
    shutil.copytree(src, dst)
    assert state(SproutDB(path=dst)) == before

"""Automatic checkpoints: SproutDB(path, checkpoint_every=N) writes a snapshot and empties the log once
N records have been logged since the snapshot on disk. A failed automatic checkpoint only warns: the
write it followed has already succeeded and is safe in the log.
"""

import os
import warnings
from uuid import uuid4

import pytest

import sproutdb.engine.engine as engine_module
from sproutdb import CheckpointFailedWarning, NodeNotFoundError, SproutDB, SproutDBWarning
from sproutdb.persistence import LOG_FILE
from tests.helpers import stop


@pytest.fixture
def db_path(tmp_path):
    return str(tmp_path / "kg")


def log_records(path: str) -> int:
    with open(os.path.join(path, LOG_FILE), "rb") as f:
        return f.read().count(b"\n")


def has_snapshot(path: str) -> bool:
    return os.path.exists(os.path.join(path, "snapshot.json"))


def add(db: SproutDB, n: int, prefix: str = "N") -> None:
    for i in range(n):
        db.add_node(f"{prefix}{i}", "P")


@pytest.fixture
def full_disk(monkeypatch):
    """Make every snapshot write fail as if the disk were full. Returns a function that fixes it."""
    real = engine_module.write_snapshot

    def broken(path, snapshot):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(engine_module, "write_snapshot", broken)
    return lambda: monkeypatch.setattr(engine_module, "write_snapshot", real)


class TestSetting:
    def test_default_is_50000(self, db_path):
        db = SproutDB(path=db_path)
        assert db._checkpoint_every == 50_000
        db.close()

    @pytest.mark.parametrize("value", [-1, 1.5, "10", True, False])
    def test_invalid_values_raise_before_touching_the_folder(self, db_path, value):
        with pytest.raises(ValueError):
            SproutDB(path=db_path, checkpoint_every=value)
        assert not os.path.exists(db_path)  # no folder, no lock, no namespace

    def test_in_memory_accepts_it_and_never_checkpoints(self):
        db = SproutDB(checkpoint_every=1)
        add(db, 3)  # nothing to write to; must not raise
        assert len(db.list_nodes()) == 3


class TestWhenItFires:
    def test_fires_at_exactly_n(self, db_path):
        db = SproutDB(path=db_path, checkpoint_every=3)
        add(db, 2)
        assert not has_snapshot(db_path) and log_records(db_path) == 2
        db.add_node("third", "P")
        assert has_snapshot(db_path) and log_records(db_path) == 0
        db.close()

    def test_fires_again_every_n(self, db_path):
        db = SproutDB(path=db_path, checkpoint_every=3)
        add(db, 7)
        assert log_records(db_path) == 1  # checkpoints at 3 and 6, then one more record
        assert db._checkpoint_seq == 6
        db.close()

    def test_zero_never_checkpoints(self, db_path):
        db = SproutDB(path=db_path, checkpoint_every=0)
        add(db, 20)
        assert not has_snapshot(db_path) and log_records(db_path) == 20
        db.close()

    def test_failed_checks_do_not_count(self, db_path):
        """A write that fails its check is never logged, so it doesn't move the count."""
        db = SproutDB(path=db_path, checkpoint_every=2)
        db.add_node("A", "P")
        with pytest.raises(NodeNotFoundError):
            db.remove_node(uuid4())
        assert not has_snapshot(db_path) and log_records(db_path) == 1
        db.add_node("B", "P")  # the second logged record: due
        assert has_snapshot(db_path)
        db.close()

    def test_the_snapshot_contains_the_write_that_triggered_it(self, db_path):
        """It runs after apply: checkpointing before would truncate a record the snapshot lacks."""
        db = SproutDB(path=db_path, checkpoint_every=2)
        db.add_node("A", "P")
        node = db.add_node("B", "P")  # triggers the checkpoint
        stop(db)
        os.remove(os.path.join(db_path, LOG_FILE))  # only the snapshot is left
        assert SproutDB(path=db_path).has_node(node.id)

    def test_records_replayed_on_open_count_toward_the_next_checkpoint(self, db_path):
        """The count starts from the snapshot's seq, not from the seq after replay."""
        db = SproutDB(path=db_path, checkpoint_every=5)
        add(db, 5)  # checkpoint at seq 5
        add(db, 3, prefix="M")  # seq 6..8, only in the log
        stop(db)

        db = SproutDB(path=db_path, checkpoint_every=5)
        assert db._checkpoint_seq == 5 and db._seq == 8
        db.add_node("X", "P")  # seq 9: 4 since the snapshot, not due yet
        assert log_records(db_path) == 4
        db.add_node("Y", "P")  # seq 10: due
        assert log_records(db_path) == 0
        db.close()

    def test_a_reopened_database_without_a_snapshot_counts_from_zero(self, db_path):
        db = SproutDB(path=db_path, checkpoint_every=4)
        add(db, 3)
        stop(db)
        db = SproutDB(path=db_path, checkpoint_every=4)
        db.add_node("fourth", "P")
        assert has_snapshot(db_path) and log_records(db_path) == 0
        db.close()

    def test_explicit_checkpoint_restarts_the_count(self, db_path):
        db = SproutDB(path=db_path, checkpoint_every=3)
        add(db, 2)
        db.checkpoint()
        add(db, 2, prefix="M")
        assert log_records(db_path) == 2  # 2 since the explicit checkpoint, not 4
        db.close()


class TestInsideAWithBlock:
    def test_no_automatic_checkpoint_inside_a_block(self, db_path):
        """A checkpoint inside a block would make its writes permanent before the block succeeds."""
        with SproutDB(path=db_path, checkpoint_every=2) as db:
            add(db, 5)
            assert not has_snapshot(db_path) and log_records(db_path) == 5
        assert log_records(db_path) == 0  # the clean exit checkpoints

    def test_a_failed_block_past_n_is_still_fully_undone(self, db_path):
        with SproutDB(path=db_path) as db:
            db.add_node("Kept", "P")
        with pytest.raises(RuntimeError):
            with SproutDB(path=db_path, checkpoint_every=2) as db:
                add(db, 5)
                raise RuntimeError
        assert [n.name for n in SproutDB(path=db_path).list_nodes()] == ["Kept"]


class TestFailedAutomaticCheckpoint:
    def test_warns_and_the_write_still_returns(self, db_path, full_disk):
        db = SproutDB(path=db_path, checkpoint_every=2)
        db.add_node("A", "P")
        with pytest.warns(CheckpointFailedWarning) as record:
            node = db.add_node("B", "P")
        assert node.name == "B" and db.has_node(node.id)
        warning = record[0].message
        assert isinstance(warning.error, OSError) and warning.error.errno == 28
        assert issubclass(CheckpointFailedWarning, SproutDBWarning)

    def test_warning_points_at_the_callers_line(self, db_path, full_disk):
        db = SproutDB(path=db_path, checkpoint_every=1)
        with pytest.warns(CheckpointFailedWarning) as record:
            db.add_node("A", "P")
        assert record[0].filename == __file__

    def test_nothing_is_lost(self, db_path, full_disk):
        db = SproutDB(path=db_path, checkpoint_every=2)
        with pytest.warns(CheckpointFailedWarning):
            add(db, 4)
        stop(db)
        full_disk()  # disk fixed
        assert len(SproutDB(path=db_path).list_nodes()) == 4

    def test_retries_after_another_n_writes_not_on_every_write(self, db_path, full_disk):
        """Each attempt writes the whole graph, so retrying on every write would make each one slow."""
        db = SproutDB(path=db_path, checkpoint_every=3)
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            add(db, 9)
        assert [type(w.message) for w in record] == [CheckpointFailedWarning] * 3  # at 3, 6 and 9
        db._wal.close()
        db._lock.release()

    def test_succeeds_once_the_disk_recovers(self, db_path, full_disk):
        db = SproutDB(path=db_path, checkpoint_every=2)
        with pytest.warns(CheckpointFailedWarning):
            add(db, 2)
        full_disk()
        add(db, 2, prefix="M")  # due again at seq 4
        assert has_snapshot(db_path) and log_records(db_path) == 0
        db.close()

    def test_explicit_checkpoint_still_raises(self, db_path, full_disk):
        db = SproutDB(path=db_path, checkpoint_every=0)
        db.add_node("A", "P")
        with pytest.raises(OSError):
            db.checkpoint()
        stop(db)


class TestCloseWithAFailingCheckpoint:
    def test_raises_but_releases_the_folder(self, db_path, full_disk):
        db = SproutDB(path=db_path)
        node = db.add_node("A", "P")
        with pytest.raises(OSError):
            db.close()
        full_disk()

        reopened = SproutDB(path=db_path)  # not locked, and the write comes back from the log
        assert reopened.has_node(node.id)
        reopened.close()

    def test_a_second_close_does_nothing(self, db_path, full_disk):
        db = SproutDB(path=db_path)
        with pytest.raises(OSError):
            db.close()
        db.close()  # already closed: no second attempt on a closed log

    def test_writes_after_a_failed_close_raise(self, db_path, full_disk):
        db = SproutDB(path=db_path)
        with pytest.raises(OSError):
            db.close()
        with pytest.raises(ValueError, match="closed"):
            db.add_node("A", "P")

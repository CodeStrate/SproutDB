"""The directory lock: one SproutDB at a time per folder, in this process or any other.

The lock is an OS file lock, so it is released when the holder closes or dies; the lock file
itself staying on disk means nothing.
"""

import os
import subprocess
import sys
import textwrap

import pytest

from sproutdb import DatabaseLockedError, SproutDB, SproutDBError


@pytest.fixture
def db_path(tmp_path):
    return str(tmp_path / "kg")


def run_python(code: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-c", textwrap.dedent(code)], capture_output=True, text=True, timeout=60)


class TestOneOpenAtATime:
    def test_second_open_of_the_same_folder_raises(self, db_path):
        db = SproutDB(path=db_path)
        with pytest.raises(DatabaseLockedError) as err:
            SproutDB(path=db_path)
        assert err.value.path == os.path.abspath(db_path)
        db.close()

    def test_the_error_is_a_sproutdb_error(self):
        assert issubclass(DatabaseLockedError, SproutDBError)

    def test_a_failed_open_changes_nothing_for_the_holder(self, db_path):
        db = SproutDB(path=db_path)
        node = db.add_node("A", "P")
        with pytest.raises(DatabaseLockedError):
            SproutDB(path=db_path)
        db.add_node("B", "P")  # the holder keeps working
        db.close()
        assert SproutDB(path=db_path).has_node(node.id)

    def test_different_folders_open_together(self, tmp_path):
        a, b = SproutDB(path=str(tmp_path / "a")), SproutDB(path=str(tmp_path / "b"))
        a.close()
        b.close()

    def test_another_process_is_blocked(self, db_path):
        db = SproutDB(path=db_path)
        result = run_python(
            f"""
            from sproutdb import SproutDB, DatabaseLockedError
            try:
                SproutDB(path={db_path!r})
                print("opened")
            except DatabaseLockedError:
                print("locked")
            """
        )
        assert result.stdout.strip() == "locked", result.stderr
        db.close()


class TestReleased:
    def test_after_close(self, db_path):
        SproutDB(path=db_path).close()
        SproutDB(path=db_path).close()

    def test_after_a_clean_with_block(self, db_path):
        with SproutDB(path=db_path) as db:
            db.add_node("A", "P")
        SproutDB(path=db_path).close()

    def test_after_a_failed_with_block(self, db_path):
        with pytest.raises(RuntimeError):
            with SproutDB(path=db_path) as db:
                db.add_node("A", "P")
                raise RuntimeError
        SproutDB(path=db_path).close()

    def test_after_an_open_that_failed_on_a_bad_snapshot(self, db_path):
        """A damaged snapshot makes __init__ raise after the lock was taken; it must still be released."""
        SproutDB(path=db_path).close()
        with open(os.path.join(db_path, "snapshot.json"), "w") as f:
            f.write("{broken")
        with pytest.raises(SproutDBError) as err:
            SproutDB(path=db_path)

        # Holding the exception keeps its traceback, and with it the half-opened database, alive,
        # the way a caller that logs or retries would. The lock must not depend on that object
        # being garbage-collected.
        assert err.value is not None
        os.remove(os.path.join(db_path, "snapshot.json"))
        SproutDB(path=db_path).close()  # not locked by the failed open

    def test_after_an_open_that_failed_on_a_bad_durability(self, db_path):
        with pytest.raises(ValueError):
            SproutDB(path=db_path, durability="fast")
        SproutDB(path=db_path).close()

    def test_after_the_holder_process_dies_without_closing(self, db_path):
        """os._exit skips every cleanup; the OS still drops the lock."""
        result = run_python(
            f"""
            import os
            from sproutdb import SproutDB
            db = SproutDB(path={db_path!r})
            db.add_node("A", "P")
            os._exit(1)
            """
        )
        assert result.returncode == 1, result.stderr
        reopened = SproutDB(path=db_path)  # not locked, and the logged write is replayed
        assert [n.name for n in reopened.list_nodes()] == ["A"]
        reopened.close()


def test_in_memory_databases_take_no_lock(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    a, b = SproutDB(), SproutDB()
    a.close()
    b.close()
    assert os.listdir(tmp_path) == []

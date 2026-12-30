"""Write-ahead log: the WAL writer and read_wal in persistence/wal.py.

The log is one JSON record per line, {"seq": n, "op": {...}}, each ending in a newline.
The writer appends and flushes every record and fsyncs on a schedule set by durability.
The reader yields (seq, op) in order, stops quietly at a torn last line (a crash mid-write),
and raises WALError naming the line for anything else that is wrong.
"""

import json
import os
from uuid import uuid4

import pytest
from pydantic import TypeAdapter

import sproutdb.persistence.wal as wal_module
from sproutdb import SproutDBError, WALError
from sproutdb.engine.mutations import AddEdge, AnyOperation, NodeReference, RemoveNode, SetProp
from sproutdb.graph import Edge
from sproutdb.persistence.wal import LOG_FILE, WAL, read_wal

decode = TypeAdapter(AnyOperation).validate_python


def remove(node_id=None) -> RemoveNode:
    return RemoveNode(target=NodeReference(node_id=node_id or uuid4()))


def sample_ops() -> list:
    node = NodeReference(node_id=uuid4())
    return [
        remove(),
        SetProp(target=node, path=("a", "b"), value=[1, {"x": None}]),
        AddEdge(
            edge=Edge(
                src_id=uuid4(),
                dst_id=uuid4(),
                relation_type="über_knows",
                props={"name": "Zoë 日本", "emoji": "🌱"},
            )
        ),
    ]


def log_file(path: str) -> str:
    return os.path.join(path, LOG_FILE)


def write_log(path: str, ops: list, start: int = 1) -> None:
    wal = WAL(path)
    for seq, op in enumerate(ops, start=start):
        wal.append(seq, op)
    wal.close()


def read_lines(path: str) -> list[bytes]:
    """The log's lines without their newlines. The final empty piece after the last newline is dropped."""
    with open(log_file(path), "rb") as f:
        data = f.read()
    assert data.endswith(b"\n")
    return data.split(b"\n")[:-1]


def write_lines(path: str, lines: list[bytes]) -> None:
    with open(log_file(path), "wb") as f:
        f.write(b"".join(line + b"\n" for line in lines))


def corrupt_line(path: str, line: int, new: bytes) -> None:
    """Replace the 1-based line `line` of a log with `new`."""
    lines = read_lines(path)
    lines[line - 1] = new
    write_lines(path, lines)


def record(seq, op) -> bytes:
    return json.dumps({"seq": seq, "op": op.model_dump(mode="json")}).encode()


def read_until_error(path: str) -> tuple[list, WALError]:
    """Read the log until it raises, returning what was yielded before the error and the error."""
    got = []
    with pytest.raises(WALError) as exc_info:
        for seq, op in read_wal(path, decode):
            got.append((seq, op))
    return got, exc_info.value


@pytest.fixture
def db_dir(tmp_path):
    path = tmp_path / "kg"
    path.mkdir()
    return str(path)


@pytest.fixture
def fsyncs(monkeypatch):
    """Count os.fsync calls made by the wal module, recording the log size at each call.
    The real fsync still runs."""
    real_fsync = os.fsync
    sizes = []

    def counting_fsync(fd):
        sizes.append(os.fstat(fd).st_size)
        real_fsync(fd)

    monkeypatch.setattr(wal_module.os, "fsync", counting_fsync)
    return sizes


class TestEncoding:
    def test_encode_is_one_json_line(self, db_dir):
        wal = WAL(db_dir)
        for op in sample_ops():
            line = wal._encode(7, op)
            assert isinstance(line, bytes)
            assert line.endswith(b"\n")
            assert b"\n" not in line[:-1]
            assert json.loads(line) == {"seq": 7, "op": op.model_dump(mode="json")}
        wal.close()

    def test_round_trip_in_order(self, db_dir):
        ops = sample_ops()
        write_log(db_dir, ops)
        got = list(read_wal(db_dir, decode))
        assert got == list(enumerate(ops, start=1))

    def test_prop_path_comes_back_as_tuple(self, db_dir):
        write_log(db_dir, [SetProp(target=NodeReference(node_id=uuid4()), path=("a", "b"), value=1)])
        [(_, op)] = read_wal(db_dir, decode)
        assert op.path == ("a", "b")
        assert isinstance(op.path, tuple)

    def test_non_ascii_props_survive(self, db_dir):
        add_edge = sample_ops()[2]
        write_log(db_dir, [add_edge])
        [(_, op)] = read_wal(db_dir, decode)
        assert op.edge.relation_type == "über_knows"
        assert op.edge.props == {"name": "Zoë 日本", "emoji": "🌱"}


class TestWriter:
    def test_append_flushes_before_close(self, db_dir):
        wal = WAL(db_dir)
        op = remove()
        wal.append(1, op)
        with open(log_file(db_dir), "rb") as f:
            assert f.read() == wal._encode(1, op)
        wal.close()

    def test_creates_log_file_on_open(self, db_dir):
        wal = WAL(db_dir)
        assert os.path.exists(log_file(db_dir))
        wal.close()

    def test_reopen_appends_after_existing_records(self, db_dir):
        first, second = [remove(), remove()], [remove(), remove()]
        write_log(db_dir, first)
        write_log(db_dir, second, start=3)
        assert list(read_wal(db_dir, decode)) == list(enumerate(first + second, start=1))

    @pytest.mark.parametrize("durability", ["ful", "FULL", "", "safe"])
    def test_unknown_durability_raises(self, db_dir, durability):
        with pytest.raises(ValueError):
            WAL(db_dir, durability=durability)
        assert not os.path.exists(log_file(db_dir))

    @pytest.mark.parametrize("fsync_every", [0, -1, -1000])
    def test_fsync_every_below_one_raises(self, db_dir, fsync_every):
        with pytest.raises(ValueError):
            WAL(db_dir, fsync_every=fsync_every)
        assert not os.path.exists(log_file(db_dir))


class TestDurability:
    def test_normal_fsyncs_every_n_records(self, db_dir, fsyncs):
        wal = WAL(db_dir, durability="normal", fsync_every=10)
        for seq in range(1, 101):
            wal.append(seq, remove())
        assert len(fsyncs) == 10
        wal.close()

    def test_normal_does_not_fsync_before_n_records(self, db_dir, fsyncs):
        wal = WAL(db_dir, durability="normal", fsync_every=10)
        for seq in range(1, 10):
            wal.append(seq, remove())
        assert fsyncs == []
        wal.close()

    def test_full_fsyncs_every_record(self, db_dir, fsyncs):
        wal = WAL(db_dir, durability="full", fsync_every=10)
        for seq in range(1, 101):
            wal.append(seq, remove())
        assert len(fsyncs) == 100
        wal.close()

    @pytest.mark.parametrize("durability", ["normal", "full"])
    def test_fsync_runs_after_the_record_is_written(self, db_dir, fsyncs, durability):
        wal = WAL(db_dir, durability=durability, fsync_every=1)
        for seq in range(1, 4):
            wal.append(seq, remove())
            assert fsyncs[-1] == os.path.getsize(log_file(db_dir))
        assert len(fsyncs) == 3
        wal.close()

    def test_close_fsyncs(self, db_dir, fsyncs):
        wal = WAL(db_dir, fsync_every=1000)
        wal.append(1, remove())
        assert fsyncs == []
        wal.close()
        assert fsyncs == [os.path.getsize(log_file(db_dir))]


class TestTruncate:
    def test_truncate_empties_the_file(self, db_dir):
        wal = WAL(db_dir)
        for seq in range(1, 6):
            wal.append(seq, remove())
        wal.truncate()
        assert os.path.getsize(log_file(db_dir)) == 0
        wal.close()

    def test_next_append_starts_at_byte_zero(self, db_dir):
        wal = WAL(db_dir)
        for seq in range(1, 6):
            wal.append(seq, remove())
        wal.truncate()
        op = remove()
        wal.append(6, op)
        with open(log_file(db_dir), "rb") as f:
            data = f.read()
        assert data.startswith(b'{"seq":')
        assert data == wal._encode(6, op)
        wal.close()

    def test_truncate_fsyncs_once(self, db_dir, fsyncs):
        wal = WAL(db_dir, fsync_every=1000)
        wal.append(1, remove())
        wal.truncate()
        assert fsyncs == [0]
        wal.close()

    def test_fsync_counter_restarts_after_truncate(self, db_dir, fsyncs):
        """7 appends before the truncate must not count toward the next fsync."""
        wal = WAL(db_dir, fsync_every=10)
        for seq in range(1, 8):
            wal.append(seq, remove())
        wal.truncate()
        fsyncs.clear()
        for seq in range(8, 17):
            wal.append(seq, remove())
        assert fsyncs == []
        wal.append(17, remove())
        assert len(fsyncs) == 1
        wal.close()

    def test_read_after_truncate_yields_only_new_records(self, db_dir):
        wal = WAL(db_dir)
        for seq in range(1, 6):
            wal.append(seq, remove())
        wal.truncate()
        new = [remove(), remove()]
        wal.append(6, new[0])
        wal.append(7, new[1])
        wal.close()
        assert list(read_wal(db_dir, decode)) == [(6, new[0]), (7, new[1])]


class TestReadWal:
    def test_missing_log_yields_nothing(self, db_dir):
        assert list(read_wal(db_dir, decode)) == []

    def test_empty_log_yields_nothing(self, db_dir):
        open(log_file(db_dir), "wb").close()
        assert list(read_wal(db_dir, decode)) == []

    def test_torn_last_line_is_dropped(self, db_dir):
        ops = [remove(), remove(), remove()]
        write_log(db_dir, ops)
        with open(log_file(db_dir), "ab") as f:
            f.write(b'{"seq":4,"op":{"op":"remo')
        assert list(read_wal(db_dir, decode)) == list(enumerate(ops, start=1))

    def test_torn_last_line_that_parses_is_still_dropped(self, db_dir):
        """A complete record with no newline was never fully written, even if it happens to parse."""
        ops = [remove(), remove()]
        write_log(db_dir, ops)
        with open(log_file(db_dir), "ab") as f:
            f.write(record(3, remove()))
        assert list(read_wal(db_dir, decode)) == list(enumerate(ops, start=1))

    def test_only_a_torn_line_yields_nothing(self, db_dir):
        with open(log_file(db_dir), "wb") as f:
            f.write(record(1, remove()))
        assert list(read_wal(db_dir, decode)) == []

    def test_first_seq_is_not_checked_against_one(self, db_dir):
        ops = [remove(), remove()]
        write_log(db_dir, ops, start=5001)
        assert [seq for seq, _ in read_wal(db_dir, decode)] == [5001, 5002]

    def test_decoder_receives_the_parsed_op_dict(self, db_dir):
        ops = sample_ops()
        write_log(db_dir, ops)
        seen = []

        def spy(op):
            seen.append(op)
            return decode(op)

        list(read_wal(db_dir, spy))
        assert seen == [op.model_dump(mode="json") for op in ops]


class TestCorruption:
    @pytest.fixture
    def log(self, db_dir):
        """A three-record log; tests corrupt one of its lines."""
        self.ops = [remove(), remove(), remove()]
        write_log(db_dir, self.ops)
        return db_dir

    def assert_error_at(self, path, line, *reason_parts) -> WALError:
        got, err = read_until_error(path)
        assert err.line == line
        assert got == list(enumerate(self.ops, start=1))[: line - 1]
        for part in reason_parts:
            assert part in err.reason
        return err

    def test_broken_json_in_middle(self, log):
        corrupt_line(log, 2, b'{"seq":2,"op":{')
        self.assert_error_at(log, 2, "not a WAL record")

    def test_blank_line_in_middle(self, log):
        corrupt_line(log, 2, b"")
        self.assert_error_at(log, 2)

    def test_invalid_utf8_in_middle(self, log):
        corrupt_line(log, 2, b"\xff\xfe")
        self.assert_error_at(log, 2)

    def test_line_is_a_json_list(self, log):
        corrupt_line(log, 2, b"[2, {}]")
        self.assert_error_at(log, 2)

    def test_line_is_a_json_scalar(self, log):
        corrupt_line(log, 2, b"2")
        self.assert_error_at(log, 2)

    def test_missing_seq(self, log):
        corrupt_line(log, 2, json.dumps({"op": self.ops[1].model_dump(mode="json")}).encode())
        self.assert_error_at(log, 2, "seq")

    def test_missing_op(self, log):
        corrupt_line(log, 2, b'{"seq":2}')
        self.assert_error_at(log, 2, "op")

    def test_seq_gap(self, log):
        corrupt_line(log, 2, record(3, self.ops[1]))
        self.assert_error_at(log, 2, "2", "3")

    def test_seq_duplicated(self, log):
        corrupt_line(log, 2, record(1, self.ops[1]))
        self.assert_error_at(log, 2, "2", "1")

    def test_seq_goes_backwards(self, log):
        corrupt_line(log, 3, record(1, self.ops[2]))
        self.assert_error_at(log, 3, "3", "1")

    def test_seq_bool_rejected(self, log):
        """True == 1 in Python, so a bool seq would otherwise pass as an int."""
        corrupt_line(log, 1, b'{"seq":true,"op":' + json.dumps(self.ops[0].model_dump(mode="json")).encode() + b"}")
        self.assert_error_at(log, 1, "bool")

    def test_seq_bool_rejected_mid_log(self, log):
        """After seq 1, true == prev_seq + 1 would pass the gap check, so the type check must come first."""
        corrupt_line(log, 1, record(0, self.ops[0]))
        corrupt_line(log, 2, b'{"seq":true,"op":' + json.dumps(self.ops[1].model_dump(mode="json")).encode() + b"}")
        got, err = read_until_error(log)
        assert got == [(0, self.ops[0])]
        assert err.line == 2
        assert "bool" in err.reason

    def test_seq_as_string(self, log):
        corrupt_line(log, 2, b'{"seq":"2","op":' + json.dumps(self.ops[1].model_dump(mode="json")).encode() + b"}")
        self.assert_error_at(log, 2, "str")

    def test_seq_as_float(self, log):
        corrupt_line(log, 2, b'{"seq":2.0,"op":' + json.dumps(self.ops[1].model_dump(mode="json")).encode() + b"}")
        self.assert_error_at(log, 2, "float")

    def test_unknown_op_tag(self, log):
        corrupt_line(log, 2, b'{"seq":2,"op":{"op":"drop_table"}}')
        self.assert_error_at(log, 2)

    def test_op_field_fails_validation(self, log):
        bad = self.ops[1].model_dump(mode="json")
        bad["target"]["node_id"] = "not-a-uuid"
        corrupt_line(log, 2, json.dumps({"seq": 2, "op": bad}).encode())
        self.assert_error_at(log, 2, "node_id", "UUID")

    def test_corrupt_line_before_torn_tail_still_raises(self, log):
        corrupt_line(log, 2, b"{")
        with open(log_file(log), "ab") as f:
            f.write(b'{"seq":4')
        self.assert_error_at(log, 2)

    def test_error_names_path_and_line(self, log):
        corrupt_line(log, 3, b"nope")
        err = self.assert_error_at(log, 3)
        assert isinstance(err, SproutDBError)
        assert err.path == log_file(log)
        assert log_file(log) in str(err)
        assert "line 3" in str(err)


class TestTornTailRepair:
    """Opening a WAL cuts a torn last line (a crash mid-write) back to the last complete record,
    so the next append starts on a clean line instead of being glued onto the partial bytes."""

    TORN = b'{"seq":99,"op":{"op":"remo'

    def raw(self, path: str) -> bytes:
        with open(log_file(path), "rb") as f:
            return f.read()

    def add_raw(self, path: str, data: bytes) -> None:
        with open(log_file(path), "ab") as f:
            f.write(data)

    def test_cuts_the_torn_tail_and_keeps_every_complete_record(self, db_dir):
        ops = sample_ops()
        write_log(db_dir, ops)
        clean = self.raw(db_dir)
        self.add_raw(db_dir, self.TORN)

        WAL(db_dir).close()

        assert self.raw(db_dir) == clean
        assert [op for _, op in read_wal(db_dir, decode)] == ops

    def test_crash_then_reopen_then_append_reads_back_cleanly(self, db_dir):
        """Regression: before the repair, the next append was glued onto the torn line and the log
        could no longer be read."""
        ops = sample_ops()
        write_log(db_dir, ops)
        self.add_raw(db_dir, self.TORN)

        new = remove()
        wal = WAL(db_dir)
        wal.append(len(ops) + 1, new)
        wal.close()

        assert list(read_wal(db_dir, decode)) == [*enumerate(ops, start=1), (len(ops) + 1, new)]

    def test_records_spanning_several_chunks(self, db_dir):
        """More than 8 KB of records, so the backward scan crosses chunk boundaries."""
        ops = [remove() for _ in range(400)]
        write_log(db_dir, ops)
        clean = self.raw(db_dir)
        assert len(clean) > 3 * 8192
        self.add_raw(db_dir, self.TORN)

        WAL(db_dir).close()

        assert self.raw(db_dir) == clean

    @pytest.mark.parametrize("extra", [0, 1, 5000], ids=["exactly-one-chunk", "one-byte-over", "well-over"])
    def test_torn_tail_longer_than_a_chunk(self, db_dir, extra):
        """The last chunk holds no newline at all, so the scan has to keep going back. With exactly
        one chunk of torn bytes the last newline is the final byte of the previous chunk."""
        write_log(db_dir, sample_ops())
        clean = self.raw(db_dir)
        self.add_raw(db_dir, b"x" * (8192 + extra))

        WAL(db_dir).close()

        assert self.raw(db_dir) == clean

    @pytest.mark.parametrize("size", [5, 8192, 20000], ids=["short", "one-chunk", "several-chunks"])
    def test_a_log_that_is_only_a_torn_line_is_emptied(self, db_dir, size):
        with open(log_file(db_dir), "wb") as f:
            f.write(b"x" * size)

        WAL(db_dir).close()

        assert self.raw(db_dir) == b""
        assert list(read_wal(db_dir, decode)) == []

    def test_repair_fsyncs_once(self, db_dir, fsyncs):
        write_log(db_dir, sample_ops())
        self.add_raw(db_dir, self.TORN)
        fsyncs.clear()

        WAL(db_dir)

        assert len(fsyncs) == 1

    def test_clean_log_is_left_untouched(self, db_dir, fsyncs):
        write_log(db_dir, sample_ops())
        clean = self.raw(db_dir)
        fsyncs.clear()

        wal = WAL(db_dir)

        assert fsyncs == []  # nothing to repair, so no fsync on open
        wal.close()
        assert self.raw(db_dir) == clean

    def test_missing_and_empty_logs_open_fine(self, db_dir):
        WAL(db_dir).close()  # missing: created empty
        assert self.raw(db_dir) == b""
        WAL(db_dir).close()  # empty: stays empty
        assert self.raw(db_dir) == b""

    def test_only_the_tail_is_repaired_not_a_corrupt_middle_line(self, db_dir):
        """A broken line that ends in a newline is corruption, not a torn write: opening the
        writer must not hide it."""
        write_log(db_dir, sample_ops())
        corrupt_line(db_dir, 2, b'{"seq":2,"op":{broken')
        self.add_raw(db_dir, self.TORN)

        WAL(db_dir).close()

        got, err = read_until_error(db_dir)
        assert [seq for seq, _ in got] == [1]
        assert err.line == 2


class TestClose:
    def test_closing_twice_is_harmless(self, db_dir, fsyncs):
        wal = WAL(db_dir)
        wal.close()
        calls = len(fsyncs)

        wal.close()

        assert len(fsyncs) == calls  # the second close does nothing

    @pytest.mark.parametrize("call", ["append", "truncate"])
    def test_writes_after_close_raise_and_change_nothing(self, db_dir, call):
        write_log(db_dir, sample_ops())
        with open(log_file(db_dir), "rb") as f:
            before = f.read()
        wal = WAL(db_dir)
        wal.close()

        with pytest.raises(ValueError, match="WAL is closed"):
            wal.append(4, remove()) if call == "append" else wal.truncate()

        with open(log_file(db_dir), "rb") as f:
            assert f.read() == before

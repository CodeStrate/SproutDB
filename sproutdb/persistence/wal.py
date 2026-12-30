import json
import os
from pathlib import Path
from typing import Callable, Iterator, Literal, TypeVar

from pydantic import BaseModel, ValidationError

from sproutdb.exceptions import WALError

LOG_FILE = "wal.jsonl"

T = TypeVar("T", bound=BaseModel)


def read_wal(path: str, decode: Callable[[dict], T]) -> Iterator[tuple[int, T]]:
    wal_path = os.path.join(path, LOG_FILE)
    if not os.path.exists(wal_path):
        return
    prev_seq = None
    with open(wal_path, "rb") as f:
        for index, line in enumerate(f, start=1):
            if not line.endswith(b"\n"):
                break
            try:
                record = json.loads(line)
                seq, op = record["seq"], record["op"]
            except (ValueError, TypeError) as e:
                raise WALError(path=wal_path, line=index, reason=f"not a WAL record: {e}") from e
            except KeyError as ke:
                raise WALError(path=wal_path, line=index, reason=f"not a WAL record; missing key: {ke}") from ke
            if not isinstance(seq, int) or isinstance(seq, bool):
                raise WALError(
                    path=wal_path, line=index, reason=f"expected sequence as int; found {seq!r} ({type(seq).__name__})"
                )
            if prev_seq is not None and seq != prev_seq + 1:
                raise WALError(
                    path=wal_path,
                    line=index,
                    seq=seq,
                    reason=f"expected sequence as {prev_seq + 1}; found sequence: {seq}",
                )

            try:
                op = decode(op)
            except ValidationError as ve:
                first = ve.errors()[0]
                where = "->".join(str(part) for part in first["loc"]) or "op"
                raise WALError(path=wal_path, line=index, seq=seq, reason=f"{where}: {first['msg']}") from ve

            prev_seq = seq
            yield seq, op


# Write Ahead Log: logs operations first before database applies to persist state in crashes, connection closes, etc.
class WAL:
    def __init__(self, path: str, durability: Literal["normal", "full"] = "normal", fsync_every: int = 1000):
        self._durability = durability
        if self._durability not in ["normal", "full"]:
            raise ValueError(f"Unknown durability value in WAL: {durability}; expects (normal or full)")
        self._fsync_every = fsync_every
        if self._fsync_every < 1:
            raise ValueError(f"Fsync Interval cannot be below 1; current interval: {fsync_every}")
        log_file = os.path.join(path, LOG_FILE)
        self._fix_torn_tail(log_file)
        self._wal_buffer = open(log_file, "ab")
        # normal: only fsyncs when count reaches interval
        # full: fsyncs every record (op)
        self._count = 0
        self._closed = False

    def _fix_torn_tail(self, file: str):
        file_path = Path(file)
        if file_path.exists() and file_path.stat().st_size != 0:
            with open(file, "r+b") as f:
                f.seek(-1, os.SEEK_END)
                if f.read(1) == b"\n":
                    return
                # Scan backward in chunks to find the last '\n'
                pos = f.seek(0, os.SEEK_END)
                while pos > 0:
                    read_size = min(8192, pos)  # used 8192 as a chunk size = 8kb
                    pos -= read_size
                    f.seek(pos, os.SEEK_SET)
                    chunk = f.read(read_size)
                    idx = chunk.rfind(b"\n")
                    if idx != -1:
                        f.truncate(pos + idx + 1)
                        os.fsync(f.fileno())
                        return
                # no \n found so empty the file
                f.truncate(0)
                os.fsync(f.fileno())

    def close(self):
        if self._closed:
            return
        self._wal_buffer.flush()  # flush python buffer to OS
        os.fsync(self._wal_buffer.fileno())  # force write to disk
        self._wal_buffer.close()
        self._closed = True

    def offset(self) -> int:
        self._wal_buffer.flush()
        return self._wal_buffer.tell()

    def _encode(self, seq: int, op: T):
        return b'{"seq":%d,"op":%s}\n' % (seq, op.model_dump_json().encode())

    def append(self, seq, op):
        if self._closed:
            raise ValueError("WAL is closed.")
        self._wal_buffer.write(self._encode(seq, op))
        self._wal_buffer.flush()
        self._count += 1
        if self._durability == "full" or self._count >= self._fsync_every:
            os.fsync(self._wal_buffer.fileno())
            self._count = 0

    # Empty WAL log post a checkpoint
    def truncate(self, size: int = 0):
        if self._closed:
            raise ValueError("WAL is closed.")
        self._wal_buffer.flush()
        self._wal_buffer.truncate(size)
        os.fsync(self._wal_buffer.fileno())
        self._count = 0

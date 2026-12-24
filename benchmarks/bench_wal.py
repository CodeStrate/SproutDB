"""WAL costs with the real operation records: logging overhead per durability mode, record size,
encoding per operation, and replay speed.

The WAL isn't built yet, so WalDB subclasses SproutDB and appends one JSONL line per operation
inside _run, exactly where the WAL will go: check, log, apply. Records are the operation models
from engine/mutations, and replay decodes them with AnyOperation and runs them through _run on a
fresh database. That database has a different namespace on purpose: records must not depend on it.

Workload per chunk, through the public API: merge_node x2, add_edge, update_node_props.

Run: uv run python benchmarks/bench_wal.py
"""

import os
import random
import statistics
import tempfile
import time

from pydantic import BaseModel, TypeAdapter

from sproutdb import SproutDB
from sproutdb.engine.mutations import AnyOperation, Operation
from tests.test_restore import index_state, storage_state

N_CHUNKS = 5_000  # 4 operations each -> 20k records
REPEATS = 5
FSYNC_EVERY = 1000
MODES = ("buffered", "normal", "full")  # normal: flush each record, fsync every FSYNC_EVERY


class LogLine(BaseModel):
    seq: int
    op: AnyOperation


log_line = TypeAdapter(LogLine)


class WalDB(SproutDB):
    """SproutDB with a stand-in log in _run: check, append one line, apply."""

    def __init__(self, wal_path: str, mode: str):
        super().__init__()
        self._log = open(wal_path, "ab", buffering=-1 if mode == "buffered" else 0)
        self._mode = mode

    def _run(self, operation: Operation):
        prepared = operation.check(self._index)
        self._seq += 1
        self._log.write(b'{"seq":%d,"op":%s}\n' % (self._seq, operation.model_dump_json().encode()))
        if self._mode == "full" or (self._mode == "normal" and self._seq % FSYNC_EVERY == 0):
            os.fsync(self._log.fileno())
        return operation.apply(self._index, prepared)

    def close(self):
        self._log.flush()
        os.fsync(self._log.fileno())
        self._log.close()


def workload(seed: int):
    """Chunks mention people at companies; names repeat, so most merges hit existing nodes."""
    rng = random.Random(seed)
    people = [f"Person {i}" for i in range(N_CHUNKS // 4)]
    orgs = [f"Org {i}" for i in range(N_CHUNKS // 20)]
    return [
        (chunk, rng.choice(people), rng.choice(orgs), rng.choice([30, 31]), rng.choice(["SF", "NYC"]))
        for chunk in range(N_CHUNKS)
    ]


def ingest(db: SproutDB, chunks) -> None:
    for chunk, person, org, age, city in chunks:
        p = db.merge_node(person, "Person", {"age": age, "chunk_ids": [chunk]})
        o = db.merge_node(org, "Org", {"industry": "tools", "chunk_ids": [chunk]})
        db.add_edge(p.id, o.id, "works_at", {"chunk_ids": [chunk]})
        db.update_node_props(p.id, {"city": city})


def timed_ingest(chunks, mode: str | None) -> float:
    if mode is None:
        db = SproutDB()
    else:
        db = WalDB(os.path.join(tempfile.mkdtemp(), "wal.jsonl"), mode)
    t = time.perf_counter()
    ingest(db, chunks)
    if mode is not None:
        db.close()
    return time.perf_counter() - t


def replay(path: str) -> tuple[float, SproutDB]:
    db = SproutDB()  # fresh namespace: replay must not need the original one
    t = time.perf_counter()
    with open(path, "rb") as f:
        for line in f:
            db._run(log_line.validate_json(line).op)
    return time.perf_counter() - t, db


def main():
    chunks = workload(7)
    n_ops = len(chunks) * 4
    us = lambda seconds: seconds / n_ops * 1e6  # noqa: E731
    print(f"{n_ops} operations ({N_CHUNKS} chunks), median of {REPEATS} runs\n")

    base = statistics.median(timed_ingest(chunks, None) for _ in range(REPEATS))
    print(f"{'mode':<12}{'us/op':>8}{'vs no WAL':>12}")
    print(f"{'no WAL':<12}{us(base):8.1f}{'1.00x':>12}")
    for mode in MODES:
        t = statistics.median(timed_ingest(chunks, mode) for _ in range(REPEATS if mode != "full" else 1))
        print(f"{mode:<12}{us(t):8.1f}{t / base:11.2f}x")

    # one logged run to inspect: record sizes per op and replay
    path = os.path.join(tempfile.mkdtemp(), "wal.jsonl")
    original = WalDB(path, "buffered")
    ingest(original, chunks)
    original.close()

    sizes: dict[str, list[int]] = {}
    with open(path, "rb") as f:
        lines = f.readlines()
    for line in lines:
        sizes.setdefault(log_line.validate_json(line).op.op, []).append(len(line))
    print(f"\nlog: {os.path.getsize(path) / 1e6:.2f} MB, {len(lines)} records")
    for op, ls in sorted(sizes.items()):
        print(f"  {op:<14} {len(ls):6d} records  {statistics.mean(ls):6.0f} bytes avg")

    sample = log_line.validate_json(lines[0]).op
    k = 20_000
    t = time.perf_counter()
    for _ in range(k):
        sample.model_dump_json()
    encode = (time.perf_counter() - t) / k
    t = time.perf_counter()
    for _ in range(k):
        log_line.validate_json(lines[0])
    decode = (time.perf_counter() - t) / k
    print(f"encode {encode * 1e6:.2f} us, decode {decode * 1e6:.2f} us per record ({sample.op})")

    times = [replay(path)[0] for _ in range(REPEATS)]
    _, replayed = replay(path)
    same = storage_state(replayed._store) == storage_state(original._store) and index_state(
        replayed._index
    ) == index_state(original._index)
    r = statistics.median(times)
    print(f"\nreplay {r / len(lines) * 1e6:.1f} us/record -> 50k records: {r / len(lines) * 50_000:.2f} s")
    print(f"replay into a fresh namespace rebuilds identical storage and indexes: {same}")


if __name__ == "__main__":
    main()

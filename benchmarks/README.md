# Benchmarks

The numbers behind SproutDB's design decisions, so you can see the results without running or reading the scripts.

All results on this page come from one session on 2026-12-24, so they're comparable with each other:

- Apple M5, macOS 27.3, Python 3.14.3, Pydantic 2.13.4
- Code at branch `feat/wal-mutations`. Sections 2, 3 and 5 were rerun after the faster copy landed (same session).

Absolute numbers move a lot between machines and Python versions: the same code ran about 2x slower on another day, and Python 3.14 is about 40% faster than 3.13. Compare numbers within this page, not against your own run.

To rerun:

```bash
uv run python benchmarks/bench_merge_policies.py --seed 1   # also --founded-noise 0.3
uv run python benchmarks/bench_persistence.py
uv run python benchmarks/bench_wal.py
```

---

## 1. How should repeated mentions merge? (`bench_merge_policies.py`)

**Question:** when an LLM extracts the same entity from many chunks with slightly different props, which merge rule keeps the most information and lands on the right value?

**Setup:** 5,000 simulated entities with Zipf-like mention counts (a few mentioned hundreds of times, most a handful), about 24,000 mentions. `type` has 3% noise and `founded` 10%. Each policy ingests the same stream. Averages over 5 seeds.

Two ways of modeling the props:
- **scalar:** every field is a single value, as a naive pipeline would emit.
- **convention:** fields that accumulate (descriptions, confidence) are lists; facts with one right answer (`type`, `founded`) are single values. This is what the README recommends.

Columns:
- **obs kept:** share of extracted observations still present after merging.
- **truth ok:** share of entities whose single-value facts end on the correct value.
- **order dep:** how often the result changes if the same mentions arrive in a different order.
- **failed:** share of merges that raised an error.

### Convention modeling (what SproutDB recommends)

| Policy | Obs kept | Truth ok | Order dep | Failed | µs/merge |
|---|---|---|---|---|---|
| overwrite | 33.9% | 93.9% | 32.5% | 0% | 5.16 |
| new value wins | 100% | 93.9% | 7.2% | 0% | 4.04 |
| first value wins | 100% | 93.8% | 7.3% | 0% | 4.18 |
| promote conflicts to a list | 100% | 84.2% | 0% | 0% | 4.25 |
| raise on conflict | 86.0% | 93.8% | 7.3% | 18.3% | 3.63 |
| always a list | 100% | 0% | 0% | 0% | 5.22 |
| **majority vote (chosen)** | **100%** | **95.6%** | **2.0%** | **0%** | 6.58 |

### Scalar modeling (for comparison)

| Policy | Obs kept | Truth ok | Order dep | µs/merge |
|---|---|---|---|---|
| overwrite | 33.9% | 93.9% | 32.5% | 3.93 |
| new / first value wins | 72.1% | 93.9% / 93.8% | 32.4% / 32.2% | ~3.6 |
| majority vote | 72.1% | 95.6% | 26.0% | 10.99 |

### With noisier extraction (30% noise on `founded`, convention modeling)

| Policy | Truth ok |
|---|---|
| overwrite, new wins, first wins, raise | 83.8% |
| promote to list | 71.2% |
| **majority vote** | **87.4%** |

**Decision:** majority vote with lists for accumulating fields. It keeps every observation, gets the most facts right, and its advantage grows as extraction gets noisier. It's also the least sensitive to the order chunks arrive in (2.0% vs about 7%). The extra few microseconds per merge are irrelevant next to an LLM call per chunk.

---

## 2. Ingest, snapshots and log writes (`bench_persistence.py`)

**Setup:** 50,000 nodes and 100,000 edges through the public API.

### Ingest

| Operation | µs/op |
|---|---|
| `add_node` | 20.6 |
| `add_edge` | 22.5 |
| `merge_node` (existing node, conflicting value) | 14.7 |

Ingest runs at roughly 45,000 to 70,000 operations a second. An LLM extraction takes seconds per chunk, so the database isn't the bottleneck. These numbers include returning a copy of every result (see section 5).

### Saving and opening

| Step | Time |
|---|---|
| `checkpoint()` (write the whole graph) | 1.57 s |
| `SproutDB(path)` (read, restore, rebuild indexes) | 2.29 s |
| Snapshot size | 35.5 MB |

Where opening spends its time, per node or edge:

| Load path | µs/object |
|---|---|
| Parse with Pydantic validation | 4.49 |
| Parse with `json.loads`, no validation | 3.82 |
| Insert through the index (re-runs vote seeding) | 15.46 |
| Seeding votes alone (`merge_props` from empty) | 3.65 |
| Restoring saved vote counts instead | 1.59 |

**Decision:** restore saved counts directly into storage instead of re-inserting through the index (about 4x cheaper per object), and keep validation on load, since it costs well under a microsecond per object on top of plain parsing. Pickle was rejected as the format because loading a pickle can run code.

### Log write cost (one ~250-byte record)

| Write mode | µs/record |
|---|---|
| Encode (`json.dumps` of a dict) | 1.96 |
| Encode (`model_dump_json`) | 2.76 |
| Buffered write | 0.15 |
| Flush every record (survives a process crash) | 2.76 |
| fsync every 1,000 records | 0.27 |
| fsync every record (survives power loss) | 33.4 |

**Decision:** flush every record and fsync every N records by default (`"normal"`); fsync every record only on request (`"full"`).

---

## 3. The write-ahead log, with real records (`bench_wal.py`)

**Setup:** 20,000 operations (per chunk: two `merge_node`, one `add_edge`, one `update_node_props`). The log is simulated inside `_run` exactly where it will go: check, write the record, apply. Records are the real operation models.

| Durability | µs/op | vs no log |
|---|---|---|
| No log | 14.8 | 1.00x |
| Buffered | 18.7 | 1.26x |
| `"normal"` (flush each, fsync every 1,000) | 23.4 | 1.58x |
| `"full"` (fsync each) | 53.7 | 3.63x |

| Record | Count | Average size |
|---|---|---|
| `merge_node` | 10,000 | 168 bytes |
| `add_edge` | 5,000 | 241 bytes |
| `update_props` | 5,000 | 137 bytes |

- Encoding a record: 2.5 µs. Decoding: 2.9 µs.
- **Replay: 11.0 µs per record**, so a log of 50,000 records adds about 0.55 s to opening a database.
- Replaying into a fresh database with a **different namespace** rebuilds identical storage and indexes. Records don't depend on the namespace, as designed.

**Decisions:**
- Order is check, log, apply: an operation that fails its checks never reaches the log. (An earlier comparison found this costs the same as apply-then-log when the checks run once.)
- `"normal"` durability by default: about 9 µs per operation on top of ingest. The ratio looks higher than before only because ingest itself got faster.
- Checkpoint every 50,000 records by default, so replay never adds much more than half a second to opening.

---

## 4. Would a CSR read accelerator help? (one-off measurement)

**Setup:** 50,000 nodes, 150,000 edges, `subgraph` at depth 2 from 200 random seeds (about 41 nodes per result).

| Step of `subgraph` | Time | Share |
|---|---|---|
| Breadth-first walk | 0.019 ms | 2% |
| Collecting edges between the nodes | 0.105 ms | 13% |
| Copying the result for the caller | 0.69 ms | 85% |
| **Total** | **0.82 ms** | |

A pure-Python CSR walk (flat offset and neighbor arrays) was 2.15x faster than the dict walk, but the walk is only 2% of the call, so it would save about 1%. Building it took 0.18 s, and it goes stale on every write.

**Decision:** no CSR. It only pays off for algorithms that walk most of the graph, like PageRank, which isn't SproutDB's use.

---

## 5. The cost of returning copies

Every node, edge and subgraph `SproutDB` returns is a copy, so changing a result can never change the database. Only `props` can be changed in place (ids, names, labels and relation types are immutable), so only `props` is copied, with a pickle round trip. That's safe because SproutDB only unpickles bytes it has just produced from validated JSON data.

Ways to copy one node:

| Method | µs |
|---|---|
| `model_copy(deep=True)` (before) | 6.9 |
| `model_copy` with a `deepcopy` of `props` | 3.9 |
| **`model_copy` with a pickle round trip of `props` (now)** | **2.8** |
| Pickling the whole model | 7.0 |

Before and after switching (50,000 nodes, 100,000 edges):

| Call | Deep copy (before) | Pickled props (now) |
|---|---|---|
| `get_node` | 6.6 µs | 3.0 µs |
| `subgraph` at depth 2 | 0.48 ms (0.41 ms copying) | 0.22 ms (0.17 ms copying) |
| `list_nodes` over 50,000 nodes | 0.33 s | 0.16 s |
| `list_edges` over 100,000 edges | 1.31 s | 0.49 s |
| Ingest workload from section 3 | 20.7 µs/op | 14.8 µs/op |

Returning nothing at all would make ingest about 11.6 µs/op, so copying now costs about 3 µs per write.

---

## 6. Earlier one-off measurements

Measured on other days without a script, so not directly comparable with the numbers above:

| Question | Result | When |
|---|---|---|
| UUID keys vs name keys | UUID keys cost about 1.04x per lookup; mapping UUIDs to integer indices first was 7x slower | July 2026 storage redesign |
| Strict vs lax prop validation (100,000 models) | strict 0.16 s, lax 0.29 s, plain dict 0.07 s | 2026-12-18 |
| Long text in props | a 4.8 KB text prop made a 9.9 KB snapshot, because vote counts keep every value seen; keep chunk text outside the graph | 2026-12-20 |

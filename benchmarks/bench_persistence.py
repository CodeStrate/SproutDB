"""Costs that decide the persistence design: ingest speed today, WAL write modes, snapshot load paths.

Run: uv run python benchmarks/bench_persistence.py
"""

import json
import os
import random
import tempfile
import time
from collections import Counter
from uuid import uuid4

from sproutdb.utils import namespace as ns

_tmp = tempfile.mkdtemp()
ns.NAMESPACE_FILE = os.path.join(_tmp, "ns")
open(ns.NAMESPACE_FILE, "w").write(str(uuid4()))
ns.get_ns_uuid.cache_clear()

from sproutdb.engine import engine as eng  # noqa: E402

eng.SPROUTDB_DIR, eng.NAMESPACE_FILE = _tmp, ns.NAMESPACE_FILE

from sproutdb import Edge, Node, SproutDB  # noqa: E402
from sproutdb.graph import GraphIndex, GraphStorage  # noqa: E402
from sproutdb.utils import merge_props  # noqa: E402

N_NODES, N_EDGES = 50_000, 100_000
rng = random.Random(7)


def timed(label, fn, n):
    t = time.perf_counter()
    out = fn()
    dt = time.perf_counter() - t
    print(f"  {label:58s} {dt:7.3f}s  {dt / n * 1e6:8.2f} µs/op")
    return out


def props():
    return {"description": ["extracted description " * 3], "chunk_ids": [rng.randint(0, 9999)], "type": "Org"}


print(f"== 1. Ingest through SproutDB today ({N_NODES} nodes, {N_EDGES} edges)")
db = SproutDB()
nodes = timed("add_node", lambda: [db.add_node(f"e{i}", "Org", props()) for i in range(N_NODES)], N_NODES)
timed(
    "add_edge",
    lambda: [db.add_edge(rng.choice(nodes).id, rng.choice(nodes).id, "rel", {"w": 1}) for _ in range(N_EDGES)],
    N_EDGES,
)
timed(
    "merge_node (existing, conflicting scalar)",
    lambda: [db.merge_node(f"e{i}", "Org", {"type": "Company", "chunk_ids": [i]}) for i in range(N_NODES)],
    N_NODES,
)

print("\n== 2. WAL record encoding")
sample = nodes[0]
rec = {"seq": 1, "op": "update_node_props", "id": str(sample.id), "props": props()}
timed("json.dumps(dict record)", lambda: [json.dumps(rec) for _ in range(N_EDGES)], N_EDGES)
timed("Node.model_dump_json()", lambda: [sample.model_dump_json() for _ in range(N_EDGES)], N_EDGES)

print("\n== 3. WAL append durability modes (~250-byte records)")
line = (json.dumps(rec) + "\n").encode()


def append(n, mode, every=1000):
    path = os.path.join(tempfile.mkdtemp(), "wal.jsonl")
    with open(path, "ab", buffering=1 << 16) as f:
        for i in range(n):
            f.write(line)
            if mode in ("flush", "fsync") or (mode == "batch" and (i + 1) % every == 0):
                f.flush()
            if mode == "fsync" or (mode == "batch" and (i + 1) % every == 0):
                os.fsync(f.fileno())
        f.flush()
        os.fsync(f.fileno())


timed("buffered (OS write only at buffer fill / close)", lambda: append(N_EDGES, "buffered"), N_EDGES)
timed("flush every record (survives process crash)", lambda: append(N_EDGES, "flush"), N_EDGES)
timed("fsync every 1000 records", lambda: append(N_EDGES, "batch"), N_EDGES)
timed("fsync EVERY record (survives power loss) [2k sample]", lambda: append(2_000, "fsync"), 2_000)

print("\n== 4. Snapshot load paths (nodes + edges from JSON)")
node_json = [n.model_dump_json() for n in nodes]
edge_objs = [e for by_dst in db.store._succ.values() for by_rel in by_dst.values() for e in by_rel.values()]
edge_json = [e.model_dump_json() for e in edge_objs]
counts_json = [json.dumps({"type": {'"Org"': 1}}) for _ in nodes]
NE = len(node_json) + len(edge_json)

timed(
    "Node/Edge.model_validate_json (validated)",
    lambda: ([Node.model_validate_json(s) for s in node_json], [Edge.model_validate_json(s) for s in edge_json]),
    NE,
)
timed(
    "json.loads + model_construct (no validation)",
    lambda: (
        [Node.model_construct(**json.loads(s)) for s in node_json],
        [Edge.model_construct(**json.loads(s)) for s in edge_json],
    ),
    NE,
)
parsed_nodes = [Node.model_validate_json(s) for s in node_json]
parsed_edges = [Edge.model_validate_json(s) for s in edge_json]


def insert_via_index():
    ix = GraphIndex(GraphStorage())
    for n in parsed_nodes:
        ix.add_node(n.model_copy())
    for e in parsed_edges:
        ix.add_edge(e.model_copy())


timed("insert through GraphIndex.add_* (re-seeds votes)", insert_via_index, NE)
timed(
    "merge_props({}, props) alone (the re-seeding part)",
    lambda: [merge_props({}, n.props, {}, set()) for n in parsed_nodes],
    len(parsed_nodes),
)
timed(
    "json.loads(saved counts) instead (restore part)",
    lambda: [{tuple(k.split(".")): Counter(v) for k, v in json.loads(c).items()} for c in counts_json],
    len(counts_json),
)

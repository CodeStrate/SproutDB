<div align="center">
  <img src="https://raw.githubusercontent.com/CodeStrate/SproutDB/main/assets/logo.png#gh-light-mode-only" alt="SproutDB" width="360" />
  <img src="https://raw.githubusercontent.com/CodeStrate/SproutDB/main/assets/logo-dark.png#gh-dark-mode-only" alt="SproutDB" width="360" />

  <br /><br />

  <img src="https://raw.githubusercontent.com/CodeStrate/SproutDB/main/assets/banner.png" alt="An embedded graph database engine that grows inside your app." width="960" />

  <p>SproutDB is a small, embedded property graph for Python,<br />built for knowledge graphs and GraphRAG.</p>

  <p><a href="#install"><b>Install</b></a> · <a href="#quickstart"><b>Quickstart</b></a> · <a href="#loading-csv-files"><b>Loading CSV files</b></a> · <a href="#upgrading"><b>Upgrading</b></a></p>
</div>

---

The usual graph option for GraphRAG, Neo4j, is a server to run and a query language to learn, and Kùzu, the embedded database that inspired this project, was archived in October 2025. SproutDB aims to be as easy to pick up as SQLite or ChromaDB: `pip install`, import it, and keep the database in a folder. It merges the repeated, slightly different mentions an LLM extracts into single nodes, and returns any node's neighborhood as plain text ready for a prompt. It's pure Python, with two dependencies: Pydantic and filelock.

SproutDB is in alpha: the API can still change between minor versions. See [Limitations](#limitations) before relying on it.

## Install

```bash
pip install sproutdb
```

Requires Python 3.11+.

## Quickstart

```python
from sproutdb import SproutDB

with SproutDB(path="my_kg") as db:
    acme = db.merge_node("Acme Corp", "Org", {"industry": "manufacturing", "chunk_ids": [1]})
    alice = db.merge_node("Alice", "Person", {"chunk_ids": [1]})
    db.add_edge(alice.id, acme.id, "ceo_of", {"chunk_ids": [1]})

    # chunk 7 mentions the same company again
    db.merge_node("acme corp ", "Org", {"chunk_ids": [7]})

# later, or in another process
db = SproutDB(path="my_kg")
org = db.find_node("ACME CORP")
print(org.props)
# {'industry': 'manufacturing', 'chunk_ids': [1, 7]}

print("\n".join(db.subgraph([org.id]).to_triples()))
# Alice (Person) -[ceo_of]-> Acme Corp (Org)
```

## Nodes and edges

```python
from sproutdb import SproutDB

db = SproutDB()  # in-memory: nothing is written to disk

alice = db.add_node("Alice", "Person", {"age": 30})
acme = db.add_node("Acme", "Company")
db.add_edge(alice.id, acme.id, "works_at", {"since": 2021})

db.get_node(alice.id).name            # 'Alice'
db.find_nodes("alice")                # ignores case, see "How names match"
db.get_edge(alice.id, "works_at", acme.id).props   # {'since': 2021}
db.list_nodes(), db.list_edges()      # everything, as lists

db.remove_edge(alice.id, "works_at", acme.id)
db.remove_node(acme.id)               # also removes every edge touching it
```

Nodes are identified by UUID, so two people named Alice stay two nodes. Edges are identified by source, relation and destination, so two nodes can share several relations. Props must be JSON-compatible; dates, sets and other types are rejected when added.

Every node, edge and subgraph you get back is a copy. Changing it doesn't change the database; use the update, set and remove methods for that.

```python
node = db.get_node(alice.id)
node.props["age"] = 99           # changes only this copy
db.get_node(alice.id).props      # {'age': 30}
```

Copying costs about 3 µs for a single node, but `list_nodes()` and `list_edges()` copy the whole graph on every call (about 0.16 s for 50k nodes), so prefer `find_nodes`, `get_nodes_by_label` or `subgraph` on large graphs.

## Merging repeated mentions

`merge_node(name, label, props)` finds a node by name and label, creating it if needed. Small differences in the name are ignored (see [How names match](#how-names-match)). Props are merged by type: lists gain new items, dicts merge key by key, and any other value goes to a majority vote, with ties keeping the current value. Re-adding an existing edge merges its props the same way.

```python
from sproutdb import SproutDB

db = SproutDB()
db.merge_node("Acme Corp", "Org", {"founded": 2015, "chunk_ids": [1]})
db.merge_node("acme corp", "Org", {"founded": 2016, "chunk_ids": [4]})   # 1 vs 1: tie keeps 2015
node = db.merge_node("Acme Corp", "Org", {"founded": 2015, "chunk_ids": [9]})

print(node.props)
# {'founded': 2015, 'chunk_ids': [1, 4, 9]}
```

On simulated extraction data with 30% wrong values in one field, voting ended on the right value for 87.4% of entities, against 83.8% for keeping the latest value. That data is generated, not from a real LLM; the [benchmarks](https://github.com/CodeStrate/SproutDB/blob/main/benchmarks/README.md) explain the setup.

Use lists for things that accumulate, like source chunk ids, and plain values for facts with one right answer. `update_node_props` and `update_edge_props` follow the same rules. To correct a value by hand, `set_node_prop` and `set_edge_prop` replace it and pin it against later merges.

```python
from sproutdb import SproutDB

db = SproutDB()
node = db.merge_node("Acme Corp", "Org", {"founded": 2016})
db.set_node_prop(node.id, "founded", 2015)               # pinned
db.set_node_prop(node.id, ("address", "city"), "SF")     # nested path

for _ in range(5):
    db.update_node_props(node.id, {"founded": 2016})     # outvoted, but pinned

print(db.get_node(node.id).props)
# {'founded': 2015, 'address': {'city': 'SF'}}
```

Pass `pin=False` to replace a value without pinning it, so later merges can still outvote it. It doesn't remove a pin that's already there.

`pin_node_prop` pins the current value as it is, and `unpin_node_prop` lets merges change it again. Votes keep being counted while a path is pinned, so after unpinning, the next merge goes with the majority, including every vote cast while it was pinned. Pass `revote=True` to apply that majority straight away.

```python
from sproutdb import SproutDB

db = SproutDB()
node = db.merge_node("Acme Corp", "Org", {"founded": 2015})
db.pin_node_prop(node.id, "founded")

for _ in range(3):
    db.update_node_props(node.id, {"founded": 2016})     # counted, but pinned

db.unpin_node_prop(node.id, "founded", revote=True)
print(db.get_node(node.id).props)
# {'founded': 2016}
```

Lists and dicts can be pinned too, which stops them growing: a pinned `chunk_ids` stops recording new sources. Unpinning only removes the pin on that exact path. The edge versions are `pin_edge_prop`, `unpin_edge_prop` and `set_edge_prop`.

### How names match

`merge_node`, `find_node`, `find_nodes` and CSV loading compare a simplified form of the name. The node keeps the name it was first stored with.

| Ignored | These match |
|---|---|
| Case and extra spaces | `Acme Corp`, `acme  corp ` |
| Commas and periods, except periods between digits | `Acme, Inc.`, `Acme Inc` |
| Hyphens inside a name, and underscores | `Jean-Luc`, `jean_luc`, `Jean Luc` |
| Curly or straight quotes, and quotes or brackets around the name | `“Acme”`, `Acme` |
| Unicode variants of the same text | `Ａｃｍｅ`, `Acme` |

`GPT-3.5` and `GPT-35` stay different, and so do `-5` and `5`. A name made only of ignored characters, like `...`, is rejected.

There is no fuzzy matching or alias support yet: `Acme`, `Acme Corp` and `Acme Corporation` are three nodes. Settle on one form before adding them, for example in your extraction prompt.

Labels must match exactly, so Mercury the planet and Mercury the element stay separate.

## Loading CSV files

`ingest_csv` loads nodes and edges from files with [Neo4j import headers](https://neo4j.com/docs/operations-manual/current/import/). Node files need an `:ID`, a `:LABEL` and a name column; relation files need `:START_ID`, `:END_ID` and `:TYPE`.

`people.csv`

```csv
personId:ID(Person),name,age:int,:LABEL
1,Alice,30,Person
2,Bob,,Person
```

`orgs.csv`

```csv
orgId:ID(Org),name,:LABEL
1,Acme Corp,Org
```

`works.csv`

```csv
:START_ID(Person),:END_ID(Org),:TYPE,since:int
1,1,ceo_of,2019
2,1,works_at,2021
```

```python
from sproutdb import SproutDB

db = SproutDB()
result = db.ingest_csv("people.csv", "orgs.csv", "works.csv")

print(result.nodes_created, result.edges_created)
# 3 2
alice = db.get_node(result.ids[("Person", "1")])    # ids maps (id space, id) to the node's UUID
print(alice.props)
# {'personId': '1', 'age': 30}
```

- **All or nothing:** every file is read and checked first, and one bad row means nothing is loaded.
- **Pass relation files together with their node files**, in any order. Ids from the files aren't remembered after the call.
- **Id spaces**, the part in brackets, keep person `1` and org `1` apart. Without them, ids are shared across all files in the call.
- **Names:** nodes merge by name and label as in `merge_node`, including with nodes already in the database. Use `name_column="title"` if the name is in another column; it applies to every node file in the call.
- **Types:** `string` (the default), `int`, `long`, `float`, `double`, `boolean`, and lists such as `int[]`, separated by `;`. A `chunk_ids:int[]` column links rows to their source chunks. Empty cells are left out.
- Files must be UTF-8.

Loading the same files again adds no duplicates, but each load counts as another vote for its values.

## Retrieval

```python
from sproutdb import SproutDB

chunks = {
    1: "Alice has been CEO of Acme Corp since 2019.",
    2: "Acme Corp makes Widget X.",
    3: "Bob joined Acme Corp as an engineer.",
}

db = SproutDB()
acme = db.add_node("Acme Corp", "Org", {"chunk_ids": [1, 2, 3]})
alice = db.add_node("Alice", "Person", {"chunk_ids": [1]})
bob = db.add_node("Bob", "Person", {"chunk_ids": [3]})
widget = db.add_node("Widget X", "Product", {"chunk_ids": [2]})
db.add_edge(alice.id, acme.id, "ceo_of", {"chunk_ids": [1]})
db.add_edge(bob.id, acme.id, "works_at", {"chunk_ids": [3]})
db.add_edge(acme.id, widget.id, "makes", {"chunk_ids": [2]})

sg = db.subgraph([acme.id], depth=1, direction="both", max_nodes=50)
print("\n".join(sg.to_triples()))
# Acme Corp (Org) -[makes]-> Widget X (Product)
# Alice (Person) -[ceo_of]-> Acme Corp (Org)
# Bob (Person) -[works_at]-> Acme Corp (Org)

leaders = db.subgraph([acme.id], direction="in", relation_type="ceo_of")
print("\n".join(leaders.to_triples()))
# Alice (Person) -[ceo_of]-> Acme Corp (Org)

sources = [chunks[c] for c in sg.chunk_ids()]   # the passages behind those facts
```

`subgraph` walks `depth` hops from one or more nodes, along outgoing edges, incoming edges, or both, optionally following a single `relation_type`. The walk is breadth-first, so `max_nodes` keeps the closest nodes, and the starting nodes are always kept. `to_triples()` prints one line per edge, plus a line for any node with no edges, so starting nodes never drop out of the prompt.

`chunk_ids()` collects the `chunk_ids` lists from the subgraph's nodes and edges, closest nodes first and without duplicates, so the facts and the passages they came from can go into the same prompt. SproutDB stores the ids, not the text: keep chunk text in your own store, since long strings in props are kept once per version for voting. Pass `key=` if your props use a different name.

`bfs` and `shortest_path` are also available. With a `weight_key`, `shortest_path` uses Dijkstra on that edge prop, counting a missing weight as 1; weights must be non-negative numbers. Both raise `NodeNotFoundError` for an unknown node, and `shortest_path` returns `[]` when there's no path.

## Persistence

```python
from sproutdb import SproutDB

db = SproutDB()                 # in-memory only

db = SproutDB(path="my_kg")     # opens my_kg/, creating it if needed
db.add_node("Alice", "Person")  # already in my_kg/wal.jsonl when this returns
db.checkpoint()                 # writes my_kg/snapshot.json and empties the log
db.close()                      # checkpoints and releases the folder
```

Every write goes to a write-ahead log before it changes the graph. Opening a database loads the last snapshot and replays the log, so a crash doesn't lose finished writes. Snapshots are saved atomically, so a crash during a save keeps the previous one.

Paths can be strings or `pathlib.Path`, are resolved once when the database opens, and `~` expands to your home directory. With 50k nodes and 100k edges, a checkpoint takes about 1.6 s and opening about 2.3 s.

### Undoing a failed block

A `with` block on a database with a path saves when it exits cleanly. If it raises, its writes are undone and the database closes, so a failed ingest can be rerun without counting chunks twice.

```python
from sproutdb import SproutDB

try:
    with SproutDB(path="my_kg") as db:
        db.merge_node("Widget X", "Product")
        raise RuntimeError("extraction failed")
except RuntimeError:
    pass

with SproutDB(path="my_kg") as db:
    print(db.find_nodes("Widget X"))
    # []
```

Calling `checkpoint()` inside the block keeps everything up to that point. If the process is killed, the writes that finished are kept, because nothing was left running to undo them. An in-memory database keeps its writes when a block fails.

### Options

| Option | Default | Meaning |
|---|---|---|
| `durability` | `"normal"` | `"normal"` survives your program crashing, but a power cut or system crash can lose the latest writes. `"full"` syncs every write to disk, and writes take about twice as long. |
| `checkpoint_every` | `50_000` | Checkpoint after this many writes, so the log stays short. `0` turns it off. It never runs inside a `with` block. |

One `ingest_csv` call is one write for both options. If an automatic checkpoint fails, for example on a full disk, you get a `CheckpointFailedWarning`; the writes are still in the log.

Only one `SproutDB` can have a folder open at a time. Opening it again, from this process or another, raises `DatabaseLockedError`. The lock is released on `close()` or when the process ends, even after a crash.

## Errors

All exceptions subclass `sproutdb.SproutDBError`. A failed call changes nothing.

- `NodeNotFoundError`, `EdgeNotFoundError`: no such node or edge (also `KeyError`).
- `AmbiguousNodeNameError`: a name matched several nodes; `.matches` lists them.
- `PropPinnedError`: `set_*_prop` would replace a value with pinned paths inside it (also `ValueError`).
- `PropNotFoundError`: `pin_*_prop` on a path that doesn't exist (also `KeyError`).
- `PropNotPinnedError`: `unpin_*_prop` on a path that isn't pinned; `.pinned_below` lists pins inside it (also `KeyError`).
- `NegativeWeightError`, `InvalidWeightError`: `shortest_path` reached a negative or non-numeric weight (also `ValueError`).
- `SnapshotError`: the snapshot is damaged, from another database, or an unsupported version.
- `WALError`: the log is damaged; `.line` or `.seq` says where. A half-written last line from a crash is repaired on opening and isn't an error.
- `DatabaseLockedError`: the folder is already open.
- `IngestError`: base class for the loading errors, all raised before anything is stored:
  - `NoFilesError`: `ingest_csv` was called without paths (also `ValueError`).
  - `IngestFileError`: a bad header or row; `.path`, `.line` and `.reason` say where and why (also `ValueError`).
  - `UnknownKeyError`: a relation uses an id that none of the files define (also `KeyError`).
  - `KeyConflictError`: one id has two different names or labels (also `ValueError`).

Warnings subclass `sproutdb.SproutDBWarning`, so `warnings.filterwarnings("ignore", category=SproutDBWarning)` silences them all:

- `AlreadyPinnedWarning`: the path was already pinned; nothing changed.
- `PinsRemainingWarning`: the path was unpinned, but paths inside it are still pinned.
- `CheckpointFailedWarning`: an automatic checkpoint failed; the writes are still in the log.

## Performance

On an Apple M5 with 50k nodes and 100k edges, adding a node in memory takes about 20 µs, `get_node` about 3 µs, and a two-hop `subgraph` about 0.2 ms. With a path, the log makes writes about 1.6 times as slow, or 3.6 times with `durability="full"`. [benchmarks/README.md](https://github.com/CodeStrate/SproutDB/blob/main/benchmarks/README.md) has the full numbers and the scripts to reproduce them.

## Upgrading

### From 0.2

Databases made with 0.2 open as they are. Don't go back to 0.2 afterwards: it ignores the write-ahead log, so writes since the last checkpoint would be missing.

- Name matching ignores more, such as hyphens, commas and periods. Two stored nodes that used to differ, like `Acme-Corp` and `Acme Corp`, now match the same name, so `find_node` raises `AmbiguousNodeNameError`, and so does `merge_node` if they share a label. Nodes are never merged for you: remove one, or use its id.
- A `with` block that raises undoes its writes, and the database is closed afterwards.
- A folder can only be open once at a time.
- Using a closed database for writes raises `ValueError`.

### From 0.1

- Returned nodes, edges and subgraphs are copies. Code that changed a returned object to change the database must use `update_*_props` or `set_*_prop` instead.
- `db.store` and `db.index` are private. Use the methods on `SproutDB` instead.
- `bfs` and `shortest_path` raise `NodeNotFoundError` for an unknown node instead of returning `[]`.
- `shortest_path` raises `InvalidWeightError` for a weight that isn't a number, where 0.1 failed with a `TypeError` or treated `True` as 1.

## Limitations

- Not thread-safe: use one thread, or put your own lock around every call.
- One process at a time per folder, readers included.
- The whole graph lives in memory.
- No fuzzy name matching or aliases, and no query language.
- CSV is the only file format `ingest_csv` or any other loader reads so far.

## Development

```bash
uv sync
uv run pytest
uv run ruff check . && uv run ruff format .
```

## License

MIT

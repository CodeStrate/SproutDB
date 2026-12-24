<div align="center">
  <img src="https://raw.githubusercontent.com/CodeStrate/SproutDB/main/assets/logo.png#gh-light-mode-only" alt="SproutDB" width="360" />
  <img src="https://raw.githubusercontent.com/CodeStrate/SproutDB/main/assets/logo-dark.png#gh-dark-mode-only" alt="SproutDB" width="360" />

  <br /><br />

  <img src="https://raw.githubusercontent.com/CodeStrate/SproutDB/main/assets/banner.png" alt="An embedded graph database engine that grows inside your app." width="960" />

  <p>SproutDB is a small, embedded property graph for Python,<br />built for knowledge graphs and GraphRAG.</p>

  <p><a href="#install"><b>Install</b></a> · <a href="#quickstart"><b>Quickstart</b></a> · <a href="#upgrading-from-01"><b>Upgrading from 0.1</b></a></p>
</div>

---

The usual graph option for GraphRAG, Neo4j, is a server to run and a query language to learn, and Kùzu, the embedded database that inspired this project, was archived in October 2025. SproutDB aims to be as easy to pick up as SQLite or ChromaDB: `pip install`, import it, and keep the database in a folder. It merges the repeated, slightly different mentions an LLM extracts into single nodes, and returns any node's neighborhood as plain text ready for a prompt. It's pure Python, with Pydantic as its only dependency (as of v0.2, subject to change).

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
db.find_nodes("alice")                # case- and whitespace-insensitive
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

`merge_node(name, label, props)` finds a node by name and label, ignoring case and extra spaces, creating it if needed. Props are merged by type: lists gain new items, dicts merge key by key, and any other value goes to a majority vote, with ties keeping the current value. Re-adding an existing edge merges its props the same way.

```python
from sproutdb import SproutDB

db = SproutDB()
db.merge_node("Acme Corp", "Org", {"founded": 2015, "chunk_ids": [1]})
db.merge_node("acme corp", "Org", {"founded": 2016, "chunk_ids": [4]})   # 1 vs 1: tie keeps 2015
node = db.merge_node("Acme Corp", "Org", {"founded": 2015, "chunk_ids": [9]})

print(node.props)
# {'founded': 2015, 'chunk_ids': [1, 4, 9]}
```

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

Labels must match exactly, so Mercury the planet and Mercury the element stay separate.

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
db = SproutDB(path="my_kg")     # opens my_kg/, loading its snapshot if there is one
db.checkpoint()                 # writes my_kg/snapshot.json
db.close()                      # checkpoints

with SproutDB(path="my_kg") as db:
    ...                         # saved when the block exits cleanly
```

Paths can be strings or `pathlib.Path`, are resolved once when the database opens, and `~` expands to your home directory. Saves are atomic, so a crash mid-save keeps the previous snapshot. A `with` block only saves on a clean exit, so a failed ingest can be rerun without counting chunks twice. With 50k nodes and 100k edges, a checkpoint takes about 1.6 s and opening about 2.3 s.

## Errors

All exceptions subclass `sproutdb.SproutDBError`. A failed call changes nothing.

- `NodeNotFoundError`, `EdgeNotFoundError`: no such node or edge (also `KeyError`).
- `AmbiguousNodeNameError`: a name matched several nodes; `.matches` lists them.
- `PropPinnedError`: `set_*_prop` would replace a value with pinned paths inside it (also `ValueError`).
- `PropNotFoundError`: `pin_*_prop` on a path that doesn't exist (also `KeyError`).
- `PropNotPinnedError`: `unpin_*_prop` on a path that isn't pinned; `.pinned_below` lists pins inside it (also `KeyError`).
- `NegativeWeightError`, `InvalidWeightError`: `shortest_path` reached a negative or non-numeric weight (also `ValueError`).
- `SnapshotError`: the snapshot is damaged, from another database, or an unsupported version.

Warnings subclass `sproutdb.SproutDBWarning`, so `warnings.filterwarnings("ignore", category=SproutDBWarning)` silences them all:

- `AlreadyPinnedWarning`: the path was already pinned; nothing changed.
- `PinsRemainingWarning`: the path was unpinned, but paths inside it are still pinned.

## Performance

On an Apple M5 with 50k nodes and 100k edges, adding a node takes about 20 µs, `get_node` about 3 µs, and a two-hop `subgraph` about 0.2 ms. [benchmarks/README.md](benchmarks/README.md) has the full numbers and the scripts to reproduce them.

## Upgrading from 0.1

- Returned nodes, edges and subgraphs are copies. Code that changed a returned object to change the database must use `update_*_props` or `set_*_prop` instead.
- `db.store` and `db.index` are private. Use the methods on `SproutDB` instead.
- `bfs` and `shortest_path` raise `NodeNotFoundError` for an unknown node instead of returning `[]`.
- `shortest_path` raises `InvalidWeightError` for a weight that isn't a number, where 0.1 failed with a `TypeError` or treated `True` as 1.

## Limitations

- No write-ahead log yet: changes after the last `checkpoint()` are lost on a crash.
- One writer per directory; there's no lock.
- The whole graph lives in memory.

## Development

```bash
uv sync
uv run pytest
uv run ruff check . && uv run ruff format .
```

## License

MIT

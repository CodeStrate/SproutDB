"""Build a tiny knowledge graph, save it, open it again and print it as text."""

import tempfile
from pathlib import Path

from sproutdb import SproutDB

folder = Path(tempfile.mkdtemp()) / "my_kg"

# The with block saves the database when it ends without an error.
with SproutDB(path=folder) as db:
    acme = db.merge_node("Acme Corp", "Org", {"industry": "manufacturing", "chunk_ids": [1]})
    alice = db.merge_node("Alice", "Person", {"chunk_ids": [1]})
    db.add_edge(alice.id, acme.id, "ceo_of", {"chunk_ids": [1]})

    # Chunk 7 mentions the same company, spelled a little differently.
    db.merge_node("acme corp ", "Org", {"chunk_ids": [7]})

# Later, or in another process.
with SproutDB(path=folder) as db:
    org = db.find_node("ACME CORP")
    print(org.name, org.props)
    print("\n".join(db.subgraph([org.id]).to_triples()))

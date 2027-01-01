"""From CSV files of entities and relations to a prompt with facts and sources.

The files use Neo4j import headers. Their chunk_ids column points into CHUNKS.
"""

from pathlib import Path

from sproutdb import SproutDB

HERE = Path(__file__).parent

CHUNKS = {
    1: "Acme Corp was founded in 2015 and is run by Alice Chen.",
    2: "ACME CORP, founded in 2015, makes the Widget X sensor.",
    3: "Acme Corp. (est. 2016) hired Bob Diaz as an engineer.",
    4: "Bob Diaz designed Widget X. Globex resells it in Europe.",
}

db = SproutDB()

# Load: mentions are merged, facts are voted on, relations are connected.
result = db.ingest_csv(HERE / "entities.csv", HERE / "relations.csv")
print(f"{result.nodes_created} nodes from {result.nodes_created + result.nodes_merged} mentions")
print(db.find_node("Acme Corp").props)

# Retrieve: what the graph knows around one entity, and where it was said.
around = db.subgraph([db.find_node("Widget X").id])
facts = "\n".join(around.to_triples())
passages = "\n".join(f"[{c}] {CHUNKS[c]}" for c in around.chunk_ids())

print(f"""
Facts:
{facts}

Passages:
{passages}

Question: Who designed Widget X?""")

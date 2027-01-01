"""Load two node files and one relation file, then load them again."""

from pathlib import Path

from sproutdb import IngestFileError, SproutDB, UnknownKeyError

HERE = Path(__file__).parent
FILES = [HERE / "people.csv", HERE / "orgs.csv", HERE / "works_at.csv"]


def show(result):
    print(f"nodes: {result.nodes_created} created, {result.nodes_merged} merged")
    print(f"edges: {result.edges_created} created, {result.edges_merged} merged")


db = SproutDB()

print("First load")
result = db.ingest_csv(*FILES)
show(result)

# result.ids maps (id space, id from the file) to the node's UUID.
alice = db.get_node(result.ids["Person", "1"])
acme = db.get_node(result.ids["Org", "1"])
print(alice.name, alice.props)
print("\n".join(db.subgraph([acme.id]).to_triples()))

print("\nSecond load of the same files")
show(db.ingest_csv(*FILES))

print("\nRelations without their node files")
try:
    db.ingest_csv(HERE / "works_at.csv")
except UnknownKeyError as e:
    print("UnknownKeyError:", e)

print("\nWrong name column")
try:
    db.ingest_csv(HERE / "orgs.csv", name_column="title")
except IngestFileError as e:
    print(f"IngestFileError in {Path(e.path).name}, line {e.line}")
    print(e.reason)

"""A with block that fails leaves the saved database as it was."""

import tempfile
from pathlib import Path

from sproutdb import SproutDB

folder = Path(tempfile.mkdtemp()) / "my_kg"


def names():
    with SproutDB(path=folder) as db:
        return sorted(node.name for node in db.list_nodes())


with SproutDB(path=folder) as db:
    db.merge_node("Acme Corp", "Org")
print("saved:", names())

try:
    with SproutDB(path=folder) as db:
        db.merge_node("Globex", "Org")
        raise TimeoutError("the extraction call timed out")
except TimeoutError as e:
    print("failed:", e)
print("Globex was undone:", names())

try:
    with SproutDB(path=folder) as db:
        db.merge_node("Initech", "Org")
        db.checkpoint()  # keep everything up to here
        db.merge_node("Hooli", "Org")
        raise TimeoutError("the extraction call timed out")
except TimeoutError as e:
    print("failed:", e)
print("Initech was checkpointed, Hooli was undone:", names())

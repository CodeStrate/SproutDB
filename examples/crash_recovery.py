"""Kill a process without closing the database, then open it again."""

import subprocess
import sys
import tempfile
from pathlib import Path

from sproutdb import DatabaseLockedError, SproutDB

WRITER = """
import os, sys
from sproutdb import SproutDB

db = SproutDB(path=sys.argv[1])
for i in range(3):
    db.add_node(f"Node {i}", "Example")
os._exit(1)  # no close(), no checkpoint, like a crash
"""

folder = Path(tempfile.mkdtemp()) / "my_kg"

crashed = subprocess.run([sys.executable, "-c", WRITER, str(folder)])
print("writer exited with code", crashed.returncode)
print("files:", sorted(f.name for f in folder.iterdir()))

db = SproutDB(path=folder)  # replays the log
print("recovered:", [node.name for node in db.list_nodes()])

try:
    SproutDB(path=folder)
except DatabaseLockedError:
    print("a second SproutDB can't open the folder while this one has it")

db.close()
print("after close:", sorted(f.name for f in folder.iterdir()))
print("log size:", (folder / "wal.jsonl").stat().st_size, "bytes")

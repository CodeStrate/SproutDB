import os

from pydantic import ValidationError

from sproutdb.exceptions import SnapshotError

from .schemas import Snapshot


# helper for durable renames
def _fsync_dir(path: str) -> None:
    if os.name == "nt":
        return        # Windows can't open a directory for fsync
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)

def write_snapshot(path: str, snapshot: Snapshot) -> None:
    final = os.path.join(path, "snapshot.json")
    tmp = final + ".tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(snapshot.model_dump_json())
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, final)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
    _fsync_dir(path)

def read_snapshot(path) -> Snapshot | None:
    final = os.path.join(path, "snapshot.json")
    if not os.path.exists(final):
        return None
    # note: no encoding with binary mode
    with open(final, "rb") as f:
        data = f.read()
    try:
        return Snapshot.model_validate_json(data)
    except ValidationError as ve:
        # grab the first error from error details list
        first = ve.errors()[0]
        where = "->".join(str(part) for part in first["loc"]) or "file"
        raise SnapshotError(final, f"{where}: {first['msg']}") from ve




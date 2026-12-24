import os
from uuid import UUID, uuid4


def load_or_create_namespace(path: str) -> UUID:
    """Return the namespace UUID stored in path/namespace.uuid, creating the folder and the
    file on first open. Edge ids are derived from it, so it must stay with the data.
    """
    os.makedirs(path, exist_ok=True)
    NS_FILE = os.path.join(path, "namespace.uuid")
    try:
        with open(NS_FILE, "x", encoding="utf-8") as f:
            namespace = uuid4()
            f.write(str(namespace))
            return namespace
    except FileExistsError:
        with open(NS_FILE, "r", encoding="utf-8") as f:
            return UUID(f.read().strip())

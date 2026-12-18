import os
from uuid import UUID, uuid4


def load_or_create_namespace(path: str) -> UUID:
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

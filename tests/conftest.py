from uuid import uuid4

import pytest

from sproutdb.engine import engine as engine_module
from sproutdb.utils import namespace as namespace_module


@pytest.fixture(autouse=True)
def isolated_namespace(tmp_path, monkeypatch):
    """Edge() construction without an explicit id calls get_ns_uuid()
    (see Edge._set_id in schemas.py), so tests need a valid namespace
    file without touching the project's real .sproutdb/ directory.

    engine.py imports SPROUTDB_DIR/NAMESPACE_FILE separately from
    namespace.py, so SproutDB() bootstrap needs its own patch target too.

    get_ns_uuid() is functools.cache'd, so the cache is cleared on both
    sides or the first test's namespace leaks into every later test."""
    namespace_file = tmp_path / "namespace.uuid"
    namespace_file.write_text(str(uuid4()), encoding="utf-8")
    monkeypatch.setattr(namespace_module, "NAMESPACE_FILE", str(namespace_file))
    monkeypatch.setattr(engine_module, "SPROUTDB_DIR", str(tmp_path))
    monkeypatch.setattr(engine_module, "NAMESPACE_FILE", str(namespace_file))
    namespace_module.get_ns_uuid.cache_clear()
    yield
    namespace_module.get_ns_uuid.cache_clear()

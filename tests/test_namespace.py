import os
import shutil
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

from sproutdb import Edge, SproutDB
from sproutdb.utils import load_or_create_namespace


class TestInMemory:
    def test_each_instance_gets_its_own_namespace(self):
        assert SproutDB()._namespace != SproutDB()._namespace

    def test_writes_nothing_to_disk(self, tmp_path):
        before = set(os.listdir(tmp_path))  # conftest runs each test with tmp_path as cwd
        db = SproutDB()
        a, b = db.add_node("A", "P"), db.add_node("B", "P")
        db.add_edge(a.id, b.id, "follows")
        assert set(os.listdir(tmp_path)) == before


class TestDirectoryBound:
    def test_creates_the_directory_and_namespace_file(self, tmp_path):
        path = tmp_path / "kg"
        db = SproutDB(path=str(path))
        stored = UUID((path / "namespace.uuid").read_text().strip())
        assert db._namespace == stored

    def test_reopening_the_same_path_keeps_the_namespace(self, tmp_path):
        path = str(tmp_path / "kg")
        first = SproutDB(path=path)
        first.close()
        assert SproutDB(path=path)._namespace == first._namespace

    def test_different_paths_get_different_namespaces(self, tmp_path):
        assert SproutDB(path=str(tmp_path / "a"))._namespace != SproutDB(path=str(tmp_path / "b"))._namespace

    def test_deleted_directory_is_recreated_on_reopen(self, tmp_path):
        """Regression: a functools.cache on the loader returned the old namespace
        without recreating the directory or its namespace file."""
        path = tmp_path / "kg"
        load_or_create_namespace(str(path))
        shutil.rmtree(path)
        load_or_create_namespace(str(path))
        assert (path / "namespace.uuid").exists()

    def test_tolerates_a_trailing_newline_in_the_file(self, tmp_path):
        path = tmp_path / "kg"
        path.mkdir()
        ns = uuid4()
        (path / "namespace.uuid").write_text(f"{ns}\n")
        assert load_or_create_namespace(str(path)) == ns


class TestEdgeIds:
    def test_engine_edges_use_the_database_namespace(self):
        db = SproutDB()
        a, b = db.add_node("A", "P"), db.add_node("B", "P")
        edge = db.add_edge(a.id, b.id, "follows")
        assert edge.id == uuid5(db._namespace, f"{a.id}:follows:{b.id}")

    def test_same_triple_gets_the_same_id_in_a_reopened_database(self, tmp_path):
        path = str(tmp_path / "kg")
        first = SproutDB(path=path)
        first.close()
        second = SproutDB(path=path)
        src, dst = uuid4(), uuid4()
        # same namespace + same triple must give the same id, which is what lets a
        # reopened database recognise an edge it already stored
        assert first._namespace == second._namespace
        assert uuid5(first._namespace, f"{src}:r:{dst}") == uuid5(second._namespace, f"{src}:r:{dst}")

    def test_hand_built_edges_use_a_fixed_fallback_and_need_no_file(self):
        src, dst = uuid4(), uuid4()
        e1 = Edge(src_id=src, dst_id=dst, relation_type="r")
        e2 = Edge(src_id=src, dst_id=dst, relation_type="r")
        assert e1.id == e2.id == uuid5(uuid5(NAMESPACE_URL, "sproutdb"), f"{src}:r:{dst}")

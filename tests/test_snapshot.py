import json
import os

import pytest
from pydantic import ValidationError

import sproutdb.engine.persistence.snapshot as snapshot_module
from sproutdb import SnapshotError, SproutDB, SproutDBError
from sproutdb.engine.persistence.schemas import EdgeRecord, NodeRecord, Snapshot
from sproutdb.engine.persistence.snapshot import read_snapshot, write_snapshot


def build_snapshot(db: SproutDB) -> Snapshot:
    """Snapshot of a live database, straight from storage. Stands in for checkpoint()
    until the engine builds snapshots itself."""
    st = db.store
    nodes = [NodeRecord(node=n, counts=st._node_counts[i], pins=st._node_pins[i]) for i, n in st._nodes.items()]
    edges = []
    for by_dst in st._succ.values():
        for by_rel in by_dst.values():
            for e in by_rel.values():
                key = (e.src_id, e.relation_type, e.dst_id)
                edges.append(EdgeRecord(edge=e, counts=st._edge_counts[key], pins=st._edge_pins[key]))
    return Snapshot(format="sproutdb-snapshot", version=1, namespace=db._namespace, nodes=nodes, edges=edges)


@pytest.fixture
def populated():
    db = SproutDB()
    openai = db.add_node("OpenAI", "Org", {"type": "Org", "address": {"city": "SF"}, "chunk_ids": [1]})
    sam = db.add_node("Sam", "Person")
    db.merge_node("openai", "Org", {"type": "Company", "chunk_ids": [7]})  # 1-1 tie, list union
    db.set_node_prop(openai.id, ("address", "city"), "San Francisco")  # pinned
    db.add_edge(sam.id, openai.id, "ceo_of", {"since": 2019})
    db.add_edge(sam.id, openai.id, "founded")  # parallel relation
    db.add_edge(openai.id, openai.id, "self")  # self-loop
    return db


@pytest.fixture
def snap_dir(tmp_path):
    path = tmp_path / "kg"
    path.mkdir()
    return str(path)


def snapshot_file(path: str) -> str:
    return os.path.join(path, "snapshot.json")


class TestRoundTrip:
    def test_missing_file_returns_none(self, snap_dir):
        assert read_snapshot(snap_dir) is None

    def test_write_then_read_is_identical(self, snap_dir, populated):
        snap = build_snapshot(populated)
        write_snapshot(snap_dir, snap)
        assert read_snapshot(snap_dir) == snap

    def test_counts_and_pins_come_back_with_their_types(self, snap_dir, populated):
        write_snapshot(snap_dir, build_snapshot(populated))
        back = read_snapshot(snap_dir)
        record = next(r for r in back.nodes if r.node.name == "OpenAI")
        assert record.counts[("type",)] == {'"Org"': 1, '"Company"': 1}
        assert ("address", "city") in record.pins
        assert all(isinstance(path, tuple) for path in record.counts)

    def test_empty_database(self, snap_dir):
        snap = build_snapshot(SproutDB())
        write_snapshot(snap_dir, snap)
        assert read_snapshot(snap_dir) == snap

    def test_overwrites_the_previous_snapshot(self, snap_dir, populated):
        write_snapshot(snap_dir, build_snapshot(SproutDB()))
        newer = build_snapshot(populated)
        write_snapshot(snap_dir, newer)
        assert read_snapshot(snap_dir) == newer

    def test_leftover_tmp_file_is_ignored(self, snap_dir, populated):
        snap = build_snapshot(populated)
        write_snapshot(snap_dir, snap)
        with open(snapshot_file(snap_dir) + ".tmp", "w") as f:
            f.write("half-written garbage from a crashed save")
        assert read_snapshot(snap_dir) == snap


class TestAtomicWrite:
    def test_failed_replace_keeps_old_snapshot_and_cleans_tmp(self, snap_dir, populated, monkeypatch):
        old = build_snapshot(SproutDB())
        write_snapshot(snap_dir, old)

        def boom(*_):
            raise OSError("disk full")

        monkeypatch.setattr(snapshot_module.os, "replace", boom)
        with pytest.raises(OSError):
            write_snapshot(snap_dir, build_snapshot(populated))
        monkeypatch.undo()

        assert read_snapshot(snap_dir) == old
        assert not os.path.exists(snapshot_file(snap_dir) + ".tmp")

    def test_failure_while_serializing_leaves_nothing_behind(self, snap_dir, populated, monkeypatch):
        old = build_snapshot(SproutDB())
        write_snapshot(snap_dir, old)

        def boom(self, *a, **k):
            raise RuntimeError("serializer crashed")

        monkeypatch.setattr(Snapshot, "model_dump_json", boom)
        with pytest.raises(RuntimeError):
            write_snapshot(snap_dir, build_snapshot(populated))
        monkeypatch.undo()

        assert read_snapshot(snap_dir) == old
        assert not os.path.exists(snapshot_file(snap_dir) + ".tmp")

    def test_ctrl_c_mid_save_still_cleans_up(self, snap_dir, populated, monkeypatch):
        def interrupt(*_):
            raise KeyboardInterrupt

        monkeypatch.setattr(snapshot_module.os, "replace", interrupt)
        with pytest.raises(KeyboardInterrupt):
            write_snapshot(snap_dir, build_snapshot(populated))
        assert not os.path.exists(snapshot_file(snap_dir) + ".tmp")


class TestBadFiles:
    def write_raw(self, snap_dir, text):
        with open(snapshot_file(snap_dir), "w", encoding="utf-8") as f:
            f.write(text)

    def test_truncated_file(self, snap_dir, populated):
        write_snapshot(snap_dir, build_snapshot(populated))
        with open(snapshot_file(snap_dir)) as f:
            text = f.read()
        self.write_raw(snap_dir, text[: len(text) // 2])
        with pytest.raises(SnapshotError) as exc:
            read_snapshot(snap_dir)
        assert exc.value.path == snapshot_file(snap_dir)
        assert isinstance(exc.value.__cause__, ValidationError)  # full detail kept for debugging

    @pytest.mark.parametrize("field, value", [("version", 2), ("format", "something-else")])
    def test_unknown_format_or_version(self, snap_dir, populated, field, value):
        data = json.loads(build_snapshot(populated).model_dump_json())
        data[field] = value
        self.write_raw(snap_dir, json.dumps(data))
        with pytest.raises(SnapshotError) as exc:
            read_snapshot(snap_dir)
        assert field in exc.value.reason

    def test_not_json_at_all(self, snap_dir):
        self.write_raw(snap_dir, "this is not a snapshot")
        with pytest.raises(SnapshotError):
            read_snapshot(snap_dir)

    def test_snapshot_error_is_a_sproutdb_error(self, snap_dir):
        self.write_raw(snap_dir, "{}")
        with pytest.raises(SproutDBError):
            read_snapshot(snap_dir)

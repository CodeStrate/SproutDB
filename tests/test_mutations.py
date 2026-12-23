"""Operation records: the models in engine/mutations that the WAL will log and replay."""

import copy
from uuid import uuid4

import pytest
from pydantic import TypeAdapter

from sproutdb import (
    SproutDB,
)
from sproutdb.engine.mutations import AnyOperation, EdgeReference, NodeReference, PinProp, UnpinProp
from tests.test_restore import storage_state


@pytest.fixture
def db():
    return SproutDB()


@pytest.fixture
def pinned(db):
    """founded set to 2015 by hand, then outvoted 3 times by 2016 while pinned."""
    node = db.merge_node("Acme", "Org", {"founded": 2016})
    db.set_node_prop(node.id, "founded", 2015)
    for _ in range(3):
        db.update_node_props(node.id, {"founded": 2016})
    return db, node


class TestPinRecord:
    adapter = TypeAdapter(AnyOperation)

    @pytest.mark.parametrize(
        "op",
        [
            PinProp(target=NodeReference(node_id=uuid4()), path=("address", "city")),
            PinProp(target=EdgeReference(src_id=uuid4(), relation_type="r", dst_id=uuid4()), path=("since",)),
        ],
    )
    def test_json_round_trip_picks_the_pin_class(self, op):
        back = self.adapter.validate_json(op.model_dump_json())
        assert type(back) is PinProp
        assert back == op


class TestUnpinRecord:
    adapter = TypeAdapter(AnyOperation)

    @pytest.mark.parametrize(
        "op",
        [
            UnpinProp(target=NodeReference(node_id=uuid4()), path=("address", "city"), revote=True),
            UnpinProp(target=EdgeReference(src_id=uuid4(), relation_type="follows", dst_id=uuid4()), path=("since",)),
        ],
    )
    def test_json_round_trip(self, op):
        line = op.model_dump_json()
        back = self.adapter.validate_json(line)
        assert back == op
        assert isinstance(back.path, tuple)

    def test_record_shows_the_op_and_target_kind(self):
        op = UnpinProp(target=NodeReference(node_id=uuid4()), path=("founded",))
        data = op.model_dump(mode="json")
        assert data["op"] == "unpin_prop"
        assert data["target"]["kind"] == "node"
        assert data["path"] == ["founded"]

    def test_replaying_a_record_gives_the_same_state(self, pinned):
        """Same check + apply from a decoded record must match the facade call."""
        db, node = pinned
        twin = SproutDB()
        twin.store._restore(*copy.deepcopy(db.store._export()))  # independent copy of every object
        twin.index.rebuild()

        db.unpin_node_prop(node.id, "founded", revote=True)
        record = UnpinProp(target=NodeReference(node_id=node.id), path=("founded",), revote=True).model_dump_json()
        twin._run(self.adapter.validate_json(record))

        assert storage_state(twin.store) == storage_state(db.store)

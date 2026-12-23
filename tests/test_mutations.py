"""Operation records: the models in engine/mutations that the WAL will log and replay.

Every operation shares the same contract, so the tests run over one list of example records:
a record survives a JSON round trip as the same class, and replaying a decoded record gives
exactly the state the facade call produced. Add an example (and a replay case) for each new
operation; test_every_operation_has_an_example fails until you do.
"""

import copy
from datetime import datetime
from typing import get_args
from uuid import uuid4

import pytest
from pydantic import TypeAdapter, ValidationError

from sproutdb import SproutDB
from sproutdb.engine.mutations import AnyOperation, EdgeReference, NodeReference, PinProp, UnpinProp, UpdateProps
from tests.test_restore import storage_state

adapter = TypeAdapter(AnyOperation)

NODE = NodeReference(node_id=uuid4())
EDGE = EdgeReference(src_id=uuid4(), relation_type="follows", dst_id=uuid4())

EXAMPLES = [
    UpdateProps(target=NODE, props={"founded": 2015, "address": {"city": "SF"}, "chunk_ids": [1, "doc#2"]}),
    UpdateProps(target=EDGE, props={"since": 2019, "weight": 0.5, "note": None}),
    PinProp(target=NODE, path=("address", "city")),
    PinProp(target=EDGE, path=("since",)),
    UnpinProp(target=NODE, path=("address", "city"), revote=True),
    UnpinProp(target=EDGE, path=("since",)),
]


def operation_classes() -> set[type]:
    """The classes in AnyOperation: Annotated[Union[...], Field] -> the Union's members."""
    union = get_args(AnyOperation)[0]
    return set(get_args(union)) or {union}  # a one-member Union collapses to the class itself


class TestRecords:
    def test_every_operation_has_an_example(self):
        assert operation_classes() == {type(op) for op in EXAMPLES}

    @pytest.mark.parametrize("op", EXAMPLES, ids=lambda op: f"{op.op}-{op.target.kind}")
    def test_json_round_trip_gives_the_same_class_and_fields(self, op):
        back = adapter.validate_json(op.model_dump_json())
        assert type(back) is type(op)
        assert back == op

    @pytest.mark.parametrize("op", [op for op in EXAMPLES if hasattr(op, "path")], ids=lambda op: op.op)
    def test_paths_come_back_as_tuples(self, op):
        back = adapter.validate_json(op.model_dump_json())
        assert isinstance(back.path, tuple)

    def test_record_shape(self):
        data = UnpinProp(target=NodeReference(node_id=uuid4()), path=("founded",)).model_dump(mode="json")
        assert data["op"] == "unpin_prop"
        assert data["target"]["kind"] == "node"
        assert data["path"] == ["founded"]

    def test_unknown_op_is_rejected(self):
        with pytest.raises(ValidationError):
            adapter.validate_python({"op": "drop_everything", "target": NODE.model_dump()})


class TestUpdatePropsRecord:
    @pytest.mark.parametrize(
        "props",
        [{"when": datetime(2026, 1, 1)}, {"tags": {"a", "b"}}, {"x": float("nan")}, {1: "non-str key"}],
        ids=["datetime", "set", "nan", "int-key"],
    )
    def test_invalid_props_are_rejected_when_the_record_is_built(self, props):
        with pytest.raises(ValidationError):
            UpdateProps(target=NODE, props=props)

    def test_invalid_props_are_rejected_when_a_record_is_read(self):
        record = {"op": "update_props", "target": NODE.model_dump(mode="json"), "props": {"x": {1, 2}}}
        with pytest.raises(ValidationError):
            adapter.validate_python(record)

    def test_invalid_props_reach_no_storage(self):
        db = SproutDB()
        node = db.add_node("A", "P", {"age": 30})
        with pytest.raises(ValidationError):
            db.update_node_props(node.id, {"when": datetime(2026, 1, 1)})
        assert db.get_node(node.id).props == {"age": 30}


# ---- replay: a decoded record must reproduce the facade call exactly ----


def twin_of(db: SproutDB) -> SproutDB:
    """An independent copy of db's storage and indexes."""
    twin = SproutDB()
    twin.store._restore(*copy.deepcopy(db.store._export()))
    twin.index.rebuild()
    return twin


@pytest.fixture
def graph():
    """A node with votes, a pin and nested props, and an edge with a pinned prop."""
    db = SproutDB()
    a = db.merge_node("Acme", "Org", {"founded": 2016, "address": {"city": "SF"}, "chunk_ids": [1]})
    db.set_node_prop(a.id, "founded", 2015)
    for _ in range(3):
        db.update_node_props(a.id, {"founded": 2016})
    b = db.add_node("Bob", "Person")
    db.add_edge(b.id, a.id, "works_at", {"since": 2019})
    db.set_edge_prop(b.id, "works_at", a.id, "since", 2020)
    return db, a, b


REPLAY_CASES = {
    "update_props-node": (
        lambda db, a, b: db.update_node_props(a.id, {"address": {"zip": "94105"}, "chunk_ids": [7], "tier": 2}),
        lambda a, b: UpdateProps(
            target=NodeReference(node_id=a.id), props={"address": {"zip": "94105"}, "chunk_ids": [7], "tier": 2}
        ),
    ),
    "update_props-edge": (
        lambda db, a, b: db.update_edge_props(b.id, "works_at", a.id, {"since": 2018, "role": "eng"}),
        lambda a, b: UpdateProps(
            target=EdgeReference(src_id=b.id, relation_type="works_at", dst_id=a.id),
            props={"since": 2018, "role": "eng"},
        ),
    ),
    "pin_prop-node": (
        lambda db, a, b: db.pin_node_prop(a.id, ("address", "city")),
        lambda a, b: PinProp(target=NodeReference(node_id=a.id), path=("address", "city")),
    ),
    "unpin_prop-node-revote": (
        lambda db, a, b: db.unpin_node_prop(a.id, "founded", revote=True),
        lambda a, b: UnpinProp(target=NodeReference(node_id=a.id), path=("founded",), revote=True),
    ),
    "unpin_prop-edge": (
        lambda db, a, b: db.unpin_edge_prop(b.id, "works_at", a.id, "since"),
        lambda a, b: UnpinProp(
            target=EdgeReference(src_id=b.id, relation_type="works_at", dst_id=a.id), path=("since",)
        ),
    ),
}


class TestReplay:
    def test_every_operation_has_a_replay_case(self):
        replayed = {name.split("-")[0] for name in REPLAY_CASES}
        assert replayed == {op.op for op in EXAMPLES}

    @pytest.mark.parametrize("case", REPLAY_CASES)
    def test_decoded_record_reproduces_the_facade_call(self, graph, case):
        db, a, b = graph
        call, build = REPLAY_CASES[case]
        twin = twin_of(db)

        call(db, a, b)
        twin._run(adapter.validate_json(build(a, b).model_dump_json()))

        assert storage_state(twin.store) == storage_state(db.store)

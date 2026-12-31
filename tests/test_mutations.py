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

from sproutdb import (
    DuplicateNodeError,
    EdgeNotFoundError,
    LabelMismatchError,
    NodeNotFoundError,
    PropPinnedError,
    SproutDB,
    SproutDBError,
)
from sproutdb.engine.mutations import (
    AddEdge,
    AddNode,
    AnyOperation,
    BatchIngestion,
    EdgeReference,
    MergeNode,
    NodeReference,
    PinProp,
    RemoveEdge,
    RemoveNode,
    SetProp,
    UnpinProp,
    UpdateProps,
)
from sproutdb.graph import Edge, Node, edge_id
from sproutdb.ingest import Entity, Relation
from tests.test_restore import index_state, storage_state

adapter = TypeAdapter(AnyOperation)

NODE = NodeReference(node_id=uuid4())
EDGE = EdgeReference(src_id=uuid4(), relation_type="follows", dst_id=uuid4())

EXAMPLES = [
    MergeNode(node=Node(name="acme corp ", label="Org", props={"chunk_ids": [7], "founded": 2016})),
    RemoveNode(target=NODE),
    RemoveEdge(target=EDGE),
    AddNode(node=Node(name="Acme Corp", label="Org", props={"chunk_ids": [1], "address": {"city": "SF"}})),
    AddEdge(edge=Edge(id=uuid4(), src_id=uuid4(), dst_id=uuid4(), relation_type="works_at", props={"since": 2019})),
    UpdateProps(target=NODE, props={"founded": 2015, "address": {"city": "SF"}, "chunk_ids": [1, "doc#2"]}),
    UpdateProps(target=EDGE, props={"since": 2019, "weight": 0.5, "note": None}),
    SetProp(target=NODE, path=("address", "city"), value={"name": "SF", "zip": ["94105"]}),
    SetProp(target=EDGE, path=("since",), value=None, pin=False),
    PinProp(target=NODE, path=("address", "city")),
    PinProp(target=EDGE, path=("since",)),
    UnpinProp(target=NODE, path=("address", "city"), revote=True),
    UnpinProp(target=EDGE, path=("since",)),
    BatchIngestion(
        ops=[
            MergeNode(node=Node(name="Acme Corp", label="Org", props={"chunk_ids": [1]})),
            AddEdge(edge=Edge(id=uuid4(), src_id=uuid4(), dst_id=uuid4(), relation_type="owns", props={"since": 2019})),
        ]
    ),
]


def operation_classes() -> set[type]:
    """The classes in AnyOperation: Annotated[Union[...], Field] -> the Union's members."""
    union = get_args(AnyOperation)[0]
    return set(get_args(union)) or {union}  # a one-member Union collapses to the class itself


class TestRecords:
    def test_every_operation_has_an_example(self):
        assert operation_classes() == {type(op) for op in EXAMPLES}

    @pytest.mark.parametrize(
        "op", EXAMPLES, ids=lambda op: f"{op.op}-{op.target.kind}" if hasattr(op, "target") else op.op
    )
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


def state(db: SproutDB):
    return storage_state(db._store), index_state(db._index)


class TestAddNodeRecord:
    def test_keeps_the_facades_id(self):
        db = SproutDB()
        node = db.add_node("Acme", "Org")
        record = AddNode(node=Node(id=node.id, name="Acme", label="Org"))
        assert adapter.validate_json(record.model_dump_json()).node.id == node.id

    def test_existing_id_fails_in_check_and_changes_nothing(self):
        db = SproutDB()
        node = db.add_node("Acme", "Org", {"founded": 2015})
        before = state(db)
        op = AddNode(node=Node(id=node.id, name="Other", label="Org"))
        with pytest.raises(DuplicateNodeError):
            op.check(db._store, db._index)
        with pytest.raises(DuplicateNodeError):
            db._run(op)
        assert state(db) == before

    @pytest.mark.parametrize(
        "fields", [{"name": "   "}, {"props": {"when": datetime(2026, 1, 1)}}], ids=["blank-name", "bad-props"]
    )
    def test_invalid_node_is_rejected_when_the_record_is_built(self, fields):
        with pytest.raises(ValidationError):
            AddNode(node=Node(**{"name": "Acme", "label": "Org", **fields}))

    def test_returns_current_node(self):
        db = SproutDB()
        node = db.add_node("Acme", "Org")
        assert node == db.get_node(node.id)


class TestAddEdgeRecord:
    @pytest.fixture
    def pair(self):
        db = SproutDB()
        return db, db.add_node("A", "P"), db.add_node("B", "P")

    def test_id_comes_from_the_database_namespace(self, pair):
        db, a, b = pair
        edge = db.add_edge(a.id, b.id, "r")
        assert edge.id == edge_id(db._namespace, a.id, "r", b.id)

    def test_record_keeps_the_namespaced_id(self, pair):
        """Replay has no namespace of its own, so the id has to travel in the record."""
        db, a, b = pair
        edge = db.add_edge(a.id, b.id, "r")
        twin = SproutDB()  # a different namespace
        for node in (a, b):
            twin._run(AddNode(node=Node(id=node.id, name=node.name, label=node.label)))
        twin._run(adapter.validate_json(AddEdge(edge=edge).model_dump_json()))
        assert twin.get_edge(a.id, "r", b.id).id == edge.id

    @pytest.mark.parametrize("missing", ["src", "dst"])
    def test_missing_endpoint_fails_in_check_and_changes_nothing(self, pair, missing):
        db, a, b = pair
        ghost = uuid4()
        src, dst = (ghost, b.id) if missing == "src" else (a.id, ghost)
        before = state(db)
        op = AddEdge(edge=Edge(src_id=src, dst_id=dst, relation_type="r"))
        with pytest.raises(NodeNotFoundError) as exc:
            op.check(db._store, db._index)
        assert exc.value.node_id == ghost
        with pytest.raises(NodeNotFoundError):
            db.add_edge(src, dst, "r")
        assert state(db) == before

    def test_existing_edge_returns_merged_edge_props(self, pair):
        """Regression guard: apply must return what the index stored, not the incoming edge."""
        db, a, b = pair
        first = db.add_edge(a.id, b.id, "r", {"chunk_ids": [1]})
        again = db.add_edge(a.id, b.id, "r", {"chunk_ids": [2]})
        assert again.id == first.id
        assert again == db.get_edge(a.id, "r", b.id)
        assert again.props == {"chunk_ids": [1, 2]}

    def test_invalid_props_are_rejected_when_the_record_is_built(self, pair):
        db, a, b = pair
        with pytest.raises(ValidationError):
            AddEdge(edge=Edge(src_id=a.id, dst_id=b.id, relation_type="r", props={"x": {1, 2}}))


class TestMergeNodeRecord:
    def test_record_carries_the_resolved_id(self):
        """Replay must not re-resolve names: the id decides which node is merged."""
        db = SproutDB()
        first = db.merge_node("Acme", "Org")
        db.add_node("acme", "Org")  # now the name alone is ambiguous
        record = MergeNode(node=Node(id=first.id, name="ACME", label="Org", props={"x": 1}))
        merged = db._run(adapter.validate_json(record.model_dump_json()))
        assert merged.id == first.id
        assert merged.props == {"x": 1}
        assert db.get_node(first.id) == merged

    def test_unknown_id_creates_the_node_with_that_id(self):
        db = SproutDB()
        node_id = uuid4()
        created = db._run(MergeNode(node=Node(id=node_id, name="Acme", label="Org", props={"x": 1})))
        assert created.id == node_id and db.get_node(node_id) == created
        assert db.find_node("acme") == created

    def test_merge_keeps_the_stored_name_and_label(self):
        db = SproutDB()
        first = db.merge_node("Acme Corp", "Org")
        db._run(MergeNode(node=Node(id=first.id, name="acme corp", label="Org")))
        assert db.get_node(first.id).name == "Acme Corp"
        assert db.find_nodes("acme corp") == [first]

    def test_label_mismatch_fails_in_check_and_changes_nothing(self):
        db = SproutDB()
        stored = db.merge_node("Mercury", "Planet", {"moons": 0})
        before = state(db)
        op = MergeNode(node=Node(id=stored.id, name="Mercury", label="Element", props={"moons": 1}))
        with pytest.raises(LabelMismatchError) as exc:
            op.check(db._store, db._index)
        with pytest.raises(LabelMismatchError):
            db._run(op)
        assert state(db) == before
        err = exc.value
        assert err.node_id == stored.id
        assert err.found_label == "Planet"  # what the stored node has
        assert err.expected_label == "Element"  # what the record says
        assert str(err) == f"Node {stored.id} has label 'Planet', expected label from record: 'Element'"

    def test_label_mismatch_is_not_a_missing_node(self):
        """Code that catches KeyError for a missing node must not swallow a corrupt record."""
        db = SproutDB()
        stored = db.merge_node("Mercury", "Planet")
        op = MergeNode(node=Node(id=stored.id, name="Mercury", label="Element"))
        with pytest.raises(LabelMismatchError) as exc:
            op.check(db._store, db._index)
        assert isinstance(exc.value, SproutDBError) and isinstance(exc.value, ValueError)
        assert not isinstance(exc.value, (KeyError, NodeNotFoundError))

    def test_facade_never_produces_a_mismatch(self):
        db = SproutDB()
        planet = db.merge_node("Mercury", "Planet")
        element = db.merge_node("mercury", "Element")
        assert element.id != planet.id
        assert {n.label for n in db.find_nodes("MERCURY")} == {"Planet", "Element"}

    def test_check_does_not_change_anything(self):
        db = SproutDB()
        first = db.merge_node("Acme", "Org", {"founded": 2015})
        before = state(db)
        MergeNode(node=Node(id=first.id, name="Acme", label="Org", props={"founded": 2016})).check(db._store, db._index)
        MergeNode(node=Node(name="New", label="Org")).check(db._store, db._index)
        assert state(db) == before


class TestRemoveRecords:
    @pytest.fixture
    def trio(self):
        db = SproutDB()
        a, b, c = db.add_node("A", "P"), db.add_node("B", "P"), db.add_node("C", "P")
        db.add_edge(a.id, b.id, "r")
        db.add_edge(c.id, a.id, "r")
        return db, a, b, c

    def test_missing_node_fails_in_check_and_changes_nothing(self, trio):
        db, *_ = trio
        before = state(db)
        ghost = uuid4()
        op = RemoveNode(target=NodeReference(node_id=ghost))
        with pytest.raises(NodeNotFoundError) as exc:
            op.check(db._store, db._index)
        assert exc.value.node_id == ghost
        with pytest.raises(NodeNotFoundError):
            db.remove_node(ghost)
        assert state(db) == before

    @pytest.mark.parametrize("missing", ["src", "dst"])
    def test_missing_endpoint_fails_in_check_and_names_it(self, trio, missing):
        db, a, b, _ = trio
        ghost = uuid4()
        src, dst = (ghost, b.id) if missing == "src" else (a.id, ghost)
        before = state(db)
        op = RemoveEdge(target=EdgeReference(src_id=src, relation_type="r", dst_id=dst))
        with pytest.raises(NodeNotFoundError) as exc:
            op.check(db._store, db._index)
        assert exc.value.node_id == ghost
        assert state(db) == before

    def test_missing_relation_fails_in_check(self, trio):
        db, a, b, _ = trio
        before = state(db)
        with pytest.raises(EdgeNotFoundError):
            RemoveEdge(target=EdgeReference(src_id=a.id, relation_type="nope", dst_id=b.id)).check(db._store, db._index)
        with pytest.raises(EdgeNotFoundError):
            RemoveEdge(target=EdgeReference(src_id=b.id, relation_type="r", dst_id=a.id)).check(
                db._store, db._index
            )  # reversed
        assert state(db) == before

    def test_one_record_removes_the_whole_cascade(self, trio):
        """Only RemoveNode is logged; replay must reach the same graph without separate edge records."""
        db, a, b, c = trio
        db._run(RemoveNode(target=NodeReference(node_id=a.id)))
        assert db.list_edges() == []
        assert {n.id for n in db.list_nodes()} == {b.id, c.id}

    def test_target_kind_is_fixed(self):
        """A node removal can't be given an edge reference, and the reverse."""
        with pytest.raises(ValidationError):
            RemoveNode(target=EDGE)
        with pytest.raises(ValidationError):
            RemoveEdge(target=NODE)

    def test_edge_reference_key(self):
        assert EDGE.key() == (EDGE.src_id, EDGE.relation_type, EDGE.dst_id)


class TestCheckReadsApplyWrites:
    """check computes everything and changes nothing; apply only writes what check prepared.
    Storage and the index hold no rules of their own, so these pin the rules down here."""

    @pytest.fixture
    def pair(self):
        db = SproutDB()
        a, b = db.add_node("A", "P"), db.add_node("B", "P")
        return db, a, b

    def edge_op(self, db, a, b, props):
        edge = Edge(
            id=edge_id(db._namespace, a.id, "r", b.id), src_id=a.id, dst_id=b.id, relation_type="r", props=props
        )
        return AddEdge(edge=edge)

    @pytest.mark.parametrize("exists", [False, True], ids=["new", "existing"])
    def test_add_edge_check_changes_nothing(self, pair, exists):
        db, a, b = pair
        if exists:
            db.add_edge(a.id, b.id, "r", {"since": 2020})
        before = state(db)
        self.edge_op(db, a, b, {"since": 2021}).check(db._store, db._index)
        assert state(db) == before

    def test_add_node_check_changes_nothing(self):
        db = SproutDB()
        before = state(db)
        AddNode(node=Node(name="A", label="P", props={"x": 1})).check(db._store, db._index)
        assert state(db) == before

    def test_remove_node_check_changes_nothing(self, pair):
        db, a, b = pair
        db.add_edge(a.id, b.id, "r")
        db.add_edge(a.id, a.id, "self")
        before = state(db)
        keys = RemoveNode(target=NodeReference(node_id=a.id)).check(db._store, db._index)
        assert keys == {(a.id, "r", b.id), (a.id, "self", a.id)}  # a self-loop counted once
        assert state(db) == before

    @pytest.mark.parametrize("how", ["add_node", "merge_node"])
    def test_new_node_props_are_seeded_with_one_vote(self, how):
        db = SproutDB()
        node = getattr(db, how)("A", "P", {"x": 1})
        assert db._store._node_counts[node.id] == {("x",): {"1": 1}}

    def test_new_edge_props_are_seeded_with_one_vote(self, pair):
        """Regression: the phase 2 split once dropped edge seeding, leaving empty counts."""
        db, a, b = pair
        db.add_edge(a.id, b.id, "r", {"x": 1})
        assert db._store._edge_counts[(a.id, "r", b.id)] == {("x",): {"1": 1}}

    def test_re_adding_an_edge_counts_its_props_once(self, pair):
        """Regression: an AddEdge.check that inserted the edge made apply merge the same props again."""
        db, a, b = pair
        db.add_edge(a.id, b.id, "r", {"since": 1999})
        db.add_edge(a.id, b.id, "r", {"since": 2000})
        assert db._store._edge_counts[(a.id, "r", b.id)] == {("since",): {"1999": 1, "2000": 1}}
        assert db.get_edge(a.id, "r", b.id).props["since"] == 1999  # 1-1 tie keeps the current value

    @pytest.mark.parametrize("kind", ["add_node", "merge_node", "add_edge"])
    def test_the_record_is_not_the_stored_object(self, pair, kind):
        """apply stores a copy, so the logged record keeps exactly the props it was given."""
        db, a, b = pair
        if kind == "add_edge":
            op = self.edge_op(db, a, b, {"tags": ["x"]})
        else:
            cls = AddNode if kind == "add_node" else MergeNode
            op = cls(node=Node(name="New", label="P", props={"tags": ["x"]}))
        record_before = op.model_dump()

        stored = db._run(op)
        assert stored is not (op.edge if kind == "add_edge" else op.node)
        stored.props["tags"].append("changed")
        assert op.model_dump() == record_before


class TestSetPropRecord:
    @pytest.mark.parametrize(
        "value", [datetime(2026, 1, 1), {1, 2}, float("inf"), {1: "x"}], ids=["datetime", "set", "inf", "int-key"]
    )
    def test_invalid_value_is_rejected_when_the_record_is_built(self, value):
        with pytest.raises(ValidationError):
            SetProp(target=NODE, path=("x",), value=value)

    def test_pin_defaults_to_true(self):
        assert SetProp(target=NODE, path=("x",), value=1).pin is True

    def test_bad_path_fails_in_check_and_changes_nothing(self):
        """A level that isn't a dict must raise before logging, not in apply."""
        db = SproutDB()
        node = db.add_node("A", "P", {"founded": 2015})
        before = storage_state(db._store)
        with pytest.raises(TypeError):
            db.set_node_prop(node.id, ("founded", "year"), 1)
        op = SetProp(target=NodeReference(node_id=node.id), path=("founded", "year"), value=1)
        with pytest.raises(TypeError):
            op.check(db._store, db._index)
        assert storage_state(db._store) == before

    def test_pinned_children_fail_in_check_before_logging(self):
        db = SproutDB()
        node = db.add_node("A", "P", {"address": {"city": "SF"}})
        db.set_node_prop(node.id, ("address", "city"), "SF")
        op = SetProp(target=NodeReference(node_id=node.id), path=("address",), value="flat")
        with pytest.raises(PropPinnedError):
            op.check(db._store, db._index)

    def test_invalid_value_reaches_no_storage(self):
        db = SproutDB()
        node = db.add_node("A", "P", {"age": 30})
        with pytest.raises(ValidationError):
            db.set_node_prop(node.id, "when", datetime(2026, 1, 1))
        assert db.get_node(node.id).props == {"age": 30}
        assert db._store._node_pins[node.id] == set()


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
    twin._store._restore(*copy.deepcopy(db._store._export()))
    twin._index.rebuild()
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
    db.add_edge(a.id, b.id, "manages", {"chunk_ids": [5]})  # outgoing from a
    db.add_edge(b.id, a.id, "reports_to")  # parallel relation b -> a
    db.add_edge(a.id, a.id, "owns")  # self-loop
    return db, a, b


def ingest_batch(db, a, b):
    """An ingest that merges a stored node, creates one and links them. Returns the result and the edge."""
    acme, carol = ("Org", "acme"), ("Person", "carol")
    result = db._ingest(
        [
            Entity(key=acme, name="ACME", label="Org", props={"founded": 2016}, chunk_ids=[8]),
            Entity(key=carol, name="Carol", label="Person", props={"age": 30}),
        ],
        [Relation(src_key=carol, relation_type="works_at", dst_key=acme, props={"since": 2024}, chunk_ids=[8])],
    )
    return result, db.get_edge(result.ids[carol], "works_at", a.id)


def ingest_batch_record(a, b, returned):
    result, edge = returned
    carol = result.ids[("Person", "carol")]
    return BatchIngestion(
        ops=[
            MergeNode(node=Node(id=a.id, name="ACME", label="Org", props={"founded": 2016, "chunk_ids": [8]})),
            MergeNode(node=Node(id=carol, name="Carol", label="Person", props={"age": 30})),
            AddEdge(
                edge=Edge(
                    id=edge.id,
                    src_id=carol,
                    dst_id=a.id,
                    relation_type="works_at",
                    props={"since": 2024, "chunk_ids": [8]},
                )
            ),
        ]
    )


REPLAY_CASES = {
    "batch_ingest-merges-creates-and-links": (ingest_batch, ingest_batch_record),
    "merge_node-existing-votes-and-pins": (
        lambda db, a, b: db.merge_node(" ACME", "Org", {"founded": 2016, "chunk_ids": [9], "address": {"zip": "1"}}),
        lambda a, b, node: MergeNode(
            node=Node(
                id=node.id,
                name=" ACME",
                label="Org",
                props={"founded": 2016, "chunk_ids": [9], "address": {"zip": "1"}},
            )
        ),
    ),
    "merge_node-new": (
        lambda db, a, b: db.merge_node("Acme", "Product", {"sku": "X1"}),  # same name, other label
        lambda a, b, node: MergeNode(node=Node(id=node.id, name="Acme", label="Product", props={"sku": "X1"})),
    ),
    "remove_node-with-edges-both-ways-and-self-loop": (
        lambda db, a, b: db.remove_node(a.id),
        lambda a, b, *_: RemoveNode(target=NodeReference(node_id=a.id)),
    ),
    "remove_edge-keeps-parallel-relation": (
        lambda db, a, b: db.remove_edge(b.id, "works_at", a.id),
        lambda a, b, *_: RemoveEdge(target=EdgeReference(src_id=b.id, relation_type="works_at", dst_id=a.id)),
    ),
    "add_node": (
        lambda db, a, b: db.add_node("Carol", "Person", {"age": 30, "chunk_ids": [3]}),
        lambda a, b, node: AddNode(
            node=Node(id=node.id, name="Carol", label="Person", props={"age": 30, "chunk_ids": [3]})
        ),
    ),
    "add_edge-new": (
        lambda db, a, b: db.add_edge(a.id, b.id, "employs", {"since": 2019, "chunk_ids": [4]}),
        lambda a, b, edge: AddEdge(
            edge=Edge(
                id=edge.id, src_id=a.id, dst_id=b.id, relation_type="employs", props={"since": 2019, "chunk_ids": [4]}
            )
        ),
    ),
    "add_edge-existing-merges": (
        lambda db, a, b: db.add_edge(b.id, a.id, "works_at", {"since": 2021, "role": "eng"}),
        lambda a, b, edge: AddEdge(
            edge=Edge(
                id=edge.id, src_id=b.id, dst_id=a.id, relation_type="works_at", props={"since": 2021, "role": "eng"}
            )
        ),
    ),
    "set_prop-node-pinned": (
        lambda db, a, b: db.set_node_prop(a.id, ("address", "zip"), "94105"),
        lambda a, b, *_: SetProp(target=NodeReference(node_id=a.id), path=("address", "zip"), value="94105"),
    ),
    "set_prop-node-unpinned-overwrites-voted": (
        lambda db, a, b: db.set_node_prop(a.id, "chunk_ids", [9], pin=False),
        lambda a, b, *_: SetProp(target=NodeReference(node_id=a.id), path=("chunk_ids",), value=[9], pin=False),
    ),
    "set_prop-edge-new-nested": (
        lambda db, a, b: db.set_edge_prop(b.id, "works_at", a.id, ("meta", "source"), "hr", pin=False),
        lambda a, b, *_: SetProp(
            target=EdgeReference(src_id=b.id, relation_type="works_at", dst_id=a.id),
            path=("meta", "source"),
            value="hr",
            pin=False,
        ),
    ),
    "update_props-node": (
        lambda db, a, b: db.update_node_props(a.id, {"address": {"zip": "94105"}, "chunk_ids": [7], "tier": 2}),
        lambda a, b, *_: UpdateProps(
            target=NodeReference(node_id=a.id), props={"address": {"zip": "94105"}, "chunk_ids": [7], "tier": 2}
        ),
    ),
    "update_props-edge": (
        lambda db, a, b: db.update_edge_props(b.id, "works_at", a.id, {"since": 2018, "role": "eng"}),
        lambda a, b, *_: UpdateProps(
            target=EdgeReference(src_id=b.id, relation_type="works_at", dst_id=a.id),
            props={"since": 2018, "role": "eng"},
        ),
    ),
    "pin_prop-node": (
        lambda db, a, b: db.pin_node_prop(a.id, ("address", "city")),
        lambda a, b, *_: PinProp(target=NodeReference(node_id=a.id), path=("address", "city")),
    ),
    "unpin_prop-node-revote": (
        lambda db, a, b: db.unpin_node_prop(a.id, "founded", revote=True),
        lambda a, b, *_: UnpinProp(target=NodeReference(node_id=a.id), path=("founded",), revote=True),
    ),
    "unpin_prop-edge": (
        lambda db, a, b: db.unpin_edge_prop(b.id, "works_at", a.id, "since"),
        lambda a, b, *_: UnpinProp(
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

        result = call(db, a, b)
        twin._run(adapter.validate_json(build(a, b, result).model_dump_json()))

        assert storage_state(twin._store) == storage_state(db._store)
        assert index_state(twin._index) == index_state(db._index)

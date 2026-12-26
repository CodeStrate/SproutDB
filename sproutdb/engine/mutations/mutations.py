from typing import Annotated, Any, Literal, Union
from uuid import UUID

from pydantic import BaseModel, Field

from sproutdb.exceptions import DuplicateNodeError, LabelMismatchError, PropPinnedError
from sproutdb.graph import Edge, EdgeKey, GraphIndex, GraphStorage, Node, Props, StrictJson
from sproutdb.utils import PropPath, VoteCounts, merge_props, pinned_below, prepare_pin, prepare_unpin, set_prop_at


def _seed(props: Props) -> tuple[Props, VoteCounts, set[PropPath]]:
    counts = {}
    pins = set()
    seeded_props = merge_props({}, props, counts, pins)
    return seeded_props, counts, pins


class NodeReference(BaseModel):
    kind: Literal["node"] = "node"
    node_id: UUID

    def find(self, store: GraphStorage) -> tuple[Node, VoteCounts, set[PropPath]]:
        node = store._find_node(self.node_id)
        return node, store._node_counts[self.node_id], store._node_pins[self.node_id]


class EdgeReference(BaseModel):
    kind: Literal["edge"] = "edge"
    src_id: UUID
    relation_type: str
    dst_id: UUID

    def key(self) -> EdgeKey:
        return (self.src_id, self.relation_type, self.dst_id)

    def find(self, store: GraphStorage) -> tuple[Edge, VoteCounts, set[PropPath]]:
        key = self.key()
        store._require_endpoints(self.src_id, self.dst_id)
        edge = store._find_edge(key)
        return edge, store._edge_counts[key], store._edge_pins[key]


OperationTarget = Annotated[Union[NodeReference, EdgeReference], Field(discriminator="kind")]


class Operation(BaseModel):
    # check operation: validate and raise if any issues.
    def check(self, store: GraphStorage, index: GraphIndex) -> Any:
        raise NotImplementedError

    # apply operation: do the mutation/write and never raise after check.
    def apply(self, store: GraphStorage, index: GraphIndex, prepared_op: Any) -> Any:
        raise NotImplementedError


class AddNode(Operation):
    op: Literal["add_node"] = "add_node"
    node: Node

    def check(self, store, index):
        if self.node.id in store._nodes:
            raise DuplicateNodeError(node_id=self.node.id)
        seeded_props, counts, pins = _seed(self.node.props)
        node = self.node.model_copy(update={"props": seeded_props})
        return node, counts, pins

    def apply(self, store, index, prepared_op):
        new_node, counts, pins = prepared_op
        store._insert_node(new_node, counts, pins)
        index._index_node(new_node)
        return new_node


class MergeNode(Operation):
    op: Literal["merge_node"] = "merge_node"
    node: Node

    def check(self, store, index):
        is_new = self.node.id not in store._nodes
        if not is_new:
            n, counts, pins = NodeReference(node_id=self.node.id).find(store)
            if self.node.label != n.label:
                raise LabelMismatchError(node_id=self.node.id, expected_label=self.node.label, found_label=n.label)
            return is_new, n, counts, pins
        else:
            # we already checked if node is in store, add
            seeded_props, counts, pins = _seed(self.node.props)
            node = self.node.model_copy(update={"props": seeded_props})
            return is_new, node, counts, pins

    def apply(self, store, index, prepared_op):
        is_new, n, counts, pins = prepared_op
        if is_new:
            store._insert_node(n, counts, pins)
            index._index_node(n)
        else:
            n.props = merge_props(n.props, self.node.props, counts, pins)
        return n


class RemoveNode(Operation):
    op: Literal["remove_node"] = "remove_node"
    target: NodeReference

    def check(self, store, index):
        self.target.find(store)
        node_edge_keys = set()
        node_id = self.target.node_id

        for dst_id, by_rel in store._neighbors(node_id).items():
            for rel in by_rel:
                node_edge_keys.add((node_id, rel, dst_id))
        for src_id, by_rel in store._predecessors(node_id).items():
            for rel in by_rel:
                node_edge_keys.add((src_id, rel, node_id))
        return node_edge_keys

    def apply(self, store, index, prepared_op):
        keys_to_delete = prepared_op
        for key in keys_to_delete:
            # we don't find the edge since we collected them from pred and succ, they are guaranteed to exist.
            store._delete_edge(key)
            index._unindex_edge(key)

        store._delete_node(self.target.node_id)
        index._unindex_node(self.target.node_id)
        return None


class AddEdge(Operation):
    op: Literal["add_edge"] = "add_edge"
    edge: Edge

    def check(self, store, index):
        key: EdgeKey = (self.edge.src_id, self.edge.relation_type, self.edge.dst_id)
        store._require_endpoints(src_id=self.edge.src_id, dst_id=self.edge.dst_id)
        found = store._get_edge(key)
        if found is None:
            seeded_props, counts, pins = _seed(self.edge.props)
            new_edge = self.edge.model_copy(update={"props": seeded_props})
            return True, new_edge, counts, pins
        else:
            return False, found, store._edge_counts[key], store._edge_pins[key]

    def apply(self, store, index, prepared_op):
        is_new, edge, counts, pins = prepared_op
        if is_new:
            store._insert_edge(edge, counts, pins)
            index._index_edge(edge)
        else:
            edge.props = merge_props(edge.props, self.edge.props, counts, pins)

        return edge


class RemoveEdge(Operation):
    op: Literal["remove_edge"] = "remove_edge"
    target: EdgeReference

    def check(self, store, index):
        self.target.find(store)
        return None

    def apply(self, store, index, prepared_op):
        key = self.target.key()
        store._delete_edge(key)
        index._unindex_edge(key)
        return None


class PropOperation(Operation):
    target: OperationTarget


class SetProp(PropOperation):
    op: Literal["set_prop"] = "set_prop"
    path: PropPath
    value: StrictJson
    pin: bool = True

    def check(self, store, index):
        t, _, pins = self.target.find(store)
        below = pinned_below(pins, self.path)
        if below:
            raise PropPinnedError(self.path, below)
        return t, pins, set_prop_at(t.props, self.path, self.value)

    def apply(self, store, index, prepared_op):
        t, pins, new_props = prepared_op
        t.props = new_props
        if self.pin:
            pins.add(self.path)


class UpdateProps(PropOperation):
    op: Literal["update_props"] = "update_props"
    props: Props

    def check(self, store, index):
        t, counts, pins = self.target.find(store)
        return t, counts, pins

    def apply(self, store, index, prepared_op):
        t, counts, pins = prepared_op
        t.props = merge_props(t.props, self.props, counts, pins)


class UnpinProp(PropOperation):
    op: Literal["unpin_prop"] = "unpin_prop"
    path: PropPath
    revote: bool = False

    def check(self, store, index):
        t, counts, pins = self.target.find(store)
        new_props, below = prepare_unpin(t.props, pins, counts, self.path, self.revote)
        return t, pins, new_props, below

    def apply(self, store, index, prepared_op):
        holder, pins, new_props, below = prepared_op
        pins.remove(self.path)
        if new_props is not None:
            holder.props = new_props
        return below


class PinProp(PropOperation):
    op: Literal["pin_prop"] = "pin_prop"
    path: PropPath

    def check(self, store, index):
        holder, _, pins = self.target.find(store)
        already_pinned = prepare_pin(holder.props, pins, self.path)
        return pins, already_pinned

    def apply(self, store, index, prepared_op):
        pins, already_pinned = prepared_op
        pins.add(self.path)  # a set, so pinning twice changes nothing
        return already_pinned


AnyOperation = Annotated[
    Union[AddNode, AddEdge, MergeNode, RemoveNode, RemoveEdge, SetProp, UpdateProps, PinProp, UnpinProp],
    Field(discriminator="op"),
]

from typing import Annotated, Any, Literal, Union
from uuid import UUID

from pydantic import BaseModel, Field

from sproutdb.graph import Edge, GraphIndex, Node, Props
from sproutdb.utils import PropPath, VoteCounts, prepare_pin, prepare_unpin, merge_props


class NodeReference(BaseModel):
    kind: Literal["node"] = "node"
    node_id: UUID

    def find(self, index: GraphIndex) -> tuple[Node, set[PropPath], VoteCounts]:
        store = index.store
        node = store._find_node(self.node_id)
        return node, store._node_pins[self.node_id], store._node_counts[self.node_id]


class EdgeReference(BaseModel):
    kind: Literal["edge"] = "edge"
    src_id: UUID
    relation_type: str
    dst_id: UUID

    def find(self, index: GraphIndex) -> tuple[Edge, set[PropPath], VoteCounts]:
        store = index.store
        store._require_endpoints(self.src_id, self.dst_id)
        key = (self.src_id, self.relation_type, self.dst_id)
        edge = store._find_edge(key)
        return edge, store._edge_pins[key], store._edge_counts[key]


OperationTarget = Annotated[Union[NodeReference, EdgeReference], Field(discriminator="kind")]


class Operation(BaseModel):
    def check(self, index: GraphIndex) -> Any:
        raise NotImplementedError

    def apply(self, index: GraphIndex, prepared_op: Any) -> Any:
        raise NotImplementedError

class PropOperation(Operation):
    target: OperationTarget

class UpdateProps(PropOperation):
    op: Literal["update_props"] = "update_props"
    props: Props

    def check(self, index):
        t, pins, counts = self.target.find(index)
        return t, pins, counts

    def apply(self, index, prepared_op):
        t, pins, counts = prepared_op
        t.props = merge_props(t.props, self.props, counts, pins)


class UnpinProp(PropOperation):
    op: Literal["unpin_prop"] = "unpin_prop"
    path: PropPath
    revote: bool = False

    def check(self, index):
        t, pins, counts = self.target.find(index)
        new_props, below = prepare_unpin(t.props, pins, counts, self.path, self.revote)
        return t, pins, new_props, below

    def apply(self, index, prepared_op):
        holder, pins, new_props, below = prepared_op
        pins.remove(self.path)
        if new_props is not None:
            holder.props = new_props
        return below


class PinProp(PropOperation):
    op: Literal["pin_prop"] = "pin_prop"
    path: PropPath

    def check(self, index):
        holder, pins, _ = self.target.find(index)
        already_pinned = prepare_pin(holder.props, pins, self.path)
        return pins, already_pinned

    def apply(self, index, prepared_op):
        pins, already_pinned = prepared_op
        pins.add(self.path)  # a set, so pinning twice changes nothing
        return already_pinned


AnyOperation = Annotated[Union[UpdateProps, PinProp, UnpinProp], Field(discriminator="op")]

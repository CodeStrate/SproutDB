from collections import defaultdict
from .schemas import Node, Edge, EdgeKey
from uuid import UUID
from src.exceptions import EdgeNotFoundError, DuplicateNodeError

class GraphStorage:
    def __init__(self):
        self._nodes: dict[UUID, Node] = {} # node_id -> Node object , stays plain dict
        self._pred: defaultdict[UUID, defaultdict[UUID, dict[str, Edge]]] = defaultdict(lambda: defaultdict(dict)) # dst_id -> src_id (reverse: keyed from dst)
        self._succ: defaultdict[UUID, defaultdict[UUID, dict[str, Edge]]] = defaultdict(lambda: defaultdict(dict)) # src_id -> dst_id (keyed from src)
        self._name_idx: defaultdict[str, list[UUID]] = defaultdict(list) # name -> [node_id, ...] can support duplicate names (i.e. Bob can be 2 diff nodes)

    
    def _add_node(self, node: Node) -> None:
        if node.id in self._nodes:
            raise DuplicateNodeError(node.id)

        self._nodes[node.id] = node
        self._name_idx[node.name].append(node.id)
        self._pred[node.id]
        self._succ[node.id] # merely accessing node.id in _succ will fetch the record or create the record {} if not already there. its not dead code. 

    def _add_edge(self, edge: Edge) -> None:
        if edge.src_id not in self._nodes or edge.dst_id not in self._nodes:
            raise KeyError(f"Both edge endpoints must exist in the graph.")

        edge_by_dst = self._succ[edge.src_id]
        edge_by_relation = edge_by_dst[edge.dst_id]

        # duplicate edge relation is prop update
        if edge.relation_type in edge_by_relation:
            edge_by_relation[edge.relation_type].props.update(edge.props)
            return

        edge_by_relation[edge.relation_type] = edge # edge by relation type gets assigned here so never should need a default
        self._pred[edge.dst_id][edge.src_id][edge.relation_type] = edge # pred is storing backwards

    def _neighbors(self, node_id: UUID) -> dict[UUID, dict[str, Edge]]:
        return self._succ.get(node_id, {})
    
    def _predecessors(self, node_id: UUID) -> dict[UUID, dict[str, Edge]]:
        return self._pred.get(node_id, {})

    def _remove_edge(self, key: EdgeKey):
        src_id, relation_type, dst_id = key
        # find the edge
        by_dst = self._succ.get(src_id, {})
        by_rel = by_dst.get(dst_id, {})
        if relation_type not in by_rel:
            raise EdgeNotFoundError(src_id, relation_type, dst_id)

        # delete the edge
        del self._succ[src_id][dst_id][relation_type]

        # prune
        if not self._succ[src_id][dst_id]:
            del self._succ[src_id][dst_id]
        # delete from pred
        del self._pred[dst_id][src_id][relation_type]

        # prune
        if not self._pred[dst_id][src_id]:
            del self._pred[dst_id][src_id]

    
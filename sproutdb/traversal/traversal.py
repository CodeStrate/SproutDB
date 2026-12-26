import heapq
from collections import deque
from typing import Literal
from uuid import UUID

from sproutdb.exceptions import InvalidWeightError, NegativeWeightError, NodeNotFoundError
from sproutdb.graph import Edge, GraphIndex, GraphStorage, Node, SubGraph


class GraphTraversal:
    def __init__(self, store: GraphStorage, index: GraphIndex):
        self._store = store
        self._index = index

    # helper for neighbors / predecessors
    def _next_nodes(self, node_id: UUID, relation_type: str | None, direction: str) -> list[UUID]:
        """Ids one hop from node_id in direction ("out", "in" or "both"), optionally only along
        relation_type. With "both" a node can appear twice.
        """
        next_nodes = []
        if direction in ("out", "both"):
            if relation_type is None:
                next_nodes.extend(self._index.get_neighbors(node_id))
            else:
                next_nodes.extend(self._index.get_neighbors_by_relation_type(node_id, relation_type))

        if direction in ("in", "both"):
            if relation_type is None:
                next_nodes.extend(self._index.get_predecessors(node_id))
            else:
                next_nodes.extend(self._index.get_predecessors_by_relation_type(node_id, relation_type))
        return next_nodes

    # BFS walk helper for bfs and subgraph
    def _walk_graph(
        self,
        starts: list[UUID],
        max_depth: int | None,
        max_nodes: int | None = None,
        direction: str = "out",
        relation_type: str | None = None,
    ) -> dict[UUID, int]:
        """Breadth-first walk from every start at once.

        Returns {node_id: depth} in visit order: starts first, then nearest nodes. Stops expanding
        at max_depth hops and stops entirely once max_nodes nodes are collected. Starts are
        always included.
        """
        visited: dict[UUID, int] = {}
        q = deque()
        for start in starts:
            if start not in visited:
                visited[start] = 0
                q.append((start, 0))

        while q:
            current_node, depth = q.popleft()
            if max_depth is not None and depth >= max_depth:
                continue
            for neighbor in self._next_nodes(current_node, relation_type, direction):
                if neighbor in visited:
                    continue
                # early return if we reach max_nodes
                if max_nodes is not None and len(visited) >= max_nodes:
                    return visited

                visited[neighbor] = depth + 1
                q.append((neighbor, depth + 1))

        return visited

    def bfs(
        self, start: UUID, relation_type: str | None = None, node_label: str | None = None, max_depth: int | None = None
    ) -> list[tuple[UUID, int]]:
        """Nodes reachable from start along outgoing edges, as (node_id, depth) in visit order.

        relation_type limits which edges are followed; node_label only filters the result, so
        nodes of other labels are still walked through. max_depth caps the hops from start.

        Raises NodeNotFoundError if start doesn't exist.
        """
        if start not in self._store._nodes:
            raise NodeNotFoundError(node_id=start)

        traversed_path: list[tuple[UUID, int]] = []

        visited = self._walk_graph([start], max_depth, relation_type=relation_type)
        for node_id, depth in visited.items():
            # Move the label filter in the end. traversing by label will break under this case Person -> Person -> Book,
            # if Person gets dropped Book label isn't reached
            # Better move is filter nodes by label as we append.
            if node_label is None or self._index.get_node_label(node_id) == node_label:
                traversed_path.append((node_id, depth))

        return traversed_path

    # dijkstra if weight, fall back to bfs otherwise
    def shortest_path(self, start: UUID, end: UUID, weight_key=None, relation_type: str | None = None) -> list:
        """Path from start to end as a list of node ids, or [] if end can't be reached. Follows
        outgoing edges, optionally only along relation_type.

        With weight_key, uses Dijkstra on that edge prop (a missing weight counts as 1).
        Without it, finds the fewest hops.

        Raises NodeNotFoundError naming a missing start or end. With weight_key, raises
        NegativeWeightError for a negative weight and InvalidWeightError for a weight that isn't
        a number (bools included). Weights are only checked on edges the search reaches.
        """
        self._store._require_endpoints(src_id=start, dst_id=end)

        if start == end:
            return [start]

        if weight_key is None:
            return self._bfs_shortest_path(start, end, relation_type)
        return self._dijkstra_shortest_path(start, end, weight_key, relation_type)

    def _bfs_shortest_path(self, start: UUID, end: UUID, relation_type: str | None = None) -> list:
        """Fewest-hops path from start to end along outgoing edges, or []."""
        parent = {start: None}
        q = deque([start])

        while q:
            current_node = q.popleft()
            if current_node == end:
                return self._reconstruct_path(parent, end)
            neighbors = (
                self._index.get_neighbors(current_node)
                if relation_type is None
                else self._index.get_neighbors_by_relation_type(current_node, relation_type)
            )
            for neighbor in neighbors:
                if neighbor not in parent:
                    parent[neighbor] = current_node
                    q.append(neighbor)

        return []

    def _dijkstra_shortest_path(self, start: UUID, end: UUID, weight_key, relation_type: str | None = None) -> list:
        """Lowest total weight path from start to end along outgoing edges, or [].
        Parallel relations between two nodes are separate candidates.

        Raises InvalidWeightError or NegativeWeightError on the first bad weight it relaxes.
        """
        parent = {start: None}
        dist = {start: 0}
        heap = [(0, start)]

        while heap:
            current_dist, current_node = heapq.heappop(heap)
            if current_node == end:
                return self._reconstruct_path(parent, end)
            if current_dist > dist[current_node]:
                continue  # stale entry: a shorter path to this node was already found

            if relation_type is None:
                # unfiltered as every (neighbor, relation_type) edge is its own candidate —
                # a multigraph with parallel edges of different weights isn't collapsed
                # to one edge per neighbor

                # dict[UUID, dict[str, Edge]]
                neighbor_edges = self._index.get_neighbors(current_node)
                edge_candidates = (
                    (neighbor, edge)
                    for neighbor, edges_by_relation in neighbor_edges.items()
                    for edge in edges_by_relation.values()
                )
            else:
                # dict[UUID, Edge]
                neighbor_edges = self._index.get_neighbor_edges_by_relation_type(current_node, relation_type)
                edge_candidates = neighbor_edges.items()

            for neighbor, edge in edge_candidates:
                weight = edge.props.get(weight_key, 1)
                if isinstance(weight, bool) or not isinstance(weight, (int, float)):
                    raise InvalidWeightError(
                        src_id=current_node, relation_type=edge.relation_type, dst_id=neighbor, weight=weight
                    )
                if weight < 0:
                    raise NegativeWeightError(src_id=current_node, dst_id=neighbor, weight=weight)

                new_dist = current_dist + weight
                if new_dist < dist.get(neighbor, float("inf")):
                    dist[neighbor] = new_dist
                    parent[neighbor] = current_node
                    heapq.heappush(heap, (new_dist, neighbor))

        return []

    def subgraph(
        self,
        seeds: list[UUID],
        depth: int = 1,
        direction: Literal["out", "in", "both"] = "both",
        max_nodes: int | None = None,
        relation_type: str | None = None,
    ) -> SubGraph:
        """Nodes within depth hops of seeds, plus the edges between them.

        The walk is breadth-first in direction ("out", "in" or "both"), so max_nodes keeps the
        nearest nodes; seeds are always kept. With relation_type, only that relation is walked
        and returned.

        Raises ValueError for bad arguments and NodeNotFoundError for an unknown seed.
        """
        if depth < 0:
            raise ValueError(f"Depth cannot be less than 0, passed ({depth})")

        if direction not in ["out", "in", "both"]:
            raise ValueError(f"Unknown direction provided to subgraph: ({direction})")

        if max_nodes is not None and max_nodes < 1:
            raise ValueError(f"Max nodes cannot be 0 and less than 1, passed ({max_nodes})")

        for seed in seeds:
            if seed not in self._store._nodes:
                raise NodeNotFoundError(node_id=seed)

        visited = self._walk_graph(
            starts=seeds, max_depth=depth, max_nodes=max_nodes, direction=direction, relation_type=relation_type
        )
        nodes: dict[UUID, Node] = {node_id: self._store._nodes[node_id] for node_id in visited}
        edges: list[Edge] = []
        for node_id in visited:
            for dst_id, by_rel in self._index.get_neighbors(node_id).items():
                if dst_id in visited:
                    if relation_type is None:
                        edges.extend(by_rel.values())  # values() -> Edge object
                    else:
                        rel_edge = by_rel.get(relation_type)
                        if rel_edge is not None:
                            edges.append(rel_edge)

        return SubGraph(nodes=nodes, edges=edges)

    @staticmethod
    def _reconstruct_path(parent, end):
        """Follow parent links back from end and return the path start-first."""
        path = []
        node = end
        while node is not None:
            path.append(node)
            node = parent[node]
        path.reverse()
        return path

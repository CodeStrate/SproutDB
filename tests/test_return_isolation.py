"""SproutDB results are detached snapshots, including nested JSON and error matches."""

import pytest

from sproutdb import AmbiguousNodeNameError, SproutDB
from tests.helpers import assert_index_consistent


@pytest.fixture
def graph():
    db = SproutDB()
    a = db.add_node("Alice", "Person", {"meta": {"chunks": [1]}})
    b = db.add_node("Acme", "Org")
    edge = db.add_edge(a.id, b.id, "works_at", {"meta": {"chunks": [2]}})
    return db, a, b, edge


@pytest.mark.parametrize(
    "read",
    [
        pytest.param(lambda db, a: a, id="add_node"),
        pytest.param(lambda db, a: db.merge_node("alice", "Person"), id="merge_node"),
        pytest.param(lambda db, a: db.get_node(a.id), id="get_node"),
        pytest.param(lambda db, a: db.find_node("alice"), id="find_node"),
        pytest.param(lambda db, a: db.find_nodes("alice")[0], id="find_nodes"),
        pytest.param(lambda db, a: db.get_nodes_by_label("Person")[0], id="get_nodes_by_label"),
        pytest.param(lambda db, a: next(n for n in db.list_nodes() if n.id == a.id), id="list_nodes"),
        pytest.param(lambda db, a: db.subgraph([a.id]).nodes[a.id], id="subgraph"),
        pytest.param(lambda db, a: db.set_node_prop(a.id, "meta", {"chunks": [1]}), id="set_node_prop"),
    ],
)
def test_node_result_cannot_change_storage(graph, read):
    db, a, _, _ = graph
    node = read(db, a)
    node.props["meta"]["chunks"].append(99)
    node.name = "Changed"
    stored = db.get_node(a.id)
    assert stored.props == {"meta": {"chunks": [1]}}
    assert stored.name == "Alice"
    assert_index_consistent(db._index)


@pytest.mark.parametrize(
    "read",
    [
        pytest.param(lambda db, a, b, edge: edge, id="add_edge"),
        pytest.param(lambda db, a, b, edge: db.add_edge(a, b, "works_at"), id="duplicate_edge"),
        pytest.param(lambda db, a, b, edge: db.get_edge(a, "works_at", b), id="get_edge"),
        pytest.param(lambda db, a, b, edge: db.list_edges()[0], id="list_edges"),
        pytest.param(lambda db, a, b, edge: db.get_edges_by_relation_type("works_at")[0], id="relation"),
        pytest.param(
            lambda db, a, b, edge: db.get_neighbor_edges_by_relation_type(a, "works_at")[b], id="neighbor_edges"
        ),
        pytest.param(lambda db, a, b, edge: db.get_neighbors(a)[b]["works_at"], id="neighbors"),
        pytest.param(lambda db, a, b, edge: db.get_predecessors(b)[a]["works_at"], id="predecessors"),
        pytest.param(lambda db, a, b, edge: db.subgraph([a]).edges[0], id="subgraph"),
    ],
)
def test_edge_result_cannot_change_storage(graph, read):
    db, a, b, original = graph
    edge = read(db, a.id, b.id, original)
    edge.props["meta"]["chunks"].clear()
    edge.relation_type = "changed"
    stored = db.get_edge(a.id, "works_at", b.id)
    assert stored.props == {"meta": {"chunks": [2]}}
    assert stored.relation_type == "works_at"
    assert_index_consistent(db._index)


@pytest.mark.parametrize("direction", ["out", "in"])
def test_adjacency_dicts_are_detached_at_both_levels(graph, direction):
    db, a, b, _ = graph
    if direction == "out":
        result, other = db.get_neighbors(a.id), b.id
    else:
        result, other = db.get_predecessors(b.id), a.id
    result[other].clear()
    result.clear()
    assert db.get_neighbors(a.id)[b.id]["works_at"].props == {"meta": {"chunks": [2]}}
    assert db.get_predecessors(b.id)[a.id]["works_at"].props == {"meta": {"chunks": [2]}}
    assert_index_consistent(db._index)


def test_clearing_neighbor_ids_preserves_relation_index(graph):
    db, a, b, _ = graph
    db.get_neighbors_by_relation_type(a.id, "works_at").clear()
    assert db.get_neighbors_by_relation_type(a.id, "works_at") == [b.id]
    assert_index_consistent(db._index)


@pytest.mark.parametrize("method", ["find_node", "merge_node"])
def test_ambiguous_matches_are_detached(graph, method):
    db, a, _, _ = graph
    db.add_node("ALICE", "Person", {"meta": {"chunks": [1]}})
    with pytest.raises(AmbiguousNodeNameError) as exc:
        if method == "find_node":
            db.find_node("Alice")
        else:
            db.merge_node("Alice", "Person")
    match = next(n for n in exc.value.matches if n.id == a.id)
    match.props["meta"]["chunks"].clear()
    assert db.get_node(a.id).props["meta"]["chunks"] == [1]


def test_later_writes_do_not_change_earlier_results(graph):
    db, a, b, edge = graph
    db.merge_node("Alice", "Person", {"meta": {"chunks": [3]}})
    db.add_edge(a.id, b.id, "works_at", {"meta": {"chunks": [4]}})
    assert db.get_node(a.id).props["meta"]["chunks"] == [1, 3]
    assert db.get_edge(a.id, "works_at", b.id).props["meta"]["chunks"] == [2, 4]
    assert a.props["meta"]["chunks"] == [1]
    assert edge.props["meta"]["chunks"] == [2]


@pytest.mark.parametrize(
    "write",
    [
        pytest.param(lambda db, a: db.update_node_props(a.id, {"tier": 1}), id="update_node_props"),
        pytest.param(lambda db, a: db.pin_node_prop(a.id, "meta"), id="pin_node_prop"),
        pytest.param(
            lambda db, a: (db.pin_node_prop(a.id, "meta"), db.unpin_node_prop(a.id, "meta"))[1], id="unpin_node_prop"
        ),
    ],
)
def test_node_write_results_cannot_change_storage(graph, write):
    db, a, _, _ = graph
    node = write(db, a)
    node.props["meta"]["chunks"].append(99)
    assert db.get_node(a.id).props["meta"] == {"chunks": [1]}


@pytest.mark.parametrize(
    "write",
    [
        pytest.param(lambda db, a, b: db.update_edge_props(a, "works_at", b, {"tier": 1}), id="update_edge_props"),
        pytest.param(lambda db, a, b: db.set_edge_prop(a, "works_at", b, "meta", {"chunks": [2]}), id="set_edge_prop"),
        pytest.param(lambda db, a, b: db.pin_edge_prop(a, "works_at", b, "meta"), id="pin_edge_prop"),
        pytest.param(
            lambda db, a, b: (db.pin_edge_prop(a, "works_at", b, "meta"), db.unpin_edge_prop(a, "works_at", b, "meta"))[
                1
            ],
            id="unpin_edge_prop",
        ),
    ],
)
def test_edge_write_results_cannot_change_storage(graph, write):
    db, a, b, _ = graph
    edge = write(db, a.id, b.id)
    edge.props["meta"]["chunks"].clear()
    assert db.get_edge(a.id, "works_at", b.id).props["meta"] == {"chunks": [2]}


def test_renaming_a_copy_leaves_name_and_label_lookups_alone(graph):
    db, a, _, _ = graph
    node = db.get_node(a.id)
    node.name = "Mallory"
    node.label = "Org"
    assert [n.id for n in db.find_nodes("alice")] == [a.id]
    assert db.find_nodes("mallory") == []
    assert [n.id for n in db.get_nodes_by_label("Person")] == [a.id]
    assert db.get_node_label(a.id) == "Person"


def test_changing_a_copied_edges_endpoints_leaves_lookups_alone(graph):
    db, a, b, _ = graph
    edge = db.get_edge(a.id, "works_at", b.id)
    edge.src_id, edge.dst_id = b.id, a.id
    assert [e.src_id for e in db.get_edges_by_relation_type("works_at")] == [a.id]
    assert db.get_neighbors_by_relation_type(a.id, "works_at") == [b.id]
    assert_index_consistent(db._index)


def test_results_are_equal_to_the_stored_state(graph):
    """Copies, not stale or partial views: equal by value to what the database holds."""
    db, a, b, _ = graph
    assert db.get_node(a.id) == db._store._nodes[a.id]
    assert db.get_node(a.id) is not db._store._nodes[a.id]
    stored_edge = db._store._find_edge((a.id, "works_at", b.id))
    assert db.get_edge(a.id, "works_at", b.id) == stored_edge
    sg = db.subgraph([a.id])
    assert sg.nodes[a.id] == db._store._nodes[a.id] and sg.edges == [stored_edge]

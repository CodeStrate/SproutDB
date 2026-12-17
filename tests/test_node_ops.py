import pytest
from uuid import uuid4

from sproutdb.graph import GraphStorage, GraphIndex
from sproutdb.engine.node_ops import NodeOperations
from sproutdb.exceptions import NodeNotFoundError, AmbiguousNodeNameError
from tests.helpers import assert_index_consistent


@pytest.fixture
def ops():
    store = GraphStorage()
    return NodeOperations(store, GraphIndex(store))


class TestFindNormalized:
    def test_find_node_ignores_case_and_whitespace(self, ops):
        node = ops.add_node("OpenAI", "Org")
        assert ops.find_node("  openai ") is node

    def test_find_node_miss_reports_the_queried_name(self, ops):
        with pytest.raises(NodeNotFoundError) as exc:
            ops.find_node("Nobody")
        assert exc.value.name == "Nobody"

    def test_find_node_ambiguous_across_variants(self, ops):
        ops.add_node("OpenAI", "Org")
        ops.add_node("openai", "Org")
        with pytest.raises(AmbiguousNodeNameError) as exc:
            ops.find_node("OPENAI")
        assert len(exc.value.matches) == 2


class TestMergeNode:
    def test_creates_when_absent(self, ops):
        node = ops.merge_node("OpenAI", "Org", {"founded": 2015})
        assert ops.get_node(node.id).props == {"founded": 2015}
        assert_index_consistent(ops.index)

    def test_returns_existing_for_case_variant(self, ops):
        first = ops.merge_node("OpenAI", "Org")
        second = ops.merge_node("openai ", "Org")
        assert second.id == first.id
        assert len(ops.find_nodes("openai")) == 1
        assert_index_consistent(ops.index)

    def test_keeps_first_seen_display_name(self, ops):
        ops.merge_node("OpenAI", "Org")
        node = ops.merge_node("openai", "Org")
        assert node.name == "OpenAI"

    def test_merges_props_into_existing(self, ops):
        ops.merge_node("OpenAI", "Org", {"founded": 2015})
        node = ops.merge_node("openai", "Org", {"hq": "SF"})
        assert node.props["founded"] == 2015 and node.props["hq"] == "SF"

    def test_existing_node_without_props_is_a_no_op(self, ops):
        """Regression: props=None reached dict.update(None) -> TypeError."""
        first = ops.merge_node("OpenAI", "Org", {"founded": 2015})
        again = ops.merge_node("openai", "Org")
        assert again.id == first.id and again.props == {"founded": 2015}

    def test_same_name_different_label_are_separate_entities(self, ops):
        company = ops.merge_node("Apple", "Company")
        fruit = ops.merge_node("apple", "Fruit")
        assert company.id != fruit.id
        assert ops.merge_node("APPLE", "Company").id == company.id

    def test_ambiguous_reports_only_same_label_candidates(self, ops):
        """Regression: the error carried every node with the name, any label."""
        ops.add_node("Apple", "Company")
        ops.add_node("apple", "Company")
        ops.add_node("Apple", "Fruit")
        with pytest.raises(AmbiguousNodeNameError) as exc:
            ops.merge_node("apple", "Company", {"x": 1})
        assert {n.label for n in exc.value.matches} == {"Company"}
        assert len(exc.value.matches) == 2

    def test_does_not_create_when_ambiguous(self, ops):
        ops.add_node("Apple", "Company")
        ops.add_node("apple", "Company")
        with pytest.raises(AmbiguousNodeNameError):
            ops.merge_node("apple", "Company")
        assert len(ops.find_nodes("apple")) == 2

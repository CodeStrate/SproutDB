import json
from collections import Counter

from sproutdb.utils.merge_props import merge_props


def ingest(first: dict, mentions: list[dict], pinned: set | None = None):
    """Seed like storage does at creation (merge into {}), then merge each mention."""
    counts: dict = {}
    pins = set(pinned or ())
    props = merge_props({}, first, counts, set())
    for mention in mentions:
        props = merge_props(props, mention, counts, pins)
    return props, counts


def votes(counts, *path):
    return {json.loads(k): v for k, v in counts.get(path, Counter()).items()}


class TestSeeding:
    def test_seeding_stores_every_value(self):
        props, _ = ingest({"type": "Org", "chunks": [1], "address": {"city": "Pune"}}, [])
        assert props == {"type": "Org", "chunks": [1], "address": {"city": "Pune"}}

    def test_seeding_votes_scalars_only_at_their_own_path(self):
        _, counts = ingest({"type": "Org", "chunks": [1], "address": {"city": "Pune"}}, [])
        assert votes(counts, "type") == {"Org": 1}
        assert votes(counts, "address", "city") == {"Pune": 1}
        assert ("chunks",) not in counts  # lists collect, they don't vote

    def test_counts_only_ever_hold_path_tuples(self):
        _, counts = ingest(
            {"type": "Org", "address": {"city": "Pune"}}, [{"type": "Co"}, {"address": "X"}, {"address": "X"}]
        )
        assert all(isinstance(k, tuple) for k in counts)


class TestScalarVote:
    def test_majority_flips_the_value(self):
        props, counts = ingest({"type": "Org"}, [{"type": "Company"}] * 3)
        assert props["type"] == "Company"
        assert votes(counts, "type") == {"Org": 1, "Company": 3}

    def test_tie_keeps_the_current_value(self):
        props, _ = ingest({"type": "Org"}, [{"type": "Company"}])
        assert props["type"] == "Org"

    def test_same_value_again_just_adds_a_vote(self):
        props, counts = ingest({"type": "Org"}, [{"type": "Org"}])
        assert props["type"] == "Org"
        assert votes(counts, "type") == {"Org": 2}

    def test_true_and_one_are_separate_votes(self):
        props, counts = ingest({"flag": True}, [{"flag": 1}, {"flag": 1}])
        assert props["flag"] == 1 and props["flag"] is not True
        assert counts[("flag",)] == Counter({"true": 1, "1": 2})

    def test_string_and_int_are_separate_votes(self):
        _, counts = ingest({"year": "2015"}, [{"year": 2015}])
        assert counts[("year",)] == Counter({'"2015"': 1, "2015": 1})

    def test_dict_key_order_does_not_split_a_vote(self):
        props, _ = ingest({"m": "a"}, [{"m": {"x": 1, "y": 2}}, {"m": {"y": 2, "x": 1}}])
        assert props["m"] == {"x": 1, "y": 2}


class TestTypeMismatches:
    def test_list_replaces_scalar_only_by_majority(self):
        once, _ = ingest({"type": "Org"}, [{"type": ["Org", "Co"]}])
        thrice, _ = ingest({"type": "Org"}, [{"type": ["Org", "Co"]}] * 3)
        assert once["type"] == "Org"
        assert thrice["type"] == ["Org", "Co"]

    def test_dict_survives_one_conflicting_scalar(self):
        """Regression: a dict never got a seed vote, so one plain mention won 1-0
        and replaced the whole dict."""
        props, _ = ingest({"address": {"city": "Pune"}}, [{"address": "Pune, India"}])
        assert props["address"] == {"city": "Pune"}

    def test_dict_replaced_by_scalar_majority(self):
        props, _ = ingest({"address": {"city": "Pune"}}, [{"address": "Pune, India"}] * 2)
        assert props["address"] == "Pune, India"


class TestNestedDicts:
    def test_merges_field_by_field(self):
        props, _ = ingest({"address": {"city": "Pune"}}, [{"address": {"zip": "411001"}}])
        assert props["address"] == {"city": "Pune", "zip": "411001"}

    def test_nested_scalar_votes_under_its_full_path(self):
        props, counts = ingest({"address": {"city": "Pune"}}, [{"address": {"city": "Mumbai"}}] * 2)
        assert props["address"]["city"] == "Mumbai"
        assert votes(counts, "address", "city") == {"Pune": 1, "Mumbai": 2}

    def test_nested_and_top_level_keys_with_same_name_do_not_share_votes(self):
        _, counts = ingest({"city": "A", "address": {"city": "B"}}, [])
        assert votes(counts, "city") == {"A": 1}
        assert votes(counts, "address", "city") == {"B": 1}


class TestListUnion:
    def test_ordered_union_without_duplicates(self):
        props, _ = ingest({"chunks": [1]}, [{"chunks": [2, 1]}, {"chunks": [3, 3]}])
        assert props["chunks"] == [1, 2, 3]

    def test_scalar_incoming_is_treated_as_one_item(self):
        props, _ = ingest({"chunks": [1]}, [{"chunks": 2}])
        assert props["chunks"] == [1, 2]

    def test_unhashable_items_are_deduplicated(self):
        props, _ = ingest({"refs": [{"id": 1}]}, [{"refs": [{"id": 1}, {"id": 2}]}])
        assert props["refs"] == [{"id": 1}, {"id": 2}]


class TestPins:
    def test_pinned_scalar_ignores_majority_but_keeps_counting(self):
        props, counts = ingest({"founded": 2016}, [{"founded": 2017}] * 5, pinned={("founded",)})
        assert props["founded"] == 2016
        assert votes(counts, "founded") == {2016: 1, 2017: 5}

    def test_pinned_list_is_not_unioned(self):
        props, _ = ingest({"chunks": [1]}, [{"chunks": [2]}], pinned={("chunks",)})
        assert props["chunks"] == [1]

    def test_pinned_dict_is_not_merged(self):
        props, _ = ingest({"address": {"city": "Pune"}}, [{"address": {"zip": "1"}}], pinned={("address",)})
        assert props["address"] == {"city": "Pune"}

    def test_pinned_child_survives_parent_losing_a_vote(self):
        props, _ = ingest({"address": {"city": "Pune"}}, [{"address": "X"}] * 3, pinned={("address", "city")})
        assert props["address"] == {"city": "Pune"}

    def test_pin_on_one_key_does_not_protect_a_sibling(self):
        props, _ = ingest({"a": 1, "b": 1}, [{"a": 2, "b": 2}] * 2, pinned={("a",)})
        assert props == {"a": 1, "b": 2}


class TestNoAliasing:
    def test_inputs_are_not_mutated(self):
        existing = {"chunks": [1], "meta": {"tags": ["a"]}, "type": "Org"}
        incoming = {"chunks": [2], "meta": {"tags": ["b"]}, "type": "Co", "new": [9]}
        before = (json.dumps(existing, sort_keys=True), json.dumps(incoming, sort_keys=True))
        merge_props(existing, incoming, {}, set())
        assert (json.dumps(existing, sort_keys=True), json.dumps(incoming, sort_keys=True)) == before

    def test_output_does_not_share_lists_with_inputs(self):
        existing = {"chunks": [1]}
        incoming = {"chunks": [2], "new": [9], "nested": {"l": [7]}}
        out = merge_props(existing, incoming, {}, set())
        existing["chunks"].append("x")
        incoming["new"].append("x")
        incoming["nested"]["l"].append("x")
        assert out == {"chunks": [1, 2], "new": [9], "nested": {"l": [7]}}

    def test_winner_is_a_fresh_object(self):
        winner = {"x": [1]}
        props, _ = ingest({"m": "a"}, [{"m": winner}, {"m": winner}])
        winner["x"].append(2)
        assert props["m"] == {"x": [1]}

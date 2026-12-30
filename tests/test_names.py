"""Name matching: normalize_name builds the lookup key that merge_node and find_nodes use.

The stored name always keeps its original spelling; only the key is normalized. These tests pin down
which spellings must find the same node and, just as important, which must not.
"""

import pytest
from pydantic import ValidationError

from sproutdb import SproutDB
from sproutdb.utils import normalize_name


class TestSameKey:
    @pytest.mark.parametrize(
        "variant",
        [
            "Acme Corp",
            "acme corp ",
            "ACME  CORP",
            "Acme\u00a0Corp",  # no-break space
            "Acme Corp.",
            "Acme, Corp",
            "“Acme Corp”",  # curly quotes
            '"Acme Corp"',
            "'Acme Corp'",
            "Acme-Corp",
            "Acme_Corp",
            "Ａｃｍｅ Corp",  # full-width letters
            "  “Acme Corp” ",  # spaces outside the quotes
            "(Acme Corp).",  # period after the bracket
            "“Acme Corp.”",
            "[Acme Corp]",
        ],
    )
    def test_variants_of_one_name(self, variant):
        assert normalize_name(variant) == "acme corp"

    @pytest.mark.parametrize(
        "a, b",
        [
            ("U.S.", "US"),
            ("Node.js", "Nodejs"),
            ("Coca-Cola", "Coca Cola"),
            ("SKU-1234", "SKU 1234"),
            ("Smith-Jones", "Smith Jones"),
            ("user_id", "user id"),
            ("café", "cafe\u0301"),  # composed vs decomposed accent
            ("ﬁnance", "finance"),  # ligature
        ],
    )
    def test_spellings_that_should_merge(self, a, b):
        assert normalize_name(a) == normalize_name(b)


class TestDifferentKeys:
    @pytest.mark.parametrize(
        "a, b",
        [
            ("-5", "5"),  # a leading minus is a sign, not a joiner
            ("-40 C", "40 C"),
            ("5-", "5"),
            ("3.14", "314"),  # a period between digits is a decimal point
            ("1.5", "15"),
            ("C++", "C"),
            ("C#", "C"),
            ("C++", "C#"),
            ("AT&T", "ATT"),
            ("re-sign", "resign"),  # a hyphen becomes a space, never nothing
        ],
    )
    def test_spellings_that_must_stay_apart(self, a, b):
        assert normalize_name(a) != normalize_name(b)

    def test_decimal_point_is_kept(self):
        assert normalize_name("Version 3.14") == "version 3.14"

    def test_leading_minus_is_kept(self):
        assert normalize_name("-5") == "-5"


class TestMergeNodeWithVariants:
    def test_variants_merge_into_one_node(self):
        """The review's case: realistic LLM variants of one company."""
        db = SproutDB()
        variants = ["Acme Corp", "acme corp ", "Acme Corp.", "Acme, Corp", "“Acme Corp”", "Acme-Corp", "Ａｃｍｅ Corp"]
        ids = {db.merge_node(v, "Org").id for v in variants}
        assert len(ids) == 1

    def test_first_spelling_is_kept_as_the_display_name(self):
        db = SproutDB()
        node = db.merge_node("Acme Corp.", "Org")
        db.merge_node("“acme corp”", "Org")
        assert db.get_node(node.id).name == "Acme Corp."

    def test_find_node_uses_the_same_key(self):
        db = SproutDB()
        node = db.add_node("Coca-Cola", "Brand")
        assert db.find_node("coca cola").id == node.id

    def test_what_normalization_does_not_merge(self):
        """Known limits (aliases and label synonyms need their own features): a short name, a
        legal suffix and a different label still make separate nodes."""
        db = SproutDB()
        ids = {
            db.merge_node("Acme Corp", "Org").id,
            db.merge_node("Acme", "Org").id,
            db.merge_node("Acme Corporation", "Org").id,
            db.merge_node("Acme Corp", "Company").id,
        }
        assert len(ids) == 4


class TestBlankAfterNormalization:
    @pytest.mark.parametrize("name", ["", "   ", '""', "()", "...", "_", "“ ”"])
    def test_names_with_nothing_left_are_rejected(self, name):
        with pytest.raises(ValidationError):
            SproutDB().add_node(name, "P")

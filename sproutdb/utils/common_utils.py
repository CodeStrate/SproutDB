# Common Utilities used by Sprout
import re
from unicodedata import normalize

_PERIOD = re.compile(r"(?<!\d)\.|\.(?!\d)")
_TABLE = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'", "_": " ", ",": ""})
_INNER_HYPHENS = re.compile(r"(?<=\S)-(?=\S)")


def normalize_name(name: str) -> str:
    """
    Normalizes a name (Node, etc) to a strict lowercase with casefolding, ensuring aliases get
    normalized aswell with re and unicode.
    """
    name = normalize("NFKC", name)  # turns Ａｃｍｅ into Acme and unifies accented characters.
    name = name.translate(_TABLE)  # make curly quotes straight, remove commas and underscores
    name = _INNER_HYPHENS.sub(" ", name)  # only strips in-between hyphens for node names
    name = _PERIOD.sub("", name)
    name = name.strip(" \"'()[]{}")  # remove brackets, quotes

    # join and split strip trailing, leading and extra spaces in between the name like "   Open  Ai " becomes "Open Ai".
    return " ".join(name.split()).casefold()  # casefold is a stricter lowercase, "Open Ai" -> "open ai"

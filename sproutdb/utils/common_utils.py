# Common Utilities used by Sprout
from typing import TypeVar

from pydantic import BaseModel

# a generic type so basemodel doesn't make users lose typehints.
T = TypeVar("T", bound=BaseModel)


def normalize_name(name: str) -> str:
    """
    Normalizes a name (Node, etc) to a strict lowercase with casefolding
    eg.
    user_input = "PyThOn"
    stored_word = "python"

    if user_input.casefold() == stored_word.casefold():
        print("Match found!")  # Output: Match found!
    """
    # join and split strip trailing, leading and extra spaces in between the name like "   Open  Ai " becomes "Open Ai".
    return " ".join(name.split()).casefold()  # casefold is a stricter lowercase, "Open Ai" -> "open ai"


def copy_obj(obj: T) -> T:
    """
    Returns a deep copy of a pydantic object. Used to protect direct storage mutations.
    """
    return obj.model_copy(deep=True)

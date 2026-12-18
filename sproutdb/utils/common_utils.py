# Common Utilities used by Sprout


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

import json
from collections import Counter
from copy import deepcopy
from typing import Any

from sproutdb.exceptions import PropNotFoundError, PropNotPinnedError

from .merge_types import PropPath, VoteCounts


def as_prop_path(path: str | PropPath) -> PropPath:
    """A bare string means a top-level key: "age" -> ("age",)."""
    if isinstance(path, str):
        return (path,)
    if not isinstance(path, tuple) or not all(isinstance(part, str) for part in path):
        raise TypeError(f"prop path must be a str or a tuple of str, got {path!r}")
    return path


def pinned_below(pins: set[PropPath], path: PropPath) -> list[PropPath]:
    pb = []
    for p in pins:
        if len(p) > len(path) and p[: len(path)] == path:
            pb.append(p)
    return sorted(pb)


# count a vote
def _count_vote(counts: VoteCounts, path: PropPath, value: Any) -> None:
    """Record one vote for value at path, keyed by its JSON so equal values count together."""
    val_key = json.dumps(value, sort_keys=True)
    counts.setdefault(path, Counter())[val_key] += 1


def _pick_vote_winner(counter: Counter, current_value: Any) -> Any:
    """Majority value from the counter, ties or an empty Counter keep current_value. Never makes changes to the counter itself."""
    # get key from current_value for counter
    current_key = json.dumps(current_value, sort_keys=True)
    current_votes = max(counter.get(current_key, 0), 1)  # at least 1 if key isn't there or is 0 for any reason.

    if current_votes >= max(counter.values(), default=0):
        return current_value

    winner_key = max(counter, key=counter.get)
    return json.loads(winner_key)


## Prop Merge Policy Utility - Merging by majority vote


def merge_props(
    existing_props: dict, incoming_props: dict, counts: VoteCounts, pinned_props: set[PropPath], _prefix: PropPath = ()
) -> dict:
    """Merge incoming_props into a copy of existing_props and return it.

    Lists gain new items in order, dicts merge key by key, and other values go to a majority
    vote recorded in counts (ties keep the current value). Pinned paths never change, though
    scalar votes for them are still counted, and a parent can't be replaced while a path
    inside it is pinned. Only counts is mutated.
    """
    # 1. copy existing_props
    current_props = dict(existing_props)

    # 2. iterate over incoming_props
    for key, new_value in incoming_props.items():
        path = _prefix + (key,)
        # case 1 : props path is in pinned props (protect these)
        if path in pinned_props:
            if not isinstance(new_value, (list, dict)):
                _count_vote(counts, path, new_value)
            continue

        # case 2: key isnt in current props
        if key not in current_props:
            # store it
            if isinstance(new_value, dict):
                current_props[key] = merge_props({}, new_value, counts, pinned_props, path)
            else:
                current_props[key] = deepcopy(new_value)
                if not isinstance(new_value, list):
                    _count_vote(counts, path, new_value)
            continue

        # case 3: both existing value and new_value are dicts
        if isinstance(current_props[key], dict) and isinstance(new_value, dict):
            # recursively call merge
            current_props[key] = merge_props(current_props[key], new_value, counts, pinned_props, path)
            continue

        # case 4: existing value is a list
        if isinstance(current_props[key], list):
            incoming_items = new_value if isinstance(new_value, list) else [new_value]
            merged = list(current_props[key])
            # add new values to list
            for item in incoming_items:
                if item not in merged:
                    merged.append(item)

            current_props[key] = merged
            continue

        # case 5: else, vote
        else:
            # protect pinned_props
            if any(p[: len(path)] == path for p in pinned_props):
                continue

            counter = counts.setdefault(path, Counter())
            current_key = json.dumps(current_props[key], sort_keys=True)

            if counter[current_key] == 0:
                counter[current_key] = 1

            _count_vote(counts, path, new_value)

            # pick winner.
            current_props[key] = _pick_vote_winner(counter, current_props[key])

    return current_props


def get_prop_at(props: dict, path: PropPath) -> Any:
    if len(path) == 0:
        raise ValueError("Props path is empty. Cannot get prop.")
    current = props
    for key in path:
        current = current[key]

    return current


def set_prop_at(props: dict, path: PropPath, value: Any) -> dict:
    """Return a copy of props with value set at path, copying each level on the way down and
    creating missing dicts. props itself isn't modified.

    Raises ValueError for an empty path and TypeError if a level on the path isn't a dict.
    """
    if len(path) == 0:
        raise ValueError(f"Props path is empty. Cannot set prop: {value}")

    result_props = dict(props)
    current = result_props

    for key in path[:-1]:
        child = current.get(key, {})
        if not isinstance(child, dict):
            raise TypeError(f"Path contains non-dict levels: {child} : {type(child)}")
        child = dict(child)  # copy level
        current[key] = child  # assign
        current = child  # go down the level

    # assign value at the last level
    current[path[-1]] = deepcopy(value)
    return result_props


def prepare_pin(props: dict, pins: set[PropPath], path: PropPath) -> bool:
    """Check that path can be pinned and return whether it already is.

    Raises PropNotFoundError if path doesn't exist in props, including when a level on the
    way down isn't a dict. Mutates nothing.
    """
    try:
        get_prop_at(props, path)
    except (KeyError, TypeError):
        # TypeError: a level on the path is a list, str or number, so the next key can't exist
        raise PropNotFoundError(path) from None
    return path in pins


def prepare_unpin(
    props: dict, pins: set[PropPath], counts: VoteCounts, path: PropPath, revote: bool = False
) -> tuple[dict | None, list[PropPath]]:
    below = pinned_below(pins, path)

    if path not in pins:
        raise PropNotPinnedError(path, below)
    new_props = None
    if revote:
        counter = counts.get(path)
        if counter:
            current = get_prop_at(props, path)
            winner = _pick_vote_winner(counter, current)
            if winner != current:
                new_props = set_prop_at(props, path, winner)  # value gets revoted

    return new_props, below

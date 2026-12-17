import json
from collections import Counter
from copy import deepcopy
from typing import Any

## Prop Merge Policy Utility - Merging by majority vote

PropPath = tuple[str, ...]  # ellipsis here just makes it a tuple of strings of any length
VoteCounts = dict[PropPath, Counter]


def as_prop_path(path: str | PropPath) -> PropPath:
    """A bare string means a top-level key: "age" -> ("age",)."""
    if isinstance(path, str):
        return (path,)
    if not isinstance(path, tuple) or not all(isinstance(part, str) for part in path):
        raise TypeError(f"prop path must be a str or a tuple of str, got {path!r}")
    return path


# count a vote
def _count_vote(counts: VoteCounts, path: PropPath, value: Any) -> None:
    val_key = json.dumps(value, sort_keys=True)
    counts.setdefault(path, Counter())[val_key] += 1


def merge_props(
    existing_props: dict, incoming_props: dict, counts: VoteCounts, pinned_props: set[PropPath], _prefix: PropPath = ()
) -> dict:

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

            # pick winner : one with the higher counts.
            if counter[current_key] != max(counter.values()):
                winner_key = max(counter, key=counter.get)
                current_props[key] = json.loads(winner_key)

    return current_props


def set_prop_at(props: dict, path: PropPath, value: Any) -> dict:
    if len(path) == 0:
        raise ValueError(f"Props path is empty. Cannot set prop: {value}") from None

    result_props = dict(props)
    current = result_props

    for key in path[:-1]:
        child = current.get(key, {})
        if not isinstance(child, dict):
            raise TypeError(f"Path contains non-dict levels: {child} : {type(child)}") from None
        child = dict(child)  # copy level
        current[key] = child  # assign
        current = child  # go down the level

    # assign value at the last level
    current[path[-1]] = deepcopy(value)
    return result_props

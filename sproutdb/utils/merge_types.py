from collections import Counter

PropPath = tuple[str, ...]  # ellipsis here just makes it a tuple of strings of any length
VoteCounts = dict[PropPath, Counter]

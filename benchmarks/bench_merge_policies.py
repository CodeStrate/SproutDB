"""Compare props merge policies on a simulated GraphRAG ingest stream.

Each entity is mentioned a Zipf-like number of times (a few head entities
hundreds of times, most entities a handful). Every mention carries the props
an LLM extractor would emit for it. All policies ingest the same stream.

Two data modelings are run:
  scalar     every field is emitted as a scalar, as a naive pipeline would.
  convention per-observation fields (description, confidence) are lists;
             single-truth fields (type, founded) stay scalar.

Run: uv run python benchmarks/bench_merge_policies.py [--entities N] [--seed S]
"""

import argparse
import copy
import json
import random
import time
from collections import Counter, defaultdict


class MergeConflict(Exception):
    pass


def _union(old: list, new: list) -> list:
    out = list(old)
    for item in new:
        if item not in out:
            out.append(item)
    return out


def _structural_merge(existing: dict, incoming: dict, on_scalar_conflict) -> dict:
    out = dict(existing)
    for key, new in incoming.items():
        if key not in out:
            out[key] = copy.deepcopy(new)
            continue
        old = out[key]
        if isinstance(old, list):
            out[key] = _union(old, new if isinstance(new, list) else [new])
        elif isinstance(old, dict) and isinstance(new, dict):
            out[key] = _structural_merge(old, new, on_scalar_conflict)
        elif old != new:
            out[key] = on_scalar_conflict(key, old, new)
    return out


def overwrite(existing, incoming, _counts):
    return {**existing, **copy.deepcopy(incoming)}


def new_wins(existing, incoming, _counts):
    return _structural_merge(existing, incoming, lambda k, old, new: new)


def first_wins(existing, incoming, _counts):
    return _structural_merge(existing, incoming, lambda k, old, new: old)


def promote_to_list(existing, incoming, _counts):
    return _structural_merge(existing, incoming, lambda k, old, new: [old, new])


def raise_on_conflict(existing, incoming, _counts):
    def conflict(k, old, new):
        raise MergeConflict(k)

    return _structural_merge(existing, incoming, conflict)


def always_list(existing, incoming, _counts):
    as_lists = {k: v if isinstance(v, list) else [v] for k, v in incoming.items()}
    return _structural_merge(existing, as_lists, lambda k, old, new: new)


def majority(existing, incoming, counts):
    """Scalars resolve to the most frequently observed value. Needs a per-key
    value counter stored alongside the node, which the others do not."""
    for key, new in incoming.items():
        if not isinstance(new, (list, dict)):
            counts[key][json.dumps(new)] += 1
    return _structural_merge(
        existing,
        incoming,
        lambda k, old, new: json.loads(counts[k].most_common(1)[0][0]),
    )


POLICIES = {
    "overwrite (today)": overwrite,
    "new_wins": new_wins,
    "first_wins": first_wins,
    "promote_to_list": promote_to_list,
    "raise_on_conflict": raise_on_conflict,
    "always_list": always_list,
    "majority (+counts)": majority,
}

PER_OBSERVATION = ("description", "confidence", "chunk_ids", "aliases")
SINGLE_TRUTH = ("type", "founded")


def generate(n_entities: int, rng: random.Random, type_noise: float, founded_noise: float):
    types = ["Person", "Organization", "Location", "Event", "Product"]
    truths, stream = {}, []
    chunk = 0
    for e in range(n_entities):
        truth = {"type": rng.choice(types), "founded": rng.randint(1900, 2025)}
        truths[e] = truth
        paraphrases = [f"entity {e} paraphrase {i}" for i in range(rng.randint(2, 8))]
        aliases = [f"alias {e}-{i}" for i in range(rng.randint(1, 4))]
        mentions = min(int(rng.paretovariate(1.1)), 400)
        for _ in range(mentions):
            chunk += 1
            stream.append(
                (
                    e,
                    {
                        "description": rng.choice(paraphrases),
                        "confidence": round(rng.uniform(0.5, 1.0), 2),
                        "type": rng.choice(types) if rng.random() < type_noise else truth["type"],
                        "founded": truth["founded"] + rng.choice([-1, 1, 10])
                        if rng.random() < founded_noise
                        else truth["founded"],
                        "chunk_ids": [chunk],
                        "aliases": [rng.choice(aliases)],
                    },
                )
            )
    rng.shuffle(stream)
    return truths, stream


def to_convention(props: dict) -> dict:
    out = dict(props)
    out["description"] = [props["description"]]
    out["confidence"] = [props["confidence"]]
    return out


def _values(v) -> set:
    return {json.dumps(x) for x in v} if isinstance(v, list) else {json.dumps(v)}


def _canonical(props: dict) -> str:
    return json.dumps({k: sorted(_values(v)) for k, v in props.items()}, sort_keys=True)


def ingest(policy, stream):
    nodes: dict = {}
    counts: dict = defaultdict(lambda: defaultdict(Counter))
    first_type: dict = {}
    type_changed: set = set()
    failed = 0
    t0 = time.perf_counter()
    for e, props in stream:
        try:
            nodes[e] = policy(nodes.get(e, {}), props, counts[e])
        except MergeConflict:
            failed += 1
            continue
        for k, v in nodes[e].items():
            first_type.setdefault((e, k), type(v))
            if type(v) is not first_type[(e, k)]:
                type_changed.add((e, k))
    elapsed = time.perf_counter() - t0
    return nodes, len(type_changed), failed, elapsed


def evaluate(name, policy, truths, stream, reorder_stream):
    nodes, type_changed, failed, elapsed = ingest(policy, stream)

    observed: dict = defaultdict(lambda: defaultdict(set))
    for e, props in stream:
        for k, v in props.items():
            observed[e][k] |= _values(v)

    def retention(fields):
        kept = total = 0
        for e, by_key in observed.items():
            for k in fields:
                vals = by_key.get(k, set())
                total += len(vals)
                kept += len(vals & _values(nodes.get(e, {}).get(k, [])))
        return kept / total if total else 1.0

    correct = present = n = 0
    for e, truth in truths.items():
        if e not in nodes:
            continue
        for k in SINGLE_TRUTH:
            if k not in nodes[e]:
                continue
            n += 1
            final = nodes[e][k]
            truth_json = json.dumps(truth[k])
            present += truth_json in _values(final)
            correct += (not isinstance(final, list)) and json.dumps(final) == truth_json

    reordered, *_ = ingest(policy, reorder_stream)
    differs = sum(_canonical(nodes.get(e, {})) != _canonical(reordered.get(e, {})) for e in nodes)

    keys = sum(len(p) for p in nodes.values())
    size = len(json.dumps(list(nodes.values())).encode())
    return {
        "policy": name,
        "obs_kept": retention(PER_OBSERVATION),
        "truth_correct": correct / n if n else 0.0,
        "truth_present": present / n if n else 0.0,
        "type_changed": type_changed / keys if keys else 0.0,
        "order_dep": differs / len(nodes) if nodes else 0.0,
        "failed": failed / len(stream),
        "us_per_merge": elapsed / len(stream) * 1e6,
        "size_mb": size / 1e6,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--entities", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--type-noise", type=float, default=0.03)
    ap.add_argument("--founded-noise", type=float, default=0.10)
    args = ap.parse_args()

    truths, stream = generate(args.entities, random.Random(args.seed), args.type_noise, args.founded_noise)
    reorder = list(stream)
    random.Random(args.seed + 1).shuffle(reorder)
    counts = Counter(e for e, _ in stream)
    print(
        f"{args.entities} entities, {len(stream)} mentions, max {max(counts.values())} mentions/entity, "
        f"type noise {args.type_noise:.0%}, founded noise {args.founded_noise:.0%}, seed {args.seed}\n"
    )

    for modeling, s, r in [
        ("scalar", stream, reorder),
        ("convention", [(e, to_convention(p)) for e, p in stream], [(e, to_convention(p)) for e, p in reorder]),
    ]:
        print(f"== modeling: {modeling}")
        print(
            f"{'policy':20s} {'obs_kept':>9s} {'truth_ok':>9s} {'truth_in':>9s} {'type_chg':>9s} "
            f"{'order_dep':>9s} {'failed':>7s} {'us/merge':>9s} {'size_MB':>8s}"
        )
        for name, policy in POLICIES.items():
            m = evaluate(name, policy, truths, s, r)
            print(
                f"{m['policy']:20s} {m['obs_kept']:9.1%} {m['truth_correct']:9.1%} {m['truth_present']:9.1%} "
                f"{m['type_changed']:9.1%} {m['order_dep']:9.1%} {m['failed']:7.1%} "
                f"{m['us_per_merge']:9.2f} {m['size_mb']:8.2f}"
            )
        print()


if __name__ == "__main__":
    main()

"""Rebuild the final 800 IDs from the frame and the retained subset."""
from collections import defaultdict
import csv
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1] / "manifests"


def load(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def select(records):
    """Allocate final counts by largest remainder, then sample additional IDs."""
    groups = defaultdict(set)
    retained = set()
    for row in records:
        key = row["dataset"], row["condition"], int(row["views"])
        window = row["window_id"]
        groups[key].add(window)
        if int(row["retained"]):
            retained.add(window)

    exhausted = {key for key, group in groups.items() if group <= retained}
    remaining = sorted(groups.keys() - exhausted)
    target = 800 - sum(len(groups[key]) for key in exhausted)
    total = sum(len(groups[key]) for key in remaining)
    shares = {key: divmod(target * len(groups[key]), total) for key in remaining}
    quota = {key: shares[key][0] for key in remaining}
    ranked = sorted(remaining, key=lambda key: (-shares[key][1], key))
    for key in ranked[:target - sum(quota.values())]:
        quota[key] += 1

    chosen = set(retained)
    rng = np.random.Generator(np.random.PCG64(20261221))
    for key in remaining:
        candidates = sorted(groups[key] - retained)
        count = quota[key] - len(groups[key] & retained)
        if count:
            for j in rng.choice(len(candidates), size=count, replace=False):
                chosen.add(candidates[j])
    return chosen


def main():
    selected = select(load("sampling_frame.csv"))
    observed = load("panel800.csv")
    if len(selected) != 800 or len(observed) != 800 or selected != {r["window_id"] for r in observed}:
        raise ValueError("The selected IDs differ from the distributed panel")
    print("The selection matches all 800 window IDs.")


if __name__ == "__main__":
    main()

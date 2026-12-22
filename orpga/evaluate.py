"""Score saved ORPGA partitions against identity or pairwise geometric references.

Run "python -m orpga.evaluate --help" from the project root. Standard library only.
"""
import argparse
import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

METRICS = ("F1", "P", "R", "WOR", "CGR", "Coverage")
LEVELS = ("dataset", "views", "condition", "scene_or_video")
TOLERANCE = 1e-10


def partition_sha256(groups):
    """Keep all singleton observations. Group and member order are immaterial."""
    canonical = sorted(sorted(list(node) for node in g) for g in groups)
    data = json.dumps(canonical, separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


def _partition(groups, universe):
    seen = set()
    result = []
    for group in groups:
        views = set()
        members = set()
        for node in group:
            vertex = tuple(node)
            if len(vertex) != 2 or any(type(i) is not int for i in vertex):
                raise ValueError("Each observation must be an integer [view, index] pair")
            if vertex not in universe or vertex in seen:
                raise ValueError(f"Out-of-range or repeated observation {vertex}")
            if vertex[0] in views:
                raise ValueError(f"Group contains two observations of view {vertex[0]}")
            seen.add(vertex)
            members.add(vertex)
            views.add(vertex[0])
        if not members:
            raise ValueError("An empty group does not represent an unmatched observation")
        result.append(frozenset(members))
    if seen != universe:
        raise ValueError("Every observation must appear, including unmatched singletons")
    return result


def _edges(groups):
    return {edge for group in groups for edge in combinations(sorted(group), 2)}


def _identity(partition, sizes, universe, reference):
    labels = reference["labels"]
    mask = reference.get("ignore_mask", [[False] * n for n in sizes])
    if list(map(len, labels)) != sizes or list(map(len, mask)) != sizes:
        raise ValueError("Identity reference dimensions differ from the observations")
    active = {(v, i) for v, i in universe if not mask[v][i]}
    counts = defaultdict(set)
    for v, i in active:
        label = labels[v][i]
        if label >= 0:
            counts[label].add((v, i))
    truth = {frozenset(g) for g in counts.values() if len(g) > 1}
    predicted = {g & active for g in partition if len(g & active) > 1}
    return _edges(truth), _edges(predicted), len(active), len(truth & predicted), len(truth)


def _pair_blocks(reference):
    if "pair_reference" in reference:
        for block in reference["pair_reference"]:
            yield tuple(block["views"]), block
    else:
        # The Oxford representation stores the 3-pixel domain by view pair.
        for key, block in reference["pair_references"]["3"].items():
            yield tuple(int(v) for v in key.split("_")), block


def _geometry(partition, sizes, universe, reference):
    # An endpoint may be ambiguous for one partner view and valid for another.
    by_pair = {pair: set() for pair in combinations(range(len(sizes)), 2)}
    for (v, i), (w, j) in _edges(partition):
        by_pair[v, w].add((i, j))
    truth, predicted = set(), set()
    for pair, block in _pair_blocks(reference):
        if pair not in by_pair:
            raise ValueError(f"Unexpected or repeated reference view pair {pair}")
        v, w = pair
        if float(block.get("threshold_pixels", 3.0)) != 3.0:
            raise ValueError("Expected frozen 3-pixel pairwise references")
        if (block.get("source_count", sizes[v]), block.get("target_count", sizes[w])) != (
            sizes[v], sizes[w]
        ):
            raise ValueError(f"Observation count mismatch for view pair {pair}")
        omit_v = set(block["ignored_source_indices"])
        omit_w = set(block["ignored_target_indices"])
        if not omit_v <= set(range(sizes[v])) or not omit_w <= set(range(sizes[w])):
            raise ValueError(f"Invalid ambiguity index for view pair {pair}")
        for i, j in block["pairs"]:
            if (v, i) not in universe or (w, j) not in universe:
                raise ValueError(f"Invalid reference endpoint for view pair {pair}")
            truth.add(((v, i), (w, j)))
        for i, j in by_pair.pop(pair):
            if i not in omit_v and j not in omit_w:
                predicted.add(((v, i), (w, j)))
    if by_pair:
        raise ValueError("Missing geometric reference for one or more view pairs")
    return truth, predicted, len(universe), None, None


def score(groups, sizes, reference):
    """Compute frozen window-level metrics. Undefined values remain None."""
    sizes = list(sizes)
    universe = {(v, i) for v, n in enumerate(sizes) for i in range(n)}
    partition = _partition(groups, universe)
    identity = "labels" in reference
    scorer = _identity if identity else _geometry
    truth, predicted, n, recovered, true_groups = scorer(partition, sizes, universe, reference)
    tp = len(truth & predicted)
    fp = len(predicted) - tp
    fn = len(truth) - tp
    linked = {node for e in predicted for node in e}
    wrong = {node for e in predicted - truth for node in e}
    raw = sum(len(g) * (len(g) - 1) // 2 for g in partition)
    # Identity precision requires a positive reference. Geometric precision
    # remains zero when a measured prediction exists but no reference edge does.
    return {
        "TP": tp, "FP": fp, "FN": fn,
        "P": tp / len(predicted) if predicted and (truth or not identity) else None,
        "R": tp / len(truth) if truth else None,
        "F1": 2 * tp / (len(truth) + len(predicted)) if truth else None,
        "WOR": len(wrong) / n if n else None,
        "Coverage": len(linked) / n if n else None,
        "CGR": recovered / true_groups if true_groups else None,
        "raw_edges": raw, "ignored_edges": raw - len(predicted),
        "evaluable_observations": n, "linked_observations": len(linked),
        "wrong_observations": len(wrong), "recovered_groups": recovered,
        "true_groups": true_groups, "empty_output": raw == 0,
        "empty_after_exclusion": not predicted,
    }


def score_files(observations, prediction, reference, panel_row=None):
    """Load the reference only after a valid saved result has been identified."""
    meta = panel_row or {}
    raw = Path(observations).read_bytes()
    input_hash = hashlib.sha256(raw).hexdigest()
    sizes = [len(view) for view in json.loads(raw)["points"]]
    result = json.loads(Path(prediction).read_bytes())
    if result["status"] != "VALID":
        raise ValueError(f"Cannot score a {result['status']} prediction")
    if result["input_sha256"] != input_hash or meta.get("input_hash", input_hash) != input_hash:
        raise ValueError("Prediction or panel points to a different observation file")
    if panel_row is not None:
        if int(meta["views"]) != len(sizes):
            raise ValueError("Number of views does not match the manifest")
        if int(result["seed"]) != int(meta.get("seed") or 2026111831):
            raise ValueError("Unexpected seed for the frozen panel")
    raw_ref = Path(reference).read_bytes()
    ref_hash = hashlib.sha256(raw_ref).hexdigest()
    if meta.get("evaluation_hash", ref_hash) != ref_hash:
        raise ValueError("Reference file does not match the manifest")
    metrics = score(result["groups"], sizes, json.loads(raw_ref))
    return {
        "input_sha256": input_hash, "reference_sha256": ref_hash, "seed": result["seed"],
        "partition_sha256": partition_sha256(result["groups"]), **metrics,
    }


def _mean(values):
    available = [x for x in values if x is not None]
    return math.fsum(available) / len(available) if available else None


def aggregate(records):
    """Average within source, then equally across sources, conditions, view counts and datasets."""
    buckets = defaultdict(list)
    for row in records:
        buckets[tuple(row[k] for k in LEVELS)].append(row)
    tables = {}
    for depth, name in enumerate(("by_source", "by_condition", "by_view", "by_dataset", "overall")):
        parents = defaultdict(list)
        output = []
        for key, children in sorted(buckets.items()):
            summary = dict(zip(LEVELS, key))
            summary["windows"] = sum(r["windows"] for r in children) if depth else len(children)
            summary["empty_windows"] = sum(
                r["empty_windows"] if depth else r["empty_output"] for r in children
            )
            for metric in METRICS:
                summary[metric] = _mean(r[metric] for r in children)
                count_key = metric + "_defined_windows"
                summary[count_key] = sum(
                    r[count_key] if depth else r[metric] is not None for r in children
                )
            output.append(summary)
            parents[key[:-1]].append(summary)
        tables[name] = output
        buckets = parents
    return tables


def _indexed(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    keyed = {row["window_id"]: row for row in rows}
    if not keyed or len(rows) != len(keyed):
        raise ValueError(f"Expected unique, nonempty rows in {path}")
    for window in keyed:
        if not window or window in {".", ".."} or "/" in window or "\\" in window or ":" in window:
            raise ValueError(f"Invalid window ID in {path}")
    return keyed


def compare(records, expected):
    """Compare groups irrespective of order and scores before display rounding."""
    differences = []
    for row in records:
        window = row["window_id"]
        baseline = expected[window]
        for name in ("partition_sha256", "TP", "FP", "FN", *METRICS):
            value = row[name]
            text = baseline[name].strip()
            if name == "partition_sha256":
                match = text == value
            elif text.lower() in {"", "na", "none", "null", "nan"}:
                match = value is None
            else:
                threshold = 0 if name in ("TP", "FP", "FN") else TOLERANCE
                match = value is not None and abs(value - float(text)) <= threshold
            if not match:
                differences.append({"window_id": window, "field": name, "expected": text, "observed": value})
    return differences


def write_table(path, rows, fields=None):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate_panel(panel, runs, out, expected_path=None, window_id=None):
    panel_rows = _indexed(panel / "panel.csv")
    if window_id and window_id not in panel_rows:
        raise ValueError(f"Unknown window {window_id}")
    selected = [window_id] if window_id else list(panel_rows)
    records = []
    for window in selected:
        meta = panel_rows[window]
        name = window + ".json"
        try:
            values = score_files(panel / "observations" / name, runs / window / "prediction.json",
                                 panel / "evaluation_only" / name, meta)
        except (ValueError, KeyError, OSError, TypeError) as exc:
            raise ValueError(f"{window}: {exc}") from exc
        row = {k: meta[k] for k in ("window_id", *LEVELS)}
        row["views"] = int(row["views"])
        records.append({**row, **values})
    summary = aggregate(records)
    result = dict(summary["overall"][0], compared=False)
    changes = []
    # Expected results are never used in solving, scoring or selecting records.
    if expected_path:
        expected = _indexed(expected_path)
        if (not window_id and set(expected) != set(panel_rows)) or any(w not in expected for w in selected):
            raise ValueError("Expected results and selected panel have different window IDs")
        changes = compare(records, expected)
        result.update(
            compared=True,
            matching_partitions=len(records) - sum(c["field"] == "partition_sha256" for c in changes),
            matching_metrics=len(records) - len({c["window_id"] for c in changes
                                                if c["field"] != "partition_sha256"}),
            differing_windows=len({c["window_id"] for c in changes}),
        )
    out.mkdir(parents=True, exist_ok=True)
    write_table(out / "per_window.csv", records)
    for name, table in summary.items():
        write_table(out / f"{name}.csv", table)
    write_table(out / "differences.csv", changes, ["window_id", "field", "expected", "observed"])
    (out / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, help="Directory containing panel.csv and paired JSON files")
    parser.add_argument("--runs", type=Path, help="Directory containing one prediction subdirectory per ID")
    parser.add_argument("--out", type=Path, help="Directory for panel reports")
    parser.add_argument("--expected", type=Path, help="Optional CSV of frozen scores and canonical group digests")
    parser.add_argument("--window", help="Score one panel window and keep the same report format")
    parser.add_argument("--input", type=Path, help="One coordinate JSON file")
    parser.add_argument("--prediction", type=Path, help="One saved prediction JSON file")
    parser.add_argument("--reference", type=Path, help="One frozen reference JSON file")
    args = parser.parse_args(argv)
    try:
        if args.panel:
            if not args.runs or not args.out or args.input or args.prediction or args.reference:
                parser.error("Use --panel with --runs and --out, optionally --window and --expected")
            result = evaluate_panel(args.panel, args.runs, args.out, args.expected, args.window)
        else:
            if not all((args.input, args.prediction, args.reference)) or any(
                (args.runs, args.out, args.window, args.expected)
            ):
                parser.error("Provide --input, --prediction and --reference for one window")
            result = score_files(args.input, args.prediction, args.reference)
    except (OSError, ValueError, TypeError, KeyError, IndexError, ArithmeticError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))
    return int(bool(result.get("differing_windows")))


if __name__ == "__main__":
    sys.exit(main())

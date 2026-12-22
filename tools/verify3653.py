"""Evaluate ORPGA on the 3,653-window panel. Optionally compare a traced run."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
import json
from pathlib import Path
import sys
import tarfile

from evaluation.aggregate import MAIN, REPEAT, POOL, Observation, macro, pct
from orpga.evaluate import METRICS, score_files, write_table
from ._window_check import FIELDS, compare_window, indexed, load, number, read_csv

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "data" / "panel3653"
N = 3653
SEED = 2026111831
GROUP = ("cohort", "dataset", "condition", "views")


def score_window(job):
    panel, runs, meta, ref, state = job
    wid = meta["window_id"]
    name = wid + ".json"
    try:
        path = runs / wid / "prediction.json"
        prediction = load(path)
        if not prediction["partition_legal"] or prediction["completed_initial_states"] != 6:
            raise ValueError("Invalid or incomplete ORPGA prediction")
        values = score_files(
            panel / "observations" / name,
            path,
            panel / "evaluation_only" / name,
            meta,
        )
        verified = None
        if ref is not None:
            measured = {k: "" if v is None else str(v) for k, v in values.items()}
            verified = compare_window(wid, runs, meta, ref, state, measured)
            verified["cohort"] = meta["cohort"]
        unused = ("input_hash", "evaluation_hash", "point_order")
        return {
            **{k: v for k, v in meta.items() if k not in unused},
            **values,
        }, verified
    except (
        OSError, ValueError, KeyError, IndexError, TypeError, ArithmeticError,
        EOFError, tarfile.TarError,
    ) as error:
        raise ValueError(f"{wid}: {error}") from error


def strata(records):
    """Preserve original instances when also pooling the additional CMU seeds."""
    blocks = defaultdict(dict)
    for row in records:
        cohort, dataset, condition, views = (row[k] for k in GROUP)
        conditions = [condition, POOL] if cohort == REPEAT else [condition]
        scores = {m: row[m] for m in METRICS if row[m] is not None}
        obs = Observation(
            row["scene_or_video"], Fraction(row["frozen_within_source_weight"]),
            True, True, scores,
        )
        for label in conditions:
            blocks[cohort, dataset, label, views][row["window_id"]] = {"ORPGA": obs}
    return blocks


def summarize_panel(records):
    result = []
    for group, block in sorted(strata(records).items()):
        for metric in METRICS:
            ids = [wid for wid, methods in block.items() if metric in methods["ORPGA"].scores]
            value, sources = macro(block, ids, "ORPGA", metric)
            result.append(dict(
                zip(GROUP, group), metric=metric, planned=len(block), N=len(ids),
                sources=len(sources), score=value, percentage=pct(value),
            ))
    return result


def compare_summary(records, reference_rows):
    """Compare exact scores and denominators with an independently supplied run."""
    keys = (*GROUP, "metric")
    expected = {tuple(r[k] for k in keys): r for r in reference_rows}
    if len(expected) != len(reference_rows):
        raise ValueError("Repeated entry in expected_scores.csv")
    output = []
    for row in summarize_panel(records):
        ref = expected.pop(tuple(row[k] for k in keys))
        value, old = row["score"], number(ref["score"])
        same = all(row[k] == int(ref[k]) for k in ("planned", "N", "sources")) and value == old
        output.append(dict(
            **{k: row[k] for k in keys}, planned=row["planned"],
            formal_N=ref["N"], observed_N=row["N"],
            formal_sources=ref["sources"], observed_sources=row["sources"],
            formal_value=old, observed_value=value,
            delta=value - old if old is not None and value is not None else None,
            exact=same,
        ))
    if expected:
        raise ValueError("Unmatched entries in expected_scores.csv")
    return output


def check(runs, out, workers, panel=PANEL, reference_dir=None):
    manifest = indexed(panel / "panel.csv", N)
    original = indexed(ROOT / "manifests" / "window_index.csv", N)
    if original != manifest:
        raise ValueError("The panel manifest differs from the window index")
    for wid, meta in manifest.items():
        if int(meta["seed"]) != SEED:
            raise ValueError(f"{wid}: unexpected solver seed")
        if meta["cohort"] not in (MAIN, REPEAT) or Fraction(meta["frozen_within_source_weight"]) <= 0:
            raise ValueError(f"{wid}: invalid cohort or sampling weight")
    baseline, formal = {}, {}
    if reference_dir is not None:
        baseline = indexed(reference_dir / "expected.csv", N)
        formal = load(reference_dir / "formal_states.json")
        if not (manifest.keys() == baseline.keys() == formal.keys()):
            raise ValueError("Panel membership differs from comparison IDs")
    jobs = ((panel, runs, r, baseline.get(i), formal.get(i)) for i, r in manifest.items())
    scores, checks = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (row, detail) in enumerate(pool.map(score_window, jobs, chunksize=4), 1):
            scores.append(row)
            if detail is not None:
                checks.append(detail)
            if i % 250 == 0 or i == N:
                print(f"Scored {i}/{N} windows", file=sys.stderr, flush=True)
    cells = summarize_panel(scores)
    missing = Counter(k for r in scores for k in FIELDS if r[k] is None)
    result = {
        "compared": reference_dir is not None,
        "windows": len(scores),
        "cohorts": {k: {"windows": sum(r["cohort"] == k for r in scores)} for k in (MAIN, REPEAT)},
        "defined_metric_and_count_fields": N * len(FIELDS) - sum(missing.values()),
        "undefined_fields": sum(missing.values()),
        "undefined_by_metric": dict(missing),
        "summary_cells": len(cells),
    }
    out.mkdir(parents=True, exist_ok=True)
    write_table(out / "per_window.csv", scores)
    write_table(out / "scores.csv", cells)
    failed = False
    if reference_dir is not None:
        comparison = compare_summary(scores, read_csv(reference_dir / "expected_scores.csv"))
        different = [r for r in checks if not r["exact"]]
        result.update(
            exact_windows=N - len(different),
            exact_partitions=sum(r["same_groups"] for r in checks),
            exact_metric_rows=sum(r["same_metrics"] for r in checks),
            exact_slots=sum(6 - len(r["different_slots"].split()) for r in checks),
            accepted_events=sum(r["accepted_events"] for r in checks),
            different_windows=[r["window_id"] for r in different],
            exact_summary_cells=sum(r["exact"] for r in comparison),
        )
        for key in (MAIN, REPEAT):
            result["cohorts"][key]["exact"] = sum(r["cohort"] == key and r["exact"] for r in checks)
        write_table(out / "exact_windows.csv", checks)
        write_table(out / "differences.csv", different, list(checks[0]))
        write_table(out / "score_comparison.csv", comparison)
        failed = bool(different) or result["exact_summary_cells"] != len(cells)
    text = json.dumps(result, indent=2, allow_nan=False)
    (out / "summary.json").write_text(text + "\n", encoding="utf-8")
    if reference_dir is not None:
        (out / "exact_summary.json").write_text(text + "\n", encoding="utf-8")
    print(text)
    return int(failed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, default=PANEL)
    parser.add_argument("--runs", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--reference-dir", type=Path,
                        help="Optional directory of expected scores and state signatures. Requires traced outputs.")
    parser.add_argument("--workers", type=int, default=4, help="Independent scoring processes")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Use at least one worker")
    try:
        return check(args.runs, args.out, args.workers, args.panel, args.reference_dir)
    except (OSError, ValueError, KeyError, IndexError, TypeError, ArithmeticError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())

"""Summarize eight-method window scores. See docs/aggregation.md."""
import argparse
import csv
import gzip
import hashlib
import math
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP
from fractions import Fraction
from pathlib import Path
from typing import NamedTuple

METHODS = ("MPT", "FMGM", "kwise", "GREEDA", "NMGM", "TMM", "CPD_CLEAR", "ORPGA")
METRICS = ("F1", "P", "R", "WOR", "CGR", "Coverage")
VIEWS = ("3", "4", "6")
TAP, OXF, HP, CMU = "TAP_Vid_DAVIS", "Oxford_Affine", "HPatches", "CMU_House_Hotel"
MAIN, REPEAT = "main", "cmu_repeat"
POOL = "All perturbations"
TABLES = {
    "table_1": [(MAIN, d, "Natural") for d in (TAP, OXF, HP)],
    "table_2": [(MAIN, CMU, c) for c in ("Clutter-3", "Clutter-6")],
    "table_A1": [(MAIN, CMU, "Original")],
    "table_A2": [(MAIN, CMU, c) for c in ("Missing-20%", "Missing-40%")],
    "table_A3": [(REPEAT, CMU, POOL)],
}


class Observation(NamedTuple):
    source: str
    weight: Fraction
    applicable: bool
    valid: bool
    scores: dict


def flag(value):
    if value.lower() not in ("true", "false", "1", "0"):
        raise ValueError(f"Invalid Boolean: {value!r}")
    return value.lower() in ("true", "1")


def parse(row):
    applicable = flag(row["applicable"])
    valid = flag(row["prediction_valid"])
    if (valid and not applicable) or valid != (row["run_status"] == "VALID"):
        raise ValueError("Inconsistent applicability, run status or prediction validity")
    weight = Fraction(row["frozen_within_source_weight"])
    if weight <= 0 or not row["source_id"]:
        raise ValueError("Supply a positive weight and a source ID")
    scores = {}
    for metric in METRICS:
        if flag(row[metric + "_defined"]):
            value = float(row[metric])
            if not valid or not 0 <= value <= 1:
                raise ValueError(f"Unexpected {metric} on this row")
            scores[metric] = value
        elif row[metric] not in ("", "NA", "null"):
            raise ValueError(f"Undefined {metric} must not carry a score")
    return Observation(row["source_id"], weight, applicable, valid, scores)


def read_blocks(path):
    blocks = defaultdict(dict)
    metadata = {}
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as file:
        for line, row in enumerate(csv.DictReader(file), 2):
            try:
                key = (row["cohort"], row["dataset"], row["condition"], row["views"])
                wid = row["input_id"]
                method = row["method_id"]
                obs = parse(row)
                if not wid or method not in METHODS or key[3] not in VIEWS:
                    raise ValueError("Missing input ID or unsupported method/view count")
                meta = (key, obs.source, obs.weight, row.get("input_hash"), row.get("reference_hash"))
                if metadata.setdefault(wid, meta) != meta:
                    raise ValueError(f"Inconsistent metadata for {wid}")
                window = blocks[key].setdefault(wid, {})
                if method in window:
                    raise ValueError(f"Duplicate {wid}/{method}")
                window[method] = obs
            except (KeyError, ValueError, ZeroDivisionError) as err:
                raise ValueError(f"Invalid row {line}: {err}") from err
    if not blocks:
        raise ValueError("No observations")
    repeated = defaultdict(dict)
    for (cohort, dataset, condition, views), block in blocks.items():
        for wid, window in block.items():
            if len(window) != len(METHODS):
                raise ValueError(f"Missing methods for {wid}: {sorted(set(METHODS) - window.keys())}")
        if cohort == REPEAT and dataset == CMU:
            if condition == POOL:
                raise ValueError("Pass individual CMU perturbation instances, not pooled summaries")
            repeated[cohort, dataset, POOL, views].update(block)
    blocks.update(repeated)
    return blocks


def macro(block, ids, method, metric):
    """Normalize frozen weights within each contributing source, then average sources."""
    sources = defaultdict(list)
    for wid in sorted(ids):
        run = block[wid][method]
        sources[run.source].append((run.weight, run.scores[metric]))
    means = []
    for items in sources.values():
        mass = sum(weight for weight, _ in items)
        means.append(math.fsum(float(weight / mass) * value for weight, value in items))
    return (math.fsum(means) / len(means) if means else None), sorted(sources)


def pct(value):
    if value is None:
        return "--"
    hundred = Decimal(format(value, ".15g")) * 100
    return str(hundred.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def summarize(blocks):
    results = {"common": [], "full": [], "denominators": []}
    for key, block in sorted(blocks.items()):
        base = dict(zip(("cohort", "dataset", "condition", "views"), key), planned=len(block))
        joint = {i for i, w in block.items() if all(run.valid for run in w.values())}
        eligible = sum(all(run.applicable for run in w.values()) for w in block.values())
        covered = {block[i][METHODS[0]].source for i in joint}
        counts = dict(base, common_eligible=eligible, common_valid=len(joint), valid_sources=len(covered))
        per_method = {
            m: dict(eligible=sum(w[m].applicable for w in block.values()),
                    valid=sum(w[m].valid for w in block.values()))
            for m in METHODS
        }
        for metric in METRICS:
            own = {m: {i for i, w in block.items() if metric in w[m].scores} for m in METHODS}
            shared = set.intersection(*own.values())
            counts[metric + "_N"] = len(shared)
            counts[metric + "_sources"] = len({block[i][METHODS[0]].source for i in shared})
            for method in METHODS:
                for domain, ids in (("common", shared), ("full", own[method])):
                    value, sources = macro(block, ids, method, metric)
                    digest = hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()
                    results[domain].append(dict(
                        base, method=method, metric=metric, **per_method[method],
                        common_valid=len(joint), N=len(ids), sources=len(sources),
                        source_ids="|".join(sources), input_set_sha256=digest,
                        score=value, percentage=pct(value),
                    ))
        results["denominators"].append(counts)
    return results


def display_tables(common):
    lookup = {}
    marks = {}
    for row in common:
        key = tuple(row[k] for k in ("cohort", "dataset", "condition", "views", "metric"))
        lookup.setdefault(key, {})[row["method"]] = row["percentage"]
    for key, scores in lookup.items():
        distinct = {Decimal(x) for x in scores.values() if x != "--"}
        ranks = sorted(distinct, reverse=key[-1] != "WOR")
        for method, score in scores.items():
            if score != "--" and key[-1] != "Coverage":
                rank = ranks.index(Decimal(score)) + 1
                if rank <= 2:
                    marks[key, method] = "bold" if rank == 1 else "underline"
    for name, sections in TABLES.items():
        data = []
        for cohort, dataset, condition in sections:
            for method in METHODS:
                record = dict(dataset=dataset, condition=condition, method=method)
                styles = {"bold": [], "underline": []}
                for views in VIEWS:
                    for metric in METRICS[:5]:
                        key = (cohort, dataset, condition, views, metric)
                        if key not in lookup:
                            continue
                        column = views + "v_" + metric
                        record[column] = lookup[key][method]
                        if (key, method) in marks:
                            styles[marks[key, method]].append(column)
                if len(record) > 3:
                    record.update({k: "|".join(v) for k, v in styles.items()})
                    data.append(record)
        if data:
            yield name, data


def write_table(file, records):
    fields = list(dict.fromkeys(k for row in records for k in row))
    with file.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    result = summarize(read_blocks(args.input))
    result.update(display_tables(result["common"]))
    result["tap_full"] = [r for r in result["full"] if r["dataset"] == TAP and r["cohort"] == MAIN]
    args.out.mkdir(parents=True, exist_ok=True)
    for key, records in result.items():
        if records:
            write_table(args.out / f"{key}.csv", records)
    print("Generated", ", ".join(k for k, items in result.items() if items))


if __name__ == "__main__":
    main()

"""ORPGA controlled experiments on the paper's 800 coordinate windows."""

import argparse
import copy
import csv
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
from typing import NamedTuple

from orpga.evaluate import LEVELS, METRICS, aggregate, score_files, write_table


class Setting(NamedTuple):
    distribution: str = "t4"
    kappa: float = 0.50
    eta_w: float = 0.15
    refinement: str = "full"


SEED = 2026111831
EPS = 1e-8
PANEL = Path("data/panel3653")
DATASETS = ("CMU_House_Hotel", "TAP_Vid_DAVIS", "HPatches", "Oxford_Affine")
# Entries are ordered by three, four and six views.
QUOTAS = {
    (DATASETS[0], "Missing-40%"): (19, 19, 19),
    (DATASETS[0], "Clutter-6"): (19, 18, 18),
    (DATASETS[1], "Natural"): (203, 77, 51),
    (DATASETS[2], "Natural"): (109, 109, 55),
    (DATASETS[3], "Natural"): (38, 38, 8),
}

CORE = {
    "base_initial": Setting("gaussian", 0.0, 0.0, "initial"),
    "initial": Setting(refinement="initial"),
    "base_refine": Setting("gaussian", 0.0, 0.0),
    "full": Setting(),
}
COMPONENTS = {
    "gaussian": Setting(distribution="gaussian"),
    "no_kappa": Setting(kappa=0.0),
    "no_structure": Setting(eta_w=0.0),
    "initial": CORE["initial"],
    "fixed": Setting(refinement="fixed"),
    "geometry": Setting(refinement="geometry"),
    "monotone": Setting(refinement="monotone"),
    "full": CORE["full"],
}
GRID = {
    "eta_w": (0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3),
    "kappa": (0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0),
}


def sensitivity():
    """Use the same decision when a sensitivity point coincides with a table row."""
    shared = {setting: name for name, setting in COMPONENTS.items()}
    for parameter, grid in GRID.items():
        for value in grid:
            setting = Setting(**{parameter: value})
            name = shared.get(setting, f"{parameter}_{value}")
            yield parameter, value, name, setting


def variants(study):
    if study not in {"all", "ablation", "components", "sensitivity"}:
        raise ValueError(f"Unknown study {study!r}")
    result = {}
    if study in {"all", "ablation"}:
        result.update(CORE)
    if study in {"all", "components"}:
        result.update(COMPONENTS)
    if study in {"all", "sensitivity"}:
        for _, _, name, setting in sensitivity():
            result[name] = setting
    return result


def check_panel(rows):
    expected = {
        (dataset, condition, views): n
        for (dataset, condition), counts in QUOTAS.items()
        for views, n in zip((3, 4, 6), counts)
    }
    actual = Counter((r["dataset"], r["condition"], int(r["views"])) for r in rows)
    if actual != expected or any(not r["scene_or_video"] for r in rows):
        raise ValueError("Expected the 800-window panel with all 15 strata and named sources")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def panel_rows(panel, window=None):
    rows = read_csv(panel / "panel800.csv")
    ids = [row["window_id"] for row in rows]
    if len(ids) != len(set(ids)) or not all(re.fullmatch(r"[A-Za-z0-9_-]+", w) for w in ids):
        raise ValueError("Expected unique window IDs in panel800.csv")
    if any(row.get("seed") not in (None, "", str(SEED)) for row in rows):
        raise ValueError("Unexpected panel solver seed")
    check_panel(rows)
    if window is None:
        return rows
    if window not in ids:
        raise ValueError(f"Unknown window {window!r}")
    return [rows[ids.index(window)]]



def save(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"), allow_nan=False)


def coordinate_input(panel, row):
    src = panel / "observations" / (row["window_id"] + ".json")
    raw = src.read_bytes()
    if sha256(raw).hexdigest() != row["input_hash"]:
        raise ValueError(f"Changed observations in {src.name}")
    obj = json.loads(raw)
    if set(obj) != {"points"} or len(obj["points"]) != int(row["views"]):
        raise ValueError("Expected only an array of coordinate views")
    return obj["points"]


def capture_bank(points, input_hash, np):
    from orpga._engine import multistart as family
    from orpga._engine.partition_search import decode_profile
    from orpga._engine.penalized_model import make_model
    from orpga._engine.group_model import prepare

    raw = [np.asarray(v, dtype=float).reshape(-1, 2) for v in points]
    captured = []

    def capture(raw, cfg, deadline, seed, initial=None, checkpoint=None):
        if initial is None:
            raise ValueError("Missing converted initial state")
        captured.append(copy.deepcopy(initial))
        return initial["groups"], {"status": "INITIAL_CAPTURE_NO_SEARCH", "new_model_ran": False}

    entry = family.search_engine.predict
    try:
        family.search_engine.predict = capture
        _, info = family.predict(
            raw,
            dict(
                supply="CPD_NATIVE",
                search_arm="conflict_guided",
                model_options=dict(combo="010", kappa=0.5, eta_w=0.15),
                distribution="t4",
                identifiability_hold=False,
                opp_multiplier=2.0,
            ),
            float("inf"),
            SEED,
        )
    finally:
        family.search_engine.predict = entry
    if len(captured) != 6 or len(info["slots"]) != 6:
        raise ValueError("All six starts are required")
    profile = decode_profile(raw, captured[0])
    prepared = prepare(raw, None, profile)
    cfg = info["effective_model_config"]
    sizes = tuple(map(len, raw))
    slots = []
    for i, state in enumerate(captured):
        model = make_model(prepared, cfg)
        model.set_transforms(np.asarray(state["shared_A"]), np.asarray(state["shared_b"]))
        groups = family.U.complete(state["groups"], sizes)
        scored = model.state(groups)
        state.update(
            objective=scored["value"], objective_components=scored["parts"], effective_config=cfg
        )
        slots.append(dict(slot=i, source=info["slots"][i]["actual_source"], state=state))
    return dict(input_sha256=input_hash, seed=SEED, points=points, config=cfg, slots=slots)


def target_config(base, setting):
    distribution, kappa, eta, _ = setting
    heavy = distribution == "t4"
    return dict(
        base,
        distribution=distribution,
        anchor_conditional=False,
        student_t=heavy,
        repair_enabled=False,
        combo="010" if heavy else "000",
        kappa=kappa,
        eta_w=eta,
        opp_multiplier=2.0,
        prior=0.7,
        lambda_transform=0.2,
        student_df=4.0,
        identifiability_hold=False,
    )


def selected_prediction(bank, arm, setting, np):
    from orpga._engine import partition_search as search
    from orpga._engine.shared_inputs import complete_partition
    from orpga._solve import validate

    points = [np.asarray(v, dtype=float).reshape(-1, 2) for v in bank["points"]]
    sizes = tuple(map(len, points))
    cfg = target_config(bank["config"], setting)
    if [s["slot"] for s in bank["slots"]] != list(range(6)):
        raise ValueError("Invalid slot order")
    selected = None
    best = dict(
        groups=[[[v, i]] for v, size in enumerate(sizes) for i in range(size)],
        shared_A=np.repeat(np.eye(2)[None], len(points), axis=0).tolist(),
        shared_b=np.zeros((len(points), 2)).tolist(),
        objective=0.0,
        objective_components=None,
    )
    outputs = []
    for row in bank["slots"]:
        initial = copy.deepcopy(row["state"])
        groups, info = search.predict(
            points,
            dict(arm="conflict_guided", objective_config=cfg, refinement=setting.refinement),
            float("inf"),
            SEED,
            initial=initial,
        )
        if (
            not info["new_model_ran"]
            or not info["conditioned_on_shared_state"]
            or info.get("source_seconds")
            or info["received_reference_data"]
        ):
            raise RuntimeError("Unexpected input or initialization step")
        if info["status"] not in {
            "NO_IMPROVEMENT_IN_BOUNDED_LOCAL_SCOPE",
            "DECLARED_BOUNDED_RANGE_COMPLETE",
        }:
            raise RuntimeError(info["status"])
        start = info["exact_initial_state"]
        if not (
            np.array_equal(start["shared_A"], initial["shared_A"])
            and np.array_equal(start["shared_b"], initial["shared_b"])
            and complete_partition(start["groups"], sizes)
            == complete_partition(initial["groups"], sizes)
        ):
            raise ValueError("Stored start was altered")
        counts = info["counts"]
        if (
            counts["exact_local_delta_calls"] > 24 * (1 + 96 * (len(sizes) - 1))
            or counts["full_J_acceptance_checks"] > 24
            or counts["transform_proposals"] > 3
        ):
            raise RuntimeError("Refinement exceeds the study budget")
        if (
            setting.refinement in {"initial", "geometry"} and counts["exact_local_delta_calls"]
        ) or (setting.refinement in {"initial", "fixed"} and counts["transform_proposals"]):
            raise RuntimeError("Disabled refinement step was executed")
        value = info["objective"]
        if not math.isfinite(value) or value < 0:
            raise ArithmeticError("Invalid retained objective")
        validate(groups, sizes)
        slot = dict(
            slot=row["slot"],
            source=row["source"],
            groups=complete_partition(groups, sizes),
            shared_A=info["shared_A"],
            shared_b=info["shared_b"],
            initial_objective=start["objective"],
            objective=value,
            objective_components=info["objective_components"],
            zero_retained=info["zero_retained"],
            counts=counts,
        )
        outputs.append(slot)
        if value > best["objective"] + EPS:
            best, selected = slot, row["slot"]
    validate(best["groups"], sizes)
    return dict(
        status="VALID",
        arm=arm,
        seed=SEED,
        input_sha256=bank["input_sha256"],
        selected_slot=selected,
        effective_config=cfg,
        refinement=setting.refinement,
        slots=outputs,
        **{
            k: best[k]
            for k in ("groups", "shared_A", "shared_b", "objective", "objective_components")
        },
    )


def plain(x):
    if isinstance(x, dict):
        return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return [plain(v) for v in x]
    if hasattr(x, "tolist"):
        return plain(x.tolist())
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def compute_window(args, meta):
    import cv2
    import numpy as np
    from threadpoolctl import threadpool_limits

    cv2.setNumThreads(1)
    np.random.seed(SEED)
    win = meta["window_id"]
    with threadpool_limits(limits=1):
        points = coordinate_input(args.panel, meta)
        stored = args.bank / (win + ".json")
        if args.command == "bank":
            if stored.exists():
                raise FileExistsError(stored)
            save(stored, plain(capture_bank(points, meta["input_hash"], np)))
            return win
        bank = json.loads(stored.read_bytes())
        if (
            bank["seed"] != SEED
            or bank["points"] != points
            or bank["input_sha256"] != meta["input_hash"]
        ):
            raise ValueError(f"Initial-state bank mismatch for {win}")
        for arm, setting in variants(args.study).items():
            dest = args.runs / arm / win / "prediction.json"
            if dest.exists():
                raise FileExistsError(dest)
            save(dest, plain(selected_prediction(bank, arm, setting, np)))
    return win


def compute(args):
    if args.workers < 1:
        raise ValueError("Use at least one worker")
    for key in (
        "OMP_NUM_THREADS", "NUMBA_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[key] = "1"
    jobs = panel_rows(args.panel, args.window)
    if args.workers == 1 or len(jobs) == 1:
        for row in jobs:
            print(args.command, compute_window(args, row), flush=True)
    else:
        # Isolate the temporary capture callback and numerical libraries per process.
        from itertools import repeat
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for win in pool.map(compute_window, repeat(args), jobs):
                print(args.command, win, flush=True)


def score_panel(panel, runs, study, out, window=None):
    records = []
    for meta in panel_rows(panel, window):
        win = meta["window_id"]
        for arm, setting in variants(study).items():
            pred = runs / arm / win / "prediction.json"
            output = json.loads(pred.read_bytes())
            cfg = output["effective_config"]
            if output.get("arm") != arm or (
                cfg["distribution"],
                cfg["kappa"],
                cfg["eta_w"],
                output["refinement"],
            ) != setting:
                raise ValueError(f"Run does not match {arm}, {win}")
            values = score_files(
                panel / "observations" / (win + ".json"),
                pred,
                panel / "evaluation_only" / (win + ".json"),
                meta,
            )
            records.append(dict(arm=arm, window_id=win, **{k: meta[k] for k in LEVELS}, **values))
    out.mkdir(parents=True, exist_ok=True)
    write_table(out / "windows.csv", records)



def scored_rows(path):
    for row in read_csv(path):
        if row.get("seed") not in ("", None, str(SEED)):
            raise ValueError("Unexpected solver seed")
        yield row


def component_switches(setting):
    mode = setting.refinement
    return dict(
        t4=int(setting.distribution == "t4"),
        penalty=int(setting.kappa != 0),
        structure=int(setting.eta_w != 0),
        geometry=int(mode in {"geometry", "monotone", "full"}),
        merge=int(mode in {"monotone", "fixed", "full"}),
        reversible=int(mode in {"fixed", "full"}),
    )


def summarize(windows, out, study):
    arms = variants(study)
    aliases = {f"{axis}_{value}": arm for axis, value, arm, _ in sensitivity()}
    grouped = {arm: {} for arm in arms}
    seen = set()
    for item in scored_rows(windows):
        name = item["arm"]
        arm = aliases.get(name, name)
        if arm not in arms:
            continue
        row = {k: item[k] for k in LEVELS}
        row["views"] = int(row["views"])
        for metric in METRICS:
            raw = item[metric]
            row[metric] = None if raw in ("", "None", "null") else float(raw)
            if row[metric] is not None and not math.isfinite(row[metric]):
                raise ValueError(f"Non-finite {metric}")
        if any(row[m] is None for m in ("F1", "WOR", "Coverage")):
            raise ValueError("Window is missing a required score")
        if (row["CGR"] is not None) != (row["dataset"] in DATASETS[:2]):
            raise ValueError("Only the identity datasets have complete-group recall")
        row["empty_output"] = int(item["raw_edges"]) == 0
        window = item["window_id"]
        key = name, window
        existing = grouped[arm].get(window)
        if key in seen or (existing is not None and existing != row):
            raise ValueError(f"Conflicting or repeated record for {arm}, {window}")
        seen.add(key)
        grouped[arm][window] = row
    first = next(iter(grouped.values()))
    check_panel(first.values())
    for arm, records in grouped.items():
        if records.keys() != first.keys() or any(
            any(r[k] != first[w][k] for k in LEVELS) for w, r in records.items()
        ):
            raise ValueError(f"Panel differs for {arm}")
    summaries = {a: aggregate(list(records.values())) for a, records in grouped.items()}
    out.mkdir(parents=True, exist_ok=True)
    for table in summaries["full"]:
        write_table(
            out / (table + ".csv"),
            [dict(arm=arm, **row) for arm, b in summaries.items() for row in b[table]],
        )

    def scores(arm, with_wor=False):
        by_dataset = {r["dataset"]: r for r in summaries[arm]["by_dataset"]}
        total = summaries[arm]["overall"][0]
        metrics = ("F1", "WOR") if with_wor else ("F1",)
        fields = {
            f"{d}_{m}": by_dataset[d][m] for d in DATASETS for m in metrics
        }
        return dict(
            **fields,
            **{k: total[k] for k in ("F1", "WOR", "Coverage", "CGR")},
            empty=total["empty_windows"],
        )

    if study in ("ablation", "all"):
        write_table(out / "table3.csv", [
            dict(
                arm=arm,
                full_objective=int(setting.distribution == "t4"),
                joint_refinement=int(setting.refinement == "full"),
                **scores(arm),
            )
            for arm, setting in CORE.items()
        ])
    if study in ("components", "all"):
        write_table(out / "table_a4.csv", [
            dict(arm=arm, **component_switches(setting), **scores(arm))
            for arm, setting in COMPONENTS.items()
        ])
    if study in ("sensitivity", "all"):
        sweeps = [
            dict(
                parameter=parameter,
                value=value,
                arm=arm,
                eta_w=setting.eta_w,
                kappa=setting.kappa,
                is_default=int(arm == "full"),
                **scores(arm, with_wor=True),
            )
            for parameter, value, arm, setting in sensitivity()
        ]
        write_table(out / "table_a5.csv", sweeps)
        write_table(
            out / "sensitivity_ranges.csv",
            [
                dict(parameter=axis, metric=metric, range_pp=100 * (max(values) - min(values)))
                for axis in GRID
                for metric in ("F1", "WOR", "Coverage")
                for values in [[r[metric] for r in sweeps if r["parameter"] == axis]]
            ],
        )
    print(f"Aggregated {len(arms)} distinct settings across {len(first)} windows.")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    command = ap.add_subparsers(dest="command", required=True)
    for name in ("bank", "run", "score", "aggregate"):
        sub = command.add_parser(name)
        if name != "aggregate":
            sub.add_argument("--panel", default=PANEL, type=Path,
                             help="Directory with panel800.csv and the shared data files")
            sub.add_argument("--window", help="Use one window ID for a smoke test")
        else:
            sub.add_argument("--windows", required=True, type=Path)
        if name in ("bank", "run"):
            sub.add_argument("--bank", required=True, type=Path)
            sub.add_argument("--workers", type=int, default=1)
        if name in ("run", "score"):
            sub.add_argument("--runs", required=True, type=Path)
        if name in ("score", "aggregate"):
            sub.add_argument("--out", required=True, type=Path)
        if name != "bank":
            sub.add_argument("--study", choices=("ablation", "components", "sensitivity", "all"),
                             default="all")
    args = ap.parse_args()
    if args.command in ("bank", "run"):
        compute(args)
    elif args.command == "score":
        score_panel(args.panel, args.runs, args.study, args.out, args.window)
    else:
        summarize(args.windows, args.out, args.study)


if __name__ == "__main__":
    main()


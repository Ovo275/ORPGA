"""One cold solve. Import no dataset evaluators, outcome tables or historical states."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import tarfile
import tempfile
import time
from .__main__ import SEED, engine_digest


def observations(doc):
    if not isinstance(doc, dict) or set(doc) != {"points"}:
        raise ValueError("The only permitted input key is 'points'")
    views = doc["points"]
    if not isinstance(views, list) or len(views) < 2 or not all(isinstance(v, list) for v in views):
        raise ValueError("Provide a list containing at least two views")
    if not any(views):
        raise ValueError("At least one observation is required")
    for v in views:
        for xy in v:
            if (
                not isinstance(xy, list)
                or len(xy) != 2
                or any(type(x) not in (float, int) or not math.isfinite(x) for x in xy)
            ):
                raise ValueError("Every point must be a finite [x, y] pair")
    return views


def validate(groups, sizes):
    nodes = [tuple(n) for group in groups for n in group]
    universe = {(v, i) for v, n in enumerate(sizes) for i in range(n)}
    if len(nodes) != len(universe) or set(nodes) != universe:
        raise ValueError("Every observation must appear exactly once")
    for group in groups:
        if not group or len({v for v, i in group}) != len(group):
            raise ValueError("Empty group or more than one observation from a view")


def clean(x):
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return [clean(y) for y in x]
    if hasattr(x, "tolist"):
        return clean(x.tolist())
    if not isinstance(x, (int, str, float)) and hasattr(x, "item"):
        return clean(x.item())
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def write(path, obj):
    stage = path.with_suffix(path.suffix + ".tmp")
    stage.write_text(
        json.dumps(clean(obj), allow_nan=False, separators=(",", ":")) + "\n", encoding="utf-8"
    )
    stage.replace(path)


def solve(source, folder, trace):
    raw = source.read_bytes()
    points = observations(json.loads(raw))
    from ._engine.baseline_frontends import strong_modules
    try:
        strong_modules()
    except ModuleNotFoundError as exc:
        raise RuntimeError("The bundled Strong initializer is required. See docs/initialization.md.") from exc
    import cv2

    cv2.setNumThreads(1)
    import numpy as np
    from threadpoolctl import threadpool_limits
    from ._engine import journal_entry
    from ._engine.schedule import audit_completion

    spec = json.loads(Path(__file__).with_name("defaults.json").read_bytes())
    sizes = list(map(len, points))
    xy = [np.asarray(v, dtype=float).reshape(-1, 2) for v in points]
    cfg = spec["config"]
    np.random.seed(SEED)
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(dir=folder) as temp, threadpool_limits(limits=1):
        tmp = Path(temp)
        evidence = tmp / "result.work" / "A"
        evidence.mkdir(parents=True)
        cfg["_record_dir"] = str(evidence / "observer")

        def checkpoint(groups, detail):
            write(evidence / "checkpoint.json", {"groups": groups, "diag": detail})

        groups, diag = journal_entry.predict(xy, cfg, float("inf"), SEED, checkpoint=checkpoint)
        validate(groups, sizes)
        if audit_completion(diag)["cap_count"] or diag["received_reference_data"]:
            raise RuntimeError("The six-start schedule did not complete as specified")
        payload = diag["state_payload"]
        state = {
            key: payload[key]
            for key in ("groups", "shared_A", "shared_b", "objective", "objective_components")
        }
        if sorted(sorted(map(tuple, g)) for g in groups) != sorted(
            sorted(map(tuple, g)) for g in state["groups"]
        ):
            raise RuntimeError("Returned groups differ from the selected state")
        for key, shape in (("shared_A", (len(xy), 2, 2)), ("shared_b", (len(xy), 2))):
            value = np.asarray(state[key], dtype=float)
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError("Invalid shared affine state")
        result = {
            "method": "ORPGA",
            "algorithm": "ORPGA",
            "version": spec["version"],
            "status": "VALID",
            "seed": SEED,
            "point_counts": sizes,
            "views": len(sizes),
            "input_sha256": hashlib.sha256(raw).hexdigest(),
            "engine_digest": engine_digest(),
            "partition_legal": True,
            "groups": groups,
            "singletons": [g[0] for g in groups if len(g) == 1],
            "state": state,
            "selected_origin": diag["selected_origin"],
            "completed_initial_states": diag["completed_initial_states"],
            "process_seconds": time.perf_counter() - started,
        }
        if trace:
            # Keep the same state and event fields as the paper diagnostics.
            diag["actual_target_module_file"] = "joint_solver.py"
            diag["trajectory_journal"] = "trajectory_journal.jsonl"
            write(
                evidence / "prediction.json",
                {"groups": groups, "diag": diag, "ground_truth_opened": False},
            )
            write(tmp / "result.json", result)
            stage = folder / "native_orpga.tar.gz.tmp"
            with tarfile.open(stage, "w:gz", compresslevel=4) as t:
                for f in [
                    tmp / "result.json",
                    evidence / "prediction.json",
                    *sorted((evidence / "observer").glob("start_*.json")),
                ]:
                    t.add(f, arcname=f.relative_to(tmp).as_posix())
            stage.replace(folder / "native_orpga.tar.gz")
        write(folder / "prediction.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--trace", action="store_true")
    args = parser.parse_args()
    solve(args.input, args.out, args.trace)

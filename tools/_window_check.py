"""Compare one saved prediction and its trace with the supplied reference result."""

import csv
import json
import math

from orpga.evaluate import METRICS, partition_sha256
from ._trace import comparison_state, normalized, part, pick, state

FIELDS = ("TP", "FP", "FN", *METRICS)


def load(path):
    return json.loads(path.read_bytes())


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def indexed(path, count):
    rows = read_csv(path)
    data = {r["window_id"]: r for r in rows}
    if any(not wid or wid in {".", ".."} or any(s in wid for s in ("/", "\\", ":")) for wid in data):
        raise ValueError(f"Invalid window identifier in {path}")
    if len(data) != count or len(rows) != count:
        raise ValueError(f"Expected {count} distinct windows in {path}")
    return data


def number(text):
    if not text.strip():
        return None
    x = float(text)
    if not math.isfinite(x):
        raise ValueError(f"Unexpected non-finite value {text!r}")
    return x


def compare_window(wid, runs, meta, ref, st, measured):
    if ref["run_id"] != st["run_id"]:
        raise ValueError(f"{wid}: inconsistent formal task identifiers")
    p = load(runs / wid / "prediction.json")
    trace = runs / wid / "native_orpga.tar.gz"
    if not trace.is_file():
        raise ValueError(
            f"{wid}: missing {trace.name}. A full comparison requires --trace."
        )
    rec = normalized(trace.read_bytes())
    if (
        rec["final"] != state(p["state"])
        or part(p["groups"]) != rec["final"]["partition"]
    ):
        raise ValueError(f"{wid}: saved prediction and trace disagree")
    chosen = pick(p.get("selected_origin") or {}, "slot actual_source phase")
    if chosen != rec["selected"]:
        raise ValueError(f"{wid}: inconsistent slot metadata")
    if rec["control"]["ground_truth_opened"] or rec["control"]["received_reference_data"]:
        raise ValueError(f"{wid}: reference data reported in solver diagnostics")
    if not p["partition_legal"] or p["completed_initial_states"] != 6:
        raise ValueError(f"{wid}: invalid or incomplete prediction")
    if (
        rec["control"]["input_sha256"] != p["input_sha256"]
        or rec["control"]["seed"] != p["seed"]
    ):
        raise ValueError(
            f"{wid}: trace and saved prediction use different inputs or seeds"
        )
    current = comparison_state(rec)
    fields = {
        "window_id": wid,
        "run_id": ref["run_id"],
        "dataset": meta["dataset"],
        "views": meta["views"],
        "scene": meta["scene_or_video"],
        "condition": meta["condition"],
        "same_groups": measured["partition_sha256"] == ref["partition_sha256"],
        "same_slot": chosen == st["selected"],
        "formal_start": st["selected"].get("actual_source", "zero"),
        "observed_start": chosen.get("actual_source", "zero"),
        "formal_slot": st["selected"].get("slot"),
        "observed_slot": chosen.get("slot"),
        "same_affines": all(
            current["final"][k] == st["final"][k] for k in ("shared_A", "shared_b")
        ),
        "same_objective": all(
            current["final"][k] == st["final"][k]
            for k in ("objective", "objective_components")
        ),
        "same_order": current["final"]["order_digest"] == st["final"]["order_digest"],
        "same_configuration": current["control"] == st["control"],
    }
    if partition_sha256(p["groups"]) != measured["partition_sha256"]:
        raise ValueError(f"{wid}: inconsistent saved partition")
    if len(st["slot_signatures"]) != 6:
        raise ValueError(f"{wid}: incomplete formal comparison record")
    different = [
        i for i in range(6) if current["slot_signatures"][i] != st["slot_signatures"][i]
    ]
    fields["different_slots"] = " ".join(map(str, different))
    fields["same_trajectories"] = (
        not different and current["accepted_events"] == st["accepted_events"]
    )
    fields["accepted_events"] = current["accepted_events"]
    metric_diff = []
    for key in FIELDS:
        a, b = number(ref[key]), number(measured[key])
        fields[key + "_formal"] = ref[key]
        fields[key + "_observed"] = measured[key]
        fields[key + "_delta"] = b - a if a is not None and b is not None else None
        if a != b:
            metric_diff.append(key)
    fields["different_metrics"] = " ".join(metric_diff)
    fields["same_metrics"] = not metric_diff
    fields["exact"] = all(v for k, v in fields.items() if k.startswith("same_"))

    return fields

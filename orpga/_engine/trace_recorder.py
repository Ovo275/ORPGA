"""Capture the starting states and CPD posteriors without refitting."""

from pathlib import Path
from itertools import combinations
import json
import time
import numpy as np


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if hasattr(value, "tolist"):
        return clean(value.tolist())
    if hasattr(value, "item"):
        return clean(value.item())
    return value


def publish_json(path, value, deadline):
    """Use the existing last-good publication semantics, with paid encoding."""
    if time.monotonic() >= deadline:
        return False
    encoded = (
        json.dumps(clean(value), ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
    )
    if time.monotonic() >= deadline:
        return False
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(encoded, encoding="utf8")
    if time.monotonic() >= deadline:
        return False
    temporary.replace(path)
    return True


def run_observed_family(family, points, config, deadline, seed, initial=None, checkpoint=None):
    """No extra registration/score/fit.  Paths are write-only observation sinks."""
    from . import affine_cpd as registration

    cfg = dict(config)
    record_dir = cfg.pop("_record_dir", None)
    record_dir = Path(record_dir) if record_dir else None
    soft = {}
    pair_records = []
    observation = dict(
        frontend_wall_seconds=0.0,
        capture_wall_seconds=0.0,
        serialization_wall_seconds=0.0,
        saved=False,
        initial_states=[],
        CPD_calls=0,
    )
    original_pair = registration.cpd_pair_native
    original_cpd = registration._cpd
    original_search = family.search_engine.predict
    pair_order = iter(())

    def observed_pair(x, y, pair_config, pair_deadline):
        pair = next(pair_order)
        fitted, detail = original_pair(x, y, pair_config, pair_deadline)
        tick = time.perf_counter()
        if fitted is not None:
            # Exactly the orientation passed to the original partial LAP.
            posterior = np.asarray(fitted.P.T, dtype=float).copy()
            expected = (len(points[pair[0]]), len(points[pair[1]]))
            if posterior.shape != expected or not np.isfinite(posterior).all():
                raise ValueError("CPD observation shape/nonfinite posterior")
            soft[pair] = posterior
        pair_records.append(
            dict(views=list(pair), posterior_saved=fitted is not None, native_record=dict(detail))
        )
        observation["capture_wall_seconds"] += time.perf_counter() - tick
        return fitted, detail

    def observed_cpd(raw, native_config, native_deadline, native_checkpoint):
        nonlocal pair_order
        observation["CPD_calls"] += 1
        if observation["CPD_calls"] != 1:
            raise ValueError("ORPGA recorder expects its one native all-pairs CPD supply call")
        pair_order = iter(
            (v, w)
            for v, w in combinations(range(len(raw)), 2)
            if min(len(raw[v]), len(raw[w])) >= 3
        )
        tick = time.perf_counter()
        result = original_cpd(raw, native_config, native_deadline, native_checkpoint)
        observation["frontend_wall_seconds"] = time.perf_counter() - tick
        serialized = dict(
            pair_posteriors=[
                dict(views=list(pair), posterior=matrix) for pair, matrix in sorted(soft.items())
            ],
            frontend_wall_seconds=observation["frontend_wall_seconds"],
            pair_records=pair_records,
            orientation="rows=view v, columns=view w; unchanged raw reg.P.T",
            normalization="unchanged affine_cpd._normalise",
            affine_readout_preserved=True,
            capture_wall_seconds=observation["capture_wall_seconds"],
        )
        if record_dir is not None:
            tick = time.perf_counter()
            path = record_dir / "cpd_soft_evidence.json"
            observation["saved"] = publish_json(path, serialized, deadline)
            observation["serialization_wall_seconds"] += time.perf_counter() - tick
            observation["soft_evidence_path"] = str(path)
        return result

    def observed_search(raw, search_config, search_deadline, search_seed, initial=None, checkpoint=None):
        index = len(observation["initial_states"])
        record = dict(slot_call=index, complete_state_available=initial is not None, saved=False)
        if initial is not None and record_dir is not None:
            tick = time.perf_counter()
            path = record_dir / ("start_%02d.json" % index)
            record["saved"] = publish_json(path, initial, deadline)
            record["path"] = str(path)
            observation["serialization_wall_seconds"] += time.perf_counter() - tick
        observation["initial_states"].append(record)
        passed = dict(search_config)
        if getattr(family, "ACCEPTS_CPD_POSTERIOR", False):
            passed["_cpd_posterior"] = soft
        return original_search(
            raw, passed, search_deadline, search_seed, initial=initial, checkpoint=checkpoint
        )

    registration.cpd_pair_native = observed_pair
    registration._cpd = observed_cpd
    family.search_engine.predict = observed_search
    started = time.perf_counter()
    try:
        groups, diag = family.predict(
            points, cfg, deadline, seed, initial=initial, checkpoint=checkpoint
        )
        observation["captured_pairs"] = len(soft)
        observation["native_plus_observation_wall_seconds"] = (
            observation["frontend_wall_seconds"] + observation["serialization_wall_seconds"]
        )
        observation["external_seconds_including_all_observation"] = time.perf_counter() - started
        observation["no_additional_fit_or_score"] = True
        return groups, dict(diag, trace_observer=observation)
    finally:
        family.search_engine.predict = original_search
        registration._cpd = original_cpd
        registration.cpd_pair_native = original_pair

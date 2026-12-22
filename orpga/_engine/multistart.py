"""Build the six starts, refine each and retain the best complete state in fixed order."""

import time
import numpy as np
from .start_order import ARMS, ORDER, _source_partition, _reuse_profile
from . import baseline_frontends as F
from . import baseline_models as B
from . import baseline_utils as U
from .group_model import Model, prepare, BudgetReached, budget_check
from .model_config import effective_configuration
from .group_model import coordinate_initial
from .joint_state import pack, serialize_scores
from .state_identity import identity
from . import partition_search as search_engine
from .penalized_model import make_model, factor_record

VERSION = "multistart_v1"


def owned_target_snapshot(candidate, sizes, actual_target, expected_request=None):
    """Copy a trusted full-objective result without evaluating the same J twice.

    The search code owns the fresh complete-J acceptance check.  The wrapper owns its saved
    Pi/Theta and labels the actual target factors, including Gaussian/hold
    combinations whose requested student_t bit differs from the FactorModel bit.
    """
    if expected_request is not None and candidate["effective_config"] != expected_request:
        raise ValueError("Search snapshot did not use the requested fusion target")
    supplied = candidate["groups"]
    groups = U.complete(supplied, sizes)
    if sum(map(len, supplied)) != sum(sizes):
        raise ValueError("Search snapshot must retain every observation")
    A = np.asarray(candidate["shared_A"], float)
    b = np.asarray(candidate["shared_b"], float)
    if (
        A.shape != (len(sizes), 2, 2)
        or b.shape != (len(sizes), 2)
        or not np.isfinite(A).all()
        or not np.isfinite(b).all()
    ):
        raise ValueError("Incomplete or nonfinite fusion snapshot transforms")
    if not np.array_equal(A[0], np.eye(2)) or not np.array_equal(b[0], np.zeros(2)):
        raise ValueError("Fusion snapshot changed the fixed view-zero gauge")
    if len(sizes) > 1:
        sv = np.linalg.svd(A[1:], compute_uv=False)
        if (
            np.min(sv) < actual_target["sv_min"] - 1e-7
            or np.max(sv) > actual_target["sv_max"] + 1e-7
        ):
            raise ValueError("Fusion snapshot transforms outside the common domain")
    value = float(candidate["objective"])
    parts = dict(candidate["objective_components"])
    if not np.isfinite(value) or not all(np.isfinite(x) for x in parts.values()):
        raise ArithmeticError("Nonfinite fusion objective or components")
    return dict(
        candidate,
        groups=groups,
        shared_A=A.copy(),
        shared_b=b.copy(),
        objective=value,
        objective_components=parts,
        effective_config=dict(actual_target),
    )


def actual_event_records(events, actual_target):
    """Record existing accepted events using the actual density/hold labels."""
    records = []
    for event in events:
        row = dict(event)
        if "joint_state_after" in row:
            row["joint_state_after"] = dict(
                row["joint_state_after"], effective_config=dict(actual_target)
            )
        records.append(row)
    return records


def predict(points, config, deadline, seed, initial=None, checkpoint=None):
    if initial is not None:
        raise ValueError("Generate all six starting partitions from the input points.")
    search_arm = config.get("search_arm")
    if search_arm not in ("view_update", "ordinary_local", "conflict_guided"):
        raise ValueError("Unknown explicit multistart search arm")
    supply = str(config.get("supply", "CORE")).upper()
    if supply not in ARMS:
        raise ValueError("Unknown initializer")
    begin = time.perf_counter()
    cpu0 = time.process_time()
    raw = U.points_only(points)
    sizes = tuple(map(len, raw))
    search_end = deadline - 0.20
    source_cfg = effective_configuration(dict(combo="010", kappa=0.5))
    source_cfg["frontend_config"] = {"graph_order": "sequential"}
    target_options = dict(
        objective_config=config.get("model_options", config.get("objective_config", {}))
    )
    for key in ("distribution", "identifiability_hold", "opp_multiplier"):
        if key in config:
            target_options[key] = config[key]
    requested_target = search_engine.objective_configuration(target_options)
    requested_target["frontend_config"] = {"graph_order": "sequential"}
    profile = {}
    source_model = None
    target_model = None
    actual_target = None
    best = U.singletons(raw)
    best_value = 0.0
    best_payload = None
    best_origin = None
    slots = []
    costs = {}
    seen = set()
    rng = np.random.default_rng(int(seed))

    def actual_factors():
        if target_model is None:
            return dict(actual_distribution=None, actual_identifiability_hold=None)
        return factor_record(target_model)

    def emit(stage):
        if checkpoint is None:
            return
        checkpoint(
            best,
            dict(
                status=stage,
                model_version=VERSION,
                objective=best_value,
                objective_components=(
                    best_payload.get("objective_components") if best_payload else None
                ),
                state_payload=best_payload,
                shared_A=best_payload.get("shared_A") if best_payload else None,
                shared_b=best_payload.get("shared_b") if best_payload else None,
                slots=slots,
                selected_origin=best_origin,
                source_objective_config=source_cfg,
                requested_target_config=requested_target,
                effective_model_config=actual_target,
                source_supply=supply,
                search_arm=search_arm,
                fixed_slot_order=list(ORDER),
                costs=costs,
                **actual_factors(),
                received_reference_data=False,
            ),
        )

    def target_offer(candidate, row, phase, slot_end, reported_as_target):
        """Use the optimizer's actual Pi/Theta, never source_model's residual fit."""
        nonlocal best, best_value, best_payload, best_origin
        budget_check(slot_end)
        target_model.deadline = slot_end
        tick = time.perf_counter()
        if reported_as_target:
            # Same-call, same-target search already calculated this full objective;
            # its fresh complete-J acceptance check is left untouched.
            normalized = owned_target_snapshot(candidate, sizes, actual_target, actual_target)
            row["search_full_J_results_reused"] = row.get("search_full_J_results_reused", 0) + 1
            row["search_checkpoint_copy_seconds"] = (
                row.get("search_checkpoint_copy_seconds", 0.0) + time.perf_counter() - tick
            )
        else:
            groups = U.complete(candidate["groups"], sizes)
            target_model.set_transforms(
                np.asarray(candidate["shared_A"], float), np.asarray(candidate["shared_b"], float)
            )
            state = target_model.state(groups)
            budget_check(slot_end)
            normalized = owned_target_snapshot(
                dict(candidate, objective=state["value"], objective_components=state["parts"]),
                sizes,
                actual_target,
            )
            row["source_initial_target_full_J_calls"] = (
                row.get("source_initial_target_full_J_calls", 0) + 1
            )
            row["target_rescore_seconds"] = (
                row.get("target_rescore_seconds", 0.0) + time.perf_counter() - tick
            )
        budget_check(slot_end)
        value = normalized["objective"]
        groups = normalized["groups"]
        if phase == "source_selected_initial":
            row["target_initial_J"] = value
            row["source_to_target_initial_score_difference"] = value - row["source_conversion_J"]
        if value > best_value + 1e-8:
            best = groups
            best_value = value
            best_payload = normalized
            best_origin = dict(
                slot=row["slot"],
                declared_source=row["declared_source"],
                actual_source=row["actual_source"],
                phase=phase,
                source_initial_hash=row.get("initial_state_hash"),
            )
            emit("FUSION_GLOBAL_BEST_" + phase)
            return True
        return False

    try:
        budget_check(search_end)
        tick = time.perf_counter()
        g0, common = F.frontend(
            raw, "GREEDA", search_end, int(seed), config={"graph_order": "sequential"}
        )
        costs["common_frontend"] = time.perf_counter() - tick
        budget_check(search_end)
        profile = common.get("pair_scores", {})
        if len(profile) != len(raw) * (len(raw) - 1) // 2:
            raise ValueError("Complete current-call profile required")
        profile_diag = dict(
            pairs_requested=len(profile),
            pairs_completed=len(profile),
            profile_origin="fresh same-call GREEDA profile, generation charged",
        )
        tick = time.perf_counter()
        prepared = prepare(raw, search_end, profile)
        source_model = Model(prepared, source_cfg)
        costs["shared_source_preparation"] = time.perf_counter() - tick
        budget_check(search_end)
        tick = time.perf_counter()
        target_model = make_model(prepared, requested_target)
        actual_target = dict(target_model.cfg)
        target_model.deadline = search_end
        costs["actual_target_model_construction"] = time.perf_counter() - tick
        budget_check(search_end)
        zero = target_model.state(())
        best_payload = pack(
            raw,
            best,
            target_model.A,
            target_model.b,
            profile,
            actual_target,
            zero["value"],
            zero["parts"],
        )
        emit("FUSION_ZERO_WITH_ACTUAL_COMMON_PROFILE")
        slot_begin = time.monotonic()
        slot_seconds = max(0.0, search_end - slot_begin) / len(ORDER)
        boundaries = [slot_begin + (index + 1) * slot_seconds for index in range(len(ORDER))]
        for index, (name, slot_end) in enumerate(zip(ORDER, boundaries)):
            budget_check(search_end)
            source_model.deadline = slot_end
            row = dict(
                slot=index,
                declared_source=name,
                actual_source=supply if index == 0 and supply != "CORE" else name,
                slot_deadline=slot_end,
                slot_allowance_seconds=slot_seconds,
                slot_entered_monotonic=time.monotonic(),
                status="ENTERED",
            )
            slots.append(row)
            tick = time.perf_counter()
            chosen_payload = None
            try:
                source_end = slot_end - min(0.75, 0.3 * slot_seconds)
                if index == 0 and supply != "CORE":
                    groups, sd = _source_partition(
                        raw, supply, source_end, int(seed), profile, profile_diag, {}, g0
                    )
                    row["source_diagnostics"] = sd
                elif name == "GREEDA":
                    groups = g0
                elif name == "coordinate":
                    groups = coordinate_initial(raw)
                elif name == "Strong":
                    with _reuse_profile(profile, profile_diag):
                        groups, _ = F.frontend(raw, "Strong", source_end, int(seed))
                elif name == "NMGM":
                    with _reuse_profile(profile, profile_diag):
                        groups, _ = B.predict(raw, dict(method="NMGM"), source_end, int(seed))
                else:
                    maps = [rng.permutation(n) for n in sizes]
                    groups = U.complete([[(v, int(maps[v][i])) for v, i in g] for g in g0], sizes)
                groups = U.complete(groups, sizes)
                row["source_seconds"] = time.perf_counter() - tick
                budget_check(slot_end)
                # Use the same initial maps for every objective. Gaussian,
                # hold-off, no-structure never reselect source Theta.
                source_best = -np.inf
                candidates = []
                tick = time.perf_counter()
                for kind in ("identity", "seed"):
                    budget_check(slot_end)
                    if kind == "identity":
                        A = np.repeat(np.eye(2)[None], len(raw), axis=0)
                        b = np.zeros((len(raw), 2))
                    else:
                        A, b = source_model.seed_transforms(groups)
                    budget_check(slot_end)
                    source_model.set_transforms(A, b)
                    state = source_model.state(groups)
                    budget_check(slot_end)
                    candidates.append(dict(kind=kind, source_objective=float(state["value"])))
                    if state["value"] > source_best + 1e-9:
                        source_best = float(state["value"])
                        chosen_payload = pack(
                            raw, groups, A, b, profile, source_cfg, source_best, state["parts"]
                        )
                        row.update(
                            initial_state_hash=identity(chosen_payload),
                            initial_groups=groups,
                            initial_shared_A=A.tolist(),
                            initial_shared_b=b.tolist(),
                            source_conversion_J=source_best,
                            source_objective_components=state["parts"].copy(),
                            complete_source_state_scored=True,
                            selected_conversion=kind,
                        )
                row["conversion_seconds"] = time.perf_counter() - tick
                row["conversion_candidates"] = candidates
                row["duplicate_partition"] = groups in seen
                seen.add(groups)
                target_offer(chosen_payload, row, "source_selected_initial", slot_end, False)
                budget_check(slot_end)
                tick = time.perf_counter()

                def optimizer_checkpoint(_groups, detail):
                    if time.monotonic() > slot_end:
                        return
                    row["optimizer_status_as_observed"] = detail.get("status")
                    row["optimizer_counts"] = detail.get("counts")
                    row["optimizer_durations"] = detail.get("durations")
                    row["optimizer_live_initial"] = detail.get("exact_initial_state")
                    row["optimizer_accepted_events"] = actual_event_records(
                        detail.get("accepted_events", []), actual_target
                    )
                    payload = detail.get("state_payload")
                    changed = False
                    if payload is not None and payload.get("objective") is not None:
                        changed = target_offer(payload, row, "search_actual_checkpoint", slot_end, True)
                    if not changed:
                        emit("FUSION_SLOT_PROGRESS_" + str(index))

                output, detail = search_engine.predict(
                    raw,
                    dict(arm=search_arm, objective_config=requested_target),
                    slot_end,
                    int(seed),
                    initial=chosen_payload,
                    checkpoint=optimizer_checkpoint,
                )
                row["optimization_seconds"] = time.perf_counter() - tick
                row["optimizer_final_status"] = detail.get("status")
                row["optimizer_counts"] = detail.get("counts", row.get("optimizer_counts"))
                row["optimizer_durations"] = detail.get("durations", row.get("optimizer_durations"))
                row["optimizer_supplied_hash"] = detail.get("supplied_state_hash")
                row["optimizer_live_initial"] = detail.get(
                    "exact_initial_state", row.get("optimizer_live_initial")
                )
                row["optimizer_accepted_events"] = actual_event_records(
                    detail.get("accepted_events", row.get("optimizer_accepted_events", [])),
                    actual_target,
                )
                if (
                    time.monotonic() <= slot_end
                    and detail.get("new_model_ran")
                    and detail.get("state_payload") is not None
                ):
                    target_offer(detail["state_payload"], row, "search_actual_return", slot_end, True)
                    row["status"] = "COMPLETED_SLOT"
                else:
                    row["status"] = "SLOT_TIME_LIMIT_LAST_COMMITTED_TARGET_INCUMBENT"
            except BudgetReached:
                row["status"] = "SLOT_TIME_LIMIT_LAST_COMMITTED_TARGET_INCUMBENT"
            emit("FUSION_SLOT_END_" + str(index))
        stop = "COMPLETED_FIXED_SIX_SLOT_FUSION_SCHEDULE"
    except BudgetReached:
        stop = "FUSION_TIME_LIMIT_LAST_COMMITTED_TARGET_INCUMBENT"
    return best, dict(
        status=stop,
        model_version=VERSION,
        objective=best_value,
        objective_components=best_payload.get("objective_components") if best_payload else None,
        state_payload=best_payload,
        shared_A=best_payload.get("shared_A") if best_payload else None,
        shared_b=best_payload.get("shared_b") if best_payload else None,
        source_objective_config=source_cfg,
        requested_target_config=requested_target,
        effective_model_config=actual_target,
        slots=slots,
        selected_origin=best_origin,
        costs=costs,
        supply=supply,
        search_arm=search_arm,
        common_pair_scores=serialize_scores(profile),
        fixed_slot_order=list(ORDER),
        attempted_slots=len(slots),
        completed_initial_states=sum(bool(s.get("complete_source_state_scored")) for s in slots),
        **actual_factors(),
        received_reference_data=False,
        new_model_ran=target_model is not None,
        seconds=time.perf_counter() - begin,
        cpu_seconds=time.process_time() - cpu0,
        stopping_identity="The six starts share one deadline including scoring and state capture.",
        identity="All six starts use the same conversion rule and independent refinement.",
        no_free_profile_after_hardstop=True,
        original_unlimited_CORE_separate=True,
    )

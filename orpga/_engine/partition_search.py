"""Conflict ordering, legal edits and full-objective acceptance for a supplied start."""

import time
from itertools import combinations
import numpy as np
from .state_identity import identity
from .model_config import effective_configuration
from .group_model import BudgetReached
from .joint_state import unpack
from .shared_inputs import complete_partition
from .partition_edits import proposals as pair_edit_candidates
from .penalized_model import make_model, factor_record

VERSION = "partition_search_v1"
DEFAULT = dict(
    arm="conflict_guided",
    rounds=3,
    anchors_per_round=8,
    neighbors_per_view=16,
    ordinary_anchor_seed_offset=20261024,
    source="GREEDA",
    source_module="initial_partitions",
    source_config={},
)


def objective_configuration(config):
    cfg = effective_configuration(
        {"combo": "010", "kappa": 0.5, **config.get("objective_config", {})}
    )
    for key in ("distribution", "identifiability_hold", "opp_multiplier"):
        if key in config:
            cfg[key] = config[key]
    return cfg


def generate_state(*args, **kwargs):
    """The six-start solver provides the initial state."""
    raise ValueError("Call the ORPGA six-start entry to generate the initial state.")


def active(groups):
    return tuple(g for g in groups if len(g) > 1)


def decode_profile(points, state):
    """Restore only uniquely determined empty-axis shapes from coordinate-only sizes.

    JSON does not preserve the column count of an empty matrix.
    Never reshape nonempty/malformed evidence or change the original payload.
    """
    sizes = tuple(map(len, points))
    profile = {}
    for row in state["pair_scores"]:
        pair = tuple(row["views"])
        if len(pair) != 2 or not (0 <= pair[0] < pair[1] < len(sizes)):
            raise ValueError("Invalid profile view pair")
        expected = (sizes[pair[0]], sizes[pair[1]])
        array = np.asarray(row["matrix"], float)
        if array.shape != expected:
            if array.size == 0 and 0 in expected:
                array = array.reshape(expected)
            else:
                raise ValueError("Nonempty or incompatible joint-state profile shape")
        if not np.isfinite(array).all():
            raise ValueError("Nonfinite joint-state profile")
        profile[pair] = array
    return profile


def unpack_target(points, state, objective_config, deadline=None):
    """Validate full state first, then score it with the explicit factor model.

    Reproduction of Gaussian/hold ablations must use this target-aware path,
    not silently replay their objective with another density model.
    """
    profile = decode_profile(points, state)
    decoded = dict(
        state, pair_scores=[dict(views=list(pair), matrix=array) for pair, array in profile.items()]
    )
    groups, model = unpack(points, decoded, objective_config, deadline)
    if any(
        key in objective_config
        for key in ("distribution", "identifiability_hold", "opp_multiplier")
    ):
        validated = model
        model = make_model(validated.p, objective_config)
        model.set_transforms(validated.A, validated.b)
    model.deadline = deadline
    return groups, model


def full_local_gain(model, current, removed_full, added_full):
    """Exact fixed-map gain including interactions with unchanged groups.

    Only the eventual acceptance uses a freshly evaluated complete Model.state.
    Both affected and unchanged groups contribute to the gain.
    """
    removed = active(removed_full)
    added = active(added_full)
    others = [g for g in current["groups"] if g not in removed]
    geometry = sum(model.geometry(g)[0] for g in added) - sum(model.geometry(g)[0] for g in removed)
    structure = sum(model.pair_energy(g, h) for g in added for h in others) - sum(
        model.pair_energy(g, h) for g in removed for h in others
    )
    structure += sum(model.pair_energy(g, h) for g, h in combinations(added, 2)) - sum(
        model.pair_energy(g, h) for g, h in combinations(removed, 2)
    )
    counts = current["counts"].copy()
    for g in removed:
        for v, i in g:
            counts[v] -= 1
    for g in added:
        for v, i in g:
            counts[v] += 1
    complexity = 3 * float((np.log1p(counts[1:]) - np.log1p(current["counts"][1:])).sum())
    opportunity = sum(model.opp(g) for g in added) - sum(model.opp(g) for g in removed)
    components = dict(
        geometry=float(geometry),
        structure=float(structure),
        group_count=-model.gamma * (len(added) - len(removed)),
        opportunity=-model.cfg["kappa"] * opportunity,
        active_count_complexity=-model.cfg["kappa"] * complexity,
        transform_ridge=0.0,
    )
    return float(sum(components.values())), components


def legal_local(old, new):
    before = sorted(n for g in old for n in g)
    after = sorted(n for g in new for n in g)
    return (
        before == after
        and len(after) == len(set(after))
        and all(len({v for v, i in g}) == len(g) for g in new)
    )


def replace_groups(groups, old, new, sizes):
    return complete_partition([g for g in groups if g not in old] + list(new), sizes)


def detach_proposal(groups, node):
    g = next(g for g in groups if node in g)
    if len(g) < 2:
        return None
    return (
        (g,),
        (tuple(n for n in g if n != node), (node,)),
        dict(operation="detach_revoke", anchor=node),
    )


def pair_proposals(groups, a, b, offsets, flat_views, nodes):
    left = next(g for g in groups if a in g)
    right = next(g for g in groups if b in g)
    if left == right:
        return []
    flatten = lambda g: tuple(int(offsets[v] + i) for v, i in g)
    old = (left, right)
    moves = pair_edit_candidates(
        flatten(left),
        flatten(right),
        int(offsets[a[0]] + a[1]),
        int(offsets[b[0]] + b[1]),
        flat_views,
    )
    return [
        (
            old,
            tuple(tuple(nodes[n] for n in g) for g in new),
            dict(operation=kind, anchor=a, neighbor=b),
        )
        for new, kind in moves.items()
    ]


def gvalue(model, g):
    return model.geometry(g)[0] if len(g) > 1 else 0.0


def contradiction_anchors(model, groups, limit):
    """Geometry contradictions rank proposals only; full-J delta pays all terms."""
    rows = []
    for source in groups:
        for node in source:
            model.check_budget()
            v, i = node
            remainder = tuple(n for n in source if n != node)
            current = gvalue(model, source) - gvalue(model, remainder)
            alternatives = []
            for target in groups:
                if target == source:
                    continue
                reduced = tuple(n for n in target if n[0] != v)
                if not reduced:
                    continue
                joined = tuple(sorted(reduced + (node,)))
                alternatives.append(gvalue(model, joined) - gvalue(model, reduced))
            if not alternatives:
                continue
            ranked = sorted(alternatives, reverse=True)
            best = ranked[0]
            second = ranked[1] if len(ranked) > 1 else 0.0
            priority = (
                max(best - current, 0.0) + max(-current, 0.0) + 0.1 / (1.0 + abs(best - second))
            )
            rows.append(
                (
                    -priority,
                    node,
                    dict(
                        current_geometry_support=float(current),
                        best_alternative_geometry_gain=float(best),
                        alternative_margin=float(best - second),
                    ),
                )
            )
    rows.sort(key=lambda row: (row[0], row[1]))
    return [(node, reason) for _, node, reason in rows[:limit]]


def neighbors(model, groups, node, raw_profile, per_view):
    """Same neighbor ranking in ordinary and targeted arms; not an acceptance J."""
    v, i = node
    own = next(g for g in groups if node in g)
    result = []
    for w, n in enumerate(model.sizes):
        if w == v or not n:
            continue
        delta = model.Y[w] - model.Y[v][i]
        approximate = -np.sum(delta * delta, axis=1) / (2 * model.s2)
        profile = raw_profile.get((v, w)) if v < w else raw_profile.get((w, v))
        if profile is not None:
            approximate = approximate + (profile[i] if v < w else profile[:, i])
        order = np.argsort(-approximate, kind="stable")[: min(per_view, n)]
        result.extend(
            (-float(approximate[j]), (w, int(j))) for j in order if (w, int(j)) not in own
        )
    result.sort(key=lambda row: (row[0], row[1]))
    return [node for _, node in result]


def predict(points, config, deadline, seed, initial=None, checkpoint=None):
    begin = time.perf_counter()
    cfg = {**DEFAULT, **config}
    arm = cfg["arm"]
    refinement = cfg.get("refinement", "full")
    if refinement not in {"full", "initial", "fixed", "geometry", "monotone"}:
        raise ValueError("Unknown refinement setting")
    if refinement != "full" and arm != "conflict_guided":
        raise ValueError("Restricted refinement requires conflict-ranked anchors")
    if arm not in ("view_update", "ordinary_local", "conflict_guided"):
        raise ValueError("Unknown search mode")
    if cfg["rounds"] != 3 or cfg["anchors_per_round"] != 8 or cfg["neighbors_per_view"] != 16:
        raise ValueError(
            "Use 3 rounds, 8 anchors and 16 neighbors per other view."
        )
    sizes = tuple(map(len, points))
    source_diag = {}
    source_seconds = 0.0
    internally_generated = False
    if initial is None:
        tick = time.perf_counter()
        groups, source_diag = generate_state(points, cfg, deadline, seed, checkpoint=checkpoint)
        source_seconds = time.perf_counter() - tick
        initial = source_diag.get("state_payload")
        internally_generated = True
        if initial is None:
            return groups, dict(
                status="SOURCE_BUDGET_WITHOUT_COMPLETE_JOINT_STATE",
                new_model_ran=False,
                conditioned_on_shared_state=False,
                source_seconds=source_seconds,
                source_diagnostics=source_diag,
                method_version=VERSION,
                arm=arm,
                received_reference_data=False,
            )
    initial_hash = identity(initial)
    tick = time.perf_counter()
    requested_objective_cfg = objective_configuration(cfg)
    objective_cfg = requested_objective_cfg
    try:
        groups, model = unpack_target(points, initial, objective_cfg, deadline)
        objective_cfg = dict(model.cfg)
        raw_profile = decode_profile(points, initial)
        prepared_seconds = time.perf_counter() - tick
        Ainitial = model.A.copy()
        binitial = model.b.copy()
        initial_state = model.state(groups)
        model.set_transforms(
            np.repeat(np.eye(2)[None], len(sizes), axis=0), np.zeros((len(sizes), 2))
        )
        zero = model.state(())
        zeroA = model.A.copy()
        zerob = model.b.copy()
        model.set_transforms(Ainitial, binitial)
    except BudgetReached:
        return complete_partition(initial["groups"], sizes), dict(
            status="TIME_LIMIT_INITIAL_STATE_PREPARATION",
            new_model_ran=False,
            state_payload=initial,
            objective=None,
            method_version=VERSION,
            arm=arm,
            internally_generated_state_hash=initial_hash if internally_generated else None,
            supplied_state_hash=initial_hash if not internally_generated else None,
            source_seconds=source_seconds,
            conditioned_on_shared_state=not internally_generated,
            received_reference_data=False,
        )
    initial_score_difference = (
        initial_state["value"] - float(initial["objective"])
        if initial.get("objective") is not None
        else None
    )
    same_objective_replay_error = (
        abs(initial_score_difference)
        if initial.get("effective_config") == objective_cfg and initial_score_difference is not None
        else None
    )
    initial_record = dict(
        groups=complete_partition(groups, sizes),
        shared_A=model.A.tolist(),
        shared_b=model.b.tolist(),
        objective=initial_state["value"],
        objective_components=initial_state["parts"],
        raw_profile_hash=identity(initial["pair_scores"]),
        prepared_unary_hash=identity(model.U),
    )
    # A legitimate zero alternative is common to every arm, not an extra fitted
    # source. The search itself still starts at the exact supplied Pi/Theta.
    best = dict(groups=complete_partition((), sizes), shared_A=zeroA, shared_b=zerob, state=zero)
    current = initial_state
    counts = dict(
        proposals=0,
        accepted=0,
        rejected=0,
        full_J_acceptance_checks=0,
        exact_local_delta_calls=0,
        transform_proposals=0,
        transform_accepted=0,
    )
    durations = dict(
        source=source_seconds,
        state_unpack_prepare=prepared_seconds,
        anchor_ranking=0.0,
        local_proposal_blocks=0.0,
        full_acceptance_checks=0.0,
        view_update_blocks=0.0,
        transform_updates=0.0,
        checkpoint_serialization_callback=0.0,
    )
    events = []
    rounds = []
    offsets = np.r_[0, np.cumsum(sizes)]
    nodes = tuple((v, i) for v, n in enumerate(sizes) for i in range(n))
    flat_views = np.array([v for v, i in nodes])
    rng = np.random.default_rng(int(seed) + cfg["ordinary_anchor_seed_offset"])

    def joint_record(state=None):
        state = current if state is None else state
        return dict(
            groups=complete_partition(state["groups"], sizes),
            shared_A=model.A.copy(),
            shared_b=model.b.copy(),
            objective=state["value"],
            objective_components=state["parts"].copy(),
            effective_config=objective_cfg,
            fixed_profile_reference=initial_hash,
        )

    def payload(snapshot):
        return dict(
            initial,
            groups=snapshot["groups"],
            shared_A=snapshot["shared_A"],
            shared_b=snapshot["shared_b"],
            effective_config=objective_cfg,
            objective=snapshot["state"]["value"],
            objective_components=snapshot["state"]["parts"],
        )

    def emit(phase):
        if checkpoint is None:
            return
        tick = time.perf_counter()
        snapshot = best
        checkpoint(
            snapshot["groups"],
            dict(
                status="search_LEGAL_INCUMBENT",
                phase=phase,
                arm=arm,
                method_version=VERSION,
                objective=snapshot["state"]["value"],
                objective_components=snapshot["state"]["parts"],
                shared_A=snapshot["shared_A"],
                shared_b=snapshot["shared_b"],
                state_payload=payload(snapshot),
                internally_generated_state_hash=initial_hash if internally_generated else None,
                supplied_state_hash=initial_hash if not internally_generated else None,
                counts=dict(counts),
                durations=dict(durations),
                effective_config=dict(
                    objective=objective_cfg,
                    search={
                        k: cfg[k]
                        for k in ("arm", "rounds", "anchors_per_round", "neighbors_per_view")
                    },
                    source_config=cfg["source_config"],
                ),
                search_events=list(events),
                accepted_events=[e for e in events if e["after"] > e["before"] + 1e-8],
                round_records=list(rounds),
                exact_initial_state=initial_record,
                current_search_joint_state=dict(
                    groups=complete_partition(current["groups"], sizes),
                    shared_A=model.A,
                    shared_b=model.b,
                    objective=current["value"],
                    objective_components=current["parts"],
                    effective_config=objective_cfg,
                    fixed_profile_reference=initial_hash,
                    profile_available_in_state_payload=True,
                ),
                module_actual=dict(anchor_conditional=objective_cfg["anchor_conditional"], student_t=objective_cfg["student_t"], repair_enabled=False),
                requested_objective_config=requested_objective_cfg,
                effective_model_config=objective_cfg,
                **factor_record(model),
                received_reference_data=False,
            ),
        )
        durations["checkpoint_serialization_callback"] += time.perf_counter() - tick

    def retain(phase, record_progress=False):
        nonlocal best
        if current["value"] > best["state"]["value"] + 1e-9:
            best = dict(
                groups=complete_partition(current["groups"], sizes),
                shared_A=model.A.copy(),
                shared_b=model.b.copy(),
                state=current,
            )
            emit(phase)
        elif record_progress:
            emit(phase + "_search_progress_best_held")

    emit("common_zero_alternative_available")
    retain("exact_shared_initial_state")
    stop = "DECLARED_BOUNDED_RANGE_COMPLETE"

    def transform(outer):
        nonlocal current
        oldA = model.A.copy()
        oldb = model.b.copy()
        before = current["value"]
        before_parts = current["parts"]
        counts["transform_proposals"] += 1
        tick = time.perf_counter()
        try:
            trial, info = model.transform_proposal(current)
        except BudgetReached:
            model.set_transforms(oldA, oldb)
            raise
        finally:
            durations["transform_updates"] += time.perf_counter() - tick
        if trial["value"] < before - 1e-7:
            raise ArithmeticError("Shared transform decreased complete J")
        current = trial
        changed_views = [
            v
            for v in range(model.m)
            if not np.array_equal(model.A[v], oldA[v]) or not np.array_equal(model.b[v], oldb[v])
        ]
        events.append(
            dict(
                operation="shared_transform",
                round=outer,
                before=before,
                after=current["value"],
                detail=info,
                joint_state_after=joint_record(),
                changed_views=changed_views,
                affected_groups=sum(
                    any(v in changed_views for v, i in g) for g in current["groups"]
                ),
                gain_components=dict(
                    geometry=current["parts"]["geometry"] - before_parts["geometry"],
                    transform_ridge=before_parts["transform_ridge"]
                    - current["parts"]["transform_ridge"],
                ),
            )
        )
        if info["status"] == "ACCEPTED":
            counts["transform_accepted"] += 1
            retain("shared_transform", True)

    try:
        if arm == "view_update":
            for outer in range(objective_cfg["outer_iterations"]):
                before = current["value"]
                tick = time.perf_counter()
                for v in range(model.m):
                    model.check_budget()
                    counts["proposals"] += 1
                    trial = model.view_proposal(current, v)
                    if trial["value"] > current["value"] + 1e-8:
                        counts["full_J_acceptance_checks"] += 1
                        events.append(
                            dict(
                                operation="whole_view_LAP",
                                view=v,
                                round=outer,
                                before=current["value"],
                                after=trial["value"],
                                joint_state_after=joint_record(trial),
                            )
                        )
                        current = trial
                        counts["accepted"] += 1
                        retain("assignment_update", True)
                    else:
                        counts["rejected"] += 1
                for _ in range(10):
                    model.check_budget()
                    if not current["groups"]:
                        break
                    gain, g = max(
                        ((model.deletion_gain(g, current), g) for g in current["groups"]),
                        key=lambda row: (row[0], row[1]),
                    )
                    if gain <= 1e-9:
                        break
                    trial = model.state([h for h in current["groups"] if h != g])
                    counts["full_J_acceptance_checks"] += 1
                    if abs(trial["value"] - current["value"] - gain) > 1e-7 * max(
                        1.0, abs(current["value"])
                    ):
                        raise ArithmeticError("Search delete delta mismatch")
                    events.append(
                        dict(
                            operation="group_removal",
                            round=outer,
                            before=current["value"],
                            after=trial["value"],
                            joint_state_after=joint_record(trial),
                        )
                    )
                    current = trial
                    counts["proposals"] += 1
                    counts["accepted"] += 1
                    retain("group_removal", True)
                durations["view_update_blocks"] += time.perf_counter() - tick
                transform(outer)
                if current["value"] <= before + 1e-8:
                    stop = "NO_IMPROVEMENT_IN_DECLARED_VIEW_PROPOSALS"
                    break
        else:
            for outer in range(0 if refinement == "initial" else cfg["rounds"]):
                model.check_budget()
                before = current["value"]
                complete = complete_partition(current["groups"], sizes)
                tick = time.perf_counter()
                if refinement == "geometry":
                    chosen = []
                elif arm == "ordinary_local":
                    chosen = [
                        (nodes[int(k)], dict(selection="uniform_without_replacement"))
                        for k in rng.choice(
                            len(nodes),
                            size=min(cfg["anchors_per_round"], len(nodes)),
                            replace=False,
                        )
                    ]
                else:
                    chosen = contradiction_anchors(model, complete, cfg["anchors_per_round"])
                durations["anchor_ranking"] += time.perf_counter() - tick
                round_record = dict(
                    round=outer, anchors=[dict(node=n, **why) for n, why in chosen], accepted=0
                )
                rounds.append(round_record)
                for node, why in chosen:
                    model.check_budget()
                    complete = complete_partition(current["groups"], sizes)
                    tick = time.perf_counter()
                    candidates = []
                    detached = detach_proposal(complete, node)
                    if detached is not None:
                        candidates.append(detached)
                    for other in neighbors(
                        model, complete, node, raw_profile, cfg["neighbors_per_view"]
                    ):
                        candidates.extend(
                            pair_proposals(complete, node, other, offsets, flat_views, nodes)
                        )
                    seen = set()
                    selected = None
                    for old, new, metadata in candidates:
                        model.check_budget()
                        new = tuple(sorted(tuple(sorted(g)) for g in new if g))
                        old = tuple(sorted(old))
                        # A singleton attachment can be labeled as a move.
                        # Admit any exact union of two blocks of the current partition.
                        if refinement == "monotone" and not (
                            len(old) == 2 and len(new) == 1 and tuple(sorted(old[0] + old[1])) == new[0]
                        ):
                            continue
                        key = (old, new)
                        if key in seen:
                            continue
                        seen.add(key)
                        if not legal_local(old, new):
                            raise ArithmeticError(
                                "Search proposal changed coverage or view exclusivity"
                            )
                        counts["proposals"] += 1
                        counts["exact_local_delta_calls"] += 1
                        counts["rejected"] += 1
                        gain, parts = full_local_gain(model, current, old, new)
                        if gain > 1e-8:
                            rank = (-gain, key)
                            if selected is None or rank < selected[0]:
                                selected = (rank, old, new, metadata, parts)
                    durations["local_proposal_blocks"] += time.perf_counter() - tick
                    if selected is None:
                        continue
                    _, old, new, metadata, parts = selected
                    tick = time.perf_counter()
                    candidate = replace_groups(complete, old, new, sizes)
                    trial = model.state(candidate)
                    counts["full_J_acceptance_checks"] += 1
                    gain = trial["value"] - current["value"]
                    expected = sum(parts.values())
                    durations["full_acceptance_checks"] += time.perf_counter() - tick
                    if abs(gain - expected) > 1e-7 * max(
                        1.0, abs(current["value"]), abs(trial["value"])
                    ):
                        raise ArithmeticError("Exact local gain differs from fresh complete J")
                    if gain <= 1e-8:
                        raise ArithmeticError("A nonpositive Search proposal reached acceptance")
                    events.append(
                        dict(
                            **metadata,
                            round=outer,
                            anchor_reason=why,
                            before=current["value"],
                            after=trial["value"],
                            gain=gain,
                            joint_state_after=joint_record(trial),
                            gain_components=parts,
                            affected_old_groups=old,
                            affected_new_groups=new,
                            structural_interactions_with_unchanged_groups=len(current["groups"])
                            - len(active(old)),
                            Theta_unchanged=True,
                        )
                    )
                    current = trial
                    counts["accepted"] += 1
                    counts["rejected"] -= 1
                    round_record["accepted"] += 1
                    retain("search_" + metadata["operation"], True)
                if refinement != "fixed":
                    transform(outer)
                if current["value"] <= before + 1e-8:
                    stop = "NO_IMPROVEMENT_IN_BOUNDED_LOCAL_SCOPE"
                    break
    except BudgetReached:
        stop = "TIME_LIMIT_LEGAL_INCUMBENT"
    # Restrictions apply to the search path. All settings may still return
    # the all-singleton partition with identity maps.
    if "refinement" in cfg:
        terminal = complete_partition(current["groups"], sizes)
        if zero["value"] != 0.0:
            raise ArithmeticError("The all-singleton reference must score zero")
        if refinement in {"initial", "geometry"} and terminal != initial_record["groups"]:
            raise ArithmeticError("Unexpected partition change")
        if refinement == "monotone" and any(
            not any(set(g) <= set(h) for h in terminal) for g in initial_record["groups"]
        ):
            raise ArithmeticError("A merge removed an initial link")
        if refinement in {"initial", "fixed"} and not (
            np.array_equal(model.A, Ainitial) and np.array_equal(model.b, binitial)
        ):
            raise ArithmeticError("Unexpected affine update")
    # Restore the maps belonging to the retained partition.
    model.deadline = None
    model.set_transforms(best["shared_A"], best["shared_b"])
    final = best["state"]
    out = complete_partition(best["groups"], sizes)
    diag = dict(
        status=stop,
        method_version=VERSION,
        arm=arm,
        objective=final["value"],
        objective_components=final["parts"],
        shared_A=model.A,
        shared_b=model.b,
        state_payload=payload(best),
        counts=counts,
        durations=durations,
        duration_seconds=time.perf_counter() - begin,
        duration_clock="perf_counter; absolute deadline remains monotonic",
        initial_state_hash=initial_hash,
        internally_generated_state_hash=initial_hash if internally_generated else None,
        supplied_state_hash=initial_hash if not internally_generated else None,
        exact_initial_state=initial_record,
        initial_objective_under_target=initial_state["value"],
        source_to_target_initial_score_difference=initial_score_difference,
        same_objective_initial_replay_error=same_objective_replay_error,
        conditioned_on_shared_state=not internally_generated,
        source_seconds=source_seconds,
        source_diagnostics={k: v for k, v in source_diag.items() if k != "state_payload"},
        effective_config=dict(
            objective=objective_cfg,
            search={
                k: cfg[k]
                for k in (
                    "arm",
                    "rounds",
                    "anchors_per_round",
                    "neighbors_per_view",
                    "ordinary_anchor_seed_offset",
                )
            },
            source_config=cfg["source_config"],
        ),
        search_events=events,
        accepted_events=[e for e in events if e["after"] > e["before"] + 1e-8],
        round_records=rounds,
        new_model_ran=True,
        received_reference_data=False,
        identity="Bounded search over legal partition edits and shared affine updates",
        module_actual=dict(anchor_conditional=objective_cfg["anchor_conditional"], student_t=objective_cfg["student_t"], repair_enabled=False),
        requested_objective_config=requested_objective_cfg,
        effective_model_config=objective_cfg,
        **factor_record(model),
        applicability="Fixed-input geometry/background/structure and affine bounds; hold constrains optimization, not all affine seed initialization",
    )
    if "refinement" in cfg:
        diag["refinement"] = refinement
        diag["zero_retained"] = final is zero
    return out, diag

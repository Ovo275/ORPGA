"""Run the six-start solver without optional refinement stages."""

import importlib, time

VERSION = "joint_solver_v1"


def snapshot(state):
    if state is None:
        return None
    return {
        k: state[k]
        for k in (
            "schema",
            "groups",
            "shared_A",
            "shared_b",
            "objective",
            "objective_components",
            "effective_config",
        )
        if k in state
    }


def predict(points, config, deadline, seed, initial=None, checkpoint=None):
    if initial is not None:
        raise ValueError("Unified policy requires a fresh end-to-end call")
    cfg = dict(config)
    policy = cfg.pop("deep_search_policy")
    tail = bool(cfg.pop("terminal_refinement"))
    held = bool(cfg.pop("review_groups"))
    base = dict(cfg.pop("solver_config"))
    cfg.pop("fit_options", None)
    if policy != "six_starts" or tail or held:
        raise ValueError("Only the frozen six-start version is distributed.")
    if cfg.keys() - {"_record_dir"}:
        raise ValueError("Unknown unified options: " + str(cfg.keys()))
    if "_record_dir" in cfg:
        base["_record_dir"] = cfg["_record_dir"]
    prefix = "multistart_entry"
    entry = prefix
    started = time.perf_counter()
    groups, detail = importlib.import_module("." + entry, __package__).predict(
        points, base, deadline, seed, checkpoint=checkpoint
    )
    final = detail.get("state_payload")
    after_tail = detail.get("pre_review_state_payload", final)
    before_tail = detail.get("pre_terminal_state_payload", after_tail)
    result = dict(
        detail,
        joint_version=VERSION,
        joint_switches=dict(
            deep_search_policy=policy,
            terminal_refinement=tail,
            review_groups=held,
            all_six_initials_eligible=True,
        ),
        joint_stages=dict(
            deep_search_return=snapshot(before_tail),
            terminal_return=snapshot(after_tail) if tail else None,
            final_return=snapshot(final),
        ),
        joint_stage_execution=dict(
            terminal=tail,
            held_H=held,
            review_completed=detail.get("review_completed") if held else None,
        ),
        joint_function_seconds=time.perf_counter() - started,
        received_reference_data=False,
    )
    if checkpoint:
        checkpoint(groups, result)
    return groups, result

"""Check the original completion and status rules."""


def audit_completion(diag):
    stops = []

    def walk(value, path="diag"):
        if isinstance(value, dict):
            for key, item in value.items():
                where = path + "." + key
                if isinstance(item, str) and (
                    "status" in key or key in ("reason", "termination_reason")
                ):
                    if any(
                        token in item.upper()
                        for token in ("TIME_LIMIT", "TIMEOUT", "BUDGET_STOPPED", "HARDSTOP")
                    ):
                        stops.append(where + "=" + item)
                walk(item, where)
        elif isinstance(value, list):
            for index, item in enumerate(value):
                walk(item, f"{path}[{index}]")

    walk(diag)
    slots = diag.get("slots", [])
    final = [x.get("optimizer_final_status") for x in slots]
    complete = (
        diag.get("status") == "COMPLETED_FIXED_SIX_SLOT_FUSION_SCHEDULE"
        and diag.get("attempted_slots") == 6
        and diag.get("completed_initial_states") == 6
        and len(slots) == 6
        and all(x.get("status") == "COMPLETED_SLOT" for x in slots)
        and all(
            x in ("DECLARED_BOUNDED_RANGE_COMPLETE", "NO_IMPROVEMENT_IN_BOUNDED_LOCAL_SCOPE")
            for x in final
        )
    )
    return dict(
        termination=(
            "FROZEN_ORPGA_COMPLETE_FIXED_SCHEDULE_NO_TIME_CUT"
            if complete and not stops
            else "ORPGA_TIME_CUT_OR_INCOMPLETE_SCHEDULE"
        ),
        cap_count=0 if complete and not stops else 1,
        criterion_met_count=0,
        unknown_stop_count=0,
        retry_priority=(
            "REUSE_FIXED_REFERENCE_QUALITY"
            if complete and not stops
            else "RERUN_SAME_ORPGA_SPEC_WITH_INFINITE_DEADLINE"
        ),
        top_status=diag.get("status"),
        attempted_slots=diag.get("attempted_slots"),
        completed_initial_states=diag.get("completed_initial_states"),
        slot_statuses=[x.get("status") for x in slots],
        optimizer_final_statuses=final,
        time_exit_records=stops,
        reasons=[
            "Fixed bounded proposal ranges or no-improvement exits; not a numerical-convergence claim"
        ],
    )

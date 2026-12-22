import argparse, json
from pathlib import Path
from collections import Counter
from itertools import combinations
from math import isfinite
from hashlib import sha256

CAP = 100
BALANCE_TOL = 1e-5


def validate_partition(groups, sizes):
    expected = [(v, i) for v, n in enumerate(sizes) for i in range(n)]
    actual = []
    for group in groups:
        if not group or len({v for v, _ in group}) != len(group):
            raise ValueError("Empty group or two points from the same view")
        if any(type(v) is not int or type(i) is not int for v, i in group):
            raise ValueError("Non-integer observation ordinal")
        actual.extend(tuple(node) for node in group)
    if sorted(actual) != expected:
        raise ValueError("Prediction does not partition the input observation domain")


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def check_finite(value):
    if value is None or (isinstance(value, float) and not isfinite(value)):
        raise ValueError("Nonfinite native numerical evidence")
    if isinstance(value, dict):
        for item in value.values():
            check_finite(item)
    elif isinstance(value, list):
        for item in value:
            check_finite(item)


def integer_between(value, lower, upper):
    return type(value) is int and lower <= value <= upper


def accepted_terminal(raw, sizes, validate_partition):
    require(
        raw["status"] == "VALID"
        and raw["mode"] == "paper"
        and raw["method"] == "FMGM_RECTANGULAR"
        and raw["sizes"] == sizes,
        "Missing legal FMGM paper-mode output for the input observation shape",
    )
    require(raw["pair_cap"] == raw["block_cap"] == CAP, "Wrong RRWM budget")
    count, n0 = len(sizes), min(sizes)
    anchor = raw["anchor_view"]
    require(
        n0 >= 3 and integer_between(anchor, 0, count - 1) and sizes[anchor] == n0,
        "Invalid rectangular shared-universe reference",
    )
    residuals = raw["initial_residuals"]
    require(
        len(residuals) == count
        and all(
            (
                (type(residual) in (int, float) and isfinite(residual))
                if size == n0
                else residual is None
            )
            for size, residual in zip(sizes, residuals)
        ),
        "Invalid rectangular reference residuals",
    )
    check_finite({key: value for key, value in raw.items() if key != "initial_residuals"})
    groups = raw["groups"]
    validate_partition(groups, sizes)
    rows, singleton_count = raw["universe_rows"], sum(sizes) - n0 * count
    require(
        len(rows) == n0
        and len(groups) == n0 + singleton_count
        and raw["universe_size"] == n0
        and raw["singleton_count"] == singleton_count
        and all(len(g) == 1 for g in groups[n0:]),
        "Wrong rectangular shared slots or leftover singleton count",
    )
    require(
        all(
            len(row) == count and group == [[view, index] for view, index in enumerate(row)]
            for row, group in zip(rows, groups[:n0])
        ),
        "LAP rows and final partition differ",
    )
    history = raw["objective_history"]
    require(
        history
        and history[0] == raw["initial_objective"]
        and history[-1] == raw["final_objective"]
        and all(x <= y for x, y in zip(history, history[1:])),
        "Invalid objective history",
    )
    steps, fixed = raw["outer_steps"], raw["fixed_point_by_phase"]
    require(
        len(steps) == len(fixed) == 2
        and all(
            type(done) is bool and integer_between(step, 1, CAP) and (done or step == CAP)
            for step, done in zip(steps, fixed)
        ),
        "Incomplete outer iteration evidence",
    )
    pairs, blocks = raw["pair_trace"], raw["block_trace"]
    require(
        [tuple(item["pair"]) for item in pairs] == list(combinations(range(count), 2)),
        "Missing or reordered pair initialization evidence",
    )
    expected_blocks = []
    for phase, passes in enumerate(steps, 1):
        for pass_number in range(1, passes + 1):
            for view in range(count):
                if view == anchor:
                    continue
                neighbors = tuple(index for index in range(count) if index != view)
                orders = (neighbors,) if phase == 1 else tuple((index,) for index in neighbors)
                expected_blocks.extend((phase, pass_number, view, order) for order in orders)
    actual_blocks = [
        (
            x["phase"],
            x["pass"],
            x["view"],
            tuple(x["neighbors"]) if isinstance(x["neighbors"], list) else (x["neighbors"],),
        )
        for x in blocks
    ]
    require(actual_blocks == expected_blocks, "Incomplete or reordered universe update evidence")
    require(
        len(history) == 1 + sum(x["accepted_change"] is True for x in blocks),
        "Accepted update count and objective history disagree",
    )

    cap_events = []
    balance_hits = 0
    reasons = Counter()
    for trace, kind, tol in (
        (pairs, "PAIR_INITIALIZATION", 1e-4),
        (blocks, "UNIVERSE_UPDATE", 1e-3),
    ):
        for i, item in enumerate(trace):
            reason, iterations = item["reason"], item["steps"]
            delta = item["last_delta"]
            period = item["observed_period"]
            require(
                integer_between(iterations, 1, CAP) and item["tol"] == tol and delta >= 0,
                "Invalid RRWM iteration evidence",
            )
            if reason == "TOLERANCE":
                require(delta < tol and period == 0, "Contradictory RRWM tolerance evidence")
            else:
                require(
                    iterations == CAP
                    and delta >= tol
                    and (
                        (reason == "CAP_UNRESOLVED" and period == 0)
                        or (integer_between(period, 2, 4) and reason == f"PERIOD_{period}_AT_CAP")
                    ),
                    "Invalid finite-budget RRWM stop",
                )
                cap_events.append(
                    {"stage": kind, "trace_index": i, "reason": reason, "last_delta": delta}
                )
            balance = item["balance_final_delta"]
            balance_steps = item["balance_final_steps"]
            hits = item["balance_cap_hits"]
            require(
                integer_between(balance_steps, 1, CAP)
                and integer_between(hits, 0, iterations)
                and balance >= 0
                and (balance < BALANCE_TOL or (balance_steps == CAP and hits > 0)),
                "Invalid finite-budget balancing evidence",
            )
            if balance >= BALANCE_TOL:
                cap_events.append(
                    {
                        "stage": kind,
                        "trace_index": i,
                        "reason": "FINAL_BALANCE_BUDGET",
                        "last_delta": balance,
                    }
                )
            reasons[reason] += 1
            balance_hits += hits
    outer_caps = [index for index, done in enumerate(fixed, 1) if not done]
    # An earlier balance budget which is resolved in the final update stays visible in diagnostics.
    terminal = "BUDGET_EXHAUSTED" if cap_events or outer_caps else "TOLERANCE"
    return {
        "numerical_terminal": terminal,
        "partition_legal": True,
        "finite_final_state": True,
        "pair_cap": CAP,
        "block_cap": CAP,
        "balance_cap": CAP,
        "outer_phase_cap": CAP,
        "pair_updates": len(pairs),
        "block_updates": len(blocks),
        "rrwm_stop_counts": dict(reasons),
        "author_budget_events": cap_events,
        "balance_cap_hits_all_steps": balance_hits,
        "outer_fixed_point": fixed,
        "outer_steps": steps,
        "outer_budget_phases": outer_caps,
        "final_objective": raw["final_objective"],
    }


def main():
    p = argparse.ArgumentParser()
    for name in ("input", "native", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    b = args.input.read_bytes()
    doc = json.loads(b)
    if set(doc) != {"points"}:
        raise ValueError("Expected input with points only")
    sizes = list(map(len, doc["points"]))
    raw = json.loads(args.native.read_bytes())
    proof = accepted_terminal(raw, sizes, validate_partition)
    with args.output.open("x", encoding="utf8") as f:
        json.dump(
            dict(
                status="VALID",
                groups=raw["groups"],
                input_sha256=sha256(b).hexdigest(),
                seed=2026111831,
                terminal=proof,
            ),
            f,
            allow_nan=False,
        )


if __name__ == "__main__":
    main()

"""k-wise matching from unlabeled 2D point coordinates. Evaluation happens in another process."""

from hashlib import sha256
import json
from pathlib import Path


DIRECTORY = Path(__file__).resolve().parent
METHOD = "KWISE_MGM"
SEED = 2026112401
SOURCE = {
    "kwise_coordinate.py": "eb79785acc55920c903a024d8f38e816ff451f74d330003796b11cba90ee1ea5",
    "kwise_rectangular.py": "b4295c296c7d465159966fbe197424ce81240f29ef6dbcf3566ad298a616f33a",
}
DISPATCH_POLICY = {
    "same_number": "equal_cardinality",
    "unequal_certified": "rectangular_eq16_certified",
    "unequal_not_certified": "blocked_reference_formulation",
}


def identity():
    for file, expected in SOURCE.items():
        if sha256((DIRECTORY / file).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Solver bytes differ for {file}")
    import pygmtools

    if pygmtools.__version__ != "0.6.0":
        raise RuntimeError("The RRWM backend is pygmtools NumPy 0.6.0")


def classify(sizes):
    if len(sizes) < 3 or min(sizes) < 2:
        return (
            "NATIVE_UNSUPPORTED",
            "selected edge-only k=3 requires three graphs and at least two reference observations",
        )
    if len(set(sizes)) == 1:
        return "APPLICABLE_EQUAL", DISPATCH_POLICY["same_number"]
    if sum(n > min(sizes) for n in sizes) > 2:
        return "BLOCKED_REFERENCE_FORMULATION", DISPATCH_POLICY["unequal_not_certified"]
    return "APPLICABLE_RECTANGULAR", DISPATCH_POLICY["unequal_certified"]


def solve(points):
    identity()
    from dataclasses import asdict
    import kwise_coordinate as equal
    import kwise_rectangular as rectangular

    sizes = list(map(len, points))
    result_type, reason = classify(sizes)
    settings = equal.Settings()
    cfg = dict(
        method=METHOD,
        solver_sources=SOURCE,
        settings=asdict(settings),
        dispatch_policy=DISPATCH_POLICY,
        seed_role="deterministic marker only",
        coordinate_context="points only, edge length and zero node unary",
    )
    config_sha = sha256(json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    base = dict(
        method=METHOD,
        configuration=cfg,
        configuration_sha256=config_sha,
        sizes=sizes,
        ground_truth_opened=False,
    )
    if result_type in ("NATIVE_UNSUPPORTED", "BLOCKED_REFERENCE_FORMULATION"):
        return dict(base, status=result_type, stop_reason=reason, partition_legal=False)
    selected = equal.solve if result_type == "APPLICABLE_EQUAL" else rectangular.solve
    try:
        result = selected(points, settings)
    except equal.StructuralNA as error:
        return dict(
            base, status="NATIVE_UNSUPPORTED", stop_reason=str(error), partition_legal=False
        )
    except equal.ResourceBlocked as error:
        return dict(base, status="RESOURCE_STOPPED", stop_reason=str(error), partition_legal=False)
    expected = sorted((v, i) for v, n in enumerate(sizes) for i in range(n))
    observed = sorted((v, i) for group in result["groups"] for v, i in group)
    if observed != expected or any(len({v for v, _ in g}) != len(g) for g in result["groups"]):
        raise ValueError("Native solver groups do not partition the observations")
    return dict(
        result,
        **base,
        solver_implementation=result["method"],
        solver_branch=reason,
        partition_legal=True,
    )

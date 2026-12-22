import argparse, ast, json, hashlib, itertools
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import connected_components

FRONTEND_SHA = "10a4da9f449ea673351f0c23b718b8325412b8f6eeb979804298c645c266414b"
VERSION = "CPD_CLEAR"
CONFIG = {
    "frontend": "CPD_2.1_affine",
    "posterior": "author_optional_correspondence",
    "clear_conversion": "fixed_by_moving_partial_LAP",
    "threshold": 0.5,
    "self_blocks": "identity",
    "unavailable_pair": "zero_block",
    "numObj": None,
}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def clear_author():
    for name, expected in PINNED_CLEAR.items():
        if sha((AUTHOR / name).read_bytes()) != expected:
            raise ValueError("Different CLEAR source: " + name)
    # Keep the published implementation. The end of CLEAR.py contains a standalone file-I/O demo.
    import types

    util = types.ModuleType("clear_author_util")
    exec(compile((AUTHOR / "util.py").read_bytes(), str(AUTHOR / "util.py"), "exec"), util.__dict__)
    tree = ast.parse((AUTHOR / "CLEAR.py").read_text(encoding="utf-8-sig"))
    fun = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "CLEAR"
    )
    ns = {"np": np, "util": util}
    exec(compile(ast.Module(body=[fun], type_ignores=[]), str(AUTHOR / "CLEAR.py"), "exec"), ns)
    return ns["CLEAR"]


def partial_pairs(p):
    """CPD returns rows=moving Y, columns=fixed X. The assignment adapter uses fixed rows."""
    probability = np.asarray(p, dtype=float).T
    n, m = probability.shape
    if (
        not np.isfinite(probability).all()
        or (probability < 0).any()
        or (probability > 1 + 1e-10).any()
        or (probability.sum(axis=1) > 1 + 1e-8).any()
    ):
        raise ValueError("Invalid CPD posterior")
    reward = np.concatenate([probability - 0.5, np.zeros((n, n))], axis=1)
    rr, cc = linear_sum_assignment(-reward)
    return [
        [int(i), int(j), float(probability[i, j])]
        for i, j in zip(rr, cc)
        if j < m and probability[i, j] > 0.5
    ]


def synchronize(sizes, edges):
    offsets = np.r_[0, np.cumsum(sizes)]
    pin = np.eye(sum(sizes))
    for (a, b), block in edges.items():
        if (
            not a < b
            or len({i for i, j in block}) != len(block)
            or len({j for i, j in block}) != len(block)
        ):
            raise ValueError("Expected a partial one-to-one ordered graph pair")
        for i, j in block:
            if not (0 <= i < sizes[a] and 0 <= j < sizes[b]):
                raise ValueError("Point index outside pair")
            pin[offsets[a] + i, offsets[b] + j] = pin[offsets[b] + j, offsets[a] + i] = 1
    xx = clear_author()(pin.copy(), np.asarray(sizes), len(sizes), numObj=None)
    nodes = [(view, index) for view, size in enumerate(sizes) for index in range(size)]
    if not np.isfinite(xx).all():
        raise ValueError("Nonfinite CLEAR output")
    _, labels = connected_components(xx > 0.5, directed=False)
    if not np.array_equal(np.equal.outer(labels, labels), xx > 0.5):
        raise ValueError("CLEAR output violates clique closure")
    groups = [[nodes[i] for i in np.flatnonzero(labels == key)] for key in sorted(set(labels))]
    if any(len(set(view for view, _ in group)) != len(group) for group in groups):
        raise ValueError("CLEAR output violates within-view distinctness")
    return groups, pin.astype(int).tolist(), xx.astype(int).tolist()


def predict(observations, bundle):
    points = observations["points"]
    if set(observations) != {"points"}:
        raise ValueError("Expected unlabeled 2D point coordinates")
    sizes = list(map(len, points))
    seen = {}
    trace = []
    for item in bundle["pairs"]:
        i, j = item["ij"]
        pair = (i, j)
        if pair in seen or not 0 <= i < j < len(points):
            raise ValueError("Invalid parent pair")
        pair_input = json.dumps(
            {"points": [points[i], points[j]]},
            ensure_ascii=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
        if sha(pair_input) != item["method_input_sha256"]:
            raise ValueError("Pair coordinates differ")
        if item["state"] == "STRUCTURAL_UNSUPPORTED":
            seen[pair] = []
            trace.append(item)
            continue
        if item["state"] != "VALID" or item["source_sha256"] != FRONTEND_SHA:
            raise ValueError("Invalid frontend identity")
        raw = bytes.fromhex(item["native_json_hex"])
        if sha(raw) != item["native_sha256"]:
            raise ValueError("Native CPD payload changed")
        doc = json.loads(raw)
        p = np.array(doc["native_pair_correspondence_posteriors"], dtype=float)
        if p.shape != (sizes[j], sizes[i]):
            raise ValueError("Posterior direction mismatch")
        native_pairs = [[int(k), s] for s, k in enumerate(p.argmax(axis=1))]
        if (
            native_pairs != doc["pairs"]
            or p.argmax(axis=1).tolist() != doc["native_moving_to_fixed_zero_based"]
        ):
            raise ValueError("Native CPD correspondence does not reproduce its stored posterior")
        matches = partial_pairs(p)
        seen[pair] = [(x, y) for x, y, _ in matches]
        trace.append(
            dict(
                ij=[i, j],
                frontend_run=item["run_id"],
                method_input_sha256=item["method_input_sha256"],
                raw_sha256=item["native_sha256"],
                native_directed_pairs=native_pairs,
                partial_lap_edges=matches,
                native_termination=doc["native_termination"],
                iterations=doc["iterations"],
            )
        )
    if set(seen) != set(itertools.combinations(range(len(points)), 2)):
        raise ValueError("Partial frontend bundle")
    if not any(z.get("frontend_run") for z in trace):
        raise ValueError("No admissible CPD pair")
    groups, pin, xx = synchronize(sizes, seen)
    return dict(
        groups=groups,
        sizes=sizes,
        configuration=CONFIG,
        complete_pair_provenance=trace,
        clear_input=pin,
        clear_output=xx,
        clear_author_sha256=sha((AUTHOR / "CLEAR.py").read_bytes()),
        clear_util_sha256=sha((AUTHOR / "util.py").read_bytes()),
        ground_truth_opened=False,
    )


PINNED_CLEAR = {
    "CLEAR.py": "ead4063418f7ebccfc860befd41e7e669bcb97e931f3e5c844484c3fa935ec64",
    "util.py": "f9f55cd504943dfe31ca5c249befa2596939a1af363984e928ab76a19bc37a78",
}
AUTHOR = None


def main():
    global AUTHOR
    p = argparse.ArgumentParser()
    for name in ("input", "bundle", "output", "clear-dir"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    AUTHOR = a.clear_dir
    b = a.input.read_bytes()
    bundle = json.loads(a.bundle.read_bytes())
    if sha(b) != bundle["input_sha256"]:
        raise ValueError("Wrong parent observation file")
    prediction = predict(json.loads(b), bundle)
    with a.output.open("x", encoding="utf8") as f:
        json.dump(
            dict(
                status="VALID",
                groups=prediction["groups"],
                input_sha256=sha(b),
                seed=2026111831,
                configuration=CONFIG,
            ),
            f,
            allow_nan=False,
        )


if __name__ == "__main__":
    main()

"""GREEDA on unlabeled 2D point coordinates with support for sparse views.

A view with no observations contains no vertices. A one-point view contains one vertex,
and no pair of within-view points that could contribute a quadratic edge.
"""

import argparse
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import runpy
import tempfile
from time import perf_counter

import numpy as np

SOURCE_SHA256 = "60192459739f865cdf94754dbd3f487d4b70290243495b25be4ae86c0db8d54b"
ADAPTER_PATH = Path(__file__).resolve().with_name("greeda_coordinate.py")
ADAPTER_SHA256 = "803a2c2f9afe06990eb2aa5d6d00a9d97e39ea4c0d7dcee8f92664ab7e0d2be2"
CONFIG = "GREEDA"


def load_adapter():
    raw = ADAPTER_PATH.read_bytes()
    if sha256(raw).hexdigest() != ADAPTER_SHA256:
        raise ValueError("GREEDA coordinate adapter fingerprint differs")
    return runpy.run_path(str(ADAPTER_PATH))


def variant(points):
    sizes = list(map(len, points))
    if sum(n > 0 for n in sizes) < 2:
        raise ValueError("Fewer than two observed objects")
    if 2 in sizes:
        return "INTRINSIC_TWO_POINT_EDGE"
    if 0 in sizes:
        return "EMPTY_PLUS_SINGLETON" if 1 in sizes else "EMPTY_VIEW_PROJECTION"
    if 1 in sizes:
        return "SINGLETON_EDGELESS"
    return "UNCHANGED"


def write_singleton_costs(points, path, native):
    graphs = []
    for view in points:
        if len(view) == 1:
            if not np.isfinite(np.asarray(view, dtype=float)).all():
                raise ValueError("Singleton observation is not finite")
            graphs.append((np.empty((0, 2), dtype=int), np.empty(0, dtype=float)))
        elif len(view) == 2:
            coordinates = np.asarray(view, dtype=float).reshape(2, 2)
            length = float(np.linalg.norm(coordinates[0] - coordinates[1]))
            if not np.isfinite(length) or length <= 0:
                raise ValueError("Coincident or nonfinite pair has no intrinsic segment")
            graphs.append((np.array([[0, 1]], dtype=int), np.array([length])))
        else:
            graphs.append(native["edge_list"](view))
    with path.open("w", encoding="ascii", newline="\n") as out:
        for a, b in combinations(range(len(points)), 2):
            ea, la = graphs[a]
            eb, lb = graphs[b]
            delta = np.abs(la[:, None] - lb)
            if delta.size:
                scale = delta.max()
                if not scale:
                    raise ValueError("Paper affinity denominator is zero")
                costs = -np.exp(-delta / (0.1 * scale))
            else:
                costs = delta
            n, m = len(points[a]), len(points[b])
            out.write(f"gm {a} {b}\np {n} {m} {n*m} {2*len(ea)*len(eb)}\n")
            out.writelines(f"a {i*m+j} {i} {j} 0\n" for i in range(n) for j in range(m))
            for (i, j), row in zip(ea.tolist(), costs):
                for (k, l), value in zip(eb.tolist(), row):
                    out.write(f"e {i*m+k} {j*m+l} {value:.17g}\ne {i*m+l} {j*m+k} {value:.17g}\n")


def prepare(points, path, native):
    model = variant(points)
    view_map = [i for i, view in enumerate(points) if len(view)]
    observed = [points[i] for i in view_map]
    if model in ("SINGLETON_EDGELESS", "EMPTY_PLUS_SINGLETON", "INTRINSIC_TWO_POINT_EDGE"):
        write_singleton_costs(observed, path, native)
    else:
        native["write_costs"](observed, path)
    return model, view_map


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--method", choices=["GREEDA"], default="GREEDA")
    args = p.parse_args()
    started = perf_counter()
    raw = args.input.read_bytes()
    payload = json.loads(raw)
    if set(payload) != {"points"}:
        raise ValueError("Expected unlabeled 2D point coordinates only")
    points = payload["points"]
    sizes = list(map(len, points))
    native = load_adapter()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "input.dd"
        model, view_map = prepare(points, path, native)
        construct_s = perf_counter() - started
        groups, diag = native["greeda"](path)
    groups = [[[view_map[v], i] for v, i in group] for group in groups]
    domain = [(v, i) for v, n in enumerate(sizes) for i in range(n)]
    if sorted(tuple(p) for g in groups for p in g) != domain or any(
        len(dict(g)) != len(g) for g in groups
    ):
        raise ValueError("Native result does not partition the original observations")
    diag.update(
        geometry_case=model,
        original_view_order=view_map,
        original_adapter_sha256=SOURCE_SHA256,
        prepared_adapter_sha256=ADAPTER_SHA256,
    )
    output = dict(
        status="VALID",
        groups=groups,
        method=args.method,
        input_sha256=sha256(raw).hexdigest(),
        config=CONFIG,
        sizes=sizes,
        diag=diag,
        construct_s=construct_s,
        elapsed_s=perf_counter() - started,
    )
    args.output.write_text(json.dumps(output, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()

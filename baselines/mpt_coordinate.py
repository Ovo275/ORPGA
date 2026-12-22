import re, subprocess
from itertools import combinations
import numpy as np
from scipy.spatial import Delaunay


def edge_list(x):
    x = np.asarray(x, dtype=float).reshape(-1, 2)
    if len(x) == 2 and np.isfinite(x).all():
        length = float(np.linalg.norm(x[0] - x[1]))
        if not length:
            raise ValueError("Two coincident observations do not specify a unique one-edge graph")
        return np.array([[0, 1]], dtype=int), np.array([length], dtype=float)
    if len(x) == 1 and np.isfinite(x).all():
        return np.empty((0, 2), dtype=int), np.empty(0, dtype=float)
    if len(x) < 3 or not np.isfinite(x).all() or len(np.unique(x, axis=0)) != len(x):
        raise ValueError("Delaunay input requires three distinct finite points without duplicates")
    triangles = Delaunay(x).simplices
    edges = np.unique(
        np.sort(
            np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [0, 2]]]),
            axis=1,
        ),
        axis=0,
    )
    if len(np.unique(edges)) != len(x):
        raise ValueError("Delaunay omitted an observation")
    return edges, np.linalg.norm(x[edges[:, 0]] - x[edges[:, 1]], axis=1)


def write_costs(points, path):
    graphs = [edge_list(p) for p in points]
    with path.open("w", encoding="ascii", newline="\n") as out:
        for a, b in combinations(range(len(points)), 2):
            ea, la = graphs[a]
            eb, lb = graphs[b]
            delta = np.abs(la[:, None] - lb)
            scale = delta.max() if delta.size else None
            if scale == 0:
                raise ValueError("Paper affinity denominator is zero")
            cost = -np.exp(-delta / (0.1 * scale)) if delta.size else delta
            n, m = len(points[a]), len(points[b])
            out.write(f"gm {a} {b}\np {n} {m} {n*m} {2*len(ea)*len(eb)}\n")
            out.writelines(f"a {i*m+j} {i} {j} 0\n" for i in range(n) for j in range(m))
            for (i, j), row in zip(ea.tolist(), cost):
                for (k, l), value in zip(eb.tolist(), row):
                    out.write(f"e {i*m+k} {j*m+l} {value:.17g}\ne {i*m+l} {j*m+k} {value:.17g}\n")


MP_FLAGS = """--standardReparametrization uniform --roundingReparametrization uniform:0.5
--tightenReparametrization uniform:0.5 --tightenInterval 50 --tightenIteration 300
--tightenConstraintsPercentage 0.05 --mcfReparametrization --primalComputationStart 1
--primalComputationInterval 50 -v 2 --lowerBoundComputationInterval 10 --tighten
--multigraphMatchingOutputFormat matching --multigraphMatchingRoundingMethod gaec_KL""".split()


def mpt(dd, sizes, binary, output):
    raw = output.with_suffix(".lpmp.txt")
    with output.with_suffix(".lpmp.log").open("w", encoding="utf8") as log:
        completed = subprocess.run(
            [binary, "-i", str(dd), "-o", str(raw), *MP_FLAGS], stdout=log, stderr=subprocess.STDOUT
        )
    # LPMP Solver::Solve() returns int(!c.error), which is 1 on success.
    if completed.returncode != 1 or not raw.is_file():
        raise RuntimeError(
            f"LPMP did not write a successful primal (native exit {completed.returncode})"
        )
    # Verify all pairwise assignments before describing its native output as a partition.
    blocks = {}
    for line in raw.read_text().splitlines():
        header = re.fullmatch(r"graph matching (\d+) -> (\d+)", line.strip())
        if header:
            pair = tuple(map(int, header.groups()))
            if pair in blocks:
                raise ValueError("Duplicate pairwise solution")
            blocks[pair] = {}
            continue
        node = re.fullmatch(r"(\d+) (?:-> (\d+)|not matched)", line.strip())
        if not node:
            if line.strip():
                raise ValueError(f"Unrecognized native solution line {line!r}")
            continue
        i = int(node[1])
        if i in blocks[pair]:
            raise ValueError("Duplicate assignment")
        blocks[pair][i] = int(node[2]) if node[2] else None
    nodes = [(v, i) for v, n in enumerate(sizes) for i in range(n)]
    neighbors = {n: {n} for n in nodes}
    if set(blocks) != set(combinations(range(len(sizes)), 2)):
        raise ValueError("Native solution omitted a graph pair")
    for (a, b), labels in blocks.items():
        if set(labels) != set(range(sizes[a])):
            raise ValueError("Native solution omitted an assignment row")
        for i, j in labels.items():
            if j is not None:
                neighbors[a, i].add((b, j))
                neighbors[b, j].add((a, i))
    if any(neighbors[k] != neighbors[n] for n in nodes for k in neighbors[n]):
        raise ValueError("Pairwise solution is cycle inconsistent; raw output retained")
    return [sorted(nb) for n, nb in neighbors.items() if n == min(nb)], {"rounding": "gaec_KL"}

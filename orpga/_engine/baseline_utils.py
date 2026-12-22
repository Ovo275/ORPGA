"""Point-only baseline utilities; no case IDs, label/P paths or data caches."""

from itertools import combinations
import time
import numpy as np
from scipy.spatial import Delaunay
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
from importlib.metadata import version

STRONG = "topomatch"
GREEDA = "pylibmgm==1.1.3"
_CHECKPOINT = None


class BaselineUnsupported(RuntimeError):
    status = "UNSUPPORTED_INPUT"


def set_checkpoint(callback):
    global _CHECKPOINT
    old = _CHECKPOINT
    _CHECKPOINT = callback
    return old


def points_only(points):
    out = []
    for p in points:
        p = np.asarray(p, dtype=np.float64)
        if p.ndim != 2 or p.shape[1] != 2 or not np.isfinite(p).all():
            raise ValueError("coordinate-only requires finite Nv by2 point arrays")
        out.append(np.ascontiguousarray(p))
    if not out:
        raise ValueError("At least one view required")
    return out


def canonical(groups):
    return tuple(sorted(tuple(sorted((int(v), int(i)) for v, i in g)) for g in groups if len(g)))


def complete(groups, sizes):
    groups = canonical(groups)
    nodes = [x for g in groups for x in g]
    if len(nodes) != len(set(nodes)):
        raise ValueError("Observation assigned twice")
    if any(len({v for v, i in g}) != len(g) for g in groups):
        raise ValueError("Group repeats a view")
    domain = {(v, i) for v, n in enumerate(sizes) for i in range(n)}
    if not set(nodes) <= domain:
        raise ValueError("Node index outside supplied points")
    return canonical(groups + tuple((x,) for x in sorted(domain - set(nodes))))


def singletons(points):
    return complete((), tuple(map(len, points)))


def expired(deadline):
    return time.monotonic() >= deadline


def emit(groups, diag, checkpoint=None):
    callback = checkpoint if checkpoint is not None else _CHECKPOINT
    if callback is not None:
        callback(groups, diag)


def pair_projection(groups):
    result = {}
    for g in groups:
        for (v, i), (w, j) in combinations(g, 2):
            result.setdefault((v, w), []).append((i, j))
    return {key: sorted(value) for key, value in result.items()}


def lift(pairs, scores, sizes):
    """Declared confidence-sorted, view-disjoint pair-to-partition adapter."""
    offsets = np.r_[0, np.cumsum(sizes)]
    N = int(offsets[-1])
    parent = list(range(N))
    views = [{v} for v, n in enumerate(sizes) for _ in range(n)]

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    edges = []
    for (v, w), matches in pairs.items():
        S = scores[v, w]
        for i, j in matches:
            edges.append((-float(S[i, j]), v, w, int(i), int(j)))
    skipped = 0
    for neg, v, w, i, j in sorted(edges):
        a, b = find(int(offsets[v] + i)), find(int(offsets[w] + j))
        if a == b:
            continue
        if views[a] & views[b]:
            skipped += 1
            continue
        if a > b:
            a, b = b, a
        parent[b] = a
        views[a] |= views[b]
    groups = {}
    for v, n in enumerate(sizes):
        for i in range(n):
            groups.setdefault(find(int(offsets[v] + i)), []).append((v, i))
    return complete(list(groups.values()), sizes), skipped


def partial_lap(scores, threshold=0.5):
    n, m = scores.shape
    if not n or not m:
        return []
    utility = scores - threshold
    rr, cc = linear_sum_assignment(np.c_[-utility, np.zeros((n, n))])
    return [(int(i), int(j)) for i, j in zip(rr, cc) if j < m and utility[i, j] > 0]


def graph(points):
    n = len(points)
    D = cdist(points, points)
    E = np.zeros((n, n), bool)
    rank = int(np.linalg.matrix_rank(points - points.mean(0))) if n else 0
    if n >= 3 and rank >= 2:
        for tri in Delaunay(points).simplices:
            for i, j in combinations(tri, 2):
                E[i, j] = E[j, i] = True
        mode = "Delaunay"
    elif n >= 2:
        axis = int(np.argmax(np.var(points, axis=0)))
        order = np.argsort(points[:, axis], kind="stable")
        for i, j in zip(order[:-1], order[1:]):
            E[i, j] = E[j, i] = True
        mode = "low_rank_sorted_path"
    else:
        mode = "no_edges"
    return E, D, dict(nodes=n, rank=rank, edges=int(E.sum() // 2), mode=mode)


def profiles(points):
    result = []
    scales = []
    for p in points:
        D = cdist(p, p)
        positive = D[D > 0]
        scale = float(np.median(positive)) if len(positive) else 1.0
        D /= max(scale, 1e-12)
        Q = (
            np.stack(
                [np.quantile(np.delete(D[i], i), np.linspace(0.0, 1.0, 9)) for i in range(len(p))]
            )
            if len(p) > 1
            else np.zeros((len(p), 9))
        )
        result.append(Q)
        scales.append(scale)
    return result, scales


def profile_scores(points, deadline, seed=0):
    Q, scales = profiles(points)
    scores = {}
    definition = "exp(-mean squared discrepancy of9 internal-distance quantiles/(2*.25^2)); each view distances/its positive-distance median; no pair-max rescaling"
    for v, w in combinations(range(len(points)), 2):
        if expired(deadline):
            break
        if min(len(points[v]), len(points[w])) < 2:
            S = np.zeros((len(points[v]), len(points[w])))
        else:
            S = np.exp(-cdist(Q[v], Q[w], "sqeuclidean") / (9 * 2 * 0.25**2))
        scores[v, w] = S
    return scores, dict(
        score_definition=definition,
        score_range=[0.0, 1.0],
        view_distance_scales=scales,
        undefined_single_node_scores="zero evidence",
        pairs_completed=len(scores),
        pairs_requested=len(points) * (len(points) - 1) // 2,
    )


def candidates(scores, topk=8):
    n, m = scores.shape
    mask = np.zeros((n, m), bool)
    if not n or not m:
        return mask
    for i in range(n):
        mask[i, np.argsort(-scores[i], kind="stable")[: min(topk, m)]] = True
    for j in range(m):
        mask[np.argsort(-scores[:, j], kind="stable")[: min(topk, n)], j] = True
    return mask


def load_nm():
    from . import nmgm_core

    return nmgm_core


def load_greeda():
    if version("pylibmgm") != "1.1.3":
        raise RuntimeError("ORPGA requires pylibmgm 1.1.3")
    import pylibmgm

    return pylibmgm

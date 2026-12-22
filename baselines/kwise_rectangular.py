"""Rectangular experiment for the unambiguous Eq. (9)/(11)/(16) k=3 domain."""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

from itertools import combinations
import time

import numpy as np
import pygmtools
from scipy.optimize import linear_sum_assignment

from kwise_coordinate import ResourceBlocked, Settings, StructuralNA

METHOD = "KWISE_RECTANGULAR"


def geometry(points, settings):
    sizes = [len(view) for view in points]
    if len(sizes) < 3 or min(sizes) < 2:
        raise StructuralNA("The k=3 edge-only objective requires at least three nonempty views and two reference nodes")
    if sum(n > min(sizes) for n in sizes) > 2:
        raise StructuralNA("A triple omits all minimum views; its saturated axis is not certified by this reference domain")
    data = [np.asarray(view, dtype=np.float64) for view in points]
    if any(view.shape != (n, 2) or not np.isfinite(view).all() for view, n in zip(data, sizes)):
        raise StructuralNA("Expected finite unlabeled 2D point coordinates per view")
    lengths = [np.linalg.norm(view[:, None, :] - view[None, :, :], axis=-1) for view in data]
    edge_extrema = []
    for view, n in zip(lengths, sizes):
        edge = view[np.triu_indices(n, k=1)]
        edge_extrema.append((float(edge.min()), float(edge.max())))
    sigmas = np.zeros((len(sizes), len(sizes)), dtype=np.float64)
    for a, b in combinations(range(len(sizes)), 2):
        lo_a, hi_a = edge_extrema[a]
        lo_b, hi_b = edge_extrema[b]
        value = settings.edge_sigma_multiplier * max(hi_a - lo_b, hi_b - lo_a)
        if value <= 0.0:
            raise StructuralNA(f"Paper normalization denominator zero for view pair {a},{b}")
        sigmas[a, b] = sigmas[b, a] = value
    return lengths, sigmas


def bytes_for_block(n_source, n_reference):
    item = np.dtype(np.float64).itemsize
    return item * (2 * (n_source * n_reference)**2 + 4 * min(n_reference, 8) * n_reference * n_source**2)


def tiles(source, fixed, sigma, joint_sigma=None):
    """Yield affinity in assignment order [slot_a, node_i, slot_b, node_j]."""
    ns, nr = len(source), len(fixed[0])
    node_valid = ~np.eye(ns, dtype=bool)
    slots = np.arange(nr)
    for a in range(0, nr, 8):
        region = slice(a, min(a+8, nr))
        u = fixed[0][region, None, :, None]
        diff = np.abs(source[None, :, None, :] - u)
        diff /= sigma[0]
        if len(fixed) == 2:
            v = fixed[1][region, None, :, None]
            np.maximum(diff, np.abs(source[None, :, None, :] - v) / sigma[1], out=diff)
            np.maximum(diff, np.abs(u - v) / joint_sigma, out=diff)
        np.negative(diff, out=diff)
        np.exp(diff, out=diff)
        diff *= (slots[region, None] != slots[None, :])[:, None, :, None]
        diff *= node_valid[None, :, None, :]
        yield region, diff


def rrwm_assignment(affinity, n_source, n_reference, settings, start=None):
    value = pygmtools.rrwm(
        affinity[None, ...], n1max=n_source, n2max=n_reference,
        x0=None if start is None else start[None, ...],
        max_iter=settings.rrwm_iterations, sk_iter=settings.sinkhorn_iterations,
        alpha=1.0-settings.rrwm_alpha, beta=settings.rrwm_beta, backend="numpy",
    )[0]
    if value.shape != (n_source, n_reference) or not np.isfinite(value).all():
        raise FloatingPointError("RRWM output invalid for rectangular assignment")
    return linear_sum_assignment(value, maximize=True)


def initialize(lengths, sigmas, settings):
    sizes = list(map(len, lengths))
    starts = np.r_[0, np.cumsum(sizes)]
    views = [slice(starts[i], starts[i+1]) for i in range(len(sizes))]
    W = np.eye(int(starts[-1]), dtype=np.float64)
    for i,j in combinations(range(len(sizes)), 2):
        n, r = sizes[i], sizes[j]
        K = np.empty((r,n,r,n), dtype=np.float64)
        for tile, data in tiles(lengths[i], [lengths[j]], [sigmas[i,j]]):
            K[tile] = data
        rows, cols = rrwm_assignment(K.reshape(n*r,n*r), n, r, settings)
        X = np.zeros((n,r), dtype=np.float64)
        X[rows,cols] = 1
        W[views[i], views[j]] = X
        W[views[j], views[i]] = X.T
        del K
    # Saturating a shared reference across every graph requires a minimum-size reference.
    discrepancies = {i:float(np.sum((W-W[region].T @ W[region])**2))
                     for i,region in enumerate(views) if sizes[i] == min(sizes)}
    reference = min(discrepancies, key=discrepancies.__getitem__)
    mappings = []
    for region in views:
        X = W[region, views[reference]]
        if not np.all(X.sum(axis=0) == 1) or not np.all(X.sum(axis=1) <= 1):
            raise RuntimeError("Initialization did not saturate the reference one-to-one")
        mappings.append(np.argmax(X, axis=0))
    return reference, mappings, discrepancies


def objective(lengths, maps, sigma):
    aligned = [data[np.ix_(nodes,nodes)] for data,nodes in zip(lengths,maps)]
    off = ~np.eye(len(maps[0]), dtype=bool)
    score = 0.0
    for a,b,c in combinations(range(len(lengths)),3):
        diff = np.maximum(np.maximum(np.abs(aligned[a]-aligned[b])/sigma[a,b],
                                     np.abs(aligned[a]-aligned[c])/sigma[a,c]),
                          np.abs(aligned[b]-aligned[c])/sigma[b,c])
        score += float(np.exp(-diff[off]).sum())
    return 6.0 * score


def induced(lengths, maps, update, sigma):
    ns, r = len(lengths[update]), len(maps[0])
    block = np.zeros((r,ns,r,ns), dtype=np.float64)
    others = [i for i in range(len(lengths)) if i != update]
    aligned = {u:lengths[u][np.ix_(maps[u],maps[u])] for u in others}
    for u,v in combinations(others, 2):
        for region,data in tiles(lengths[update], [aligned[u], aligned[v]],
                                 [sigma[update,u], sigma[update,v]], sigma[u,v]):
            block[region] += data
    return block.reshape(ns*r, ns*r)


def solve(points, settings=Settings()):
    if pygmtools.__version__ != "0.6.0":
        raise ValueError("This adaptation uses the existing pygmtools NumPy RRWM 0.6.0")
    started = time.perf_counter()
    lengths, sigma = geometry(points, settings)
    sizes = list(map(len, lengths))
    r = min(sizes)
    peak = max(bytes_for_block(n,m) for n,m in combinations(sizes,2))
    peak = max(peak, max(bytes_for_block(n,r) for n in sizes))
    if peak > settings.dense_workspace_bytes:
        raise ResourceBlocked("Exact rectangular affinity exceeds the existing workspace budget")
    reference,maps,discrepancies = initialize(lengths,sigma,settings)
    initial = objective(lengths,maps,sigma)
    gains = []
    iterations = 0
    slots = np.arange(r)
    while True:
        previous = len(gains)
        iterations += 1
        for q,n in enumerate(sizes):
            if q == reference:
                continue
            B = induced(lengths,maps,q,sigma)
            warm = np.zeros((n,r))
            warm[maps[q],slots] = 1.0/r
            rows,cols = rrwm_assignment(B,n,r,settings,warm)
            if len(rows) != r:
                raise RuntimeError("Rectangular projection did not saturate the reference")
            proposed = rows[np.argsort(cols)]
            before = slots*n + maps[q]
            after = slots*n + proposed
            old = float(B[np.ix_(before,before)].sum())
            new = float(B[np.ix_(after,after)].sum())
            del B
            if new-old > settings.comparison_relative_tie * max(abs(old),1.0):
                maps[q] = proposed
                gains.append(float(6*(new-old)))
        if previous == len(gains):
            break
    final = objective(lengths,maps,sigma)
    if not np.isclose(final,initial+sum(gains),rtol=1e-11,atol=1e-9):
        raise RuntimeError("Rectangular block increments disagree with the triple objective")
    groups = [[[i,int(mapping[slot])] for i,mapping in enumerate(maps)] for slot in range(r)]
    groups.extend([[i,j]] for i,n in enumerate(sizes) for j in sorted(set(range(n))-set(maps[i])))
    return dict(status="VALID",method=METHOD,sizes=sizes,groups=groups,
                reference_view=reference,reference_candidates=discrepancies,
                initial_objective=initial,native_objective=final,accepted_objective_gains=gains,
                outer_passes=iterations,elapsed_seconds=time.perf_counter()-started,
                estimated_dense_scratch_bytes=peak)

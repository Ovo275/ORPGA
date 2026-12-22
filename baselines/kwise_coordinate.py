"""Independent k=3 coordinate reproduction of DOI 10.1049/ipr2.13285.

§3.4 and §4.1–4.3, with complete graphs, length features and zero unaries.
The block matrix contracts the original three-view affinity along the fixed
permutations, avoiding a dense six-index affinity. No ground truth is read.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import time

import numpy as np
from scipy.optimize import linear_sum_assignment
import pygmtools

METHOD = 'KWISE_EQUAL'
MIN_VIEWS = 3
BYTES_PER_FLOAT = np.dtype(np.float64).itemsize


class StructuralNA(ValueError):
    """The validated equal-cardinality permutation protocol does not apply."""


class ResourceBlocked(RuntimeError):
    """The requested dense exact block would exceed the isolation budget."""


@dataclass(frozen=True)
class Settings:
    k: int = 3
    edge_sigma_multiplier: float = 0.1
    rrwm_alpha: float = 0.2
    rrwm_beta: float = 30.0
    rrwm_iterations: int = 100
    sinkhorn_iterations: int = 20
    comparison_relative_tie: float = 1e-13
    dense_workspace_bytes: int = 512 * 1024 * 1024


def points_to_lengths(points):
    if not isinstance(points, list) or len(points) < MIN_VIEWS:
        raise StructuralNA('k=3 requires at least three views')
    sizes = [len(view) for view in points]
    if not sizes[0] or min(sizes) != max(sizes):
        raise StructuralNA('equal positive point counts required by this validated permutation branch')
    n = sizes[0]
    if n < 2:
        raise StructuralNA('edge-only affinity requires at least two points per view')
    data = np.asarray(points, dtype=np.float64)
    if data.shape != (len(points), n, 2) or not np.isfinite(data).all():
        raise StructuralNA('expected finite unlabeled 2D point coordinates')
    lengths = np.linalg.norm(data[:, :, None, :] - data[:, None, :, :], axis=-1)
    return lengths


def pair_scales(lengths, factor):
    n = lengths.shape[1]
    edge = lengths[:, np.triu_indices(n, k=1)[0], np.triu_indices(n, k=1)[1]]
    minima, maxima = edge.min(axis=1), edge.max(axis=1)
    maximum_delta = np.maximum(maxima[:, None] - minima[None, :], maxima[None, :] - minima[:, None])
    scale = maximum_delta * factor
    pairs = np.triu_indices(len(lengths), k=1)
    if (scale[pairs] <= 0).any():
        raise StructuralNA('paper normalization denominator zero for a view pair')
    return scale


def dense_budget(n, settings):
    # Stock RRWM creates a second N^2-by-N^2 array while normalizing.
    result_bytes = n ** 4 * BYTES_PER_FLOAT
    tiles = 4 * min(n, 8) * n ** 3 * BYTES_PER_FLOAT
    estimate = 2 * result_bytes + tiles
    if estimate > settings.dense_workspace_bytes:
        raise ResourceBlocked(f'exact dense block scratch bound {estimate} bytes exceeds isolated budget {settings.dense_workspace_bytes}')
    return estimate


def kernel_tiles(source, fixed, scale_source_fixed, scale_fixed_fixed, chunk=8):
    """Yield four-axis views [ref_a, node_i, ref_b, node_j] of each output tile.

    Fixed graphs are already expressed in reference coordinates. The edge term
    of an ordered assignment pair exists iff all graphs supply distinct nodes.
    All valid ordered edges remain, for two-view and three-view affinity alike.
    """
    n = len(source)
    idx = np.arange(n)
    source_disallowed = idx[:, None] == idx[None, :]
    broadcast_source = source[None, :, None, :]
    for a0 in range(0, n, chunk):
        r = slice(a0, min(n, a0 + chunk))
        local_ids = idx[r]
        allowed_ref = local_ids[:, None] != idx[None, :]
        u = fixed[0][r, None, :, None]
        differences = np.abs(broadcast_source - u)
        differences /= scale_source_fixed[0]
        if len(fixed) == 2:
            v = fixed[1][r, None, :, None]
            other = np.abs(broadcast_source - v)
            other /= scale_source_fixed[1]
            np.maximum(differences, other, out=differences)
            np.maximum(differences, np.abs(u - v) / scale_fixed_fixed, out=differences)
        np.negative(differences, out=differences)
        np.exp(differences, out=differences)
        differences *= allowed_ref[:, None, :, None]
        differences *= (~source_disallowed)[None, :, None, :]
        yield r, differences


def rrwm_permutation(affinity, n, settings, start=None):
    scores = pygmtools.rrwm(
        affinity[None, ...], n1max=n, n2max=n, x0=None if start is None else start[None, ...],
        max_iter=settings.rrwm_iterations, sk_iter=settings.sinkhorn_iterations,
        alpha=1.0 - settings.rrwm_alpha, beta=settings.rrwm_beta, backend='numpy',
    )
    scores = scores[0]
    if not np.isfinite(scores).all():
        raise FloatingPointError('RRWM produced a non-finite candidate')
    _, assigned = linear_sum_assignment(scores, maximize=True)
    return assigned


def pair_affinity(left, right, scale):
    n = len(left)
    matrix = np.empty((n, n, n, n), dtype=np.float64)
    for region, tile in kernel_tiles(left, [right], [scale], None):
        matrix[region] = tile
    return matrix.reshape(n * n, n * n)


def induced_block(lengths, inverses, update, pair_sigma):
    """Form B such that partial objective = 6*x.T @ B @ x and gradient = 12*B*x."""
    n = lengths.shape[1]
    matrix = np.zeros((n, n, n, n), dtype=np.float64)
    others = [view for view in range(len(lengths)) if view != update]
    relabeled = {v: lengths[v][np.ix_(inverses[v], inverses[v])] for v in others}
    for left, right in combinations(others, 2):
        for region, tile in kernel_tiles(
            lengths[update], [relabeled[left], relabeled[right]],
            [pair_sigma[update, left], pair_sigma[update, right]], pair_sigma[left, right],
        ):
            matrix[region] += tile
    return matrix.reshape(n * n, n * n)


def initialization(lengths, pair_sigma, settings):
    views, n, _ = lengths.shape
    W = np.eye(views * n, dtype=np.float64)
    for i, j in combinations(range(views), 2):
        indices = rrwm_permutation(pair_affinity(lengths[i], lengths[j], pair_sigma[i, j]), n, settings)
        x = np.eye(n, dtype=np.float64)[indices]
        W[i*n:(i+1)*n, j*n:(j+1)*n] = x
        W[j*n:(j+1)*n, i*n:(i+1)*n] = x.T
    errors = []
    for r in range(views):
        U = W[r*n:(r+1)*n]
        errors.append(float(np.sum((W - U.T @ U) ** 2)))
    ref = min(range(views), key=errors.__getitem__)
    mappings = np.asarray([np.argmax(W[i*n:(i+1)*n, ref*n:(ref+1)*n], axis=1) for i in range(views)])
    return ref, mappings, errors


def objective(lengths, inverses, pair_sigma):
    n = lengths.shape[1]
    off_diagonal = ~np.eye(n, dtype=np.bool_)
    aligned = np.asarray([d[np.ix_(idx, idx)] for d, idx in zip(lengths, inverses)])
    result = 0.0
    for a, b, c in combinations(range(len(lengths)), 3):
        scaled = np.maximum(
            np.maximum(np.abs(aligned[a] - aligned[b]) / pair_sigma[a, b],
                       np.abs(aligned[a] - aligned[c]) / pair_sigma[a, c]),
            np.abs(aligned[b] - aligned[c]) / pair_sigma[b, c],
        )
        result += float(np.exp(-scaled[off_diagonal]).sum())
    return 6.0 * result


def selected_block_value(matrix, mapping):
    n = len(mapping)
    key = mapping * n + np.arange(n)
    return float(matrix[np.ix_(key, key)].sum())


def solve(points, settings=Settings()):
    started = time.perf_counter()
    lengths = points_to_lengths(points)
    n = lengths.shape[1]
    bound = dense_budget(n, settings)
    sigmas = pair_scales(lengths, settings.edge_sigma_multiplier)
    reference, maps, discrepancies = initialization(lengths, sigmas, settings)
    inverses = np.argsort(maps, axis=1)
    initial = objective(lengths, inverses, sigmas)
    gains = []
    outer_passes = 0
    while True:
        changed = False
        outer_passes += 1
        for q in range(len(points)):
            if q == reference:
                continue
            B = induced_block(lengths, inverses, q, sigmas)
            initial_soft = np.eye(n)[maps[q]] / n
            candidate = rrwm_permutation(B, n, settings, start=initial_soft)
            old = selected_block_value(B, maps[q])
            new = selected_block_value(B, candidate)
            del B
            if new - old > settings.comparison_relative_tie * max(abs(old), 1.0):
                maps[q] = candidate
                inverses[q] = np.argsort(candidate)
                gains.append({'pass': outer_passes, 'view': q, 'objective_gain': 6.0 * (new - old)})
                changed = True
        if not changed:
            break
    final = objective(lengths, inverses, sigmas)
    if not np.isclose(final, initial + sum(a['objective_gain'] for a in gains), rtol=1e-11, atol=1e-9):
        raise RuntimeError('accepted block increments do not reconcile with the original objective')
    groups = [[[view, int(inverses[view, slot])] for view in range(len(points))] for slot in range(n)]
    return dict(
        status='VALID', method=METHOD, sizes=[n] * len(points), groups=groups,
        reference_view=reference, reference_cycle_discrepancy=discrepancies,
        initial_objective=initial, native_objective=final, accepted_updates=gains,
        outer_passes=outer_passes, elapsed_seconds=time.perf_counter() - started,
        estimated_dense_scratch_bytes=bound,
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--input', required=True, type=Path)
    cli.add_argument('--output', required=True, type=Path)
    cli.add_argument('--workspace-mib', type=int, default=512)
    args = cli.parse_args()
    raw = args.input.read_bytes()
    source = json.loads(raw)
    if set(source) != {'points'}:
        cli.error('expected an input with unlabeled 2D point coordinates')
    settings = Settings(dense_workspace_bytes=args.workspace_mib * 1024**2)
    try:
        result = solve(source['points'], settings)
    except (StructuralNA, ResourceBlocked, FloatingPointError) as exc:
        status = {StructuralNA:'STRUCTURAL_NA', ResourceBlocked:'RESOURCE_STOPPED', FloatingPointError:'FAILED'}[type(exc)]
        result = dict(status=status, method=METHOD, reason=str(exc))
    result.update(input_sha256=sha256(raw).hexdigest(), settings=asdict(settings),
                  code_sha256=sha256(Path(__file__).read_bytes()).hexdigest(), pygmtools_version=pygmtools.__version__)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, allow_nan=False, indent=2) + '\n', encoding='utf-8')
    print(result['status'], args.output)


if __name__ == '__main__':
    main()

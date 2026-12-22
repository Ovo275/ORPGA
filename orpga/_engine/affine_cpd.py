"""Affine CPD initializer and partial readout. The stopping statistic is corrected in the adapter below."""

import time
from importlib.metadata import version as installed_version
import itertools
import numpy as np
from scipy.optimize import linear_sum_assignment

VERSION = "affine_cpd_v1"


def _singletons(points):
    return [[(v, i)] for v, p in enumerate(points) for i in range(len(p))]


def _validate(groups, points):
    nodes = [tuple(n) for g in groups for n in g]
    expected = {(v, i) for v, p in enumerate(points) for i in range(len(p))}
    assert len(nodes) == len(expected) and set(nodes) == expected
    assert all(len({n[0] for n in g}) == len(g) for g in groups)


def _normalise(points):
    centers = [p.mean(axis=0) if len(p) else np.zeros(2) for p in points]
    radii = [
        np.sqrt(np.mean(np.sum((p - c) ** 2, axis=1))) for p, c in zip(points, centers) if len(p)
    ]
    scale = max(float(np.median(radii)) if radii else 1.0, 1e-8)
    return [(p - c) / scale for p, c in zip(points, centers)], centers, scale


def _partial_assignment(p, threshold):
    """Rows=observations, columns=other observations/components; own dummy."""
    n, m = p.shape
    if not n or not m:
        return []
    reward = np.concatenate((p - float(threshold), np.zeros((n, n))), axis=1)
    rr, cc = linear_sum_assignment(-reward)
    return [
        (int(i), int(j), float(p[i, j])) for i, j in zip(rr, cc) if j < m and p[i, j] > threshold
    ]


def _legal_edge_merge(points, edges):
    groups = {n[0]: set(n) for n in _singletons(points)}
    owner = {n: n for n in groups}
    viewsets = {n: {n[0]} for n in groups}
    for score, a, b in sorted(edges, key=lambda e: (-e[0], e[1], e[2])):
        aa, bb = owner[a], owner[b]
        if aa == bb or viewsets[aa] & viewsets[bb]:
            continue
        for n in groups[bb]:
            owner[n] = aa
        groups[aa].update(groups.pop(bb))
        viewsets[aa].update(viewsets.pop(bb))
    return sorted([sorted(g) for g in groups.values()], key=lambda g: g[0])


def cpd_pair_native(x, y, config, deadline):
    """Native affine body, deadline polls between original EM iterations."""
    from pycpd import AffineRegistration

    class AffineRegistrationQCorrected(AffineRegistration):
        # Upstream uses trace(B @ YPY @ B) in q. For TY=Y @ B+t the
        # weighted squared residual is trace(B.T @ YPY @ B). Only q/diff
        # are corrected; upstream transform and variance updates unchanged.
        def update_variance(self):
            previous_q = self.q
            previous_sigma2 = self.sigma2
            super().update_variance()
            xpx = float(self.Pt1 @ np.sum(self.X_hat * self.X_hat, axis=1))
            self.q = (
                xpx - 2 * np.trace(self.A @ self.B) + np.trace(self.B.T @ self.YPY @ self.B)
            ) / (2 * previous_sigma2) + self.D * self.Np / 2 * np.log(previous_sigma2)
            self.diff = abs(self.q - previous_q)

    reg = AffineRegistrationQCorrected(
        X=np.ascontiguousarray(x),
        Y=np.ascontiguousarray(y),
        w=float(config.get("outlier_weight", 0.1)),
        max_iterations=int(config.get("max_iterations", 100)),
        tolerance=float(config.get("tolerance", 1e-5)),
    )
    reg.transform_point_cloud()
    reason = "MAX_ITERATIONS"
    try:
        while reg.iteration < reg.max_iterations:
            if time.monotonic() >= deadline:
                reason = "TIME_LIMIT"
                break
            reg.iterate()
            if not (
                np.isfinite(reg.B).all()
                and np.isfinite(reg.TY).all()
                and np.isfinite(reg.sigma2)
                and reg.sigma2 > 0
            ):
                return None, dict(reason="NONFINITE_NATIVE_STATE", iterations=reg.iteration)
            if reg.diff <= reg.tolerance:
                reason = "NATIVE_TOLERANCE"
                break
        # E-step is evaluated at the returned transform rather than stale pre-M P.
        reg.expectation()
        if not np.isfinite(reg.P).all():
            return None, dict(reason="NONFINITE_NATIVE_POSTERIOR", iterations=reg.iteration)
        return reg, dict(
            reason=reason,
            iterations=reg.iteration,
            sigma2=float(reg.sigma2),
            affine=reg.B.tolist(),
            translation=reg.t.tolist(),
        )
    except np.linalg.LinAlgError as exc:
        return None, dict(reason="SINGULAR_NATIVE_AFFINE", iterations=reg.iteration, error=str(exc))


def _cpd(points, cfg, deadline, checkpoint):
    data, centers, scale = _normalise(points)
    pairs = list(itertools.combinations(range(len(points)), 2))
    edges, stats = [], []
    groups = _singletons(points)
    for ix, (v, w) in enumerate(pairs):
        if time.monotonic() >= deadline:
            break
        if min(len(data[v]), len(data[w])) < 3:
            stats.append(dict(views=[v, w], reason="INSUFFICIENT_AFFINE_POINTS"))
            continue
        # Share remaining budget equally across yet-unprocessed view pairs.
        pair_deadline = time.monotonic() + max(0.0, deadline - time.monotonic()) / (len(pairs) - ix)
        reg, info = cpd_pair_native(data[v], data[w], cfg, pair_deadline)
        info["views"] = [v, w]
        stats.append(info)
        if reg is not None:
            for i, j, prob in _partial_assignment(reg.P.T, cfg.get("posterior_threshold", 0.5)):
                edges.append((prob, (v, i), (w, j)))
            groups = _legal_edge_merge(points, edges)
            if checkpoint:
                checkpoint(
                    groups,
                    dict(
                        stage="CPD_PAIR_COMPLETED",
                        pair_count=len(stats),
                        native_iterations=sum(s.get("iterations", 0) for s in stats),
                    ),
                )
    return groups, dict(
        pair_records=stats,
        native_pairs_returned=sum("affine" in s for s in stats),
        pair_count_requested=len(pairs),
        decoder_edges=len(edges),
        input_centering=[c.tolist() for c in centers],
        input_common_scale=scale,
        native_identity="third_party_pycpd_affine_with_disclosed_q_stop_fix",
        implementation="pycpd",
        installed_pycpd_version=installed_version("pycpd"),
        native_output="pairwise affine transforms and soft posteriors",
        adaptation="all pairs; partial LAP posterior>0.5; descending legal DSU merges",
    )


def predict(points, config, deadline, seed, initial=None, checkpoint=None):
    start = time.monotonic()
    cfg = dict(config)
    points = [np.asarray(p, dtype=float).reshape(-1, 2) for p in points]
    if not all(np.isfinite(p).all() for p in points):
        raise ValueError("Nonfinite input point")
    groups = _singletons(points)
    if checkpoint:
        checkpoint(groups, dict(stage="REGISTRATION_SINGLETONS"))
    kind = cfg.get("kind", "cpd_affine")
    if kind == "cpd_affine":
        groups, diag = _cpd(points, cfg, deadline, checkpoint)
    else:
        raise ValueError("Unknown registration kind: " + str(kind))
    _validate(groups, points)
    diag.update(
        version=VERSION,
        kind=kind,
        effective_config=cfg,
        seconds=time.monotonic() - start,
        input_fields=["points"],
        received_reference_data=False,
        initial_used=False,
        status="TIME_LIMIT_INCUMBENT" if time.monotonic() >= deadline else "COMPUTED",
        constraint_violations=0,
        original_observations_preserved=sum(map(len, points)),
    )
    return groups, diag

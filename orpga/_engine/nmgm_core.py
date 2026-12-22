"""Independent NMGM main-body flow (Eq11/12,17,20), not an author-code reproduction.

Normalized-similarity updates and merging. Initialization,
stopping and unmatched-row/column alignment details are explicit configuration.
No camera, appearance descriptor, ground-truth ID or universe size is an input.
"""

from itertools import combinations
from dataclasses import dataclass
import time
import numpy as np
from scipy.spatial import Delaunay
from scipy.sparse import coo_matrix


def canonical(groups):
    return tuple(sorted(tuple(sorted(tuple(map(int, n)) for n in g)) for g in groups if g))


def relation_pairs(groups):
    return {(a[0], b[0], a[1], b[1]) for g in canonical(groups) for a, b in combinations(g, 2)}


def ownership(groups, sizes):
    ns = [n for g in groups for n in g]
    assert len(ns) == sum(sizes) and len(set(ns)) == len(ns)
    assert set(ns) == {(v, i) for v, n in enumerate(sizes) for i in range(n)}
    assert all(len({v for v, i in g}) == len(g) for g in groups)


def point_graph(points):
    p = np.asarray(points, float)
    n = len(p)
    if n < 3 or p.shape != (n, 2) or not np.isfinite(p).all():
        raise ValueError("Finite Nx2, N>=3 required for this Delaunay protocol")
    E = np.zeros((n, n), bool)
    for tri in Delaunay(p).simplices:
        for i, j in combinations(tri, 2):
            E[i, j] = E[j, i] = True
    lengths = np.linalg.norm(p[:, None] - p[None, :], axis=2)
    return E, lengths


def shape_context(points):
    """Prior coordinate-only frontend, retained as a separate input adapter."""
    p = np.asarray(points)
    delta = p[None] - p[:, None]
    r = np.linalg.norm(delta, axis=2)
    scale = np.median(r[r > 0])
    radius = r / max(scale, 1e-12)
    theta = np.mod(np.arctan2(delta[:, :, 1], delta[:, :, 0]), 2 * np.pi)
    bins = np.array([0, 0.125, 0.25, 0.5, 1.0, 2.0, np.inf])
    X = np.zeros((len(p), 72))
    for i in range(len(p)):
        for j in range(len(p)):
            if i == j:
                continue
            a = int(np.clip(np.searchsorted(bins, radius[i, j], side="right") - 1, 0, 5))
            b = min(int(theta[i, j] / (2 * np.pi) * 12), 11)
            X[i, 12 * a + b] += 1
    return X / np.maximum(X.sum(1, keepdims=True), 1)


def build_evidence(points, frontend="paper_delaunay_zero_unary", kernel_scale=0.1):
    """Raw edge lengths, zero unary and exponential compatibility."""
    graphs = [point_graph(p) for p in points]
    sizes = tuple(map(len, points))
    K = {}
    records = []
    desc = [shape_context(p) for p in points] if frontend == "shape_context" else None
    if frontend not in ["paper_delaunay_zero_unary", "shape_context"]:
        raise ValueError(frontend)
    for v, w in combinations(range(len(points)), 2):
        E, D = graphs[v]
        F, H = graphs[w]
        n, m = sizes[v], sizes[w]
        i, j = np.nonzero(E)
        k, l = np.nonzero(F)
        if frontend == "paper_delaunay_zero_unary":
            discrepancy = np.abs(D[i, j][:, None] - H[k, l][None, :])
            maximum = float(discrepancy.max(initial=0))
            # Equilateral fixture exposed order-one affinity changes from 1e-16
            # length roundoff; explicitly treat numerically zero kernel scale.
            zero_tolerance = 1e-12 * max(
                1.0, float(D[i, j].max(initial=0)), float(H[k, l].max(initial=0))
            )
            values = (
                np.ones_like(discrepancy)
                if maximum <= zero_tolerance
                else np.exp(-discrepancy / (kernel_scale * maximum))
            )
            unary = np.zeros((n, m))
        else:
            dv = D / max(float(np.median(D[D > 0])), 1e-12)
            hw = H / max(float(np.median(H[H > 0])), 1e-12)
            discrepancy = np.abs(dv[i, j][:, None] - hw[k, l][None, :])
            maximum = float(discrepancy.max(initial=0))
            values = np.exp(-discrepancy / 0.25)
            x, y = desc[v][:, None], desc[w][None, :]
            chi = 0.5 * np.sum((x - y) ** 2 / (x + y + 1e-12), axis=-1)
            unary = np.exp(-chi / 0.25)
        rows = (i[:, None] * m + k[None, :]).ravel()
        cols = (j[:, None] * m + l[None, :]).ravel()
        ids = np.arange(n * m)
        matrix = coo_matrix(
            (np.r_[values.ravel(), unary.ravel()], (np.r_[rows, ids], np.r_[cols, ids])),
            shape=(n * m, n * m),
        ).tocsr()
        matrix.eliminate_zeros()
        if np.max(np.abs((matrix - matrix.T).data), initial=0) > 1e-10:
            raise AssertionError("Non-symmetric affinity")
        K[v, w] = matrix.toarray()
        records.append(
            dict(
                pair=[v, w],
                kernel_max_discrepancy=maximum,
                source_edges=int(E.sum() / 2),
                target_edges=int(F.sum() / 2),
                K_nnz=matrix.nnz,
            )
        )
    return Evidence(sizes, graphs, K, frontend), records


@dataclass
class Evidence:
    sizes: tuple
    graphs: list
    K: dict
    frontend: str

    def affinity(self, p, q, a, b, c, d):
        if p < q:
            return float(self.K[p, q][a * self.sizes[q] + b, c * self.sizes[q] + d])
        return float(self.K[q, p][b * self.sizes[p] + a, d * self.sizes[p] + c])

    def node_map(self, groups, exclude=None):
        result = np.full((len(self.sizes), len(groups)), -1, int)
        for col, g in enumerate(groups):
            for v, i in g:
                if v != exclude:
                    result[v, col] = i
        return result

    def matrices(self, groups, exclude=None):
        """Eq12: both ordered view directions in C; observed-edge/self count in N."""
        idx = self.node_map(groups, exclude)
        r = len(groups)
        C = np.zeros((r, r))
        N = np.zeros((r, r), int)
        for v, (edges, _) in enumerate(self.graphs):
            valid = np.flatnonzero(idx[v] >= 0)
            obs = idx[v, valid]
            L = edges | np.eye(len(edges), dtype=bool)
            N[np.ix_(valid, valid)] += L[np.ix_(obs, obs)]
        for (v, w), K in self.K.items():
            valid = np.flatnonzero((idx[v] >= 0) & (idx[w] >= 0))
            xy = idx[v, valid] * self.sizes[w] + idx[w, valid]
            C[np.ix_(valid, valid)] += 2 * K[np.ix_(xy, xy)]
        if np.any((N == 0) & (np.abs(C) > 1e-10)):
            raise AssertionError("Nonzero numerator with zero valid evidence")
        return C, N

    def value(self, groups, normalized=True):
        C, N = self.matrices(groups)
        return (
            float(np.divide(C, N, out=np.zeros_like(C), where=N > 0).sum())
            if normalized
            else float(C.sum())
        )

    def induced(self, groups, u, normalized=True):
        """Eq17/18 sparse graph-to-current-virtual-graph affinity, row-major vec."""
        idx = self.node_map(groups, exclude=u)
        C, N = self.matrices(groups, exclude=u)
        n = self.sizes[u]
        r = len(groups)
        L = self.graphs[u][0] | np.eye(n, dtype=bool)
        rr = []
        cc = []
        vv = []
        for i, j in zip(*np.nonzero(L)):
            B = np.zeros((r, r))
            for q in range(len(self.sizes)):
                if q == u:
                    continue
                valid = np.flatnonzero(idx[q] >= 0)
                obs = idx[q, valid]
                if u < q:
                    a = i * self.sizes[q] + obs
                    b = j * self.sizes[q] + obs
                    block = self.K[u, q][np.ix_(a, b)]
                else:
                    a = obs * n + i
                    b = obs * n + j
                    block = self.K[q, u][np.ix_(a, b)]
                B[np.ix_(valid, valid)] += block
            H = (
                np.divide(2 * B * N - C, N * (N + 1), out=np.zeros_like(B), where=N > 0)
                if normalized
                else 2 * B
            )
            qi, qj = np.nonzero(H)
            rr.extend((int(i) * r + qi).tolist())
            cc.extend((int(j) * r + qj).tolist())
            vv.extend(H[qi, qj].tolist())
        result = coo_matrix((vv, (rr, cc)), shape=(n * r, n * r)).tocsr()
        result.eliminate_zeros()
        if np.max(np.abs((result - result.T).data), initial=0) > 1e-9:
            raise AssertionError("Induced matrix is not symmetric")
        return result, dict(
            r=r,
            n=n,
            nnz=result.nnz,
            negative_entries=int(np.sum(result.data < 0)),
            zero_denominator_terms=int(np.sum(N == 0)),
        )


def eq20(H, shape, config):
    n, r = shape
    scale = float(np.max(np.abs(H.data), initial=0))
    limit = config["continuous_max_iter"]
    floor = config["division_floor"]
    if scale == 0:
        return np.zeros(shape), dict(
            status="ZERO_AFFINITY",
            iterations=0,
            relative_change=0.0,
            orthogonality_error=None,
            objective=0.0,
        )
    K = H / scale
    positive = K.copy()
    positive.data = np.maximum(positive.data, 0)
    positive.eliminate_zeros()
    negative = -K.copy()
    negative.data = np.maximum(negative.data, 0)
    negative.eliminate_zeros()
    X = np.full(shape, 1 / np.sqrt(r))
    history = []
    relative = np.inf
    for iteration in range(limit):
        Rp = (positive @ X.ravel()).reshape(shape)
        Rn = (negative @ X.ravel()).reshape(shape)
        Rplus = np.maximum(Rp - Rn, 0.0)
        Delta = 0.5 * (Rplus @ X.T + X @ Rplus.T)
        denominator = Rn + Delta @ X
        Y = X * np.sqrt(Rp / np.maximum(denominator, floor))
        if not np.isfinite(Y).all():
            return None, dict(status="NUMERICAL_FAILURE", iterations=iteration + 1)
        relative = float(np.linalg.norm(Y - X) / max(np.linalg.norm(X), floor))
        X = Y
        if (
            iteration in (0, 1, 2, 9, 49, 99)
            or relative < config["continuous_relative_tolerance"]
            or iteration == limit - 1
        ):
            history.append(
                dict(
                    iteration=iteration + 1,
                    objective=float(X.ravel() @ (H @ X.ravel())),
                    orthogonality_error=float(np.linalg.norm(X @ X.T - np.eye(n))),
                    relative_change=relative,
                )
            )
        if relative < config["continuous_relative_tolerance"]:
            break
    return X, dict(
        status=(
            "CONVERGED_CHANGE"
            if relative < config["continuous_relative_tolerance"]
            else "ITERATION_LIMIT"
        ),
        iterations=iteration + 1,
        relative_change=relative,
        orthogonality_error=float(np.linalg.norm(X @ X.T - np.eye(n))),
        objective=float(X.ravel() @ (H @ X.ravel())),
        history=history,
        interpretation="No global QAP optimum/KKT certificate; raw quadratic objective need not be monotone under Eq20",
    )


def matrix2perm(C, rule="union", node_disjoint=False):
    """Maset ICCV2017 reference: row OR column maxima then greedy exclusion.

    NMGM prose also says mutual maxima: a separate literal-intersection sensitivity
    is exposed. No iterative recomputation of maxima after accepted edges.
    """
    C = np.asarray(C)
    row = C.max(1, keepdims=True)
    col = C.max(0, keepdims=True)
    mask = (C == row) & (C == col) if rule == "mutual" else (C == row) | (C == col)
    candidates = sorted(
        (-float(C[i, j]), int(i), int(j)) for i, j in zip(*np.nonzero(mask & (C > 0)))
    )
    selected = []
    rows = set()
    cols = set()
    used = set()
    for neg, i, j in candidates:
        if i in rows or j in cols or (node_disjoint and (i in used or j in used)):
            continue
        selected.append((i, j, -neg))
        rows.add(i)
        cols.add(j)
        used.update([i, j])
    return selected


def discrete_candidates(X, alpha, rule):
    selected = matrix2perm(X, rule)
    median = float(np.median([p[2] for p in selected])) if selected else 0.0
    return [(i, j, z) for i, j, z in selected if z >= alpha * median], dict(
        before_filter=len(selected),
        after_filter=sum(z >= alpha * median for i, j, z in selected),
        median=median,
        alpha=alpha,
    )


def apply_block(groups, u, chosen, n, soft, global_soft, offsets, private_soft="rowmax"):
    """Explicit missing-detail convention: unmatched observations become singletons."""
    r = len(groups)
    new = [tuple(node for node in g if node[0] != u) for g in groups]
    assigned = {i: j for i, j, z in chosen}
    used = set(assigned.values())
    private = {}
    for i, j in assigned.items():
        new[j] = new[j] + ((u, i),)
    for i in range(n):
        if i in assigned:
            continue
        # Reuse an empty column when possible; otherwise append a private one.
        old = next((j for j, g in enumerate(groups) if (u, i) in g), None)
        free = (
            old
            if old is not None and not new[old] and old not in used
            else next((j for j, g in enumerate(new) if not g and j not in used), None)
        )
        if free is None:
            free = len(new)
            new.append(())
        new[free] = ((u, i),)
        used.add(free)
        private[i] = free
    updated = np.pad(global_soft, ((0, 0), (0, len(new) - r)))
    updated[offsets[u] : offsets[u + 1], :] = 0
    updated[offsets[u] : offsets[u + 1], :r] = soft
    for i, col in private.items():
        updated[offsets[u] + i, col] = (
            0.0
            if private_soft == "zero"
            else max(float(soft[i].max(initial=0)), 1.0 if not np.any(soft[i] > 0) else 0.0)
        )
    keep = [j for j, g in enumerate(new) if g]
    new = [tuple(sorted(new[j])) for j in keep]
    return (
        new,
        updated[:, keep],
        dict(
            unmatched_rows=len(private),
            appended_singletons=max(0, len(updated.T) - r),
            removed_empty_columns=len(updated.T) - len(keep),
        ),
    )


def full_flow(evidence, config, initial_groups=None):
    """Main-body Algorithm1 with explicit non-paper details and bounded execution."""
    sizes = evidence.sizes
    groups = [((v, i),) for v, n in enumerate(sizes) for i in range(n)]
    N = sum(sizes)
    offsets = np.r_[0, np.cumsum(sizes)]
    Ucon = np.eye(N)
    if initial_groups is not None:
        groups = list(canonical(initial_groups))
        ownership(groups, sizes)
        Ucon = np.zeros((N, len(groups)))
        for k, g in enumerate(groups):
            for v, i in g:
                Ucon[offsets[v] + i, k] = 1.0
    normalized = config.get("objective", "normalized") == "normalized"
    alpha = config["alpha0"]
    history = []
    events = []
    start = time.perf_counter()
    order = sorted(range(len(sizes)), key=lambda v: (-sizes[v], v))
    seen = set()
    status = "OUTER_LIMIT"
    objective = evidence.value(groups, normalized)
    history.append(
        dict(
            stage="singletons" if initial_groups is None else "explicit_initial_partition",
            objective=objective,
            groups=len(groups),
        )
    )
    for outer in range(config["max_outer_rounds"]):
        outer_before = canonical(groups)
        for sweep in range(config["max_inner_passes"]):
            pass_before = canonical(groups)
            for u in order:
                if time.perf_counter() - start > config["case_seconds"]:
                    status = "CASE_TIME_LIMIT"
                    return groups, dict(
                        status=status,
                        history=history,
                        events=events,
                        seconds=time.perf_counter() - start,
                    )
                H, hd = evidence.induced(groups, u, normalized)
                X, cd = eq20(H, (sizes[u], len(groups)), config)
                if X is None:
                    events.append(
                        dict(
                            kind="block",
                            view=u,
                            accepted=False,
                            reason="NUMERICAL_FAILURE",
                            continuous=cd,
                        )
                    )
                    continue
                chosen, dd = discrete_candidates(X, alpha, config["maxima_rule"])
                new, newsoft, missing = apply_block(
                    groups,
                    u,
                    chosen,
                    sizes[u],
                    X,
                    Ucon,
                    offsets,
                    config.get("private_soft", "rowmax"),
                )
                newvalue = evidence.value(new, normalized)
                accepted = newvalue >= objective - config["accept_tolerance"]
                event = dict(
                    kind="block",
                    outer=outer,
                    pass_index=sweep,
                    view=u,
                    old_objective=objective,
                    new_objective=newvalue,
                    delta=newvalue - objective,
                    accepted=accepted,
                    old_groups=len(groups),
                    new_groups=len(new),
                    continuous=cd,
                    induced=hd,
                    discrete=dd,
                    ownership_extension=missing,
                    old_partition=canonical(groups),
                    proposed_partition=canonical(new),
                )
                events.append(event)
                if accepted:
                    groups, Ucon, objective = new, newsoft, newvalue
                else:
                    Ucon[offsets[u] : offsets[u + 1]] = X
                history.append(
                    dict(stage="block", objective=objective, groups=len(groups), accepted=accepted)
                )
            alpha *= config["alpha_step"]
            if canonical(groups) == pass_before:
                break
        else:
            status = "INNER_PASS_LIMIT"
            break
        if config["merge_rule"] == "disabled":
            status = "NO_MERGE_VARIANT"
            break
        norms = np.linalg.norm(Ucon, axis=0)
        normed = np.divide(Ucon, norms, out=np.zeros_like(Ucon), where=norms > 0)
        similarity = np.triu(normed.T @ normed, 1)
        proposed = matrix2perm(similarity, config["maxima_rule"], node_disjoint=True)
        merges = [
            (a, b, z)
            for a, b, z in proposed
            if not ({v for v, i in groups[a]} & {v for v, i in groups[b]})
        ]
        if not merges:
            status = "NO_FEASIBLE_MERGE"
            break
        premerge_partition = canonical(groups)
        new = list(groups)
        merged = []
        for a, b, z in merges:
            new[a] = tuple(sorted(new[a] + new[b]))
            new[b] = ()
            merged.append(dict(columns=[a, b], similarity=z))
        keep = [j for j, g in enumerate(new) if g]
        new = [new[j] for j in keep]
        newvalue = evidence.value(new, normalized)
        accept = (
            config["merge_rule"] == "paper_no_objective_gate"
            or newvalue >= objective - config["accept_tolerance"]
        )
        events.append(
            dict(
                kind="merge",
                outer=outer,
                old_objective=objective,
                new_objective=newvalue,
                delta=newvalue - objective,
                accepted=accept,
                proposed_pairs=len(proposed),
                view_conflict_rejected=len(proposed) - len(merges),
                pairs=merged,
                old_partition=canonical(groups),
                proposed_partition=canonical(new),
                rule=config["merge_rule"],
            )
        )
        if accept:
            for a, b, z in merges:
                Ucon[:, a] += Ucon[:, b]
            Ucon = Ucon[:, keep]
            groups = new
            objective = newvalue
        history.append(
            dict(stage="merge", objective=objective, groups=len(groups), accepted=accept)
        )
        current = canonical(groups)
        if current == premerge_partition:
            status = "MERGE_PARTITION_UNCHANGED"
            break
        if current in seen:
            status = "REPEATED_PARTITION_SAFEGUARD"
            break
        seen.add(current)
    ownership(groups, sizes)
    return canonical(groups), dict(
        status=status,
        history=history,
        events=events,
        seconds=time.perf_counter() - start,
        alpha_final=alpha,
        order=order,
        implementation="Independent body-supported flow; not official author code",
        merge_nonmonotonic_allowed=config["merge_rule"] == "paper_no_objective_gate",
        no_GT=True,
        assumption="Unmatched rows restored as explicit private singleton columns; soft alignment recorded; no paper appendix supplied",
    )


def lift(edges, weights, sizes):
    groups = {(v, i): {(v, i)} for v, n in enumerate(sizes) for i in range(n)}
    owner = {n: n for n in groups}
    for e in sorted(edges, key=lambda z: (-weights[z], z)):
        v, w, i, j = e
        a, b = owner[v, i], owner[w, j]
        if a == b or ({v for v, i in groups[a]} & {v for v, i in groups[b]}):
            continue
        g = groups.pop(a) | groups.pop(b)
        key = min(a, b)
        groups[key] = g
        for node in g:
            owner[node] = key
    return canonical(groups.values())

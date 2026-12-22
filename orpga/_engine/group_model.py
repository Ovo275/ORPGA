"""Coordinate preparation and covariance-matched Student-t evidence."""

from itertools import combinations
import math, time
import numpy as np
from scipy.spatial.distance import cdist
from scipy.spatial import QhullError
from scipy.optimize import minimize, linear_sum_assignment
from scipy.special import gammaln

from .baseline_utils import load_greeda

_GREEDA_RUNTIME = load_greeda()
from . import strong_shared as S
from .shared_inputs import complete_partition

from . import role_separated_objective as _objective

BudgetReached = _objective.CaseBudgetReached
VERSION = "group_model_v1"
DEFAULT = dict(
    anchor_conditional=False,
    student_t=False,
    repair_enabled=False,
    frontend="Strong",
    radius=0.35,
    eta_w=0.15,
    kappa=0.5,
    prior=0.7,
    lambda_transform=0.2,
    candidates_per_row=8,
    outer_iterations=4,
    transform_maxiter=40,
    student_df=4.0,
    condition_limit=1e6,
    repair_rounds=3,
    repair_observations=8,
    repair_candidates_per_observation=16,
    repair_profiles_per_round=3,
)


def budget_check(deadline):
    if deadline is not None and time.monotonic() >= deadline:
        raise BudgetReached("End-to-end solver wall budget reached")


class LazyAffinity:
    """Exact centered physical-edge kernel, without an (nv*nw)^2 allocation."""

    def __init__(self, E, D, F, H, deadline=None):
        self.E, self.D, self.F, self.H = E, D, F, H
        self.m = len(F)
        x = D[np.triu(E, 1)]
        y = H[np.triu(F, 1)]
        self.edge_pairs = len(x) * len(y)
        self.maximum = (
            max(abs(float(x.max()) - float(y.min())), abs(float(y.max()) - float(x.min())))
            if len(x) and len(y)
            else 0.0
        )
        self.tolerance = 1e-12 * max(1.0, float(x.max(initial=0)), float(y.max(initial=0)))
        self.constant = self.maximum <= self.tolerance
        total = second = 0.0
        count = 0
        if self.edge_pairs:
            for start in range(0, len(x), 128):
                budget_check(deadline)
                values = (
                    np.ones((len(x[start : start + 128]), len(y)))
                    if self.constant
                    else np.exp(
                        -np.abs(x[start : start + 128, None] - y[None, :]) / (0.1 * self.maximum)
                    )
                )
                total += float(values.sum())
                second += float(np.square(values).sum())
                count += values.size
            self.mean = total / count
            self.sd = max(math.sqrt(max(0.0, second / count - self.mean * self.mean)), 0.1)
        else:
            self.mean = 0.0
            self.sd = 1.0

    def __getitem__(self, index):
        row, col = index
        i, j = divmod(int(row), self.m)
        k, l = divmod(int(col), self.m)
        if not self.E[i, k] or not self.F[j, l]:
            return 0.0
        raw = (
            1.0
            if self.constant
            else math.exp(-abs(float(self.D[i, k]) - float(self.H[j, l])) / (0.1 * self.maximum))
        )
        return min(3.0, max(-3.0, (raw - self.mean) / self.sd))


def prepare(points, deadline=None, pair_scores=None):
    """Input boundary is only finite Nv x2 arrays. No cached initialization reads."""
    raw = [np.asarray(p, dtype=float) for p in points]
    if not raw or any(p.ndim != 2 or p.shape[1] != 2 or not np.isfinite(p).all() for p in raw):
        raise ValueError("Expected a nonempty list of finite Nv x2 point arrays")
    distances = []
    graphs = []
    fallback = []
    for v, p in enumerate(raw):
        budget_check(deadline)
        d = cdist(p, p)
        distances.append(d)
        if len(p) < 3:
            E = ~np.eye(len(p), dtype=bool)
            reason = "SMALL_GRAPH_COMPLETE_OFF_DIAGONAL"
        else:
            try:
                E, _ = S.nm.point_graph(p)
                reason = "DELAUNAY"
            except QhullError:
                E = np.zeros((len(p), len(p)), bool)
                for i in range(len(p)):
                    order = np.argsort(d[i], kind="stable")
                    neighbors = [j for j in order if j != i][:2]
                    E[i, neighbors] = True
                E |= E.T
                reason = "DEGENERATE_DELAUNAY_KNN2"
        graphs.append((E, d))
        fallback.append(dict(view=v, graph=reason, points=len(p)))
    available = [float(np.median(d[d > 0])) for d in distances if np.any(d > 0)]
    scale = float(np.median(available)) if available else 1.0
    centers = [p.mean(0) if len(p) else np.zeros(2) for p in raw]
    xs = [(p - c) / scale for p, c in zip(raw, centers)]
    sizes = tuple(map(len, raw))
    K = {}
    centering = []
    unary = {}
    for v, w in combinations(range(len(raw)), 2):
        budget_check(deadline)
        E, D = graphs[v]
        F, H = graphs[w]
        a = LazyAffinity(E, D, F, H, deadline)
        K[v, w] = a
        centering.append(
            dict(
                views=(v, w),
                mean=a.mean,
                sd=a.sd,
                undirected_edge_pairs=a.edge_pairs,
                storage="lazy_exact_physical_kernel",
            )
        )
        values = None if pair_scores is None else pair_scores.get((v, w))
        if values is None:
            unary[v, w] = np.zeros((sizes[v], sizes[w]))
        else:
            values = np.asarray(values, float)
            if values.shape != (sizes[v], sizes[w]):
                raise ValueError("Frontend pair score shape mismatch")
            unary[v, w] = (
                np.clip((values - values.mean()) / max(float(values.std()), 0.1), -3.0, 3.0)
                if values.size
                else values.copy()
            )
    evidence = S.nm.Evidence(sizes, graphs, K, "lazy_centered_fixed_structural_evidence")
    return dict(
        raw=raw,
        xs=xs,
        centers=centers,
        scale=scale,
        unary=unary,
        evidence=evidence,
        centering=centering,
        small_graph_boundary=any(n < 3 for n in sizes),
        graph_records=fallback,
        seeds=[],
        initial_source="Pure coordinate-only points; initialization supplied by current-round frontend",
    )


class Model(_objective.RoleModel):
    def __init__(self, prepared, config=None):
        cfg = {**DEFAULT, **(config or {})}
        super().__init__(prepared, "linear", cfg)
        self.anchor_conditional = bool(cfg["anchor_conditional"])
        self.student_t = bool(cfg["student_t"])
        self.nu = float(cfg["student_df"])
        self.scale_multiplier = (self.nu - 2) / self.nu
        if self.student_t and self.nu <= 2:
            raise ValueError("Covariance-matched t requires df>2")
        H = 1 / self.s2 * np.eye(2) + self.prior_inv
        self.integration[1] = (
            np.linalg.inv(H),
            2 * math.log(self.s2) + self.prior_logdet + float(np.linalg.slogdet(H)[1]),
        )
        self.background_intensity = []
        self.background_support = []
        for x in self.xs:
            width = np.ptp(x, axis=0) + 2 * self.sigma if len(x) else np.full(2, 2 * self.sigma)
            area = float(np.prod(width))
            self.background_intensity.append(len(x) / area if len(x) else None)
            self.background_support.append(
                dict(n=len(x), width=width, area=area, padding=self.sigma)
            )
        if self.student_t:
            pooled = S.cov_regularized(np.vstack(self.xs))
            background = []
            for x in self.xs:
                covariance = S.cov_regularized(x, pooled)
                inverse = np.linalg.inv(covariance)
                ld = float(np.linalg.slogdet(covariance)[1])
                q = np.einsum("ni,ij,nj->n", x, inverse, x)
                a = self.scale_multiplier
                d = 2
                background.append(
                    gammaln((self.nu + d) / 2)
                    - gammaln(self.nu / 2)
                    - d / 2 * math.log(self.nu * math.pi)
                    - 0.5 * (ld + d * math.log(a))
                    - (self.nu + d) / 2 * np.log1p(q / (a * self.nu))
                )
            self.background = background
        self.last_transform_status = []

    def pair_data(self, g, h):
        # A large bridge partition can spend most of its budget inside one W sum.
        self.check_budget()
        return super().pair_data(g, h)

    def opp(self, g):
        return 0.0 if self.anchor_conditional else super().opp(g)

    def moments(self, y):
        n = len(y)
        h = y.sum(0) / self.s2
        inverse, ld = self.integration[n]
        z = inverse @ h
        q = float(np.sum(y * y) / self.s2 - h @ z)
        if q < -1e-7:
            raise ArithmeticError("Negative shared-template quadratic")
        q = max(q, 0.0)
        d = 2 * n
        if self.student_t:
            a = self.scale_multiplier
            nu = self.nu
            logp = float(
                gammaln((nu + d) / 2)
                - gammaln(nu / 2)
                - d / 2 * math.log(nu * math.pi)
                - 0.5 * (ld + d * math.log(a))
                - (nu + d) / 2 * math.log1p(q / (a * nu))
            )
            weight = (nu + d) / (a * nu + q)
        else:
            logp = -n * math.log(2 * math.pi) - 0.5 * (ld + q)
            weight = 1.0
        return logp, z, q, weight

    def geometry_terms(self, g):
        y = np.array([self.Y[v][i] for v, i in g])
        logp, z, q, weight = self.moments(y)
        anchor_log = 0.0
        anchor = None
        if self.anchor_conditional:
            anchor = g[0]
            anchor_log = self.moments(y[:1])[0]
            paid = g[1:]
            background = sum(math.log(self.background_intensity[v]) for v, i in paid)
        else:
            paid = g
            background = sum(float(self.background[v][i]) for v, i in g)
        jac = sum(float(self.logdet[v]) for v, i in paid)
        value = logp - anchor_log + jac - background
        return dict(
            value=float(value),
            template=z,
            shared_quadratic=q,
            robust_derivative_weight=weight,
            matched_log_density=logp,
            anchor_log_density=anchor_log,
            jacobian=jac,
            background_log_reference=background,
            anchor=anchor,
        )

    def geometry(self, g):
        if g not in self.geom_cache:
            d = self.geometry_terms(g)
            self.geom_cache[g] = (d["value"], d["template"])
        return self.geom_cache[g]

    def geometry_with_gradient(self, gs, q_unused, A, b):
        self.check_budget()
        Y = [x @ a.T + t for x, a, t in zip(self.xs, A, b)]
        ld = []
        invt = []
        for a in A:
            sign, logdet = np.linalg.slogdet(a)
            if sign == 0:
                return None
            ld.append(logdet)
            invt.append(np.linalg.inv(a).T)
        value = 0.0
        ga = np.zeros_like(A)
        gb = np.zeros_like(b)
        for g in gs:
            y = np.array([Y[v][i] for v, i in g])
            logp, z, quad, w = self.moments(y)
            gradient = -w * (y - z) / self.s2
            if self.anchor_conditional:
                anchor_log, za, qa, wa = self.moments(y[:1])
                logp -= anchor_log
                gradient[0] += wa * (y[0] - za) / self.s2
                paid = g[1:]
                background = sum(math.log(self.background_intensity[v]) for v, i in paid)
            else:
                paid = g
                background = sum(float(self.background[v][i]) for v, i in g)
            value += logp + sum(ld[v] for v, i in paid) - background
            for derivative, (v, i) in zip(gradient, g):
                ga[v] += np.outer(derivative, self.xs[v][i])
                gb[v] += derivative
            for v, i in paid:
                ga[v] += invt[v]
        value -= self.transform_penalty(A, b)
        lam = self.cfg["lambda_transform"]
        ga[1:] -= 2 * lam * (A[1:] - np.eye(2))
        gb[1:] -= 2 * lam * b[1:]
        return float(value), ga, gb

    def transform_identifiability(self, groups):
        active = S.active(groups)
        adj = [set() for _ in range(self.m)]
        for g in active:
            views = [v for v, i in g]
            for v, w in combinations(views, 2):
                adj[v].add(w)
                adj[w].add(v)
        seen = {0}
        front = [0]
        while front:
            v = front.pop()
            for w in adj[v] - seen:
                seen.add(w)
                front.append(w)
        rows = []
        for v in range(self.m):
            indices = sorted({i for g in active for w, i in g if w == v})
            x = self.xs[v][indices] if indices else np.empty((0, 2))
            design = np.c_[x, np.ones(len(x))]
            rank = int(np.linalg.matrix_rank(design)) if len(x) else 0
            condition = float(np.linalg.cond(design)) if rank == 3 else None
            eligible = (
                v > 0 and rank == 3 and condition <= self.cfg["condition_limit"] and v in seen
            )
            rows.append(
                dict(
                    view=v,
                    matched_observations=len(x),
                    rank=rank,
                    condition=condition,
                    connected_to_reference=v in seen,
                    affine_update_eligible=bool(eligible),
                    student_t_holds_current=bool(self.student_t and v > 0 and not eligible),
                    reference_gauge=v == 0,
                )
            )
        return rows

    def transform_proposal(self, current):
        self.check_budget()
        info = self.transform_identifiability(current["groups"])
        self.last_transform_status = info
        views = (
            [r["view"] for r in info if r["affine_update_eligible"]]
            if self.student_t
            else list(range(1, self.m))
        )
        if not views or not current["groups"]:
            return current, dict(
                status="NO_IDENTIFIABLE_AFFINE_UPDATE" if self.student_t else "NO_MATCHED_GROUPS",
                identifiability=info,
            )
        A0 = self.A.copy()
        b0 = self.b.copy()
        count = len(views)

        def unpack(x):
            A = A0.copy()
            b = b0.copy()
            z = x.reshape(count, 6)
            A[views] = z[:, :4].reshape(count, 2, 2)
            b[views] = z[:, 4:]
            return A, b

        def objective(x):
            self.check_budget()
            A, b = unpack(x)
            result = self.geometry_with_gradient(current["groups"], None, A, b)
            if result is None:
                return 1e12, np.zeros_like(x)
            value, ga, gb = result
            return -value, -np.c_[ga[views].reshape(count, 4), gb[views]].ravel()

        def constraint(x):
            self.check_budget()
            A, _ = unpack(x)
            sv = np.linalg.svd(A[views], compute_uv=False)
            return np.r_[sv[:, 1] - self.cfg["sv_min"], self.cfg["sv_max"] - sv[:, 0]]

        x0 = np.c_[A0[views].reshape(count, 4), b0[views]].ravel()
        result = minimize(
            objective,
            x0,
            jac=True,
            method="SLSQP",
            bounds=[(-4.0, 4.0)] * len(x0),
            constraints=[dict(type="ineq", fun=constraint)],
            options=dict(maxiter=self.cfg["transform_maxiter"], ftol=1e-7, disp=False),
        )
        candidateA, candidateb = unpack(result.x)
        selected = current
        accepted = False
        for alpha in [1.0, 0.5, 0.25, 0.125, 0.0625]:
            self.check_budget()
            A = A0 + alpha * (candidateA - A0)
            b = b0 + alpha * (candidateb - b0)
            sv = np.linalg.svd(A[1:], compute_uv=False)
            if sv.size and (
                np.min(sv) < self.cfg["sv_min"] - 1e-8 or np.max(sv) > self.cfg["sv_max"] + 1e-8
            ):
                continue
            self.set_transforms(A, b)
            trial = self.state(current["groups"])
            if trial["value"] > current["value"] + 1e-8:
                selected = trial
                accepted = True
                break
        if not accepted:
            self.set_transforms(A0, b0)
        return selected, dict(
            status="ACCEPTED" if accepted else "RETAINED_CURRENT",
            solver_success=bool(result.success),
            solver_message=str(result.message),
            iterations=int(result.nit),
            before=current["value"],
            after=selected["value"],
            identifiability=info,
        )

    def view_proposal(self, current, v):
        self.check_budget()
        full = complete_partition(current["groups"], self.sizes)
        reduced = tuple(
            sorted(tuple(x for x in g if x[0] != v) for g in full if any(x[0] != v for x in g))
        )
        if not self.sizes[v]:
            return current
        base = self.state(reduced)
        n = self.sizes[v]
        gain = np.full((n, len(reduced) + n), -1e8)
        gain[:, len(reduced) :] = 0.0
        previous = {
            node[1]: tuple(x for x in g if x[0] != v) for g in full for node in g if node[0] == v
        }
        index = {g: j for j, g in enumerate(reduced)}
        for i in range(n):
            self.check_budget()
            preliminary = []
            unaries = []
            for g in reduced:
                ng = tuple(sorted(g + ((v, i),)))
                preliminary.append(self.geometry(ng)[0] - self.cfg["kappa"] * self.opp(ng))
                unaries.append(self.unary(ng))
            k = min(self.cfg["candidates_per_row"], len(reduced))
            selected = set(np.argsort(preliminary, kind="stable")[-k:])
            if any(unaries):
                selected.update(np.argsort(unaries, kind="stable")[-min(3, len(reduced)) :])
            if previous.get(i) in index:
                selected.add(index[previous[i]])
            for j in selected:
                gain[i, j] = self.insertion_gain((v, i), reduced[j], base)
        rows, cols = linear_sum_assignment(-gain)
        new = [list(g) for g in reduced]
        for i, j in zip(rows, cols):
            if j < len(reduced) and gain[i, j] > 1e-10:
                new[j].append((v, int(i)))
        return self.state(complete_partition(new, self.sizes))


def coordinate_initial(points):
    sizes = tuple(map(len, points))
    centers = [p.mean(0) if len(p) else np.zeros(2) for p in points]
    pairs = {}
    weights = {}
    for v, w in combinations(range(len(points)), 2):
        if not sizes[v] or not sizes[w]:
            continue
        d = cdist(points[v] - centers[v], points[w] - centers[w])
        a, b = linear_sum_assignment(d)
        for i, j in zip(a, b):
            pairs.setdefault((v, w), []).append((int(i), int(j)))
            weights[v, w, int(i), int(j)] = float(
                math.exp(-d[i, j] / max(float(np.median(d)), 1e-12))
            )
    edges = [(v, w, i, j) for (v, w), row in pairs.items() for i, j in row]
    return S.nm.lift(edges, weights, sizes)

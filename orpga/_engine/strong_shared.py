"""Shared affine model, covariance estimates and partition priors."""
from .shared_inputs import complete_partition
from itertools import combinations
import math
import numpy as np
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment, minimize
from scipy.special import expit, xlogy

from . import nmgm_core as nm
import cv2

DEFAULT = dict(
    radius=0.35,
    eta=0.15,
    kappa=1.0,
    prior=0.7,
    lambda_transform=0.2,
    reliability_passes=20,
    outer_iterations=4,
    transform_maxiter=40,
    candidates_per_row=8,
    sv_min=0.25,
    sv_max=4.0,
    fixed_reliability=False,
    update_transforms=True,
)


def active(groups):
    return tuple(sorted(tuple(sorted(tuple(x) for x in g)) for g in groups if len(g) > 1))


def kl(r, pi):
    return xlogy(r, r / pi) + xlogy(1 - r, (1 - r) / (1 - pi))


def cov_regularized(x, fallback=None):
    if len(x) < 2:
        return np.array(fallback if fallback is not None else np.eye(2), float, copy=True)
    c = np.cov(x, rowvar=False, bias=True)
    return 0.9 * c + 0.1 * max(float(np.trace(c) / 2), 1e-4) * np.eye(2)


class JointModel:
    def __init__(self, prepared, config):
        self.p = prepared
        self.cfg = config
        self.xs = prepared["xs"]
        self.m = len(self.xs)
        self.sizes = tuple(map(len, self.xs))
        self.ev = prepared["evidence"]
        self.U = prepared["unary"]
        nearest = []
        for x in self.xs:
            if len(x) < 2:
                continue
            d = cdist(x, x)
            np.fill_diagonal(d, np.inf)
            nearest.append(float(np.median(d.min(1))))
        self.sigma = (
            float(config["sigma_override"])
            if "sigma_override" in config
            else max(config["radius"] * (float(np.mean(nearest)) if nearest else 1.0), 1e-4)
        )
        self.s2 = self.sigma**2
        pooled = cov_regularized(np.vstack(self.xs))
        self.prior_cov = cov_regularized(self.xs[0], pooled)
        self.prior_inv = np.linalg.inv(self.prior_cov)
        self.prior_logdet = float(np.linalg.slogdet(self.prior_cov)[1])
        self.background = []
        for x in self.xs:
            c = cov_regularized(x, pooled)
            inv = np.linalg.inv(c)
            ld = np.linalg.slogdet(c)[1]
            self.background.append(
                -math.log(2 * math.pi) - 0.5 * ld - 0.5 * np.einsum("ni,ij,nj->n", x, inv, x)
            )
        self.struct_cache = {}
        self.unary_cache = {}
        self.integration = {}
        for n in range(2, self.m + 1):
            H = n / self.s2 * np.eye(2) + self.prior_inv
            self.integration[n] = (
                np.linalg.inv(H),
                2 * n * math.log(self.s2) + self.prior_logdet + float(np.linalg.slogdet(H)[1]),
            )
        self.set_transforms(np.repeat(np.eye(2)[None], self.m, 0), np.zeros((self.m, 2)))

    def set_transforms(self, A, b):
        self.A = np.array(A, float, copy=True)
        self.b = np.array(b, float, copy=True)
        if not np.array_equal(self.A[0], np.eye(2)) or not np.array_equal(self.b[0], np.zeros(2)):
            raise ValueError("Reference gauge changed")
        self.Y = [x @ a.T + t for x, a, t in zip(self.xs, self.A, self.b)]
        self.logdet = np.array([np.linalg.slogdet(a)[1] for a in self.A])
        self.geom_cache = {}

    def transform_penalty(self, A=None, b=None):
        A = self.A if A is None else A
        b = self.b if b is None else b
        return self.cfg["lambda_transform"] * (
            float(np.sum((A[1:] - np.eye(2)) ** 2)) + float(np.sum(b[1:] ** 2))
        )

    def geometry(self, g):
        if g in self.geom_cache:
            return self.geom_cache[g]
        y = np.array([self.Y[v][i] for v, i in g])
        h = y.sum(0) / self.s2
        inv, ld = self.integration[len(g)]
        z = inv @ h
        quad = float(np.sum(y * y) / self.s2 - h @ z)
        if quad < -1e-7:
            raise ArithmeticError("Negative Gaussian marginal quadratic")
        logp = -len(g) * math.log(2 * math.pi) - 0.5 * (ld + max(quad, 0.0))
        G = logp + sum(self.logdet[v] - self.background[v][i] for v, i in g)
        self.geom_cache[g] = (float(G), z)
        return self.geom_cache[g]

    def unary(self, g):
        if g not in self.unary_cache:
            self.unary_cache[g] = (
                2 / len(g) * sum(self.U[v, w][i, j] for (v, i), (w, j) in combinations(g, 2))
            )
        return self.unary_cache[g]

    def cross(self, g, h):
        if g == h:
            return 0.0
        key = (g, h) if g < h else (h, g)
        if key in self.struct_cache:
            return self.struct_cache[key]
        a = dict(g)
        b = dict(h)
        shared = sorted(a.keys() & b.keys())
        N = 0.0
        C = 0.0
        for v in shared:
            N += float(self.ev.graphs[v][0][a[v], b[v]])
        for v, w in combinations(shared, 2):
            K = self.ev.K[v, w]
            n = self.sizes[w]
            C += 2 * float(K[a[v] * n + a[w], b[v] * n + b[w]])
        value = C / N if N else 0.0
        self.struct_cache[key] = value
        return value

    def opp(self, g):
        return (
            (len(g) - 1) * float(np.mean([math.log(self.sizes[v]) for v, i in g]))
            if len(g) > 1
            else 0.0
        )

    def partition_prior(self, gs):
        counts = np.zeros(self.m, int)
        for g in gs:
            for v, i in g:
                counts[v] += 1
        opportunity = sum(self.opp(g) for g in gs)
        complexity = 3 * float(np.log1p(counts[1:]).sum())
        return opportunity, complexity, counts

    def state(self, groups, q_start=None):
        gs = active(groups)
        n = len(gs)
        G = np.array([self.geometry(g)[0] for g in gs])
        U = np.array([self.unary(g) for g in gs])
        W = np.zeros((n, n))
        for i in range(n):
            for j in range(i):
                W[i, j] = W[j, i] = self.cross(gs[i], gs[j])
        pi = self.cfg["prior"]
        q = np.array([q_start.get(g, pi) for g in gs]) if q_start is not None else np.full(n, pi)
        q_steps = 0
        if not self.cfg["fixed_reliability"]:
            for it in range(self.cfg["reliability_passes"]):
                before = q.copy()
                for i in range(n):
                    q[i] = expit(
                        math.log(pi / (1 - pi)) + G[i] + self.cfg["eta"] * (U[i] + W[i] @ q)
                    )
                q_steps = it + 1
                if np.max(np.abs(q - before), initial=0) < 1e-6:
                    break
        else:
            q[:] = self.cfg.get("fixed_reliability_value", pi)
        opp, complexity, counts = self.partition_prior(gs)
        parts = dict(
            geometry=float(q @ G),
            structure_unary=float(self.cfg["eta"] * (q @ U)),
            structure_pair=float(self.cfg["eta"] * 0.5 * q @ W @ q),
            reliability_KL=float(kl(q, pi).sum()),
            opportunity_prior=float(self.cfg["kappa"] * opp),
            transform_complexity=float(self.cfg["kappa"] * complexity),
            transform_ridge=self.transform_penalty(),
        )
        value = (
            parts["geometry"]
            + parts["structure_unary"]
            + parts["structure_pair"]
            - sum(
                parts[k]
                for k in [
                    "reliability_KL",
                    "opportunity_prior",
                    "transform_complexity",
                    "transform_ridge",
                ]
            )
        )
        return dict(
            groups=gs,
            G=G,
            U=U,
            W=W,
            q=q,
            qmap=dict(zip(gs, q)),
            counts=counts,
            parts=parts,
            value=float(value),
            q_steps=q_steps,
        )

    def insertion_gain(self, node, g, base):
        ng = tuple(sorted(g + (node,)))
        old_index = {z: i for i, z in enumerate(base["groups"])}.get(g)
        others = [(h, q) for h, q in zip(base["groups"], base["q"]) if h != g]
        H = self.geometry(ng)[0] + self.cfg["eta"] * (
            self.unary(ng) + sum(q * self.cross(ng, h) for h, q in others)
        )
        pi = self.cfg["prior"]
        fixed_q = self.cfg.get("fixed_reliability_value", pi)
        new = (
            fixed_q * H - float(kl(fixed_q, pi))
            if self.cfg["fixed_reliability"]
            else float(np.logaddexp(math.log1p(-pi), math.log(pi) + H))
        )
        old = 0.0
        if old_index is not None:
            r = base["q"][old_index]
            Hold = base["G"][old_index] + self.cfg["eta"] * (
                base["U"][old_index] + base["W"][old_index] @ base["q"]
            )
            old = r * Hold - float(kl(r, pi))
        add = [node[0]] + ([g[0][0]] if len(g) == 1 else [])
        model_delta = 3 * sum(
            math.log1p(base["counts"][v] + 1) - math.log1p(base["counts"][v]) for v in add if v > 0
        )
        return new - old - self.cfg["kappa"] * (self.opp(ng) - self.opp(g) + model_delta)

    def view_proposal(self, current, v):
        full = complete_partition(current["groups"], self.sizes)
        reduced = tuple(
            sorted(tuple(x for x in g if x[0] != v) for g in full if any(x[0] != v for x in g))
        )
        base = self.state(reduced, current["qmap"])
        n = self.sizes[v]
        gain = np.full((n, len(reduced) + n), -1e8)
        gain[:, len(reduced) :] = 0.0
        previous = {
            node[1]: tuple(x for x in g if x[0] != v) for g in full for node in g if node[0] == v
        }
        reduced_index = {g: j for j, g in enumerate(reduced)}
        for i in range(n):
            preliminary = []
            unaries = []
            for j, g in enumerate(reduced):
                ng = tuple(sorted(g + ((v, i),)))
                preliminary.append(
                    self.geometry(ng)[0]
                    + self.cfg["eta"] * self.unary(ng)
                    - self.cfg["kappa"] * self.opp(ng)
                )
                unaries.append(self.unary(ng))
            k = min(self.cfg["candidates_per_row"], len(reduced))
            selected = set(np.argsort(preliminary, kind="stable")[-k:])
            selected.update(np.argsort(unaries, kind="stable")[-min(3, len(reduced)) :])
            if previous.get(i) in reduced_index:
                selected.add(reduced_index[previous[i]])
            for j in selected:
                gain[i, j] = self.insertion_gain((v, i), reduced[j], base)
        rows, cols = linear_sum_assignment(-gain)
        new = [list(g) for g in reduced]
        for i, j in zip(rows, cols):
            if j < len(reduced) and gain[i, j] > 1e-10:
                new[j].append((v, int(i)))
        # Unassigned observations are implicit singletons in the energy.
        return self.state(complete_partition(new, self.sizes), current["qmap"])

    def drop_groups(self, current):
        steps = []
        for repeat in range(10):
            best = None
            for index, g in enumerate(current["groups"]):
                q = current["q"][index]
                H = current["G"][index] + self.cfg["eta"] * (
                    current["U"][index] + current["W"][index] @ current["q"]
                )
                model_delta = 3 * sum(
                    math.log1p(current["counts"][v]) - math.log1p(current["counts"][v] - 1)
                    for v, i in g
                    if v > 0
                )
                gain = (
                    -q * H
                    + float(kl(q, self.cfg["prior"]))
                    + self.cfg["kappa"] * (self.opp(g) + model_delta)
                )
                if best is None or gain > best[0]:
                    best = (gain, index)
            if best is None or best[0] <= 1e-9:
                break
            trial = self.state(
                [g for i, g in enumerate(current["groups"]) if i != best[1]], current["qmap"]
            )
            if trial["value"] <= current["value"] + 1e-9:
                break
            steps.append(dict(stage="drop_group", before=current["value"], after=trial["value"]))
            current = trial
        return current, steps

    def geometry_with_gradient(self, gs, q, A, b):
        Y = [x @ a.T + t for x, a, t in zip(self.xs, A, b)]
        ld = []
        invt = []
        for a in A:
            sign, d = np.linalg.slogdet(a)
            if sign == 0:
                return None
            ld.append(d)
            invt.append(np.linalg.inv(a).T)
        value = 0.0
        ga = np.zeros_like(A)
        gb = np.zeros_like(b)
        for g, r in zip(gs, q):
            y = np.array([Y[v][i] for v, i in g])
            h = y.sum(0) / self.s2
            hinv, logdet = self.integration[len(g)]
            z = hinv @ h
            quad = float(np.sum(y * y) / self.s2 - h @ z)
            G = (
                -len(g) * math.log(2 * math.pi)
                - 0.5 * (logdet + quad)
                + sum(ld[v] - self.background[v][i] for v, i in g)
            )
            value += r * G
            for row, (v, i) in zip(y, g):
                residual = (row - z) / self.s2
                ga[v] += r * (invt[v] - np.outer(residual, self.xs[v][i]))
                gb[v] -= r * residual
        lam = self.cfg["lambda_transform"]
        value -= self.transform_penalty(A, b)
        ga[1:] -= 2 * lam * (A[1:] - np.eye(2))
        gb[1:] -= 2 * lam * b[1:]
        return float(value), ga, gb

    def transform_proposal(self, current):
        A0 = self.A.copy()
        b0 = self.b.copy()
        nv = self.m - 1
        if not nv or not len(current["groups"]):
            return current, dict(status="NO_MATCHED_GROUPS")

        def unpack(x):
            A = A0.copy()
            b = b0.copy()
            t = x.reshape(nv, 6)
            A[1:] = t[:, :4].reshape(nv, 2, 2)
            b[1:] = t[:, 4:]
            return A, b

        def objective(x):
            A, b = unpack(x)
            result = self.geometry_with_gradient(current["groups"], current["q"], A, b)
            if result is None:
                return 1e12, np.zeros_like(x)
            val, ga, gb = result
            return -val, -np.c_[ga[1:].reshape(nv, 4), gb[1:]].ravel()

        def constraint(x):
            A, _ = unpack(x)
            sv = np.linalg.svd(A[1:], compute_uv=False)
            return np.r_[sv[:, 1] - self.cfg["sv_min"], self.cfg["sv_max"] - sv[:, 0]]

        x0 = np.c_[A0[1:].reshape(nv, 4), b0[1:]].ravel()
        res = minimize(
            objective,
            x0,
            jac=True,
            method="SLSQP",
            bounds=[(-4.0, 4.0)] * len(x0),
            constraints=[dict(type="ineq", fun=constraint)],
            options=dict(maxiter=self.cfg["transform_maxiter"], ftol=1e-7, disp=False),
        )
        candidateA, candidateb = unpack(res.x)
        selected = current
        accepted = False
        for alpha in [1.0, 0.5, 0.25, 0.125, 0.0625]:
            A = A0 + alpha * (candidateA - A0)
            b = b0 + alpha * (candidateb - b0)
            sv = np.linalg.svd(A[1:], compute_uv=False)
            if np.min(sv) < self.cfg["sv_min"] - 1e-8 or np.max(sv) > self.cfg["sv_max"] + 1e-8:
                continue
            self.set_transforms(A, b)
            trial = self.state(current["groups"], current["qmap"])
            if trial["value"] > current["value"] + 1e-8:
                selected = trial
                accepted = True
                break
        if not accepted:
            self.set_transforms(A0, b0)
        return selected, dict(
            status="ACCEPTED" if accepted else "RETAINED_CURRENT",
            solver_success=bool(res.success),
            solver_message=str(res.message),
            iterations=int(res.nit),
            proposal_feasible=bool(np.all(constraint(res.x) >= -1e-8)),
            before=current["value"],
            after=selected["value"],
        )

    def seed_transforms(self, groups):
        A = np.repeat(np.eye(2)[None], self.m, axis=0)
        b = np.zeros((self.m, 2))
        for v in range(1, self.m):
            pairs = [(dict(g)[v], dict(g)[0]) for g in groups if 0 in dict(g) and v in dict(g)]
            if len(pairs) < 3:
                continue
            x = np.array([self.xs[v][i] for i, j in pairs])
            y = np.array([self.xs[0][j] for i, j in pairs])
            if np.linalg.matrix_rank(np.c_[x, np.ones(len(x))]) < 3:
                continue
            cv2.setRNGSeed(20261021)
            fit, _ = cv2.estimateAffine2D(
                x,
                y,
                method=cv2.RANSAC,
                ransacReprojThreshold=2 * self.sigma,
                maxIters=1000,
                confidence=0.99,
                refineIters=10,
            )
            if fit is None:
                fit = np.linalg.lstsq(np.c_[x, np.ones(len(x))], y, rcond=None)[0].T
            u, s, vt = np.linalg.svd(fit[:, :2])
            A[v] = (u * np.clip(s, self.cfg["sv_min"] + 0.01, self.cfg["sv_max"] - 0.01)) @ vt
            b[v] = np.clip(fit[:, 2], -4.0, 4.0)
        return A, b

    def solve(self):
        best = None
        starts = []
        for name, g in self.p["seeds"]:
            transform_options = [
                ("identity", np.repeat(np.eye(2)[None], self.m, 0), np.zeros((self.m, 2))),
                ("Strong_seed_affine", *self.seed_transforms(g)),
            ]
            mode = self.cfg.get("initial_transform_mode", "both")
            if mode != "both":
                transform_options = [x for x in transform_options if x[0] == mode]
            for label, A, b in transform_options:
                self.set_transforms(A, b)
                state = self.state(g)
                starts.append(
                    dict(
                        partition=name,
                        transforms=label,
                        objective=state["value"],
                        active_groups=len(state["groups"]),
                        reliability=state["q"],
                        reliability_groups=state["groups"],
                    )
                )
                if best is None or state["value"] > best[0]:
                    best = (state["value"], A.copy(), b.copy(), state, name, label)
        self.set_transforms(best[1], best[2])
        current = best[3]

        def snapshot(stage, state):
            return dict(
                stage=stage,
                objective=state["value"],
                components=state["parts"],
                reliability=state["q"],
                reliability_groups=state["groups"],
            )

        trace = [snapshot("initial", current)]
        events = []
        stop = "OUTER_ITERATION_CAP"
        for outer in range(self.cfg["outer_iterations"]):
            before = current["value"]
            for v in range(self.m):
                trial = self.view_proposal(current, v)
                if trial["value"] > current["value"] + 1e-8:
                    events.append(
                        dict(
                            stage="whole_view_LAP_proposal",
                            outer=outer,
                            view=v,
                            before=current["value"],
                            after=trial["value"],
                        )
                    )
                    current = trial
                    trace.append(snapshot(f"view_{v}", current))
            current, drops = self.drop_groups(current)
            events.extend(drops)
            if drops:
                trace.append(snapshot("drop_groups", current))
            if self.cfg["update_transforms"]:
                current, event = self.transform_proposal(current)
                event["stage"] = "shared_transform_proposal"
                event["outer"] = outer
                events.append(event)
                if event["status"] == "ACCEPTED":
                    trace.append(snapshot("shared_transform", current))
            if current["value"] < before - 1e-7:
                raise ArithmeticError("Accepted global objective decreased")
            if current["value"] <= before + 1e-8:
                stop = "NO_IMPROVEMENT_IN_DECLARED_PROPOSALS"
                break
        if current["value"] < 0:
            self.set_transforms(np.repeat(np.eye(2)[None], self.m, 0), np.zeros((self.m, 2)))
            current = self.state(())
            trace.append(snapshot("all_singletons_alternative", current))
            stop = "ALL_SINGLETONS_SELECTED"
        groups = complete_partition(current["groups"], self.sizes)
        return groups, dict(
            status=stop,
            objective=current["value"],
            objective_components=current["parts"],
            objective_trace=trace,
            events=events,
            initial_candidates=starts,
            selected_initial_partition=best[4],
            selected_initial_transforms=best[5],
            active_groups=current["groups"],
            reliability=current["q"],
            reliability_update_passes=current["q_steps"],
            shared_A=self.A,
            shared_b=self.b,
            sigma=self.sigma,
            template_prior_covariance=self.prior_cov,
            templates=[self.geometry(g)[1] for g in current["groups"]],
            configuration=self.cfg,
            small_graph_boundary=self.p.get("small_graph_boundary", False),
            global_objective=True,
            posthoc_pair_lift=False,
            no_global_or_fixed_point_claim=True,
        )

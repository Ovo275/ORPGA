"""Group geometry and cross-group structural compatibility.

linear: linear C/N, full geometry, original fixed-group KL cost.
factor_availability: eliminate independent Bernoulli availability on each structural factor.
geometry_energy_control: same geometry and group/partition costs, no structural energy.
All use the same affine Jacobian and bounds.
"""

import math, time
from itertools import combinations
import numpy as np
from scipy.special import expit
from . import strong_shared as S
from .shared_inputs import complete_partition

MODEL_VERSION = "role_v1"
ARMS = {
    "linear": dict(role_mode="linear", eta_w=0.15),
    "factor_availability": dict(role_mode="factor_availability", eta_w=0.15),
    "geometry_energy_control": dict(role_mode="geometry_energy_control", eta_w=0.0),
}


class CaseBudgetReached(RuntimeError):
    pass


class RoleModel(S.JointModel):
    def __init__(self, prepared, arm, extra=None):
        cfg = {
            **S.DEFAULT,
            "eta": 0.0,
            "eta_u": 0.0,
            "kappa": 0.5,
            "prior": 0.7,
            "lambda_transform": 0.2,
            "fixed_reliability": True,
            "fixed_reliability_value": 1.0,
            **ARMS[arm],
            **(extra or {}),
        }
        super().__init__(prepared, cfg)
        self.arm = arm
        self.mode = cfg["role_mode"]
        self.eta_w = cfg["eta_w"]
        self.gamma = -math.log(cfg["prior"])
        self.pair_data_cache = {}
        self.cache_clear_count = 0
        self.deadline = None
        self.forbidden = set()
        self.factor_universe_size = sum(
            (int(np.count_nonzero(self.ev.graphs[v][0])) // 2)
            * int(np.count_nonzero(self.ev.graphs[w][0]))
            for v, w in combinations(range(self.m), 2)
        )

    def set_forbidden(self, relations=()):
        self.forbidden = {tuple(sorted(tuple(map(int, node)) for node in e)) for e in relations}

    def group_allowed(self, g):
        return not any(tuple(sorted((a, b))) in self.forbidden for a, b in combinations(g, 2))

    def check_budget(self):
        if self.deadline is not None and time.monotonic() >= self.deadline:
            raise CaseBudgetReached("Per-case candidate-pool wall budget reached")

    def pair_data(self, g, h):
        if len(g) < 2 or len(h) < 2 or self.eta_w == 0:
            return (0.0, 0.0, 0.0, 0.0, (), (), (), 0)
        key = (g, h) if g < h else (h, g)
        if key in self.pair_data_cache:
            return self.pair_data_cache[key]
        a, b = map(dict, key)
        shared = sorted(a.keys() & b.keys())
        N = sum(float(self.ev.graphs[v][0][a[v], b[v]]) for v in shared)
        ids = []
        phis = []
        if N:
            for v, w in combinations(shared, 2):
                i, k, j, l = a[v], b[v], a[w], b[w]
                # Fixed universe uses i<k in the first view and directed j,l.
                if i > k:
                    i, k, j, l = k, i, l, j
                value = (
                    2
                    * self.eta_w
                    * float(self.ev.K[v, w][i * self.sizes[w] + j, k * self.sizes[w] + l])
                    / N
                )
                # Zero potential has q=pi and exactly zero relative contribution.
                if value != 0:
                    ids.append((v, w, i, k, j, l))
                    phis.append(value)
        phi = np.asarray(phis, float)
        linear = float(phi.sum())
        pi = self.cfg["prior"]
        if self.mode == "factor_availability":
            q = expit(math.log(pi / (1 - pi)) + phi)
            weighted = float(q @ phi)
            factor_kl = float(S.kl(q, pi).sum())
            energy = float(np.logaddexp(math.log1p(-pi), math.log(pi) + phi).sum())
            if abs(energy - (weighted - factor_kl)) > 1e-10:
                raise ArithmeticError("Eliminated structural energy and explicit factor/KL differ")
        else:
            q = np.ones(len(phi))
            weighted = linear
            factor_kl = 0.0
            energy = linear
        data = (
            linear,
            energy,
            weighted,
            factor_kl,
            tuple(ids),
            tuple(map(float, phi)),
            tuple(map(float, q)),
            int(N),
        )
        # Pool search repeatedly creates many groups; bound a pure memoization
        # cache without changing any potential, candidate or scientific budget.
        if len(self.pair_data_cache) >= 50000:
            self.pair_data_cache.clear()
            self.cache_clear_count += 1
        self.pair_data_cache[key] = data
        return data

    def pair_energy(self, g, h):
        return self.pair_data(g, h)[1]

    def state(self, groups, q_start=None):
        gs = S.active(groups)
        if self.forbidden and any(not self.group_allowed(g) for g in gs):
            raise ValueError("A forbidden relation reappeared inside a group")
        G = np.array([self.geometry(g)[0] for g in gs])
        weighted = 0.0
        factor_kl = 0.0
        raw = 0.0
        eliminated = 0.0
        factor_count = 0
        for g, h in combinations(gs, 2):
            data = self.pair_data(g, h)
            raw += data[0]
            eliminated += data[1]
            weighted += data[2]
            factor_kl += data[3]
            factor_count += len(data[4])
        opp, complexity, counts = self.partition_prior(gs)
        parts = dict(
            geometry=float(G.sum()),
            structure_weighted=weighted,
            structure_factor_KL=factor_kl,
            group_count_cost=self.gamma * len(gs),
            opportunity_prior=self.cfg["kappa"] * opp,
            transform_complexity=self.cfg["kappa"] * complexity,
            transform_ridge=self.transform_penalty(),
        )
        value = (
            parts["geometry"]
            + eliminated
            - sum(
                parts[k]
                for k in [
                    "group_count_cost",
                    "opportunity_prior",
                    "transform_complexity",
                    "transform_ridge",
                ]
            )
        )
        # Legacy q fields serve only the inherited geometry optimizer; they are
        # always1 and are not the factor availability variables or confidence.
        return dict(
            groups=gs,
            G=G,
            U=np.zeros(len(gs)),
            W=None,
            q=np.ones(len(gs)),
            qmap={g: 1.0 for g in gs},
            q_steps=0,
            counts=counts,
            parts=parts,
            value=float(value),
            raw_structure=raw,
            eliminated_structure=eliminated,
            active_nonzero_factors=factor_count,
        )

    def insertion_gain(self, node, g, base):
        self.check_budget()
        ng = tuple(sorted(g + (node,)))
        if not self.group_allowed(ng):
            return -1e12
        old_active = len(g) > 1
        others = [h for h in base["groups"] if h != g]
        geometry = self.geometry(ng)[0] - (self.geometry(g)[0] if old_active else 0.0)
        structure = sum(
            self.pair_energy(ng, h) - (self.pair_energy(g, h) if old_active else 0.0)
            for h in others
        )
        added = [node[0]] + ([g[0][0]] if not old_active else [])
        complexity_delta = 3 * sum(
            math.log1p(base["counts"][v] + 1) - math.log1p(base["counts"][v])
            for v in added
            if v > 0
        )
        return (
            geometry
            + structure
            - self.gamma * (not old_active)
            - self.cfg["kappa"] * (self.opp(ng) - self.opp(g) + complexity_delta)
        )

    def deletion_gain(self, g, current):
        model_delta = 3 * sum(
            math.log1p(current["counts"][v]) - math.log1p(current["counts"][v] - 1)
            for v, i in g
            if v > 0
        )
        return (
            -self.geometry(g)[0]
            - sum(self.pair_energy(g, h) for h in current["groups"] if h != g)
            + self.gamma
            + self.cfg["kappa"] * (self.opp(g) + model_delta)
        )

    def drop_groups(self, current):
        steps = []
        for _ in range(10):
            self.check_budget()
            if not current["groups"]:
                break
            ranked = sorted(
                ((self.deletion_gain(g, current), g) for g in current["groups"]),
                key=lambda x: (-x[0], x[1]),
            )
            gain, g = ranked[0]
            if gain <= 1e-9:
                break
            trial = self.state([h for h in current["groups"] if h != g])
            if abs(trial["value"] - current["value"] - gain) > 1e-7:
                raise ArithmeticError("Complete deletion delta differs from full objective")
            if trial["value"] <= current["value"] + 1e-9:
                break
            steps.append(dict(stage="drop_group", before=current["value"], after=trial["value"]))
            current = trial
        return current, steps

    def geometry_with_gradient(self, gs, q, A, b):
        self.check_budget()
        return super().geometry_with_gradient(gs, np.ones(len(gs)), A, b)

    def describe_factors(self, groups):
        ids = []
        phi = []
        q = []
        group_pair = []
        for g, h in combinations(S.active(groups), 2):
            data = self.pair_data(g, h)
            ids.extend(data[4])
            phi.extend(data[5])
            q.extend(data[6])
            group_pair.extend([(g, h)] * len(data[4]))
        return dict(
            factor_ids=ids,
            potential=phi,
            q=q,
            group_pairs=group_pair,
            role="Conditional structural-factor availability only; not group identity probability",
            zero_potential="For factor_availability/geometry_energy_control zero potentials have q=pi, KL0; linear fixes the full universe q=1 and subtracts its common constant",
            fixed_q_one_universe_KL="For linear global factor KL is a common input-dependent constant subtracted from every partition; original per-active-group gamma retained",
            factor_universe_size=self.factor_universe_size,
            fixed_q_one_structural_constant=self.gamma * self.factor_universe_size,
        )

    def optimize_from(self, groups, A=None, b=None, forbidden=(), deadline=None, max_outer=None):
        self.deadline = deadline
        self.set_forbidden(forbidden)
        if A is None:
            A = np.repeat(np.eye(2)[None], self.m, 0)
        if b is None:
            b = np.zeros((self.m, 2))
        self.set_transforms(A, b)
        current = self.state(groups)
        trace = [dict(stage="initial", objective=current["value"], components=current["parts"])]
        events = []
        stop = "OUTER_ITERATION_CAP"
        for outer in range(self.cfg["outer_iterations"] if max_outer is None else max_outer):
            before = current["value"]
            try:
                for v in range(self.m):
                    self.check_budget()
                    trial = self.view_proposal(current, v)
                    if trial["value"] > current["value"] + 1e-8:
                        events.append(
                            dict(
                                stage="whole_view_LAP",
                                outer=outer,
                                view=v,
                                before=current["value"],
                                after=trial["value"],
                            )
                        )
                        current = trial
                        trace.append(
                            dict(
                                stage=f"view_{v}",
                                objective=current["value"],
                                components=current["parts"],
                            )
                        )
                current, drops = self.drop_groups(current)
                events.extend(drops)
                if drops:
                    trace.append(
                        dict(
                            stage="drop_groups",
                            objective=current["value"],
                            components=current["parts"],
                        )
                    )
                self.check_budget()
                oldA = self.A.copy()
                oldb = self.b.copy()
                try:
                    current, proposal = self.transform_proposal(current)
                except CaseBudgetReached:
                    self.set_transforms(oldA, oldb)
                    raise
                events.append(dict(stage="shared_transform", outer=outer, **proposal))
                if proposal["status"] == "ACCEPTED":
                    trace.append(
                        dict(
                            stage="shared_transform",
                            objective=current["value"],
                            components=current["parts"],
                        )
                    )
            except CaseBudgetReached:
                stop = "CASE_WALL_BUDGET"
                break
            if current["value"] < before - 1e-7:
                raise ArithmeticError("Accepted objective decreased")
            if current["value"] <= before + 1e-8:
                stop = "NO_IMPROVEMENT_IN_DECLARED_PROPOSALS"
                break
        if current["value"] < 0:
            self.set_transforms(np.repeat(np.eye(2)[None], self.m, 0), np.zeros((self.m, 2)))
            current = self.state(())
            trace.append(
                dict(
                    stage="all_singleton_alternative",
                    objective=current["value"],
                    components=current["parts"],
                )
            )
        self.deadline = None
        return complete_partition(current["groups"], self.sizes), dict(
            status=stop,
            objective=current["value"],
            objective_components=current["parts"],
            objective_trace=trace,
            events=events,
            active_groups=current["groups"],
            geometry_group_weights=np.ones(len(current["groups"])),
            geometry_weight_definition="Fixed1; structural q never multiplies G or geometry gradient",
            shared_A=self.A.copy(),
            shared_b=self.b.copy(),
            sigma=self.sigma,
            template_prior_covariance=self.prior_cov,
            configuration=self.cfg,
            model_version=MODEL_VERSION,
            active_nonzero_factors=current["active_nonzero_factors"],
            cache_clear_count=self.cache_clear_count,
            no_global_optimum_claim=True,
        )

    def profile_fixed(self, groups, A=None, b=None, forbidden=(), deadline=None):
        """Keep a canonical partition fixed and improve only its affine fit."""
        self.deadline = deadline
        self.set_forbidden(forbidden)
        if not S.active(groups):
            self.set_transforms(np.repeat(np.eye(2)[None], self.m, 0), np.zeros((self.m, 2)))
            current = self.state(())
            self.deadline = None
            return complete_partition((), self.sizes), dict(
                objective=current["value"],
                objective_components=current["parts"],
                shared_A=self.A.copy(),
                shared_b=self.b.copy(),
                profile_stop="ALL_SINGLETON_EXACT_PROFILE",
                profile_trace=[current["value"]],
                transform_events=[],
            )
        if A is None:
            A, b = self.seed_transforms(groups)
        if b is None:
            b = np.zeros((self.m, 2))
        self.set_transforms(A, b)
        current = self.state(groups)
        trace = [current["value"]]
        events = []
        stop = "PROFILE_OUTER_CAP"
        for _ in range(self.cfg["outer_iterations"]):
            old = current["value"]
            A0 = self.A.copy()
            b0 = self.b.copy()
            try:
                self.check_budget()
                current, e = self.transform_proposal(current)
                events.append(e)
            except CaseBudgetReached:
                self.set_transforms(A0, b0)
                stop = "CASE_WALL_BUDGET"
                break
            if current["value"] < old - 1e-7:
                raise ArithmeticError("Profile objective decreased")
            trace.append(current["value"])
            if current["value"] <= old + 1e-8:
                stop = "NO_PROFILE_IMPROVEMENT"
                break
        self.deadline = None
        return complete_partition(current["groups"], self.sizes), dict(
            objective=current["value"],
            objective_components=current["parts"],
            shared_A=self.A.copy(),
            shared_b=self.b.copy(),
            profile_stop=stop,
            profile_trace=trace,
            transform_events=events,
        )

"""Density and affine-update factors used by the joint model."""

import numpy as np
from scipy.optimize import minimize
from .group_model import Model

VERSION = "density_v1"


class FactorModel(Model):
    def __init__(self, prepared, config=None):
        cfg = dict(config or {})
        distribution = cfg.get("distribution", "t4" if cfg.get("student_t", True) else "gaussian")
        if distribution not in ("gaussian", "t4"):
            raise ValueError("Expected frozen gaussian or t4 distribution")
        self.identifiability_hold = bool(cfg.get("identifiability_hold", cfg.get("student_t", True)))
        cfg["student_t"] = distribution == "t4"
        cfg["distribution"] = distribution
        cfg["identifiability_hold"] = self.identifiability_hold
        cfg["combo"] = "".join("1" if cfg.get(k, False) else "0" for k in ("anchor_conditional", "student_t", "repair_enabled"))
        super().__init__(prepared, cfg)

    def transform_identifiability(self, groups):
        info = super().transform_identifiability(groups)
        for row in info:
            row["student_t_holds_current"] = bool(
                self.identifiability_hold and row["view"] > 0 and not row["affine_update_eligible"]
            )
            row["identifiability_hold_configured"] = self.identifiability_hold
        return info

    def transform_proposal(self, current):
        self.check_budget()
        info = self.transform_identifiability(current["groups"])
        self.last_transform_status = info
        views = (
            [r["view"] for r in info if r["affine_update_eligible"]]
            if self.identifiability_hold
            else list(range(1, self.m))
        )
        if not views or not current["groups"]:
            return current, dict(
                status=(
                    "NO_IDENTIFIABLE_AFFINE_UPDATE"
                    if self.identifiability_hold
                    else "NO_MATCHED_GROUPS"
                ),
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
        for alpha in (1.0, 0.5, 0.25, 0.125, 0.0625):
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
            distribution=self.cfg["distribution"],
            identifiability_hold=self.identifiability_hold,
        )

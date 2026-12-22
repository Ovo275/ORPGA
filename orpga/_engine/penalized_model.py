"""Scale the opportunity cost independently of the activity complexity term."""

import math
from .group_model import Model
from .density_model import FactorModel

VERSION = "opportunity_v1"


class RiskModel(FactorModel):
    def __init__(self, prepared, config=None):
        cfg = dict(config or {})
        self.opp_multiplier = float(cfg.get("opp_multiplier", 1.0))
        if not math.isfinite(self.opp_multiplier) or self.opp_multiplier not in (1.0, 2.0):
            raise ValueError("The opportunity multiplier is frozen at one or two")
        cfg["opp_multiplier"] = self.opp_multiplier
        super().__init__(prepared, cfg)

    def opp(self, group):
        return self.opp_multiplier * super().opp(group)


def make_model(prepared, config):
    if any(key in config for key in ("opp_multiplier", "distribution", "identifiability_hold")):
        return RiskModel(prepared, config)
    return Model(prepared, config)


def factor_record(model):
    return dict(
        actual_distribution="t4" if model.student_t else "gaussian",
        actual_identifiability_hold=bool(getattr(model, "identifiability_hold", model.student_t)),
        actual_opp_multiplier=float(getattr(model, "opp_multiplier", 1.0)),
        actual_opportunity_coefficient=float(model.cfg["kappa"])
        * float(getattr(model, "opp_multiplier", 1.0)),
        actual_complexity_coefficient=float(model.cfg["kappa"]),
    )

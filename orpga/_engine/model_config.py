from .search_options import configuration
from .group_model import DEFAULT, S


def effective_configuration(config):
    cfg = configuration(
        {
            **S.DEFAULT,
            "eta": 0.0,
            "eta_u": 0.0,
            "fixed_reliability": True,
            "fixed_reliability_value": 1.0,
            "role_mode": "linear",
            **DEFAULT,
            **(config or {}),
        }
    )
    if cfg["combo"] not in ("000", "010", "100", "110"):
        raise ValueError("The partition model requires the repair option to be disabled")
    cfg.update(frontend="GREEDA", search_mode="base")
    return cfg

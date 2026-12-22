"""Search settings and bounded local proposals. No labels or camera fields."""

from .group_model import DEFAULT


def configuration(config):
    cfg = {**DEFAULT, **(config or {})}
    if "combo" in cfg:
        bits = str(cfg["combo"])
        if len(bits) != 3 or set(bits) - {"0", "1"}:
            raise ValueError("The model configuration must be three binary flags")
        cfg.update({key: bit == "1" for key, bit in zip(("anchor_conditional", "student_t", "repair_enabled"), bits)})
    cfg["combo"] = "".join("1" if cfg[k] else "0" for k in ["anchor_conditional", "student_t", "repair_enabled"])
    if cfg.get("search_mode") is None:
        cfg["search_mode"] = "directed" if cfg["repair_enabled"] else "base"
    if cfg["search_mode"] not in ["base", "directed", "random", "multistart"]:
        raise ValueError("Unknown search mode")
    return cfg

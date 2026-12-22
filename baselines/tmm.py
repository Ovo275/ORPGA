"""Use the vetted 2-D Eq.(8) TMM core and its fixed partial LAP readout."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import tmm_readout

import numpy as np

from tmm_fit import CONFIG, VERSION, StructuralInapplicable, fit_native


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("input", "output"):
        p.add_argument("--" + field, type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    a = p.parse_args()
    raw = a.input.read_bytes()
    doc = json.loads(raw)
    if set(doc) != {"points"}:
        raise ValueError("TMM requires unlabeled 2D point coordinates only")
    points = [np.asarray(view, dtype=float).reshape(-1, 2) for view in doc["points"]]
    if not all(np.isfinite(view).all() for view in points):
        raise ValueError("TMM coordinates must be finite")
    core_path = Path(tmm_readout.__file__)
    core = vars(tmm_readout)
    try:
        posterior, native = fit_native(points, a.seed, core)
    except StructuralInapplicable as e:
        a.output.with_name("unsupported.txt").write_text(str(e) + "\n", encoding="utf-8")
        return 4
    groups = core["_tmm_decode"](points, posterior, 0.5)
    core["_validate"](groups, points)
    native.update(
        groups=groups,
        status="VALID",
        input_sha256=sha256(raw).hexdigest(),
        method=VERSION,
        seed=a.seed,
        configuration=CONFIG,
        portable_core_sha256=sha256(core_path.read_bytes()).hexdigest(),
    )
    with a.output.open("x", encoding="utf-8") as f:
        json.dump(native, f, allow_nan=False)
        f.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

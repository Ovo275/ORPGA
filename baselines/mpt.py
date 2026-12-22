"""Swoboda et al. MP-T with the LPMP author's MCF_PS rounding route."""

import argparse
import hashlib
import json
import tempfile
import time
from pathlib import Path

import mpt_coordinate as original


CONFIG = "MPT_MCF_PS"
BINARY_NAME = "multigraph_matching_tightening_mcf"


def project(points):
    indices = [view for view, observations in enumerate(points) if observations]
    if len(indices) < 2:
        raise ValueError("At least two observed graphs are required by the author LPMP interface")
    return [points[v] for v in indices], indices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--method", choices=["MP-T"], default="MP-T")
    parser.add_argument("--binary", default=BINARY_NAME)
    parser.add_argument("--dd-only", action="store_true")
    args = parser.parse_args()

    started = time.perf_counter()
    content = args.input.read_bytes()
    data = json.loads(content)
    if set(data) != {"points"}:
        raise ValueError("Expected a points-only predictor payload")
    points = data["points"]
    sizes = [len(view) for view in points]
    observed, ordinals = project(points)
    if args.dd_only:
        original.write_costs(observed, args.output)
        return

    flags = original.MP_FLAGS
    rounding_index = flags.index("--multigraphMatchingRoundingMethod") + 1
    if flags[rounding_index] != "gaec_KL" or "--tighten" not in flags:
        raise RuntimeError("Expected the specified LPMP tightening options")
    # The original invocation helper is local to this single predictor process.
    original.MP_FLAGS = flags[:rounding_index] + ["MCF_PS"] + flags[rounding_index + 1:]
    with tempfile.TemporaryDirectory() as temp:
        dd_path = Path(temp) / "input.dd"
        original.write_costs(observed, dd_path)
        construction_s = time.perf_counter() - started
        native_groups, _ = original.mpt(
            dd_path, [len(view) for view in observed], args.binary, args.output
        )
    groups = [[(ordinals[v], i) for v, i in group] for group in native_groups]
    domain = [(v, i) for v, size in enumerate(sizes) for i in range(size)]
    if sorted(node for group in groups for node in group) != domain:
        raise ValueError("Lifted native result does not cover all original observations")
    if any(len(dict(group)) != len(group) for group in groups):
        raise ValueError("Lifted native result repeats a view within a group")
    diag = {"rounding": "MCF_PS", "lpmp_new_to_original_view": ordinals,
            "solver_options": original.MP_FLAGS}
    result = dict(status="VALID", groups=groups, method=args.method,
                  input_sha256=hashlib.sha256(content).hexdigest(),
                  config=CONFIG, sizes=sizes, diag=diag,
                  construct_s=construction_s, elapsed_s=time.perf_counter()-started)
    args.output.write_text(json.dumps(result, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    main()

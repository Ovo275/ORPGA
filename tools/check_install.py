"""Check imports, versions, local module origins and example format without matching."""
import argparse
import hashlib
import importlib
from importlib import metadata
from pathlib import Path
import platform
import sys
import json

from .install_strong import REQUIRED

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-only", action="store_true", help="Only inspect the base dependencies and example format")
    args = parser.parse_args()
    import orpga
    from orpga._solve import observations

    if Path(orpga.__file__).resolve().parent != ROOT / "orpga":
        raise RuntimeError("Unexpected ORPGA import location")
    print(platform.system(), platform.machine(), platform.python_version())
    for k, v in {"numpy":"1.26.4", "scipy":"1.13.1", "pycpd":"2.0.0", "pylibmgm":"1.1.3",
                 "numba":"0.60.0", "networkx":"3.3", "opencv-python-headless":"4.10.0.84",
                 "llvmlite":"0.43.0", "threadpoolctl":"3.5.0", "future":"1.0.0"}.items():
        got = metadata.version(k)
        if got != v:
            raise ValueError(f"{k} requires {v}, found {got}")
    for name in ["numpy","scipy.optimize","cv2","pycpd","pycpd.affine_registration","pycpd.emregistration",
                 "pylibmgm","pylibmgm._pylibmgm","pylibmgm.io","networkx","numba","llvmlite","threadpoolctl"]:
        mod = importlib.import_module(name)
        path = Path(mod.__file__).resolve()
        if not path.is_relative_to(Path(sys.prefix).resolve()):
            raise ValueError(f"Unexpected module location for {name}: {path}")
        print(name, path)
    from orpga._engine import baseline_frontends, baseline_utils
    lib = baseline_utils.load_greeda()
    for symbol in ("MgmModel","SequentialGenerator","GMLocalSearcher","SwapLocalSearcher"):
        if not hasattr(lib, symbol):
            raise ImportError(f"Missing native symbol {symbol}")
    from pycpd import AffineRegistration
    if not callable(AffineRegistration):
        raise ImportError("Missing affine registration class")
    spec = json.loads((ROOT / "orpga/defaults.json").read_bytes())
    pkg = "orpga._engine."
    for name in ["journal_entry", spec["config"]["target_module"], "multistart_entry",
                 "trace_recorder", "affine_cpd", "multistart",
                 "partition_search", "nmgm_core", "schedule"]:
        mod = importlib.import_module(pkg + name)
        if not Path(mod.__file__).resolve().is_relative_to(ROOT / "orpga"):
            raise ImportError(f"Unexpected location for {name}")
    demo = json.loads((ROOT / "examples/01_affine/points.json").read_bytes())
    print("Example sizes:", list(map(len, observations(demo))))
    if args.base_only:
        print("Base checks passed. The required Strong modules were not checked.")
        return
    for name,digest in REQUIRED.items():
        p = ROOT / "orpga/_engine/topomatch" / name
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != digest:
            parser.error("The bundled Strong files are missing or incompatible. Extract a fresh copy of the release archive.")
    for mod in baseline_frontends.strong_modules():
        if Path(mod.__file__).resolve().parent != ROOT / "orpga/_engine/topomatch":
            raise ImportError(mod.__name__)
        print(mod.__name__, Path(mod.__file__).resolve())
    print("Import and format checks passed. No solver was called.")


if __name__ == "__main__":
    main()


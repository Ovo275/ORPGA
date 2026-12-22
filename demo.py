"""Run the complete six-start solver on six synthetic examples. Use --case to select one."""
import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parent
EXAMPLES = {p.parent.name: p.parent for p in sorted((ROOT / "examples").glob("*/points.json"))}


def run(names, output):
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"
    from orpga._solve import solve
    from orpga.evaluate import score_files

    print(f"{'Case':<23} {'Views':>5} {'Groups':>7} {'Single':>7} {'F1':>8} {'WOR':>8} {'Cov':>8}")
    for name in names:
        directory = EXAMPLES[name]
        target = output / name
        target.mkdir(parents=True, exist_ok=False)
        source = directory / "points.json"
        solve(source, target, trace=False)
        prediction = target / "prediction.json"
        result = json.loads(prediction.read_bytes())
        # Labels are read only after the solver has saved the partition.
        metrics = score_files(source, prediction, directory / "reference.json")
        groups = sum(len(group) > 1 for group in result["groups"])
        print(f"{name:<23} {result['views']:5d} {groups:7d} {len(result['singletons']):7d}"
              f" {metrics['F1']:8.2%} {metrics['WOR']:8.2%} {metrics['Coverage']:8.2%}")
        (target / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print("Groups = non-singleton groups. Single = unmatched observations.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=EXAMPLES, help="Run just this example")
    parser.add_argument("--out", type=Path, help="Keep predictions and scores in a new directory")
    args = parser.parse_args()
    cases = [args.case] if args.case else list(EXAMPLES)
    if not cases:
        parser.error("No synthetic examples were found")
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
        run(cases, args.out)
        print("Results:", args.out.resolve())
    else:
        with TemporaryDirectory(prefix="orpga_demo_") as tmp:
            run(cases, Path(tmp))


if __name__ == "__main__":
    main()

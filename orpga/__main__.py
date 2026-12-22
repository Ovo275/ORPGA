"""Command-line interface. Every solve runs in a fresh interpreter."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED

SEED = 2026111831
TIME_LIMIT = 1800
# A trace can temporarily exceed the size of the final compressed result.
SPACE_PER_WORKER = 96 * 1024**2


def cases(panel):
    """Read IDs and input digests. Never load outcomes or reference files."""
    with (panel / "panel.csv").open(encoding="utf-8-sig", newline="") as stream:
        mask = list(csv.DictReader(stream))
    ids = [row["window_id"] for row in mask]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("A panel must contain at least one window and no duplicate IDs")
    for row in mask:
        name = row["window_id"]
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
            raise ValueError(f"Invalid window ID: {name!r}")
        source = panel / "observations" / (name + ".json")
        if hashlib.sha256(source.read_bytes()).hexdigest() != row["input_hash"]:
            raise ValueError(f"Observation file does not match the manifest: {name}")
        yield name, source


def run_child(source, out, trace):
    out.mkdir(parents=True, exist_ok=False)
    cmd = [
        sys.executable,
        "-B",
        "-m",
        "orpga._solve",
        "--input",
        str(source.resolve()),
        "--out",
        str(out.resolve()),
    ]
    if trace:
        cmd.append("--trace")
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    for name in (
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "NUMBA_NUM_THREADS",
        "OMP_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        env[name] = "1"
    env["NUMBA_CACHE_DIR"] = str(out.resolve() / ".numba")
    env["TMPDIR"] = str(out.resolve())
    env["MPLCONFIGDIR"] = str(out.resolve() / ".mpl")
    log = out / "solver.log"
    start = time.monotonic()
    with log.open("x", encoding="utf-8") as f:
        proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
        try:
            rc = proc.wait(timeout=TIME_LIMIT)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            raise RuntimeError(f"Time limit reached. See {log}") from None
    if rc != 0 or not (out / "prediction.json").is_file():
        raise RuntimeError(
            f"Solver exit {rc}. See {log}\n" + log.read_text(errors="replace")[-1600:]
        )
    return round(time.monotonic() - start, 3)


def run_panel(args):
    jobs = list(cases(args.panel))
    if args.window:
        jobs = [(w, p) for w, p in jobs if w == args.window]
        if not jobs:
            raise ValueError("Window is not listed in this panel")
    args.runs.mkdir(parents=True, exist_ok=True)
    pending = []
    skipped = 0
    for wid, src in jobs:
        d = args.runs / wid
        if not d.exists():
            pending.append((wid, src))
            continue
        if not args.resume or not (d / "prediction.json").is_file():
            raise FileExistsError(
                f"{d} already exists. Use a new run directory or inspect it before resuming."
            )
        previous = json.loads((d / "prediction.json").read_bytes())
        if (
            previous["status"] != "VALID"
            or previous["seed"] != SEED
            or previous["input_sha256"] != hashlib.sha256(src.read_bytes()).hexdigest()
            or previous["engine_digest"] != engine_digest()
            or (args.trace and not (d / "native_orpga.tar.gz").is_file())
        ):
            raise ValueError(f"Existing output cannot be reused: {wid}")
        skipped += 1
    print(f"{len(jobs)} windows, {skipped} already complete, {len(pending)} pending", flush=True)
    index = iter(pending)
    active = {}
    finished = skipped
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        while finished < len(jobs):
            while len(active) < args.workers:
                job = next(index, None)
                if job is None:
                    break
                reserve = args.reserve_gib * 1024**3 + (len(active) + 1) * SPACE_PER_WORKER
                if shutil.disk_usage(args.runs).free < reserve:
                    raise RuntimeError("Disk reserve reached. Running workers will finish.")
                wid, src = job
                active[pool.submit(run_child, src, args.runs / wid, args.trace)] = wid
            ready, _ = wait(active, return_when=FIRST_COMPLETED)
            for f in ready:
                w = active.pop(f)
                elapsed = f.result()
                finished += 1
                print(f"[{finished}/{len(jobs)}] {w} {elapsed:.3f}s", flush=True)


def engine_digest():
    base = Path(__file__).resolve().parent
    src = [base / "_solve.py", base / "defaults.json", base / "__main__.py"]
    src.extend(sorted((base / "_engine").rglob("*.py")))
    h = hashlib.sha256()
    for f in src:
        h.update(f.relative_to(base).as_posix().encode() + b"\0")
        h.update(hashlib.sha256(f.read_bytes()).digest())
    return h.hexdigest()


def main():
    cmd = argparse.ArgumentParser(
        prog="python -m orpga", description="ORPGA coordinate-only multi-view association"
    )
    tasks = cmd.add_subparsers(dest="action", required=True)
    one = tasks.add_parser("solve", help="Predict from one JSON file containing only points")
    one.add_argument("--input", type=Path, required=True)
    one.add_argument("--out", type=Path, required=True, help="New result directory")
    many = tasks.add_parser("panel", help="Solve a manifest of point sets")
    many.add_argument("--panel", type=Path, required=True)
    many.add_argument("--runs", type=Path, required=True)
    many.add_argument("--window", help="Run just this ID")
    many.add_argument("--workers", type=int, default=1)
    many.add_argument(
        "--resume", action="store_true", help="Reuse valid outputs from this release and input"
    )
    many.add_argument(
        "--reserve-gib", type=float, default=3, help="Leave this much disk space unused"
    )
    for p in (one, many):
        p.add_argument(
            "--trace", action="store_true", help="Save six initial states and accepted edits"
        )
    args = cmd.parse_args()
    if args.action == "solve":
        run_child(args.input, args.out, args.trace)
        print(args.out / "prediction.json")
    else:
        if args.workers < 1 or args.reserve_gib < 0:
            cmd.error("Workers must be positive and the disk reserve must be nonnegative")
        run_panel(args)


if __name__ == "__main__":
    main()

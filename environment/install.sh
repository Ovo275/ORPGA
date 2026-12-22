#!/usr/bin/env bash
# Run from a source checkout. Only the project-local venv is modified.
set -euo pipefail

base="$(cd -- "$(dirname -- "$0")" && pwd -P)"
root="$(dirname -- "$base")"
python_bin="${ORPGA_PYTHON:-python3.10}"
venv="$root/.venv"
lock="$base/requirements-linux-cp310.lock"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH PYTHONHOME
export PIP_CONFIG_FILE=/dev/null
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMBA_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1

"$python_bin" -I -B - <<'PY'
import platform
import sys

if sys.platform != 'linux' or platform.machine() != 'x86_64':
    raise SystemExit('The locked wheels target Linux x86_64. See environment/README.md.')
if sys.implementation.name != 'cpython' or sys.version_info[:2] != (3, 10):
    raise SystemExit('Set ORPGA_PYTHON to a CPython 3.10 executable (tested patch version 3.10.22).')
if sys.version_info[:3] != (3, 10, 22):
    print('Note: the reference interpreter is CPython 3.10.22.', file=sys.stderr)
PY

source_args=(--index-url https://pypi.org/simple)
if [[ -n "${ORPGA_WHEELHOUSE:-}" ]]; then
    source_args=(--no-index --find-links "$ORPGA_WHEELHOUSE")
fi

"$python_bin" -B -I -m venv "$venv"
"$venv/bin/python" -I -B -m pip --isolated --disable-pip-version-check --no-cache-dir \
    install --no-compile --only-binary=:all: --require-hashes "${source_args[@]}" -r "$lock"
"$venv/bin/python" -I -B -m pip --isolated --disable-pip-version-check check
"$venv/bin/python" -I -B - <<'PY'
import importlib.metadata as metadata
import sys

import cv2
import networkx
import numba
import numpy
import pycpd
import pylibmgm
import scipy.optimize
from threadpoolctl import threadpool_info

print("Python", sys.version.split()[0])
for pkg in ("numpy", "scipy", "opencv-python-headless", "pycpd", "pylibmgm", "networkx", "numba"):
    print(pkg, metadata.version(pkg))
for info in threadpool_info():
    if info["user_api"] == "blas":
        print("BLAS", info["internal_api"], info["version"], info.get("architecture"), info["num_threads"])
PY
echo "Environment available at $venv/bin/python"

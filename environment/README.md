# Installation and dependency scope

## Linux reference environment

Use a clean Ubuntu 22.04 x86-64 checkout, Bash and a CPython 3.10 interpreter with venv support. CPython 3.10.22 is the reference version. The explicit Conda file specifies the 32 interpreter packages used to create that base. The library installer creates a separate virtual environment and uses [the ten-wheel lock](requirements-linux-cp310.lock). Its hashes are specific to the listed Python ABI, OS and architecture. Keep the base interpreter available for the life of the virtual environment.

```bash
export CONDA_PKGS_DIRS="$PWD/.conda-pkgs"
conda create -y --prefix "$PWD/.python310" --file environment/conda-linux-64-explicit.txt
export ORPGA_PYTHON="$PWD/.python310/bin/python"
bash environment/install.sh
.venv/bin/python -B -m tools.check_install
```

For a connected Linux CPython 3.10 host, prepare an offline wheel directory with:

```bash
"$ORPGA_PYTHON" -I -B -m pip --isolated --disable-pip-version-check --no-cache-dir download --only-binary=:all: --require-hashes -r environment/requirements-linux-cp310.lock --dest wheels
ORPGA_WHEELHOUSE="$PWD/wheels" bash environment/install.sh
```

Use official distributions. The reference installation uses NumPy 1.26.4, SciPy 1.13.1, OpenCV headless 4.10.0.84, NetworkX 3.3, Numba 0.60.0, llvmlite 0.43.0, pycpd 2.0.0, future 1.0.0, pylibmgm 1.1.3 and threadpoolctl 3.5.0. All are required by the retained solver or its dependencies. The original native matcher is a compiled extension. Merely importing the Python wrapper is insufficient. The check imports both native modules and verifies their Python prefix and entry points. The release checks the package version directly.

## Windows checkout check

Use a 64-bit CPython 3.12 interpreter with venv support on Windows. In PowerShell from the checkout root:

```powershell
python -I -B -m venv .venv
.\.venv\Scripts\python.exe -I -B -m pip --isolated --disable-pip-version-check --no-cache-dir install --no-compile --only-binary=:all: --require-hashes -r environment/requirements-win-cp312.lock
.\.venv\Scripts\python.exe -I -B -m pip --isolated check
.\.venv\Scripts\python.exe -B -m tools.check_install
```

For an offline check, append `--no-index --find-links wheels` to the install line after obtaining the exact Windows wheels. Use the Windows executable instead of the Linux .venv executable in the remaining examples. This route tests compatibility of the package and loaders. It does not certify numerical equivalence to Linux.

## Separate components

- The four modules for the [Strong initializer](../docs/initialization.md) ship with the source distribution. A full installation check must pass before attempting prediction. The local code for the six-start controller, coordinate assignment, graph features, independent NMGM and CPD adapter is in the checkout.
- The saved-prediction evaluator and both aggregation entry points use the Python standard library. A real panel requires separately obtained data.
- To render Figure 4 from aggregate scores, install Matplotlib 3.9.2 in a separate environment. Use the [controlled study guide](../docs/controlled_study.md). A matching font installation may be necessary to replicate a specific PDF layout.
- Neither MATLAB, Octave, CLEAR, LPMP, PyTorch nor pygmtools is required for ORPGA. See [external comparisons](../docs/baselines.md) for baseline-specific programs and versions.

pycpd 2.0.0 can issue syntax warnings about literal identity tests in its input checks. The locked package is retained. The local affine subclass changes the stopping statistic, as documented in the initialization guide.

# ORPGA

**Opportunity-Aware Reversible Partition–Geometry Association for Multi-View Point Sets**

ORPGA finds correspondences across views from **unlabeled 2D point coordinates**. The code includes six small examples. You can run them without the data archive.

## 1. Install and run the demo

On Linux x86-64, use Python 3.10 with `venv` support. The paper uses Python 3.10.22. On Ubuntu, install `python3.10-venv` if your Python installation lacks `ensurepip`.

Start in the directory containing `ORPGA_code.zip`. If you cloned the repository into `ORPGA/`, skip the extraction command.

```bash
python3.10 -m zipfile -e ORPGA_code.zip .
cd ORPGA
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --only-binary=:all: --require-hashes -r requirements.txt
python -B demo.py
```

The demo prints one row per example. To save the groups, affine maps and scores for one example, run `python -B demo.py --case 03_missing --out demo_run`.

<details>
<summary>Windows x86-64 with Python 3.12 (PowerShell)</summary>

```powershell
py -3.12 -m zipfile -e ORPGA_code.zip .
Set-Location ORPGA
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: --require-hashes -r requirements.txt
.\.venv\Scripts\python.exe -B demo.py
```

For the commands below, use `.\.venv\Scripts\python.exe` in place of `python`.

</details>

## 2. Add the benchmark data for the paper experiments

Place `ORPGA_data.zip` in the parent directory of `ORPGA/`. Keep the virtual environment active and run all remaining commands from inside `ORPGA/`.

```bash
python -m zipfile -e ../ORPGA_data.zip ..
```

Both archives share the `ORPGA/` directory. You should now have `data/panel3653/panel.csv`. The experiments start from the supplied coordinate files. The [preprocessing code](tools/point_sets.py) documents how the inputs were prepared. The release does not rebuild them from raw images or videos.

Run either study below independently. Use fresh output directories for a new run. Adjust `--workers` to match the available CPU cores.

## 3. Run ORPGA on all 3,653 windows

```bash
python -B -m orpga panel --panel data/panel3653 --runs runs3653 --workers 4 --reserve-gib 3.125
python -B -m tools.verify3653 --panel data/panel3653 --runs runs3653 --out scores3653 --workers 4
```

Open `scores3653/scores.csv` for the ORPGA summaries or `scores3653/per_window.csv` for individual windows. The [comparisons with other methods](docs/baselines.md) require their separate software and outputs.

## 4. Reproduce Tables 3, A.4, A.5 and Figure 4 on 800 windows

The 21 settings share six newly generated starts per window, including Strong.

```bash
python -B -m experiments.controlled bank --bank bank --workers 4
python -B -m experiments.controlled run --bank bank --runs controlled --workers 4
python -B -m experiments.controlled score --runs controlled --out scored
python -B -m experiments.controlled aggregate --windows scored/windows.csv --out tables
python -m pip install matplotlib==3.9.2
python -B -m experiments.plot_sensitivity tables/table_a5.csv figures
```

| Paper result | Generated file |
|---|---|
| Table 3 · Objective and refinement | `tables/table3.csv` |
| Table A.4 · Component ablations | `tables/table_a4.csv` |
| Table A.5 · Parameter sensitivity | `tables/table_a5.csv` |
| Figure 4 · Sensitivity curves | `figures/Figure_4.pdf` and `figures/Figure_4.png` |

The three table files store scores as fractions. Multiply them by 100 for percentages. The `empty` column counts windows. To plot the [paper results](results/README.md) directly, use `python -B -m experiments.plot_sensitivity results/table_a5.csv paper_figures`.

## Use your own points

Follow the [example JSON](examples/01_affine/points.json) and supply a list of `[x, y]` pairs for each view.

```bash
python -B -m orpga solve --input examples/01_affine/points.json --out one_window
```

The solver writes `one_window/prediction.json`. Each group lists its observations as zero-based `[view, point]` pairs.

## Citation and credits

For the software, see [CITATION.cff](CITATION.cff). When reporting benchmark results, cite the datasets used. The [dataset guide](docs/datasets.md) links to the four original sources and explains what was processed. Import [datasets.bib](docs/datasets.bib) for the references.

[Method](docs/algorithm.md) · [Data format](docs/reproduction.md) · [Full experiment](docs/panel3653.md) · [Controlled experiments](docs/controlled_study.md) · [Environment](environment/README.md)

The code is licensed under [GPL-3.0-only](LICENSE), subject to [third-party terms](THIRD_PARTY_NOTICES.md). The benchmark datasets retain their respective terms.

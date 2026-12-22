# Evaluate the full panel

Extract the separate data archive so that `data/panel3653/panel.csv` is inside the code directory. The solver starts from unlabeled 2D point coordinates. The scoring program uses the paired references after inference.

## Run and score

From the repository root, with the [solver environment](../environment/README.md) active, run:

```bash
python -B -m orpga panel --panel data/panel3653 --runs runs3653 --workers 4 --reserve-gib 3.125
python -B -m tools.verify3653 --panel data/panel3653 --runs runs3653 --out scores3653 --workers 4
```

Scoring uses the Python standard library. It requires a valid prediction for every manifest window. As a quick check on a single window, follow [Evaluating predictions](evaluation.md). The [800-window controlled experiments](controlled_study.md) use the same input collection and their own subset manifest.

## What the panel contains

| Cohort and dataset | 3 views | 4 views | 6 views | Total |
|---|---:|---:|---:|---:|
| Main · TAP-Vid-DAVIS | 450 | 450 | 450 | 1,350 |
| Main · CMU House and Hotel | 280 | 280 | 280 | 840 |
| Main · Oxford Affine | 80 | 80 | 8 | 168 |
| Main · HPatches | 230 | 230 | 115 | 575 |
| Main subtotal | 1,040 | 1,040 | 853 | 2,933 |
| CMU additional seeds | 240 | 240 | 240 | 720 |
| Total | 1,280 | 1,280 | 1,093 | 3,653 |

The `main` and `cmu_repeat` cohorts have separate input IDs. The additional perturbations use ten parent windows per sequence, six perturbations and two additional seeds for each view count. The 800 controlled windows are already included in the main cohort.

- `panel.csv` specifies window IDs, cohort, dataset, condition, scene or video, views, source weights, seeds and digests. Its rows must agree with [the full index](../manifests/window_index.csv). Keep view and point order unchanged.
- `observations/ID.json` contains only `points`. The solver seed is 2026111831.
- `evaluation_only/ID.json` provides identity labels and masks or pairwise geometric correspondences. The scorer checks the supplied input and reference digests. See [scoring rules](evaluation.md).

## Read the output

| File | Contents |
|---|---|
| `per_window.csv` | Counts, scores, input metadata and partition digest for each window |
| `scores.csv` | One row per cohort, dataset, condition, view count and metric. Counts include `planned` inputs, `N` defined values and `sources` contributing to the average. `score` is a fraction and `percentage` is its two-decimal display. |
| `summary.json` | Completion counts, undefined metric counts, number of summary rows and whether a reference comparison was performed |

The full panel has 30 main strata and 21 additional-seed strata. Each reports six metrics for 306 rows. For each metric, the scorer keeps windows with a defined value, normalizes the sampling weights over retained windows within each source and then averages sources equally. TAP uses its original temporal span weights. The additional CMU seeds have six condition-specific rows and one pooled row per view count for each metric. The pooled row reuses those inputs. Do not add it to the total.

The [external comparisons](aggregation.md) require results from all eight methods and use metric-specific intersections. The counts and averages from this single-method run can differ. The controlled-study aggregation also uses different weights.

## Optional trace comparison

For a strict comparison to another run, add `--trace` to the **solver** command and pass `--reference-dir PATH` to the **scorer**. The scoring references in `evaluation_only/` are required in both modes. The optional comparison directory must contain compatible results from a prior run:

- `expected.csv` gives `window_id,run_id,partition_sha256,TP,FP,FN,F1,P,R,WOR,CGR,Coverage`, with blank fields for undefined metrics.
- `formal_states.json` maps each window ID to the corresponding `run_id` and the fields from `comparison_state` in [the trace reader](../tools/_trace.py). These include the selected start, affine maps, objective terms, control settings and the six start signatures.
- `expected_scores.csv` uses the group, metric, count, source and score columns from `scores.csv`.

The comparison checks the canonical partition and recorded order, numerical configuration, exact scores, per-start state and accepted updates. It excludes time and unrecorded trials. It adds `exact_windows.csv`, `differences.csv`, `score_comparison.csv` and `exact_summary.json`. Exit 0 means scoring succeeded and all requested comparisons matched. Exit 1 indicates a difference and exit 2 indicates an invalid input or invocation. Use separate output directories for separate runs.

## Interrupted runs

To resume with the same code and data, confirm the original process has exited and preserve any incomplete output directory outside the runs folder for diagnosis. Use the same trace setting, worker count or fewer workers. For a run without traces:

```bash
python -B -m orpga panel --panel data/panel3653 --runs runs3653 --workers 4 --reserve-gib 3.125 --resume
```

Each process uses one numerical thread. The solver limits each window to 1,800 seconds and allows 20 seconds for termination. The command reserves 3.125 GiB plus 96 MiB per active worker. When storage or a solver error interrupts execution, inspect the corresponding solver log before resuming.

# Controlled experiments on 800 windows

This study starts from **unlabeled 2D point coordinates**. The data package supplies `data/panel3653/panel800.csv` and the associated files in `observations/` and `evaluation_only/`. The 800 rows select from the same coordinate files as the main experiment. Only scoring opens the evaluation references. All commands below run from the repository root after installation.

## Run a single window

Use this small real input to check bank generation, all 21 optimization or selection settings and scoring. The example writes six starting states, a decision for each distinct setting and one CSV with 21 rows. Keep this single-window output separate from a full study.

```bash
window=instance_bda6608a68dac074f0dcd6d6
python -B -m experiments.controlled bank --window "$window" --bank smoke/bank
python -B -m experiments.controlled run --window "$window" --bank smoke/bank --runs smoke/runs
python -B -m experiments.controlled score --window "$window" --runs smoke/runs --out smoke/scored
```

## Reproduce all three tables and Figure 4

```bash
python -B -m experiments.controlled bank --bank bank --workers 4
python -B -m experiments.controlled run --bank bank --runs controlled --workers 4
python -B -m experiments.controlled score --runs controlled --out scored
python -B -m experiments.controlled aggregate --windows scored/windows.csv --out tables
python -B -m experiments.plot_sensitivity tables/table_a5.csv figures
```

`--workers` defaults to one. Each worker uses a single numerical thread. Set `--panel` on bank, run and score if you extracted the data at a different location. The panel path must contain `panel800.csv`, `observations/` and `evaluation_only/`. Use a fresh bank and run directory for an independent experiment. The bank and run steps protect existing files against overwriting. Scoring and aggregation write their tables to the requested output directory.

The default `--study all` shares repeated configurations across the following studies. To request a single study, supply the same `--study` option to run, score and aggregate. A bank can be used for several studies. Use distinct run directories if you launch them separately.

| Paper result | Study option | Display rows | Output |
|---|---|---:|---|
| Table 3, objective and solver | `--study ablation` | 4 | `table3.csv` |
| Table A.4, components | `--study components` | 8 | `table_a4.csv` |
| Table A.5, sensitivity | `--study sensitivity` | 14 | `table_a5.csv` |
| Figure 4 | Render Table A.5 | Two curves per axis | `Figure_4.pdf` and `Figure_4.png` |

Table 3 and Table A.4 share the full method and the initial-selection result. Table A.5 has 13 distinct settings. The two default entries reuse the full method, and the zero structural weight reuses the corresponding component row. Across the three tables, 21 configurations produce 16,800 decisions and 100,800 evaluated starts.

## Read the settings

Each window uses the same six starts throughout the comparison. The bank stores each complete partition, the initial affine maps, the pairwise profiles and the default configuration. Changing the objective triggers a fresh evaluation of those states. The solver seed is 2026111831. The target score selects the output before evaluation against the reference.

The zero-score alternative consists of all singletons and identity maps. The solver keeps it available independently while each search starts at the supplied state, including negative-scoring starts. A stored state changes only when the objective gain exceeds 1e-9. The six starts compete in order against zero with a 1e-8 threshold. A null selected slot records the zero alternative. Enabled stages use up to three rounds, eight anchors per round, 16 neighbors per other view and 40 affine-solver iterations. Each local edit must improve the complete objective by more than 1e-8.

| Setting | Change relative to the full method |
|---|---|
| `full` | Student-t densities with four degrees of freedom, kappa 0.50, structural weight 0.15 and joint refinement |
| `base_refine` | Gaussian group and background densities, structural weight zero and kappa zero |
| `base_initial` | Basic Gaussian objective, with refinement disabled |
| `initial` | Score the shared initial states under the full objective, with refinement disabled |
| `gaussian` | Substitute covariance-matched Gaussian densities for both group and background terms while retaining both weights |
| `no_kappa` | Set the common opportunity and activity scale to zero |
| `no_structure` | Set the cross-group structural weight to zero |
| `fixed` | Allow all membership edits with the initial maps fixed |
| `geometry` | Allow affine refinement with each start's partition fixed |
| `monotone` | Allow affine updates and unions of view-disjoint groups only |

The group-count cost with prior 0.7, affine Jacobian and affine regularizer with coefficient 0.2 remain active. Table A.4 reports six binary flags. The penalty flag refers to both terms scaled by kappa. A singleton attachment counts as a merge when the new block is exactly the union of two old blocks. Restrictions apply to the search trajectory. The final selection can still return the zero alternative.

In Table A.5, the structural sweep varies `eta_w` from 0 to 0.30 in steps of 0.05 with kappa fixed at 0.50. The penalty sweep varies `kappa` from 0.25 to 1.00 in steps of 0.125 with eta_w fixed at 0.15. The opportunity and activity coefficients are twice and three times kappa, respectively. Figure 4 marks the shared default with a vertical dashed line and uses a common 0–100% scale. Drawing the figure requires Matplotlib.

## Window selection and averaging

The panel covers 15 strata with a positive reference edge and valid outputs from all eight comparison methods. The study retains 300 previously examined windows. A stratified draw adds 500 windows without replacement from the rest of the 1,678 eligible inputs. The panel was enlarged after the earlier analysis. Selection of the additional IDs uses the strata and previously retained IDs, without loading model scores. The extension uses NumPy 1.26.4, a PCG64 stream and seed 20261221. Oxford at six views was already exhausted. We assigned the remaining 792 positions across the other 14 strata by largest remainder, proportional to the number eligible in each. Retained windows count toward the final allocation. The final IDs in the manifest determine exactly which windows enter the comparisons.

| Dataset and condition | Three views | Four views | Six views | Total |
|---|---:|---:|---:|---:|
| CMU, 40% missing | 19 | 19 | 19 | 57 |
| CMU, six clutter points | 19 | 18 | 18 | 55 |
| TAP-Vid-DAVIS | 203 | 77 | 51 | 331 |
| HPatches | 109 | 109 | 55 | 273 |
| Oxford Affine | 38 | 38 | 8 | 84 |
| All | 388 | 261 | 151 | 800 |

The evaluator computes metrics per window. Within a fixed dataset, condition and view count, it averages windows equally within each video or sequence. It then gives equal weight to sources, conditions, view counts and datasets at successive levels. This controlled comparison uses its own hierarchy, separate from the within-source sampling weights of the external comparison. F1, WOR and coverage are defined on all 800 windows. Complete-group recall averages the CMU and TAP-Vid-DAVIS datasets equally, using their 443 windows. Empty counts outputs with no raw predicted edges. The evaluator keeps those windows in the averages.

Table CSV scores are fractions. Multiply by 100 to report percentages. The empty-window column is a count, and `sensitivity_ranges.csv` uses percentage points. The aggregate step also writes source, condition, view, dataset and overall summaries. Its input `windows.csv` contains one row per (arm, window_id), including dataset, views, condition, scene_or_video, F1, P, R, WOR, Coverage, CGR and raw_edges. Undefined values use empty fields. Aggregation requires a complete study.

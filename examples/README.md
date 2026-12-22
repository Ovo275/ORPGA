# Synthetic inputs

Run `python -B demo.py` from the project root after installing the dependencies. No benchmark download is needed. Select one example with `--case 04_clutter` or keep results in a new directory with `--out demo_run`.

| Case | Views | Construction |
|---|---:|---|
| 01_affine | 3 | Reordered points with affine changes |
| 02_rotation | 3 | A rotated and translated layout |
| 03_missing | 3 | Different missing points in each view |
| 04_clutter | 3 | Two extra background points per view |
| 05_partial_overlap | 4 | Partial visibility and extra points |
| 06_noisy | 4 | Perturbed coordinates |

Each `points.json` contains only unlabeled 2D point coordinates. Each `reference.json` contains identity labels for scoring. Negative labels represent clutter. A demonstration is a small functional example, not a performance benchmark.

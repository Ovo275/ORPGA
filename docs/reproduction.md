# Data and preprocessing

Start with the supplied **unlabeled 2D point coordinates**. Each solver input has just one key, `points`. Evaluation references remain separate. No raw imagery or video is needed. The companion archive expands into `ORPGA/data/panel3653/`. It contains no executable code, predictions, cached initial states or precomputed scores.

| Item in the data directory | Purpose |
|---|---|
| `observations/<window_id>.json` | One array of unlabeled 2D point coordinates per view |
| `evaluation_only/<window_id>.json` | Identity labels and masks or pairwise geometric references |
| `panel.csv` | Window metadata, view order, perturbations, sample weights, point order and file digests for the full inventory |
| `panel800.csv` | The 800 selected rows referencing the same files |
| `sources.csv` | Attribution, source locations and transformations for the four datasets |

The code archive contains corresponding indexes under `manifests/`. The full index lists 3,653 windows. The controlled subset includes 112 CMU, 331 TAP-Vid-DAVIS, 273 HPatches and 84 Oxford windows. See [the controlled study](controlled_study.md) for the 15 strata and [the scoring guide](evaluation.md) for exact definitions. The full inventory includes additional conditions and repeated perturbations that are outside the controlled comparison.

## Source datasets

See [dataset sources and credits](datasets.md) for the four benchmarks, the original HPatches sequence sources and the modifications to each dataset. The [BibTeX file](datasets.bib) provides the citations. The [third-party notices](../THIRD_PARTY_NOTICES.md) explain the licensing scope.

## Reference functions

[point_sets.py](../tools/point_sets.py) is a read-only reference for coordinate preparation. It is not used by the solver or needed to evaluate the supplied inputs. It documents landmark perturbations, visible point selection, coordinate scaling, corner detection, three-pixel geometric matching and point permutations. The reproduction procedure begins with the supplied coordinate files.

TAP and CMU use zero-based frame indices. Oxford and HPatches use one-based image IDs. For the two corner datasets, detect up to 48 Shi–Tomasi corners independently per grayscale image after scaling its longer side to 640 pixels. The detector uses quality level 0.01, minimum spacing 8 and block size 7. The pairwise reference excludes ambiguous endpoints and uses the maximum of the forward and backward transfer distances. It does not imply identity groups across views.

The order of views and of observations within views matters. In each array of `point_order`, position j gives the previous index of the point placed at position j. The manifest stores the exact permutations so that their application only requires the prepared points, their reference and the manifest row. `apply_point_order` is intended for data in the preceding order. The distributed observations and references already have these permutations applied. Do not reorder them a second time. The per-window solver seed is 2026111831.

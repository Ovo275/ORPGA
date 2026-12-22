# Evaluating ORPGA predictions

Run these commands from the project root. The evaluator uses only the Python standard library. It reads saved predictions and paired scoring references and never imports the optimizer.

## Choose a scoring procedure

| Task | Command or guide |
|---|---|
| Score all 3,653 windows with the dataset sampling weights | [Full panel](panel3653.md) |
| Reproduce Table 3, Table A.4, Table A.5 and Figure 4 on 800 windows | [Controlled studies](controlled_study.md) |
| Compute Tables 1, 2 and A.1–A.3 from scores for all eight methods | [External comparison tables](aggregation.md) |

To evaluate one prediction for an input with unlabeled 2D point coordinates, use:

```bash
python -B -m orpga.evaluate --input points.json \
    --prediction prediction.json --reference reference.json
```

The command prints a JSON record. To evaluate one completed window from a panel, replace `WINDOW_ID` with an ID listed in the panel manifest.

```bash
python -B -m orpga.evaluate --panel data/panel3653 --runs runs3653 \
    --window WINDOW_ID --out single_score
```

Omit `--window` to score all entries in a user-supplied `panel.csv` with the controlled-study averaging rule described below. To compare a set of saved scores and canonical partitions, add `--expected path/to/expected.csv`. Use the full-panel command above when the original within-source sampling weights are needed.

## Files and exit codes

- `per_window.csv` contains the canonical partition digest, counts, scores, seed and file digests for each window.
- `by_source.csv`, `by_condition.csv`, `by_view.csv`, `by_dataset.csv` and `overall.csv` show the successive aggregation levels. The `*_defined_windows` columns count the windows with a defined value for that metric.
- `summary.json` contains the overall scores and, if requested, the number of matching partitions and windows with matching counts and metrics.
- `differences.csv` lists every mismatched field. When no comparison was requested or no differences were found, this file contains only a header. Check `compared` in `summary.json` to distinguish the two cases.

Code **0** means scoring succeeded and any requested comparisons passed. Code **1** means the measured results were written and at least one comparison differed. Code **2** indicates an invalid invocation, missing file, non-valid solver status, inconsistent manifest or malformed partition. The panel scorer requires all listed predictions, including every singleton. For an incomplete run, use `--window` to inspect a completed case. Keep reports for different runs in different directories.

## Input contracts

A panel contains `panel.csv`, `observations/WINDOW_ID.json` and `evaluation_only/WINDOW_ID.json`. The manifest specifies `window_id,dataset,scene_or_video,condition,views,input_hash,evaluation_hash`. Hashes refer to the exact file bytes supplied to this scorer. The solver seed defaults to `2026111831` unless a `seed` column specifies another value.

Each input file contains `points`, a list of views, each holding the two-dimensional coordinates of the observed points. Each `runs/WINDOW_ID/prediction.json` contains `status` set to `VALID`, `groups`, `seed` and `input_sha256`. Each group is a list of zero-based `[view, point]` pairs. Each observation must appear exactly once, and a group can contain at most one point per view. Unmatched observations form singleton groups.

The optional `expected.csv` uses `window_id,partition_sha256,TP,FP,FN,P,R,F1,WOR,CGR,Coverage`. It is read after computing the scores. For the digest, sort the observations lexicographically within each group, sort those groups lexicographically, serialize the lists as compact JSON with no whitespace and hash the UTF-8 bytes with SHA-256. This preserves singletons and ignores ordering. Equality of this digest tests group membership only. Counts must match exactly. Scores are checked within an absolute tolerance of `1e-10` in fractional units. A partition mismatch is reported even if the scores are identical.

## Scoring rules

Expand each group into all unordered pairs of members. TP counts predicted reference links, FP counts extra links and FN counts missing links. P is TP divided by predicted links, R is TP divided by reference links, and F1 is `2 TP / (2 TP + FP + FN)`. With positive reference links but no measured predictions, F1 and R are zero and P is undefined. With no reference links, F1 and R are undefined. Scores are fractions from 0 to 1. Undefined scores are blank in CSV and null in JSON.

- **Identity references (CMU and TAP-Vid-DAVIS).** `labels` has one integer per observation. The optional `ignore_mask` removes observations from both the prediction and the reference for scoring. Negative labels are clutter. Each nonnegative label with two or more retained observations defines a group. P is undefined when no reference links exist. CGR measures the fraction of reference groups recovered as exact sets. The denominators for WOR and Coverage include all observations retained by the mask.
- **Geometric references (HPatches and Oxford Affine).** Each block in `pair_reference` contains `views`, `pairs`, `ignored_source_indices` and `ignored_target_indices`. The supplied reference uses a maximum forward and backward reprojection error of three pixels in resized coordinates. The scorer uses the supplied pairs directly. It also accepts the Oxford `pair_references["3"]` map indexed by view pair, for example `"0_1"`. Remove predicted links incident to ambiguous endpoints only within the affected view pair. If predictions remain and the reference has no links, P is zero. Geometric references do not define multiview identity groups, so CGR is undefined. WOR and Coverage use the full observation count.
- **WOR** counts distinct observations touching at least one incorrect measured link, divided by the applicable observation count. **Coverage** counts distinct observations touching any measured link, divided by the same denominator. `empty_output` means the predicted partition contains only singletons. `empty_after_exclusion` means no predicted links remain after evaluation masks.

## Controlled-study aggregation

For each metric, average windows within each source, condition, view count and dataset. Then average sources equally within each condition, conditions equally within each view count, view counts equally within each dataset and finally datasets equally. Omit undefined values at each level and retain defined zeros. Sum empty-output counts. In the 800-window controlled study, CGR covers 443 windows and gives equal weight to CMU and TAP-Vid-DAVIS. The other 357 windows use pairwise geometric references.

## Test the metric definitions

```bash
python -B -m unittest discover -s tests -p test_evaluate.py -v
```

The tests cover masking, singletons, invalid partitions, empty references, per-pair ambiguity, both geometric reference formats, hierarchical weighting and comparison exit codes.

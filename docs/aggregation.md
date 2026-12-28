# Aggregating saved comparison results

For ORPGA-only full-panel reproduction, see [the 3,653-window guide](panel3653.md). The eight-method comparison needs a separate authorized score file. Its shared-input subsets and denominators can differ from the full ORPGA panel.

This standard-library utility computes Tables 1–3 and S1–S6 from per-method scores. It reads one record per input and method. It neither imports an optimizer nor creates a prediction. Supply your own CSV or gzip-compressed CSV with scores from all eight methods.

Run both commands from the repository root.

```bash
python -B -m evaluation.aggregate --input windows.csv.gz --out tables
python -B -m unittest discover -s tests -p test_tables.py
```

Use a separate output directory for each panel. The script writes to fixed filenames. A partial input gives a partial result. Compare the input counts below before describing a run as the paper comparison.

## Input

Use UTF-8 with a header. The following columns are required.

```csv
cohort,input_id,source_id,dataset,condition,views,method_id,frozen_within_source_weight,applicable,run_status,prediction_valid,F1,F1_defined,P,P_defined,R,R_defined,WOR,WOR_defined,CGR,CGR_defined,Coverage,Coverage_defined
```

| Fields | Meaning |
|---|---|
| `cohort` | `main` for the main inventory or `cmu_repeat` for the two additional perturbation seeds. |
| `input_id`, `source_id` | One globally unique ID per concrete input and a fixed video or sequence ID. A view subset, condition or construction seed change produces a different input ID. |
| `dataset`, `views` | `TAP_Vid_DAVIS`, `Oxford_Affine`, `HPatches` or `CMU_House_Hotel`, and `3`, `4` or `6`. |
| `condition` | `Natural` outside CMU. Use `Original`, `Missing-20%`, `Missing-40%`, `Clutter-3`, `Clutter-6`, `Noise-0.5%diag` or `Noise-1%diag` in CMU. |
| `method_id` | Exactly one row each for `MPT`, `FMGM`, `kwise`, `GREEDA`, `NMGM`, `TMM`, `CPD_CLEAR` and `ORPGA`. |
| `frozen_within_source_weight` | Positive sampling weight from the original window manifest, preferably a rational value such as `1/15`. Use the same value across the eight rows. |
| `applicable`, `run_status`, `prediction_valid` | Input eligibility, recorded status and whether a valid partition was returned. A valid output has both flags true and status `VALID`. A failed attempt has eligibility true, validity false and status `FAILED`. Keep rows for ineligible inputs with both flags false and status `NOT_REGISTERED_STRUCTURAL_OR_INPUT_LIMIT`. |
| Score and definition pairs | Each score is a fraction in [0, 1]. A defined zero is numeric 0 with its definition flag true. For undefined values, leave the field blank or use `NA` or `null`, and set the flag false. Every invalid output has all definition flags false. Use `true` / `false` or `1` / `0` for flags. |

If available, include `input_hash` and `reference_hash`. The script checks that the eight rows agree on them. Use one primary output for each input and method. Exclude alternate attempts, additional solver repeats, pairwise CPD jobs and superseded producer records. CPD + CLEAR contributes one final multiview result per applicable input. The utility expects already evaluated metrics. In particular, do not infer window F1 from averaged precision and recall.

For identity references, a nonempty true edge set with an empty prediction gives F1 and R of zero, with P undefined. Without a true edge, F1, R and P are undefined. In the geometric protocol, P can be defined even without a true edge. CGR is undefined for geometric inputs. WOR and Coverage retain the denominators set by the corresponding evaluator.

## Sampling weights and common inputs

1. Group inputs by cohort, dataset, view count and condition. For each metric, form each method's set of eligible inputs with valid predictions and defined scores. Intersect these eight sets to form that metric's common set.
2. In each contributing source, normalize the sampling weights **over retained inputs only**. Sum the weighted per-window scores. Average the resulting source means equally. A source with no defined score contributes no term. This is a macro average, so the sum of all edge counts is insufficient to recover it.
3. Use the TAP stratification weights from [the full manifest](../manifests/window_index.csv). Each weight is the source population share in a temporal span stratum divided by the sample count in that stratum. Preserve the rational numerator and denominator for each ID.
4. In Table S6 the cohort contains 20 parent windows per view count, ten per sequence, under six perturbations and two additional seeds per perturbation. Filter every input by the same metric-specific rule, pool the retained perturbation instances **within each sequence**, then give House and Hotel equal mass. The row called `All perturbations` is derived from the individual perturbation records. Do not count those rows twice.

## Output and coverage checks

- `common.csv` and `full.csv` provide the shared and method-specific results, respectively. Each row gives the total plan, that method's eligible and valid counts, the joint valid count, the actual metric denominator `N`, source count and list, the score and the displayed percentage. The ID fingerprint is SHA-256 of lexicographically sorted input IDs encoded as UTF-8 and joined by line feeds with no trailing line feed.
- `denominators.csv` lists common eligibility, valid outputs, source counts and metric-specific denominators by block. `tap_full.csv` extracts the full per-method TAP results for auditing. For Table 4, Table S7 (components), Table S8 (sensitivity) and Figure 4, see the [controlled study](controlled_study.md).
- `table_1.csv`, `table_2.csv`, `table_A1.csv`, `table_A2.csv` and `table_A3.csv` contain the display values. Each row groups the three view counts in manuscript order. `--` denotes an undefined value. Rankings use distinct displayed percentages within a condition, view count and metric. A tied best or second-best value receives the same style. WOR is minimized. The `bold` and `underline` fields list the corresponding column names. Coverage is descriptive.
- The full main inventory includes 240 CMU noise inputs beyond the five reported main CMU conditions. The reported main comparison covers 2,693 input instances, with 2,037 valid for all eight methods. The full inventory has 2,277 common valid inputs out of 2,933. The repeat cohort adds 720 perturbation instances separately.

| Table | Condition | Common valid inputs for 3 / 4 / 6 views |
|---|---|---|
| 1, S1 | TAP-Vid-DAVIS | 427 / 163 / 108 |
| 2, S2 | Oxford Affine | 80 / 80 / 8 |
| 2, S2 | HPatches | 230 / 230 / 115 |
| 3, S3 | CMU Clutter-3 | 40 / 40 / 40 |
| 3, S3 | CMU Clutter-6 | 40 / 39 / 39 |
| S4 | CMU Original | 40 / 40 / 40 |
| S5 | CMU Missing-20% | 39 / 39 / 40 |
| S5 | CMU Missing-40% | 40 / 40 / 40 |
| S6 | CMU additional seeds | 239 / 239 / 238 |

The three-view precision denominators in Tables S1 and S2 are 410, 79 and 227 in the dataset order above. Three-view HPatches F1 and recall each cover 229 inputs. Four- and six-view TAP subsets differ from each other and from the three-view subset, so changes across view counts can reflect sample composition. The 800-window controlled panel averages windows equally within a source.

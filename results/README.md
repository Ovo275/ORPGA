# Aggregated paper results

| File | Paper result | Rows or panels |
|---|---|---:|
| [table3.csv](table3.csv) | Table 4 · Objective and solver ablation | 4 |
| [table_a4.csv](table_a4.csv) | Table S7 · Component ablations | 8 |
| [table_a5.csv](table_a5.csv) | Table S8 · Parameter sensitivity | 14 |
| [Figure_4.pdf](Figure_4.pdf) | Figure 4 · Mean F1 and WOR from Table S8 | Two panels |

All results use the same 800 windows. The CSV filenames retain their original numbering. Scores are fractions stored at full precision. Multiply them by 100 for percentages. The `empty` column counts windows with no predicted edges.

The `full` rows in Table 4 and Table S7 correspond to both default settings in Table S8. The penalty switch in Table S7 controls the opportunity and activity penalties together.

After installing Matplotlib, run `python -B -m experiments.plot_sensitivity results/table_a5.csv figures` to draw Figure 4. The [controlled study](../docs/controlled_study.md) explains how to regenerate the tables from points. Only this plotting shortcut reads the reference table.

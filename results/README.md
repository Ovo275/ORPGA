# Aggregated paper results

| File | Scope | Rows |
|---|---|---:|
| [table3.csv](table3.csv) | Objective and refinement | 4 |
| [table_a4.csv](table_a4.csv) | Component ablation | 8 |
| [table_a5.csv](table_a5.csv) | Parameter sensitivity | 14 |
| [Figure_4.pdf](Figure_4.pdf) | Vector rendering of Table A.5 | Two panels |

The results use the same 800 windows. Values are fractions, with full precision retained for plotting. Multiply by 100 for percentages. The last column counts empty predictions. The `full` row is shared across all tables. The two default positions in Table A.5 are the same setting. Table A.4 turns the two penalties on or off together.

After installing Matplotlib, run `python -B -m experiments.plot_sensitivity results/table_a5.csv figures` to draw Figure 4. The [controlled study](../docs/controlled_study.md) explains how to regenerate the tables from points. Only this plotting shortcut reads the reference table.

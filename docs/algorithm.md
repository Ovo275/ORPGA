# How ORPGA works

The solver receives unlabeled 2D point coordinates. It returns a partition of all observations and a shared affine map for each view. A group contains at most one observation from a given view. A singleton is an unmatched observation. View zero fixes the coordinate frame.

## Source guide

Paths below are relative to [the Python package](../orpga).

| Task | Source |
|---|---|
| Read the observation file, solve and validate the partition | [Single-window entry](../orpga/_solve.py) |
| Compute the six initial states and choose the final result | [Multi-start solver](../orpga/_engine/multistart.py) |
| Build Strong and GREEDA proposals | [Initializers](../orpga/_engine/baseline_frontends.py) |
| Score a partition and the affine maps | [Group model](../orpga/_engine/group_model.py), [structural terms](../orpga/_engine/role_separated_objective.py), [penalties](../orpga/_engine/penalized_model.py) |
| Rank anchors, propose edits and verify gains | [Partition search](../orpga/_engine/partition_search.py), [edit operators](../orpga/_engine/partition_edits.py) |
| Refine shared affine maps | [Density model](../orpga/_engine/density_model.py) |
| Score saved predictions against separate references | [Evaluator](../orpga/evaluate.py) |

## Search and selection

The six starts use affine CPD, coordinate assignment, Strong, a normalized-similarity initializer and two separate permutations of a common GREEDA partition. See [initialization](initialization.md) for their order and implementation.

The default objective contrasts covariance-matched Student-t group and background densities with four degrees of freedom, includes a signed structural term with weight 0.15 and subtracts the group-count, opportunity, activity and affine penalties. The common scale is 0.50, giving opportunity and activity coefficients of 1 and 1.5. The group-count cost per active group is −log(0.7) and the affine regularizer has coefficient 0.2.

Each start is refined for up to three rounds. Geometric conflicts rank up to eight anchors per round. At most 16 neighbors per other view enter the local search for each anchor. A proposal must improve the full objective by more than 1e-8. The affine stage uses up to 40 constrained iterations and tests a fixed sequence of step sizes.

The search keeps the zero-score, all-singleton partition with identity maps available independently of the current state. A start with a negative score can improve. The incumbent within a start is updated for gains greater than 1e-9. Selection across starts requires a gain greater than 1e-8 and keeps the earlier solution in a near tie. These tests apply to every controlled variant.

Use the optional `--trace` flag on a single-window or panel run for the initial states and accepted updates. The [scoring documentation](evaluation.md) explains the evaluation domains. A bounded search does not certify an optimum.

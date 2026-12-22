# Reproducing the external comparisons

The seven comparisons below are optional. The ORPGA entry point does not import this directory. In particular, the external NMGM and GREEDA experiments have their own objectives and settings. Their results cannot be replaced by intermediate ORPGA initializations.

[Registry](../baselines/registry.json) lists upstream revisions, module digests, solver settings and seed roles. The counts below describe the benchmark protocol. Running these comparisons requires the additional dependencies listed for each method.

| Method | What is included | Required separately | Valid / eligible windows |
|---|---|---|---:|
| MP-T | Graph conversion and native output reader | LPMP executable | 3,649 / 3,653 |
| FMGM | Rectangular paper-mode driver and terminal reader | Author utilities and GNU Octave | 3,566 / 3,566 |
| k-wise MGM | Independent implementation | pygmtools 0.6.0 | 3,015 / 3,015 |
| GREEDA | Coordinate conversion and native calls | pylibmgm 1.1.3 | 3,653 / 3,653 |
| NMGM | Independent implementation | Scientific Python | 3,643 / 3,653 |
| TMM | Independent implementation and hard readout | Scientific Python | 3,647 / 3,647 |
| Affine CPD + CLEAR | Posterior reader, assignment and synchronization adapter | Authorized CPD results and CLEAR Python sources | 3,644 / 3,644 |

These are per-method totals across 2,933 main inputs and 720 additional CMU inputs. Eligibility depends on the input requirements of each method. The comparison tables keep the two cohorts separate and use a shared subset for each metric. Additional GREEDA repetitions and CPD pair computations are excluded from the window counts above. Install the native binaries and external source trees separately.

## Installation and input

Use a separate Linux environment for comparisons. Commands assume the repository root and a fresh output directory for each input and run. Keep the supplied source bytes intact, including line endings. The GREEDA and k-wise adapters verify the versions of the local helper modules.

```bash
python3.10 -m venv .venv-comparisons
source .venv-comparisons/bin/activate
python -m pip install numpy==1.26.4 scipy==1.13.1 threadpoolctl==3.5.0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
input=observations.json
mkdir -p out
```

Use the same JSON file of unlabeled 2D point coordinates for every predictor. Its only key is `points`. Each view contains an ordered list of finite `[x, y]` pairs. Preserve view order, empty views, duplicates, original coordinates and original point indices when reading data. If a method cannot process the input, record the reason rather than adjusting the observations. Reference identities and homographies belong exclusively to the separate scoring step. Predictions partition the observations into groups of zero-based `[view, point]` pairs, including singletons.

## MP-T

[Swoboda et al.](https://openaccess.thecvf.com/content_CVPR_2019/papers/Swoboda_A_Convex_Relaxation_for_Multi-Graph_Matching_CVPR_2019_paper.pdf) use a decomposition with cycle tightening. Obtain [LPMP](https://github.com/LPMP/LPMP) separately with its submodules. The recorded checkout is given below. Use an authorized C++17 build with CMake 3.13 or later, Eigen and threads. The executable digest in the registry identifies the reference build. A local rebuild can differ.

```bash
git clone https://github.com/LPMP/LPMP.git external/lpmp
git -C external/lpmp checkout 3bd1f2735be943d874d44e155ccc79e79f55c741
git -C external/lpmp submodule update --init --recursive
cmake -S external/lpmp -B external/lpmp-build -DCMAKE_BUILD_TYPE=Release
cmake --build external/lpmp-build --target multigraph_matching_tightening_mcf
find external/lpmp-build -type f -name multigraph_matching_tightening_mcf
```

Set `binary` to the trusted executable path returned by the build. To inspect graph conversion alone, use `--dd-only` with a separate `--output out/input.dd`.

```bash
sha256sum "$binary"
python -B baselines/mpt.py --input "$input" --output out/mpt.json --binary "$binary"
```

The project adapter removes empty views and maps results back. It uses no edges for a single point, one segment for two distinct points and Delaunay edges otherwise. Unary costs are zero. With `d` the absolute edge-length difference and `D` its maximum over the current graph pair, each orientation costs `-exp(-d/(0.1 D))`. A nonempty set with zero denominator is rejected. Six inputs have just two nonempty views, so they lack three-way tightening constraints.

Use `mpt.py` as the entry. It replaces the default `gaec_KL` template value with `MCF_PS` before launch. Tightening uses interval 50, iteration 300 and fraction 0.05. The LPMP binary used in the paper returns code 1 on success. The Python reader also requires a complete legal primal, parses `not matched` and checks clique closure. Four native crashes were retained as failures.

## FMGM

The [FMGM paper](https://shinyypig.top/2.papers/2023-05-01.fmgm/FMGM.pdf) motivates the rectangular driver. Obtain the [author utilities](https://github.com/shinyypig/fmgm) separately. See the [upstream notice](../baselines/FMGM-MIT.txt) and the seven individual file digests in the registry. Use GNU Octave 10.3 with an available Euclidean `pdist2`, for example via the Octave statistics package. The archived compatibility function is identified by digest and omitted here. A different implementation may change rounding.

```bash
git clone https://github.com/shinyypig/fmgm.git external/fmgm
git -C external/fmgm checkout 58b8708c8c57afb5033a8929b79e78807ffd0837
octave --no-history --no-init-file --no-gui --eval "pkg load statistics; addpath('baselines'); fmgm_iteration_probe('observations.json','out/fmgm-native.json','external','paper',false,100,100)"
python -B baselines/fmgm_terminal.py --input "$input" --native out/fmgm-native.json --output out/fmgm.json
```

The Octave argument must point to the very same observation file as `$input`. Keep the native output paired with that input in its own directory. The terminal reader checks sizes and partition legality and cannot distinguish different coordinate files with equal sizes from native output alone.

Each view must admit a nondegenerate triangulation. The driver saturates `min(n_i)` common slots, selects a minimum-size reference by the full residual, and uses factorized affinities, RRWM and linear assignment. It mixes the gradient and the mass-normalized balanced update with weights 0.2 and 0.8, then normalizes mass before assignment. It checks global and local proposals for a nondecreasing objective. The pair, block and balancing tolerances are `1e-4`, `1e-3` and `1e-5`. Each stage and outer phase retains its 100-step cap. The reader accepts finite legal partitions at convergence or the iteration limit. The comparison contains 2,683 tolerance stops and 883 budget stops. The 3,566 eligible windows comprise 2,572 equal-size and 994 unequal-size cases.

## k-wise MGM

The independent [k-wise implementation](https://doi.org/10.1049/ipr2.13285) uses `k=3`, complete within-view edge features, a NumPy RRWM initializer and linear assignment. The stored mixing coefficient is 0.2. Its complement 0.8 is passed as `alpha` to pygmtools, with `beta=30`, 100 RRWM steps and 20 Sinkhorn steps. The dense workspace bound is 512 MiB.

```bash
python -m pip install pygmtools==0.6.0
sha=$(sha256sum "$input" | cut -d' ' -f1)
python -B baselines/kwise.py --input "$input" --input-sha256 "$sha" --seed 2026112401 --output out/kwise.json
```

The equal-size branch evaluates reference consistency. The rectangular branch uses a saturated minimum-size reference under the project's verified condition of at most two larger views. The check on larger views is a limitation of this implementation. The empty-view projection restores the original view indices. The accepted set consists of 2,572 equal-size, 440 rectangular and three projected cases. The remaining 579 reference-formulation exclusions and 59 edge-domain exclusions must stay separate from solver failures.

## GREEDA

Use the [authors' native optimization package](https://github.com/vislearn/multi-matching-optimization) for the [external GREEDA comparison](https://arxiv.org/abs/2406.18215). Install the matching CPython 3.10 Linux wheel.

```bash
python -m pip install pylibmgm==1.1.3
python -B baselines/greeda.py --input "$input" --output out/greeda.json
```

The adapter applies the sparse coordinate cost convention described for MP-T. The solver draws a random graph order, generates a solution and runs GM-LS, followed by `while swap.search(solution) and local.search(solution)`. The order is saved with the result. The native QAP seed is 42. The C++ graph order uses `std::random_device`, so repeat IDs 1, 2 and 3 identify trials and do not determine that order. Use trial 1 for the comparison tables.

## NMGM

The independent [NMGM implementation](https://doi.org/10.1016/j.patcog.2026.114748) implements the normalized objective and block, merge and virtual-graph updates of Algorithm 1. It uses sparse coordinate graphs, singleton initial identities and descending view size with index tie-breaking. The settings for Eq. (20) are a relative tolerance of `1e-6` and up to 1,000 iterations. Block candidates use mutual maxima and a nondecreasing acceptance rule. The merge stage follows the Matrix2Permutation reading of [Maset et al.](https://openaccess.thecvf.com/content_ICCV_2017/papers/Maset_Practical_and_Efficient_ICCV_2017_paper.pdf), using row or column maxima with greedy exclusion of shared nodes. It has no additional objective gate. Inner passes and outer rounds are capped at 100 each.

```bash
python -B baselines/nmgm.py --input "$input" --output out/nmgm.json
```

Read the JSON status even if the process exits normally. Valid completion requires `NO_FEASIBLE_MERGE` without numerical failure. The study recorded ten `OUTER_LIMIT` terminals. Repeated discrete groups alone do not establish convergence.

## TMM

The independent [TMM implementation](https://eprints.whiterose.ac.uk/id/eprint/134407/1/1-s2.0-S1361841517301810-main.pdf) uses a single-resolution 2D model. It centers each view and scales by a common median RMS radius. The component count is the largest observed view size. Seeded k-means++ initializes a shared mixture. The fit updates proper similarity transforms, Student-t posteriors, shared variance, means and degrees of freedom. The positive root of Eq. (8) uses an expanding bracket and Brent's method. The relative mean-shape tolerance is `1e-3` with up to 300 iterations.

```bash
python -B baselines/tmm.py --input "$input" --seed 2026111831 --output out/tmm.json
```

The project converts soft posteriors to a partial linear assignment independently in each view. Only posterior values strictly above 0.5 can yield real assignments. Unmatched observations remain singletons. This readout is separate from fitting the mixture. Six windows were outside the applicable domain.

## Affine CPD + CLEAR

This is a composed baseline. The [affine CPD](https://doi.org/10.1109/TPAMI.2010.46) front end requires a separate authorized copy of the NumPy translation of CPD 2.1 or its exact saved posteriors. This package cannot reconstruct that front end from coordinates alone. The registry lists the required revision and source digest. A replacement library needs separate validation and a distinct version.

For each pair `i < j`, view `i` is fixed and `j` moves. The reference procedure uses separate RMS normalization, outlier weight 0.1, 150 iterations, tolerance `1e-5`, a variance floor of ten machine epsilons and no fast Gauss transform. The optional correspondence posterior uses the final transformed points with the pre-update variance from the last step plus 0.001. Its rows index moving points and its columns index fixed points. The study used 27,530 distinct eligible pair jobs for 27,531 pair uses. There were also 324 unavailable pair blocks.

Obtain [CLEAR](https://github.com/mit-acl/clear) separately. The readout loads trusted pinned `util.py` and the `CLEAR` function from `CLEAR.py`, skipping the standalone demo. Preserve source line endings. See the [CLEAR paper](https://doi.org/10.1109/TRO.2020.3002432).

```bash
git clone https://github.com/mit-acl/clear.git external/clear
git -C external/clear checkout ead007b5f1195efd637d8143ef33cb9963fa4378
python -B baselines/cpd_clear_readout.py --input "$input" --bundle out/posteriors.json --clear-dir external/clear/CLEAR_Python --output out/clear.json
```

The bundle must contain the SHA-256 of the input file as `input_sha256` and a `pairs` list covering all unordered view pairs exactly once.

* Every item carries `ij`, `state` and `method_input_sha256`. To compute the pair digest, hash the bytes of `json.dumps({"points":[points[i],points[j]]}, ensure_ascii=True, separators=(",",":"), allow_nan=False).encode()`.
* A `STRUCTURAL_UNSUPPORTED` pair contributes a zero block. At least one admissible pair must exist. An interrupted or failed run cannot be represented as a structural exclusion.
* A `VALID` item additionally carries `run_id`, `source_sha256` for the specified CPD entry, `native_json_hex` for its original output bytes and `native_sha256` for those bytes. The decoded native object contains `native_pair_correspondence_posteriors`, `pairs`, `native_moving_to_fixed_zero_based`, `native_termination` and `iterations`. The stored directed matches must equal the posterior row maxima.

The reader transposes the posterior, solves a partial assignment with zero-reward dummy columns and accepts probabilities strictly above 0.5. The symmetric matrix has identity self-blocks. The author call uses `numObj=None`. Clique closure and within-view distinctness are checked on the final groups.

## Scoring and aggregation

Keep the raw prediction and run the [independent evaluator](evaluation.md) separately. The following example uses MP-T. Substitute the corresponding raw file and seed or marker from the registry for another method. Use `1` for the main GREEDA trial and `2026112401` for k-wise MGM. The others use `2026111831`.

```bash
python -B baselines/to_evaluator.py --input "$input" --raw out/mpt.json --output out/mpt-score.json --seed 2026111831
python -B -m orpga.evaluate --input "$input" --prediction out/mpt-score.json --reference reference.json
```

The converter checks the status, input digest and any supplied seed. It preserves all predicted groups. Keep unsupported inputs, solver failures, undefined metrics and valid zero scores distinct. For aggregate tables, join the per-window scores and statuses to the input manifest using the [aggregation schema](aggregation.md). Use `kwise` for the table method ID of the `KWISE` registry entry. CPD pair jobs have no separate row in the multiview table.

```bash
python -B -m evaluation.aggregate --input windows.csv.gz --out tables
```

# Third-party notices and attribution

This document describes the sources used by the ORPGA implementation, its optional comparison adapters and its data preparation tools. See [LICENSE](LICENSE) for the project license. The notices and licenses of third-party components remain applicable to those components.

## The six starting states

The ORPGA solver accepts unlabeled 2D point coordinates. It generates all six starting states during a normal solve. No external comparison results are required.

- **Affine CPD.** Start 1 uses [pycpd 2.0.0](https://pypi.org/project/pycpd/2.0.0/), an implementation of [Coherent Point Drift](https://arxiv.org/abs/0905.2635). The local subclass corrects the matrix transpose in the quadratic trace used by the stopping objective and updates the objective change accordingly. It retains the upstream transformation and variance updates. See the [upstream project](https://github.com/siavashk/pycpd) and the [MIT notice](docs/notices/pycpd-MIT.txt).
- **Coordinate assignment.** Start 2 uses SciPy's linear assignment solver on centered coordinates and a local routine to assemble a partition.
- **Strong.** Start 3 includes the authors' Strong implementation, which builds on [Dual Supporting Matching](https://doi.org/10.1016/j.aei.2025.103485) and its [published source](https://github.com/LANGZHIZHEN/Dual-Supporting-Matching/tree/563cbcf5ba0816dbf61f138cd3200bf34f18d2bb). Four bundled modules construct neighborhood graphs, compare triangles, filter candidate matches and expand neighborhood support. The triangle comparison routines retain code from the earlier implementation. Strong estimates the transformations it uses from the input point sets.
- **Normalized similarity.** Start 4 uses the authors' own implementation based on [partial multi-graph matching via normalized similarity](https://doi.org/10.1016/j.patcog.2026.114748). The external NMGM comparison uses a separate implementation with different update and stopping rules.
- **GREEDA.** The initialization procedure imports [pylibmgm 1.1.3](https://pypi.org/project/pylibmgm/1.1.3/) in the solver process. It constructs native graph models and calls the sequential generator and local search routines. ORPGA obtains starts 5 and 6 by applying two separate within-view permutations to the resulting partition. See the [method](https://arxiv.org/abs/2406.18215) and the [upstream project](https://github.com/vislearn/multi-matching-optimization). The library is a required runtime dependency for the six-start solver, even when no external comparisons are run.

## Software licenses

The upstream multi-matching project distributes its code under the [GNU General Public License, version 3](https://github.com/vislearn/multi-matching-optimization/blob/bd432ae5053c4fcf884728f7203810a9928bad03/LICENSE). Its [third-party notices](https://github.com/vislearn/multi-matching-optimization/blob/bd432ae5053c4fcf884728f7203810a9928bad03/LICENSE-3RD-PARTY.txt) cover modified QPBO (GPLv3), modified libmpopt (MIT) and additional dependencies. ORPGA installs the library separately. This source package contains no compiled multi-matching extension or upstream binary distribution.

The [environment guide](environment/README.md) lists installation instructions and version constraints for NumPy, SciPy, OpenCV, Numba, llvmlite, NetworkX, threadpoolctl and the other runtime packages. See the licenses supplied with the installed versions, including their bundled numerical libraries. Anyone redistributing third-party code or binaries should consult the applicable license terms, including notice and source obligations.

## Optional external comparisons

The [comparison guide](docs/baselines.md) describes the following methods and their inputs. The ORPGA entry point does not run these experiments.

- **MP-T** requires a separate [LPMP](https://github.com/LPMP/LPMP) build with its upstream dependencies.
- **FMGM** includes an adapted experiment driver. Retain the [MIT notice](baselines/FMGM-MIT.txt) from [the authors' project](https://github.com/shinyypig/fmgm). Obtain the remaining upstream utilities and a compatible Octave environment separately.
- **GREEDA** uses the same [pylibmgm distribution](https://pypi.org/project/pylibmgm/1.1.3/) as the initializer, with its own comparison settings.
- **k-wise MGM** uses a local implementation based on the [paper](https://doi.org/10.1049/ipr2.13285) and the RRWM routine from [pygmtools](https://pypi.org/project/pygmtools/0.6.0/).
- **NMGM** and **TMM** use local implementations of [normalized-similarity matching](https://doi.org/10.1016/j.patcog.2026.114748) and [Student-t mixture registration](https://doi.org/10.1016/j.media.2017.11.012), respectively.
- **Affine CPD + CLEAR** requires a separately obtained [CLEAR implementation](https://github.com/mit-acl/clear) and compatible posteriors from the [affine CPD](https://doi.org/10.1109/TPAMI.2010.46) comparison front end. The source package does not include that front end. The pycpd initializer does not reproduce those comparison posteriors.

## Benchmark data

The software license does not cover benchmark data. The [dataset credits](docs/datasets.md) identify the original authors, source files, changes made for ORPGA and relevant terms. The [BibTeX file](docs/datasets.bib) includes the original benchmark papers and sequence credits.

- The CMU House and Hotel annotations were obtained through [IA-GM](https://github.com/CMACH508/2021-IA-GM#cmu-househotel-dataset).
- TAP-Vid annotations are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Copyright 2022-2026 Google LLC. See the [provider's notice and disclaimer](https://github.com/google-deepmind/tapnet#license-and-disclaimer). ORPGA selects frames, converts tracks to pixel coordinates and reorders observations.
- HPatches retains its [MIT notice](docs/notices/HPatches-MIT.txt). See the [original sequence sources](manifests/hpatches_sources.csv).
- ORPGA detects corners and computes its own pairwise reference indices for [Oxford Affine](https://www.robots.ox.ac.uk/~vgg/research/affine/) and HPatches.

No original images, video files or homography matrices are distributed.

# ORPGA datasets and citations

The four benchmarks provide **3,653 windows** of unlabeled 2D point coordinates. The 800-window study selects a subset of those same windows. Cite the sources for the datasets you use. The keys below refer to [datasets.bib](datasets.bib).

| Benchmark | Full inventory | Controlled subset | Primary citation | Additional credit |
|---|---:|---:|---|---|
| CMU House and Hotel | 1,560 | 112 | [Caetano et al., 2009](https://doi.org/10.1109/TPAMI.2009.28) | [IA-GM, 2021](https://doi.org/10.1609/aaai.v35i4.16461) |
| TAP-Vid-DAVIS | 1,350 | 331 | [Doersch et al., 2022](https://proceedings.neurips.cc/paper_files/paper/2022/hash/58168e8a92994655d6da3939e7cc0918-Abstract-Datasets_and_Benchmarks.html) | [DAVIS 2017](https://arxiv.org/abs/1704.00675) and [DAVIS 2016](https://doi.org/10.1109/CVPR.2016.85) |
| HPatches | 575 | 273 | [Balntas et al., 2017](https://doi.org/10.1109/CVPR.2017.410) | [Sequence credits](../manifests/hpatches_sources.csv) |
| Oxford Affine | 168 | 84 | [Mikolajczyk et al., 2005](https://doi.org/10.1007/s11263-005-3848-x) | [Mikolajczyk and Schmid, 2005](https://doi.org/10.1109/TPAMI.2005.188) |
| **Total** | **3,653** | **800** | | |

See the [data guide](reproduction.md) for the input and evaluation formats and the [controlled study](controlled_study.md) for the sampling procedure.

The code license applies to the software. Each source retains its own terms. The archive contains no original images, videos, descriptors or homography matrices. The [source list](../manifests/sources.csv) records where the data came from and how ORPGA transformed them.

## CMU House and Hotel

Use `caetano2009learning` for *Learning Graph Matching* and `zhao2021ia` for *IA-GM*, the source of the landmark files. The [House and Hotel directory](https://github.com/CMACH508/2021-IA-GM/tree/5d4b8ea5f8bba52622a0db7906d66ff830c652bc/data/Cmu-hotel-house) identifies the exact version used. See also the [original authors' data archive](https://cseweb.ucsd.edu/~jmcauley/datasets/) and [IA-GM citation instructions](https://github.com/CMACH508/2021-IA-GM#cmu-househotel-dataset).

The original condition preserves the 30 landmark positions in each selected frame and changes the point order. Other conditions remove observations, add coordinate noise or insert clutter. The references retain landmark identities and evaluation masks. Of the 1,560 windows, 840 belong to the main cohort and 720 use additional perturbation seeds. The two cohorts are scored separately.

We found no explicit redistribution license for these landmark annotations in the linked sources. ORPGA grants no additional rights to those annotations.

## TAP-Vid-DAVIS

Use `doersch2022tapvid` for the tracks and `ponttuset2017davis` for the underlying DAVIS 2017 validation split. The original DAVIS benchmark is `perazzi2016benchmark`. See [TAP-Vid](https://github.com/google-deepmind/tapnet/blob/main/tapnet/tapvid/README.md) and [DAVIS](https://davischallenge.org/).

ORPGA selects frames from 30 videos, converts visible tracks to pixel coordinates and reorders the observations. Track IDs and evaluation masks remain separate from solver inputs.

The [TAP-Vid annotations](https://github.com/google-deepmind/tapnet#license-and-disclaimer) are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Copyright 2022-2026 Google LLC. Retain the credit, license link and description of changes. See the [provider's license and disclaimer](https://github.com/google-deepmind/tapnet#license-and-disclaimer). The DAVIS videos have their own terms.

## HPatches

Use `balntas2017hpatches` for the [full image sequences](https://github.com/hpatches/hpatches-dataset#full-image-sequences). ORPGA uses 115 sequences, with five windows per sequence. The [dataset card](https://huggingface.co/datasets/vbalnt/hpatches) lists MIT. The [MIT notice](notices/HPatches-MIT.txt) retains the HPatches copyright and license text.

The authors request credit for earlier sources. The [sequence index](../manifests/hpatches_sources.csv) maps each included sequence to its source and citation keys using the [authors' attribution list](https://github.com/hpatches/hpatches-dataset/blob/master/references.txt). Some scenes also occur in Oxford material.

| Source | Sequences used | Citation key for the source |
|---|---:|---|
| First introduced in HPatches | 52 | `balntas2017hpatches` |
| AMOS | 33 | `jacobs2007consistent` |
| DTU | 12 | `aanaes2012interesting` |
| Oxford | 10 | `mikolajczyk2005performance` |
| Hannover | 5 | `cordes2011increasing` |
| PHOS | 2 | `vonikakis2012improving` |
| ASIFT | 1 | `yu2011asift` |

## Oxford Affine

Use `mikolajczyk2005comparison` and `mikolajczyk2005performance` for the [Affine Covariant Features benchmark](https://www.robots.ox.ac.uk/~vgg/research/affine/). It contains eight sequences, `bark`, `bikes`, `boat`, `graf`, `leuven`, `trees`, `ubc` and `wall`. ORPGA evaluates 21 view combinations per sequence. The source page does not specify a separate redistribution license for derived coordinates.

## Geometry-based evaluation for HPatches and Oxford Affine

ORPGA scales each grayscale image to 640 pixels on its longer side and detects up to 48 Shi–Tomasi corners independently in each view. It uses the source homographies to compute pairwise matches at a three-pixel transfer threshold and excludes ambiguous endpoints. The evaluation files contain correspondence indices and exclusions. These pairwise references do not define identities across all views.

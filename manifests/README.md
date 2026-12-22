# Window indexes

The full inventory is indexed in `window_index.csv`. The 800-window subset is indexed in `panel800.csv`. These files contain IDs, point ordering, sampling metadata and input digests. They contain no point coordinates or scoring references.

The [controlled study](../docs/controlled_study.md) used a stratified sample of 800 with 300 retained IDs and 500 additional draws without replacement. The field `retained` in `sampling_frame.csv` marks the previously selected IDs. The file includes all 1,678 eligible IDs in the 15 strata. To reproduce this extension given the retained IDs, run `python -B -m tools.reproduce_selection` from the repository root with NumPy 1.26.4. This uses no prediction or score file.

[sources.csv](sources.csv) lists the four benchmarks, processing steps, citation keys and terms. [hpatches_sources.csv](hpatches_sources.csv) maps each included HPatches sequence to the sources credited by the authors. The keys refer to [datasets.bib](../docs/datasets.bib).

# Third-party data and attribution

This repository contains research artifacts generated from public simulated
DiTEC-WDN aggregate pressure data and original artificial graph/demo cases.
Source: H. Truong, A. Tello, A. Lazovik, V. Degeler (2025),
*DiTEC-WDN: A Large-Scale Dataset of Hydraulic Scenarios across Multiple Water
Distribution Networks*, Scientific Data 12, 1733.
DOI: https://doi.org/10.1038/s41597-025-06026-0
Dataset: https://huggingface.co/datasets/rugds/ditec-wdn
Source revision: 9a30ccd6309c03f524c0a4b5f5e6eb10b8b577c9.
License: Creative Commons Attribution 4.0 International
(https://creativecommons.org/licenses/by/4.0/).

The aggregate data is modified: deterministic observed/hidden pressure
summaries, scenario/time labels and aggregate targets; it does not redistribute
raw junction pressure arrays, coordinates, connectivity or operating data.
Source data and reproduction are described in docs/PHASE2_DATASET_CARD.md
and docs/PHASE3_VALIDATION.md. The MIT software license does not replace
the original dataset license.

WNTR and EPANET are used as independent open-source simulation dependencies.
Do not claim that their developers endorse this project. Third-party software
retains its original licenses; dependencies are installed separately.

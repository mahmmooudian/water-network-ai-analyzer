# Water Network AI Analyzer V2

### Hydraulic Intelligence Research Workbench · Phase 3 Scientific Validation

> **Status: development checkpoint (2.0.0a9).** The canonical runtime is modular; a separate public benchmark and leakage-aware evaluation path have been implemented. This is an offline research application, not a controller, verified hydraulic optimization system, or field-certified decision aid.

**Author:** Amir Mohammad Mahmoudian
**Baseline:** v1 repository commit `8dab7d7e61344fde53101f5a8055da11b15b3741`

## Motivation

The first version integrates multioutput XGBoost pressure surrogates, training-local preprocessing, a reproducible synthetic smoke test, a legacy surrogate search experiment, and independent WNTR/EPANET simulation. V2 improves the reliability and scientific evidence of the system incrementally rather than asserting unverified model superiority.

The [Phase 0 review](docs/V2_ARCHITECTURE_REVIEW.md) compares established hydraulic platforms and recent scientific work and establishes acceptance gates. The original documentation is preserved as a [V1 baseline reference](docs/V1_README.md).

## Canonical architecture

```text
water_network_ai/
  contracts.py       Explicit configuration, data and result contracts
  validation.py      Strict shape, finite-value and missing-evidence validation
  data.py            CSV ingestion and schema inference
  preprocessing.py   Training-local IQR clipping
  models.py          Canonical regression service, trusted artifact persistence
  optimization.py    Legacy surrogate experiment (unverified)
  hydraulics.py      Independent offline WNTR/EPANET adapter
  plots.py           Analysis plots
  desktop.py         Existing Tkinter adapter
  cli.py             Application entry point and reproducible synthetic smoke test
```

The old duplicate modular source is preserved in `legacy/v1_modular/` for reference only. The original V1 commit and main branch are untouched during the Phase 3 checkpoint. `main.py` is a thin compatibility entry point.

## Install and run

Create an isolated virtual environment with Python 3.11–3.13.

```bash
python -m pip install ".[desktop,hydraulics]"
python main.py --smoke-test
python -m water_network_ai --smoke-test
python -m unittest discover -s tests -v
```

Tk support is an OS-level optional prerequisite for the legacy desktop interface. To run that interface:

```bash
python -m water_network_ai --log-file water_network_analyzer.log
```

For exact replication of the **measured Linux CPython 3.12 CPU environment** (including the CPU-specific XGBoost wheel):

```bash
python -m pip install -r requirements-cpu-tested.txt
python -m pip install --no-deps .
```

The wheel package was built and tested locally; platform-specific Windows validation remains future work. The tested lock is platform-specific and not asserted as a verified Windows install.

## Numerical evidence contracts

- Duplicate and empty input headers, overlapping feature/target names, missing labels and malformed matrices are checked explicitly.
- A non-finite or incorrectly shaped required predictor result raises an exception: it cannot silently switch off critical-pressure evidence.
- Exports validate names and dimensions and carry `SURROGATE_ONLY_UNVERIFIED`. A finite surrogate score is not a hydraulic feasibility certificate.
- Model deserialization is restricted to explicitly trusted local joblib artifacts.
- Independent simulator work files are isolated; empty or non-finite results and unresolved requested series are rejected. The small simulated network used in tests is entirely synthetic.

## Validation

`tests/test_core.py` preserves the original tests. `tests/test_foundation.py` adds regression tests for observed V1 failures, model persistence, package imports, shape and finite validation, and an isolated synthetic network simulator exercise. See [Phase 1 validation](docs/PHASE1_VALIDATION.md) for measured results and limitations.

## Scientific boundaries

- The existing baseline still uses randomized holdout and shuffled cross-validation. A separate frozen scenario- and network-group benchmark is implemented in Phase 2. The legacy workflow itself still uses randomized validation until its later migration.
- No operational network performance, physical feasibility of proposed settings, external generalization, or autonomous control is established.
- Public examples use synthetic or licensed public data only. Keep authorized private network inputs and run outputs local. No SCADA or device write integration is included.
- The next phase examines advanced scientific models and uncertainty only after this benchmark checkpoint is reviewed.

## License

See `LICENSE`. Historic source and documentation are retained for attribution. No field datasets or network operational details are published.

## Phase 2 research benchmark (2.0.0a2)

See [dataset card and evaluation protocol](docs/PHASE2_DATASET_CARD.md) and [measured Phase 2 validation](docs/PHASE2_VALIDATION.md).

This isolated research path does **not** replace the legacy prediction workflow. It uses published, fully simulated DiTEC-WDN pressure snapshots, not real operating data. It evaluates aggregate junction-pressure reconstruction and one-step aggregate forecasting, with scenario-disjoint and network-held-out protocols. It excludes any automated control actions.

Reproduce on the tested Linux CPU environment:

```bash
python -m pip install -r requirements-cpu-tested.txt
python -m pip install --no-deps .
python -m water_network_ai.benchmark fetch
python -m water_network_ai.benchmark prepare
python -m water_network_ai.benchmark evaluate
python scripts/plot_phase2.py
python -m unittest discover -s tests -v
```

The source download is approximately 222 MB. Raw archives are intentionally not included, and blind-reserve rows are not evaluated. Alternatively, install the separately delivered aggregate benchmark data in `benchmarks/phase2/` (manifests and the two `*_benchmark.parquet` files). The protocol and derived-file checksums are verified before fitting. All Phase 2 model metrics and group-level evidence are preserved in `results/phase2/`.

## Phase 3: transfer robustness and uncertainty

The Phase 3 checkpoint evaluates a residual-learning candidate suite for two aggregate targets. Models are chosen using scenario-disjoint selection data; independent calibration scenarios create scenario-level split-conformal intervals. For unseen-network transfer, nested held-source validation chooses the candidate or conservatively retains the simple reference. See [Phase 3 research report](docs/PHASE3_VALIDATION.md).

```bash
# Phase 2 prepared files must be available; pristine reserve files stay separate.
python -m water_network_ai.benchmark.phase3 prepare-external --raw data/benchmark_raw/ky10_1GB_24H.parquet
python -m water_network_ai.benchmark.phase3 freeze
python -m water_network_ai.benchmark.phase3 evaluate
```

The external shard is specified in `protocol/phase3_sources.json`; fetch via the existing verified fetch entry point with that source manifest. CPU use is intentional; cap BLAS/OpenMP threads at 2 for reproducibility. Model selection and calibration are frozen before reserve/external evaluation; a changed frozen result fails closed. Forecasting requires previously measured whole-network aggregate observations (not only sparse sensors).

The future monitoring UI should visualize simulated asset classes, time-series playback, uncertainty and data quality coherently. No live connection or actuation is implemented. Node-level graph learning requires a separately validated graph/measurement protocol; aggregate results cannot establish node-level validity.

**External transfer caveat.** The original external ky10 simulated shard contains implausibly extreme finite aggregate pressure values and completely failed clean scenario coverage. A separately frozen D-town follow-up retained the original policy and revealed severe state-interval miscalibration even for inputs within the train-only empirical envelope. The support diagnostic flags gross shifts; it does not establish reliability or replace target-domain validation. See the Phase 3 report and `results/phase3/support_diagnostics.csv`.

## Phase 3B: independent artificial-graph benchmark

A separate node-level research benchmark compares pressure/head mean, harmonic
head interpolation, Ridge, MLP, GCN, mean GraphSAGE and a GraphSAGE-harmonic hybrid
on two independently generated artificial graph profiles. Each includes 3
training graph families, 1 selection/calibration-only family and 2 completely
unseen test topology families. All inputs and graph structures are synthetic.
See [Phase 3B GNN report](docs/PHASE3B_GNN_VALIDATION.md).

The archived toy graph data and model weights are included with the checkpoint.
To evaluate without retraining, run:

```bash
python -m water_network_ai.benchmark.gnn_evaluate evaluate
python -m water_network_ai.benchmark.gnn_evaluate evaluate --base benchmarks/gnn_weighted --out results/gnn_weighted --protocol protocol/gnn_weighted.json --model-protocol protocol/gnn_weighted_model.json
python -m unittest discover -s tests -v
```

To replicate from scratch, generate the artificial EPANET scenarios using
`python -m water_network_ai.benchmark.gnn_data` and the weighted counterpart
`python -m water_network_ai.benchmark.gnn_data --protocol protocol/gnn_weighted.json --out benchmarks/gnn_weighted`.
Then invoke `gnn_evaluate freeze` with a new output folder before evaluation.
Frozen artifacts are checked by SHA-256. Consider the graph-based models experimental:
the hybrid improves in-domain performance in the variable weighted profile but
does not reliably transfer to unseen graphs. Do not present any results as
field validation or as an operational decision/control capability. 

## Phase 4: numerical acceptance and fail-closed evidence

Phase 4 independently checks 96 distinct passive synthetic scenarios using a
closed-form reference, EPANET 2.2 and WNTR's Newton engine. The original
one-case failure is preserved; the remediated solver tolerance and corrected
disjoint confirmation suite pass 192/192 solver evaluations, 96/96 cross-solver
checks and 552/552 evidence-failure injections. The adjacent-seed preliminary
confirmation was found to overlap and is retained only as a diagnostic.
See [Phase 4 report](docs/PHASE4_VALIDATION.md).

```bash
python scripts/audit_phase4_independence.py
python -m water_network_ai.benchmark.phase4 --protocol protocol/phase4_remediated.json
python -m water_network_ai.benchmark.phase4 --protocol protocol/phase4_fresh.json --out results/phase4_fresh
python -m unittest discover -s tests -v
```

The evidence contract binds a numerical audit to candidate/reference content,
rejects stale or invalid data and separates independently checked synthetic
simulation from unverified simulation and ML estimates. It does not certify
arbitrary networks or real-world performance. These statuses are designed for
the next offline monitoring interface.

## Phase 5: Monitoring Studio

![Monitoring Studio — tested desktop](docs/screenshots/monitoring_desktop.png)

A read-only local web dashboard on the canonical research package. It shows the
entire artificial 22-node, 29-link network, pump/tank/valve and pipe asset
selection, time replay, pressure/flow layers, matched scenario comparison,
measured graph/aggregate model benchmarks and frozen uncertainty example
replays. See [Phase 5 report](docs/PHASE5_MONITORING.md).

### Quick start

**No installation:** open [the standalone interactive preview](preview/Water_Network_AI_Monitoring_Preview.html)
from the extracted repository in a local browser. It embeds the same validated
bundle at build time and does not make HTTP(S) requests.

**Local API and application:**

```bash
python -m pip install ".[web]"
python -m water_network_ai.webapp --open
```

Open http://127.0.0.1:8080/ (loopback only). On Windows use
`start_dashboard.bat` after installation. An optional `--port` argument
selects another local port. OpenAPI schema: `/openapi.json`.
This app intentionally accepts only the bundled artificial scenario data, with no
live telemetry, real-world network imports or equipment control. The monitored
demo is unverified simulation; the independent numerical evidence pertains to
the separate passive synthetic suite.

### Validation

```bash
python -m pip install ".[web,test,hydraulics,benchmark,desktop]"
python -m unittest discover -s tests -v
```

115 tests passed in the CPU environment, including 13 local API tests. The
full browser interaction suite was tested at desktop and mobile viewport sizes,
including failed-request recovery, benchmark model interval replay and export.
The installed wheel and standalone HTML were smoke-tested. Browser test log
and original screenshots are preserved under docs. Windows runtime and larger
network scaling have not yet been independently validated.

### Interface refinement (V2.0.0a7)

The monitoring workspace now uses a restrained engineering-console design with
a compact readout strip, searchable/filterable asset register, clearer selection
state and responsive navigation. Scientific evidence and simulation datasets
are unchanged. See [interface refinement and test results](docs/UI_REDESIGN.md).

### Detailed Workbench (V2.0.0a8)

Five map metric layers, reading/flow-direction overlays, expandable schematic,
asset connections and descriptive statistics, per-asset export, network pressure
envelope/demand/distribution charts and aligned asset-level scenario comparison
are now available. [Design and validation notes](docs/UI_WORKBENCH_DETAILS.md).

### Night-mode Workbench (V2.0.0a9)

Choose **System**, **Light** or **Night** in the top bar. The selection persists
where browser storage is available, and System follows the device preference.
A dedicated SVG palette preserves chart/legend consistency; the comparison
trace also uses dash encoding. The selected asset, scenario and replay time
remain unchanged during a theme switch. [Theme implementation and validation](docs/UI_NIGHT_MODE.md).

![Night monitoring view](docs/screenshots/network_dark.jpg)

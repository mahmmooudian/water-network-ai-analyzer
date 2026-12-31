<div align="center">

# Water Network AI Analyzer · V2

### Hydraulic Intelligence Research Workbench

![Python](https://img.shields.io/badge/Python-3.11–3.13-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Graph ML](https://img.shields.io/badge/Graph_ML-GCN_%2B_GraphSAGE-176B82?style=for-the-badge)
![WNTR](https://img.shields.io/badge/WNTR_%2F_EPANET-0284C7?style=for-the-badge)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-64748B?style=for-the-badge)

![Release candidate](https://img.shields.io/badge/Version-2.0.0rc3-176B82)
![Scope](https://img.shields.io/badge/Scope-Synthetic_research-DAA35F)
![Tests](https://img.shields.io/badge/Local_validation-See_evidence-64748B)

**Industrial AI · Graph Learning · Uncertainty Quantification · Hydraulic Verification**

[Overview](#executive-summary) · [Architecture](#high-level-architecture) ·
[Evidence](#verified-validation-results) · [Monitoring](#monitoring-studio) ·
[Quick start](#quick-start) · [Documentation](#engineering-documentation)

</div>

> **Research release candidate.** This software is a local, read-only synthetic research workbench, not a field-validated system, operational controller, or certified hydraulic decision aid.

## Executive Summary

Water Network AI Analyzer V2 separates pressure-estimation research, scenario-disjoint validation, numerical verification and an interactive monitoring workspace. The objective is reliable, reproducible evaluation rather than assuming a learned architecture is universally superior.

| Research capability | Evidence and scope |
|---|---|
| Aggregate pressure reconstruction | Scenario-grouped evaluation on public simulation-derived aggregates |
| One-hour-ahead forecasting | Causal six-hour windows, no cross-scenario windows |
| Node reconstruction | Artificial graph benchmark with harmonic, MLP, GCN, GraphSAGE and hybrid comparators |
| Uncertainty | Scenario-level conformal intervals and transfer support diagnostics; failures retained |
| Numerical acceptance | Independent analytic reference, EPANET and WNTR Newton on passive artificial cases |
| Monitoring | Complete toy network, three simulation profiles, 25 hourly snapshots, read-only CSV/API |
| Interface | Light/Night/System, accessible controls, chart/map theme palettes, responsive screens |

## High-Level Architecture

```mermaid
flowchart LR
    A["Public simulated aggregates / Artificial graphs"] --> B["Data contracts & grouped splits"]
    B --> C["ML baselines and residual / graph models"]
    C --> D["Frozen selection, uncertainty & evaluation"]
    E["Analytic passive cases"] --> F["EPANET / WNTR verification"]
    D --> G["Recorded evidence"]
    F --> G
    H["Bundled synthetic replay"] --> I["Typed read-only API"]
    G --> I
    I --> J["Monitoring Studio / offline preview"]
```

The canonical package is a modular monolith. The forecasting and graph studies are separated from numerical verification and the demonstration replay; their evidence statuses are never interchangeable.

| Component | Responsibility |
|---|---|
| `water_network_ai/` (contracts, validation, data, preprocessing, models) | Typed inputs, finite-data checks, train-local transforms, regression |
| `water_network_ai/benchmark/` | Source manifests, grouping, evaluation, residual ensembles, conformal intervals and graph learning |
| `water_network_ai/numerical.py`, `benchmark/phase4.py` | Fail-closed evidence and independent passive-case verification |
| `water_network_ai/webapp/` | Local typed FastAPI service, native HTML/CSS/JS, bundled synthetic evidence |
| `protocol/`, `results/`, `tests/` | Frozen protocols, auditable results, regression checks |

## Verified Validation Results

All values below are measured on simulation or artificial cases, not observed field data.

| Experiment | Reference | Selected result | Interpretation |
|---|---:|---:|---|
| Aggregate reconstruction, 300 reserved scenarios | 1.1921 m MAE | 0.4001 m | Known simulated networks, 93.3% scenario coverage |
| Aggregate hour-ahead, same reserve | 1.0568 m MAE | 0.7675 m | 88.7% scenario coverage; target 90% |
| Weighted GNN, known graph-domain test | 0.3835 m harmonic MAE | 0.1947 m hybrid MAE | 49.23% less error in the tested domain |
| Weighted GNN, unseen topologies | 0.3694 m harmonic MAE | 0.4604 m hybrid MAE | 24.62% worse; no cross-topology superiority |
| Passive numerical suite | independent analytic reference | 192/192 accepted solver runs | 96 distinct cases, separate from the demo |
| Fault-injection suite | expected withholding | 552/552 withheld | Missing or invalid required evidence blocks certification |

The aggregate study covers 5,000 simulated scenarios across five benchmark networks. The original graph study adds 1,200 scenarios on 12 artificial graphs; the RC2 study below adds new, independent toy graphs. The external aggregate studies include severe distribution and calibration failures; the evidence does **not** establish generalization to unseen or real-world networks. Read the original reports before reusing the numbers.

## Independent Scientific Hardening (RC2)

Three sequential, preregistered artificial graph studies generated 54 independent
graph instances (1,620 scenarios; 6,480 snapshots). Each trial froze selection and
calibration before generating its six blind graphs; negative trials are retained.
The third trial distinguishes **declared synthetic measurement noise** from
unknown noise; it does not infer sensor reliability from the same test labels.

| Third trial, six new graph instances | Harmonic MAE | Selected MAE | Adaptive coverage (all) | In-support coverage | In-support fraction |
|---|---:|---:|---:|---:|---:|
| σ = 0 m | 0.00487 m | 0.00487 m | 94.2% | 98.8% | 45.3% |
| σ = 0.25 m | 0.12409 m | 0.08259 m | 80.0% | 93.4% | 58.9% |
| σ = 0.75 m | 0.36768 m | 0.19488 m | 88.9% | 95.8% | 58.9% |

The policy retains harmonic when the declared noise is zero and uses mean-head
reconstruction at the two tested noise levels. This is a conditional, synthetic
finding, not universal architectural superiority. Exact graph-paired sign-flip
diagnostics do not remain significant after Holm correction. Unknown noise or
out-of-support inputs withhold estimates; in-support results remain explicitly
unverified. Sparse algebra was checked against the dense reference and measured
on 4,096 abstract nodes; this is a numerical-kernel test, not full operational
network scaling. See [RC2 hardening report](docs/RC2_SCIENTIFIC_HARDENING.md).

## RC3 Fixed-Policy Confirmation

RC3 prospectively fixed the RC2 declared-noise policy, calibrated on 24 new
artificial graph draws and evaluated on 36 independent blind graph draws
(432 blind scenarios). No candidate was selected using those outcomes. The
same broad artificial generator is used for calibration and blind data;
this is not a test of transfer to field networks.

| Declared σ | Harmonic MAE | Fixed-policy MAE | Graph wins | Holm sign-test p | Adaptive graph coverage | Adaptive scenario coverage |
|---|---:|---:|---:|---:|---:|---:|
| 0 m | 0.01028 | 0.01028 | 0/36 (all ties) | 1 | 86.1% | 92.2% |
| 0.25 m | 0.12590 | 0.10435 | 32/36 | 1.94e-6 | 97.2% | 99.2% |
| 0.75 m | 0.37376 | 0.20848 | 35/36 | 2.15e-9 | 100.0% | 100.0% |

The paired sign tests establish a directional advantage on the studied
synthetic graph distribution. They do not establish that the *mean* effect
is significant; the descriptive graph bootstrap interval crosses zero at
σ=0.25. Graph-level conformal coverage is simultaneous across the whole
replay and both sensor fractions; the clean graph-level result remains below
90%, and the high-noise interval averages 7.40 m wide. No field guarantee.

The real Workbench renderer was tested with generated UI-only fixtures of
up to 2,479 graphical assets, 25 snapshots, 100-row paginated register and
61,975 exported CSV rows. This is an offline display load test, not a real
hydraulic simulation. See [RC3 confirmatory report](docs/RC3_CONFIRMATORY.md)
and [field evidence protocol](docs/FIELD_VALIDATION_PROTOCOL.md).

## Monitoring Studio

![Night-mode actual dashboard](docs/screenshots/network_dark.jpg)

The bundled network contains 51 fictional assets (22 nodes and 29 links), three profiles and 25 snapshots. Inspect all equipment, step through simulated hours, show pressure/head/demand/flow layers and reading labels, review asset connections and descriptive statistics, compare aligned scenario traces, search the asset register and export CSV files. Benchmark charts distinguish recorded model estimates from numerical verification. No live equipment connection or commands exist.

![Scenario comparison](docs/screenshots/comparison_dark.jpg)

## Quick Start

**No installation:** download the repository or release source archive and open `preview/Water_Network_AI_Monitoring_Preview.html` in a local browser. It includes the complete synthetic replay and does not request HTTP(S) resources.

**Local application:** use an isolated Python 3.11–3.13 environment.

```bash
python -m pip install ".[web]"
python -m water_network_ai.webapp --open
```

Open `http://127.0.0.1:8080/`. The server binds only to loopback and permits local Host headers. Windows users can run `start_dashboard.bat` after installation. Optional standalone CLI test:

```bash
python -m water_network_ai --smoke-test
```

For the exact tested Linux x86_64 / CPython 3.12 CPU environment:

```bash
python -m pip install -r requirements-cpu-tested.txt
python -m pip install --no-deps .
python -m pip check
python scripts/run_release_tests.py --profile public
```

The public profile permits only three named tests to skip when separate aggregate data is absent. For full tests, extract the Phase 2 benchmark and Phase 3 confirmation data archives into the repository root; run `python scripts/run_release_tests.py --profile full`. This profile rejects every skip. See the reproduction guide below. The Windows and alternate Python CI matrix is configured but must be verified by actual GitHub workflow runs.

## Engineering Documentation

| Document | Contents |
|---|---|
| [Phase 0 architecture review](docs/V2_ARCHITECTURE_REVIEW.md) | Comparison of research platforms and technical design decisions |
| [Phase 1 validation](docs/PHASE1_VALIDATION.md) | Canonical package and regression guards |
| [Phase 2 data card](docs/PHASE2_DATASET_CARD.md) / [validation](docs/PHASE2_VALIDATION.md) | DiTEC attribution, grouped benchmark, baselines and leakage tests |
| [Phase 3 robust learning](docs/PHASE3_VALIDATION.md) | Residual ensembles, conformal intervals and failed transfer |
| [Graph learning study](docs/PHASE3B_GNN_VALIDATION.md) | Frozen graph experiments and held topology results |
| [Numerical verification](docs/PHASE4_VALIDATION.md) | Passive reference suites, corrected convergence and faults |
| [Monitoring](docs/PHASE5_MONITORING.md) / [Workbench](docs/UI_WORKBENCH_DETAILS.md) / [Night theme](docs/UI_NIGHT_MODE.md) | UI, API and browser validation |
| [Release qualification](docs/PHASE6_RELEASE_QUALIFICATION.md) | Reproduction, observed checks and remaining release gates |
| [Previous checkpoints](docs/V2_CHECKPOINT_HISTORY.md) / [V1 README](docs/V1_README.md) | Earlier commands and original baseline |

## Research Boundaries and License

The code is MIT-licensed. Public DiTEC-derived aggregates are attributed to the original authors under CC BY 4.0; see [third-party data](THIRD_PARTY_DATA.md). The included graph and replay data are artificial. No raw individual source pressures, field topology, operational inputs, or private trained assets are redistributed. Independently validate any new dataset and do not use this demonstration for operational decisions.

**Author:** Amir Mohammad Mahmoudian · [GitHub profile](https://github.com/mahmmooudian)

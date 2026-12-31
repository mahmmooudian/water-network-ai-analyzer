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
[![CI](https://github.com/mahmmooudian/water-network-ai-analyzer/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/mahmmooudian/water-network-ai-analyzer/actions/workflows/ci.yml)
![Full local tests](https://img.shields.io/badge/Full_local_tests-135%2F135-success)
![Public CI tests](https://img.shields.io/badge/Public_tests-132_passed%2C_3_expected_skips-64748B)

**Industrial AI · Graph Learning · Uncertainty Quantification · Hydraulic Verification**

[Overview](#executive-summary) · [Architecture](#high-level-architecture) ·
[Methodology](#technical-methodology) · [Evidence](#verified-validation-results) ·
[Monitoring](#monitoring-studio) · [API](#read-only-api) ·
[Installation](#quick-start) · [Reproduction](#reproduce-the-experiments) ·
[Documentation](#engineering-documentation)

</div>

---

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

## Research at a Glance

| Component | Measured or implemented scope |
|---|---:|
| DiTEC-WDN simulated aggregate scenarios | 5,000 across 5 benchmark networks |
| Originally reserved known-network scenarios, first used in Phase 3 | 300 |
| Phase 2 baseline runs | 56 |
| Phase 3 family/partition fits | 84 (98 estimator fits including ensemble members) |
| Initial and weighted GNN profile scenarios | 1,200 across 12 artificial graphs |
| RC2 independent artificial graph studies | 54 graph instances, 1,620 scenarios |
| RC3 fixed-policy confirmation | 60 new graphs, 720 scenarios |
| RC3 blind evaluation | 36 independent graph draws, 432 scenarios |
| Accepted numerical solver evaluations | 192/192 across 96 distinct passive cases |
| Fault injections withheld | 552/552 |
| Bundled replay | 51 fictional assets, 3 profiles, 25 snapshots per profile |
| Actual renderer load fixtures | Up to 2,479 display assets and 61,975 CSV rows |
| Full local release qualification | 135/135; 227 checksums; 52 evidence records |
| Public GitHub Actions configuration | 132 passing tests, 3 expected data-only skips, 219 checksums |

These studies have distinct sampling units and protocols. Their counts must not
be pooled into a single independent sample size or interpreted as field data.

## Engineering Problem and Objectives

Water-distribution research brings together sparse measurements, network
structure, temporally correlated simulations, numerical solvers and uncertainty.
A high score on random rows can obscure leakage, transfer failure or poorly
calibrated estimates. Solver convergence by itself is also not an independent
numerical acceptance criterion.

V2 was designed around five objectives:

1. Define and validate input/output contracts, explicit physical units and
   independent experimental partitions.
2. Compare learned methods against simple, appropriate classical references
   before selecting a more complex estimator.
3. Measure error and interval calibration on held scenarios, unseen domains
   and independent artificial graph draws; retain adverse results.
4. Separate a model estimate, a simulation replay and independently verified
   numerical evidence in both code and presentation.
5. Provide a reproducible CPU-first application with an inspectable local API,
   complete simulated-network visualization and an offline HTML preview.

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

### Architectural layers and design decisions

| Layer | Responsibilities | Main implementation |
|---|---|---|
| Domain contracts | Typed configuration, schema, validated data/results | [contracts.py](water_network_ai/contracts.py), [validation.py](water_network_ai/validation.py) |
| Data and preparation | Data ingestion, finite checks, source hashes, group assignments and feature construction | [data.py](water_network_ai/data.py), [benchmark](water_network_ai/benchmark/) |
| Modeling | Classical reference, regression, residual ensemble and graph models | [models.py](water_network_ai/models.py), [phase3.py](water_network_ai/benchmark/phase3.py), [gnn_model.py](water_network_ai/benchmark/gnn_model.py) |
| Experimental governance | Prespecified protocols, frozen selection, calibration, group-level statistics, manifests | [protocol](protocol/), [results](results/) |
| Numerical verification | Independent analytic comparisons, integrity-bound evidence, explicit rejection states | [numerical.py](water_network_ai/numerical.py), [phase4.py](water_network_ai/benchmark/phase4.py) |
| Service and view | Typed read-only data catalog, replay, research metrics and exports | [webapp](water_network_ai/webapp/) |
| Quality and packaging | Regression tests, source/integrity checks, wheel and cross-platform CI | [tests](tests/), [scripts](scripts/), [CI workflow](.github/workflows/ci.yml) |

A modular monolith keeps the deployment lightweight and isolates numerical,
research and presentation responsibilities without requiring a distributed
runtime, database, GPU or cloud account. The desktop/legacy interfaces remain
separate from the V2 monitoring studio. Legacy experimental functionality is
not an independently validated operational controller.

## Technical Methodology

### 1. Data provenance, aggregation and partitions

The public aggregate study uses pressure-head simulation data derived from
DiTEC-WDN under CC BY 4.0, with a pinned source revision, byte sizes and SHA-256
manifests. It redistributes derived evidence rather than raw individual-node
pressure matrices, topology or real-world operational records. The initial Phase
2 dataset comprises CTOWN, ky14 and ky5, with 1,000 scenarios and 24 hourly
snapshots per network.

| Initial dataset audit | Count |
|---|---:|
| Independent simulated scenarios | 3,000 |
| Hourly pressure snapshots | 72,000 |
| Pressure values audited | 28,440,000 |
| Six-history forecast windows | 54,000 |
| Missing / infinite pressure values | 0 / 0 |
| Duplicate scenario-time keys and cross-scenario exact full states | 0 / 0 |
| Observed/hidden junction intersections | 0 |

For the initial three networks, groups are assigned deterministically to
training (1,800), validation (450), earlier test (450) and locked reserve
(300). Phase 3 divides validation into separate selection and calibration
sets of 225 each. The first evaluation of the reserve occurs after model
selection and calibration are frozen. The fresh ky10 and D-town simulations
are entirely held out from fitting and calibration.

```mermaid
flowchart TD
    A["Pinned simulation-derived inputs"] --> B["Schema and source integrity audit"]
    B --> C["Scenario-level group split"]
    C --> D["Train: fit transforms and candidate models"]
    C --> E["Selection: compare families"]
    D --> E
    C --> F["Calibration: freeze intervals"]
    E --> F
    F --> G["Freeze model, protocol and artifact hashes"]
    G --> H["Reserved and unseen-domain evaluation"]
    H --> I["Report outcomes, including failures"]
```

No target pressures, network/scenario identifiers or future timestamps are
model features. All windows from a scenario remain in one split. Scalers are
fit inside training pipelines. A leave-network-out test excludes the target
network from model choice and calibration. This is simulation-based evaluation,
not a chronological field-telemetry study.

### 2. Aggregate reconstruction and forecasting

| Task | Observed inputs | Prediction target | Reference |
|---|---|---|---|
| Contemporaneous reconstruction | Deterministic 20% observed-junction subset summaries: mean, standard deviation, q10, median, q90 | Simultaneous mean pressure head of the hidden subset | Observed-subset mean |
| One-hour-ahead forecast | Lags 1, 2, 4, 6 and mean/std of previous six hourly network means | Next-hour whole-network mean pressure head | Persistence |

The sensor subset is chosen by a stable content-independent hash and its
complement is hidden. Forecast features use strictly earlier observations from
the same scenario. These tasks are aggregate predictions, not predictions of
individual unobserved node pressures; the forecast assumes observed historical
network aggregates.

Phase 2 evaluates training mean, task-specific reference, Ridge, histogram
gradient boosting and XGBoost (three predetermined seeds). Phase 3 compares
16 candidate choices: the reference plus five model families at blend weights
0.25, 0.50 and 1.00.

For the residual learning design, let $r$ be the observed mean or persistence
reference, $y$ the target and $z$ the level features centered on $r$ (spread
features remain unchanged).

$$
\hat{y}=r+w f_\theta(z),\qquad f_\theta(z)\approx y-r
$$

| Candidate | Main configuration / purpose |
|---|---|
| Ridge | L2 regularized linear baseline, alpha 10 |
| HistGradientBoosting | 120 iterations, learning rate 0.08, 31 leaves, L2 = 1 |
| XGBoost | 120 histogram trees, max depth 4, learning rate 0.08; Phase 2 seeds 42/43/44 |
| Residual neural ensemble | 32/16 hidden ReLU units; Adam, learning rate 0.002; three seeds 42/43/44 |
| Conservative residual blend | Reference plus a frozen learned correction; reference-only remains eligible |

Centering makes predictions offset equivariant under a common shift of level
inputs. It is not a conservation law. Known-domain selection minimizes mean
validation-domain MAE; transfer selection minimizes worst source-domain MAE
relative to the reference, then mean relative error and blend weight. Model
and calibration decisions never use confirmation outcomes.

### 3. Graph reconstruction

The initial node-level artificial graph studies compare eight families under
known-topology scenario holdout and entirely unseen topology evaluation. Models
use nodal observations, a mask, observed head residuals, centered elevation and
observed-only moments. Hidden labels do not enter input features. Observed
readings are copied unchanged, and estimation scores use hidden nodes only.

For a graph with adjacency $A$, degree matrix $D$ and self-loops, a GCN-style
layer applies symmetric normalized message passing:

$$
H^{(l+1)}=\sigma(\tilde D^{-1/2}(A+I)\tilde D^{-1/2}H^{(l)}W^{(l)})
$$

The GraphSAGE-style alternative concatenates a node representation with its
normalized neighbor mean before applying a shared dense layer. The hybrid
adds a learned residual to a harmonic head reference. Harmonic interpolation
uses the observed boundary values with a graph-Laplacian extension. These are
research estimators, not full hydraulic conservation solvers.

| Family | Parameters in recorded study | Reference / mechanism |
|---|---:|---|
| Pressure mean, head mean, harmonic head | No fitted neural weights | Classical controls |
| Ridge residual | 6 | Observed-only nodal features |
| MLP | 737 | Independent node features |
| GCN | 737 | Symmetric normalized graph aggregation |
| Mean-SAGE | 1,409 | Normalized neighbor mean and concatenation |
| SAGE-harmonic | 1,473 | Learned correction around harmonic head |

Each neural family uses 32/16 ReLU hidden units, fixed 80 epochs, Adam at
0.003, three fixed seeds and averaged predictions. Finite-difference gradient
checks, permutation equivariance, shape guards and observed-value preservation
have dedicated tests. Frozen weights and manifests enable independent
evaluation without fitting again.

![Recorded artificial graph profiles](results/gnn_comparison/abstract_topologies.png)

### 4. Uncertainty and statistical evaluation

For a group (scenario in the original studies, graph in RC3), use a calibration
score equal to the maximum absolute held-target residual across its relevant
observations. If there are $n$ independent calibration groups and nominal
miscoverage $\alpha$, select the
$\lceil(n+1)(1-\alpha)\rceil$-th conformal order statistic, or fail when
the permitted calibration design cannot support that finite rank.

$$
s_g=\max_{i\in g}|y_i-\hat y_i|,\qquad C_i=[\hat y_i-q,\hat y_i+q]
$$

RC3 additionally uses a frozen observed-only score normalization, separately
within each declared noise stratum. Report simultaneous group coverage and
interval width together; a wide interval may have high coverage but poor
utility. Guarantees require exchangeability at the appropriate independent
group level and do not extend automatically to distribution shift.

| Metric | Meaning |
|---|---|
| MAE | Mean absolute error in metres of pressure head |
| RMSE | Root mean squared error, penalizing large deviations |
| R² | Variance explained relative to a mean reference; can be negative |
| P95 absolute error and bias | Upper-tail error and systematic signed error |
| Simultaneous scenario / graph coverage | Fraction of groups whose required observations all fall inside intervals |
| Mean interval width | Sharpness in metres; lower is not better if coverage collapses |
| Paired graph sign test, Holm adjustment | Directional paired differences across independent graphs; controls the two prespecified noisy-condition tests |

Graph-cluster resampling keeps correlated observations together. RC2 and RC3
remain separate trials, and the RC3 policy was fixed before calibration.
Descriptive bootstrap intervals for mean effects are not substitutes for the
prespecified directional hypothesis test.

### 5. Independent numerical acceptance and evidence states

Phase 4 uses 96 distinct, controlled passive artificial cases across six
abstract topology families. Each is evaluated with the EPANET toolkit, WNTR
Newton solver and a separately calculated analytical reference. The comparator
checks the expected time grid, explicit SI units, complete asset labels,
finite arrays, consistency across head/pressure/elevation, and conservation
residuals. Numerical acceptance is conditional on the fixed test protocol,
not a conclusion about arbitrary operating systems.

| Evidence state | Meaning |
|---|---|
| `VERIFIED_SYNTHETIC_NUMERICAL` | Defined artificial numerical case passes independent reference criteria |
| `REJECTED_INVALID_EVIDENCE` | Inconsistent, malformed or out-of-tolerance evidence |
| `UNVERIFIED_NO_INDEPENDENT_REFERENCE` | No qualifying independent reference or outside protocol |
| `ESTIMATE_UNVERIFIED` | A model estimate, never a hydraulic certificate |

Accepted numerical evidence is bound to candidate, reference, engine and
synthetic case parameters using content hashes. Loading changed, stale or
invalid values does not produce a verified series; an estimate cannot acquire
verified status merely because its values are finite. The bundled 51-asset
monitoring replay is a separate artificial simulation and is not part of
that numerical certificate.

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

### Aggregate benchmark: empirical comparison

| Phase 2 family | Reconstruction test MAE (m) | Forecast test MAE (m) |
|---|---:|---:|
| Training mean | 18.325 | 18.005 |
| Task-specific reference | 1.203 | 0.905 |
| Ridge | 0.557 | **0.765** |
| HistGradientBoosting | **0.543** | 0.809 |
| XGBoost (3-seed mean) | 0.559 | 0.877 |

![Phase 2 scenario-grouped MAE](results/phase2/scenario_grouped_mae.png)

On the subsequently untouched 300-scenario reserve, Phase 3 reconstruction
MAE was 0.4001 m and forecasting MAE was 0.7675 m. Both improve the respective
reserve references, but the independent external studies expose serious
domain-shift and calibration limitations. The fresh ky10 data contain extreme
finite values and zero scenario coverage for both tracks. D-town state coverage
was only 2.2% even though its inputs passed the support check.

![Phase 3 known-network confirmation](results/phase3/known_confirmation.png)

### Graph-learning benchmark: transfer is the decisive test

| Model | Mild known test | Mild unseen | Weighted known test | Weighted unseen |
|---|---:|---:|---:|---:|
| Head mean | 0.0444 | 0.0383 | 0.8222 | 0.4220 |
| Harmonic head | 0.0229 | 0.0275 | 0.3835 | **0.3694** |
| Ridge residual | 0.0439 | 0.0398 | 0.8017 | 0.4829 |
| MLP | 0.0458 | 0.0400 | 0.6418 | 0.8521 |
| GCN | 0.0458 | 0.0400 | 0.4045 | 0.5419 |
| Mean-SAGE | 0.0457 | 0.0399 | 0.2723 | 0.6667 |
| SAGE-harmonic | 0.0232 | 0.0279 | **0.1947** | 0.4604 |

All entries are macro MAE in metres; validation, not the test columns, selected
each policy. The weighted hybrid's 49.23% known-domain improvement is paired
with a 24.62% unseen-topology deterioration. Its unseen simultaneous coverage
also falls to 74.25% versus the harmonic reference's 91.00%. The negative
transfer finding is integral to the engineering decision, not an omitted
failure.

![Measured GNN model comparison](results/gnn_comparison/model_comparison.png)

### Numerical evidence: independently checked synthetic cases

| Predeclared quantity | Absolute limit | EPANET maximum | WNTR maximum |
|---|---:|---:|---:|
| Head (m) | 0.025 | 0.005201 | 0.005208 |
| Pressure head (m) | 0.025 | 0.005200 | 0.005208 |
| Flow (m³/s) | 2e-6 | 9.025e-8 | 8.942e-8 |
| Demand (m³/s) | 2e-7 | 8.048e-9 | 8.674e-19 |
| Mass residual (m³/s) | 2e-6 | 8.048e-9 | 9.758e-19 |
| Energy residual (m) | 0.025 | 0.004748 | 0.004756 |

The two disjoint 48-case suites passed all 192 final solver comparisons and
96 direct cross-solver comparisons. An initial Newton convergence discrepancy
was retained and investigated; the acceptance thresholds were not relaxed.
An earlier overlapping follow-up was excluded from the independent count.
The 552 checked fault injections span 23 malformed, stale, unsupported and
inconsistent-evidence categories. See the [complete Phase 4 audit](docs/PHASE4_VALIDATION.md).

![Numerical acceptance margins](results/phase4_figures/tolerance_margin.png)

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

### Interpretation and calibration in RC3

| Noise stratum | Directional wins / losses / ties | MAE reduction | Mean delta 95% descriptive CI (m) | Mean adaptive width (m) |
|---|---|---:|---|---:|
| 0 m | 0 / 0 / 36 | 0% | [0, 0] | 0.953 |
| 0.25 m | 32 / 4 / 0 | 17.12% | [-0.04936, 0.01787] | 3.549 |
| 0.75 m | 35 / 1 / 0 | 44.22% | [-0.19078, -0.13204] | 7.403 |

The 60 graph instances are draws from the documented artificial mixture
(16–65 junctions, six abstract families), 24 calibration and 36 blind. Each
contains 12 scenarios of four snapshots; 25% and 50% observation fractions
are evaluated across the same graphs. This yields 2,592 paired blind
scenario/fraction/noise cells, **not** 2,592 independent graphs. The 23rd-ranked
score from 24 calibration graphs sets the nominal 90% graph-coverage interval.
The model policy is the previously fixed harmonic or mean-head estimator,
not a newly selected neural architecture.

![Actual RC3 evidence panel](docs/screenshots/rc3_evidence.jpg)

## Monitoring Studio

![Night-mode actual dashboard](docs/screenshots/network_dark.jpg)

The bundled network contains 51 fictional assets (22 nodes and 29 links), three profiles and 25 snapshots. Inspect all equipment, step through simulated hours, show pressure/head/demand/flow layers and reading labels, review asset connections and descriptive statistics, compare aligned scenario traces, search the asset register and export CSV files. Benchmark charts distinguish recorded model estimates from numerical verification. No live equipment connection or commands exist.

![Scenario comparison](docs/screenshots/comparison_dark.jpg)

### Interface capabilities

| Workspace | Function |
|---|---|
| Network map | All artificial nodes and links; pressure, head, demand, flow and asset-type layers |
| Replay | 25 hourly snapshots, playback and time-index selection |
| Inspector | Readings, connected assets, descriptive statistics and simulated history |
| Analytics | Pressure envelopes, demand profiles, pressure histogram and snapshot evidence |
| Asset register | Search/filter, 100-row pagination, pressure/head/demand/flow/link status with explicit N/A |
| Scenario comparison | Matched-asset and aggregate series on aligned time grids |
| Model benchmark and evidence | Separate research metrics and analytical verification provenance |
| Export | Complete fictional scenario grid or selected asset/paired-scenario CSV |
| Appearance | System, Light and Night with locally persisted preference when available |

Actual application screenshots (not mockups):

| Engineering network view | Mobile workspace |
|---|---|
| ![Schematic and readings](docs/screenshots/schematic_readings.png) | ![Mobile night-mode workspace](docs/screenshots/mobile_dark.jpg) |

The workbench was independently exercised at 1440×1000 desktop and 390×844
mobile. The appearance tests checked 20 sampled foreground/background or chart
contrast combinations (minimum 4.74:1), selection preservation, persistence,
mobile view and offline behavior. This is a scoped test, not an accessibility
certification.

### Measured display workload

| Fixture nodes | Links | Assets | Replay median (ms) | Replay P95 (ms) | CSV rows |
|---:|---:|---:|---:|---:|---:|
| 100 | 143 | 243 | 33.35 | 34.60 | 6,075 |
| 500 | 735 | 1,235 | 40.30 | 69.00 | 30,875 |
| 1,000 | 1,479 | 2,479 | 67.15 | 113.50 | 61,975 |

All three fixtures passed with zero browser errors and no HTTP(S) requests.
These figures are observed CPU Chromium replay-display measurements on
fabricated UI-only values, not hydraulic simulation timing, field system
throughput or a city-scale operating claim.

## Read-only API

The application uses FastAPI with Pydantic response contracts and immutable
bundled evidence. Uvicorn binds to loopback only. Allowed Host headers are
localhost and 127.0.0.1. Browser responses include no-store caching, a
same-origin content security policy, no-referrer and nosniff headers. There
are no mutation or equipment-control routes and no remote telemetry connection.

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/v1/health` | Offline/synthetic/read-only service status |
| GET | `/api/v1/catalog` | Scenario catalog; version, scope and evidence metadata |
| GET | `/api/v1/scenarios/{scenario_id}` | Structured artificial replay arrays and asset metadata |
| GET | `/api/v1/research` | Recorded aggregate, graph and verification evidence |
| GET | `/api/v1/export/{scenario_id}.csv` | Complete artificial scenario export |
| GET | `/openapi.json` | Machine-readable contract |

Example using only the local replay service:

```python
import json
from urllib.request import urlopen

with urlopen("http://127.0.0.1:8080/api/v1/catalog") as response:
    catalog = json.load(response)

print(catalog["version"], catalog["scope"])
for scenario in catalog["scenarios"]:
    print(scenario["id"], scenario["snapshots"], scenario["evidence_status"])
```

CSV preserves scenario, relative hour, asset type, units and evidence status;
fields not applicable to an asset remain empty. The API validates bundled
data lengths and SHA-256 checksums before schema parsing and rejects tampering.
It is not a hardened internet-facing multi-tenant service.

## Technology Stack

| Technology | Responsibility |
|---|---|
| Python 3.11–3.13 | Canonical CPU-first package |
| NumPy / SciPy | Vectorized graph and numerical algebra |
| pandas / PyArrow | Tabular features, audit artifacts and Parquet preparation |
| scikit-learn / XGBoost | CPU regression, baseline comparison and residual learning |
| WNTR / EPANET | Independent synthetic numerical evaluation paths |
| FastAPI / Uvicorn / Pydantic | Local typed read-only application |
| HTML / CSS / JavaScript | Native, responsive research workbench and standalone preview |
| unittest / Playwright / GitHub Actions | Regression, browser, integrity and cross-platform verification |

## Repository Structure

```text
water-network-ai-analyzer/
├── water_network_ai/
│   ├── contracts.py, validation.py       # typed contracts and guardrails
│   ├── data.py, preprocessing.py        # loading and input transforms
│   ├── models.py, numerical.py          # regression and evidence contracts
│   ├── benchmark/                      # aggregate, GNN, RC2/RC3 evaluation
│   └── webapp/                         # read-only API, bundled replay and UI
├── protocol/                           # immutable experiment designs
├── benchmarks/                         # simulation manifests and artificial graph fixtures
├── results/                            # recorded metrics, weights and figures
├── docs/                               # engineering reports, QA and screenshots
├── preview/                            # standalone offline HTML
├── scripts/                            # reproducibility, packaging and testing
├── tests/                              # automated regression suite
├── legacy/v1_modular/                   # preserved earlier implementation
├── .github/workflows/ci.yml            # build, compatibility and browser CI
├── .gitattributes                      # byte-stable scientific evidence on checkout
├── CITATION.cff, THIRD_PARTY_DATA.md    # attribution
├── pyproject.toml                      # package and optional dependencies
└── README.md
```

## Quick Start

**No installation:** download the repository or release source archive and open `preview/Water_Network_AI_Monitoring_Preview.html` in a local browser. It includes the complete synthetic replay and does not request HTTP(S) resources.

**Local application:** use an isolated Python 3.11–3.13 environment.

```bash
git clone https://github.com/mahmmooudian/water-network-ai-analyzer.git
cd water-network-ai-analyzer
python -m venv .venv
```

Activate the venv using your shell:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```bash
# Linux / macOS
source .venv/bin/activate
```

Install and launch the dashboard:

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

The public profile permits only three named tests to skip when separate aggregate data is absent. For full tests, extract the Phase 2 benchmark and Phase 3 confirmation data archives into the repository root; run `python scripts/run_release_tests.py --profile full`. This profile rejects every skip. See the reproduction guide below. The Windows and alternate Python jobs have been verified in actual GitHub
Actions runs, not inferred from local Linux execution.

## Reproduce the Experiments

### Public source verification

From an activated virtual environment using the CPU reference dependencies
above (or install the compatibility extras using
`python -m pip install ".[web,test,desktop,hydraulics,benchmark]"`),
reconcile published evidence and run the regression suite:

```bash
python scripts/run_release_tests.py --profile public
python scripts/verify_release_evidence.py --profile public
python -m pip wheel --no-deps --wheel-dir dist .
```

The public profile allows only three documented data-dependent skips;
it verifies all 219 present checksum-bound artifacts and reconciles 52
records (12 aggregate, 28 graph, 9 hardening and 3 confirmatory). The full
profile requires the eight separately distributed or reproduced aggregate
Parquet files at their exact manifest paths and rejects every skip.
Comparing stored evidence hashes is an integrity/reconciliation check, not
new model training.

### Original preparation and independent replication

The [Phase 2 dataset card](docs/PHASE2_DATASET_CARD.md) specifies the pinned
DiTEC source, preparation and attribution. The benchmark CLI provides
`fetch`, `prepare` and `evaluate` actions. Review CLI help and the
frozen protocols before generating a fresh replica. Use new output directories
so recorded artifacts and frozen decisions are not overwritten:

```bash
python -m water_network_ai.benchmark --help
python -m water_network_ai.benchmark.gnn_data --help
python -m water_network_ai.benchmark.gnn_evaluate --help
python -m water_network_ai.benchmark.rc3_confirmatory --help
```

For example, keep all regenerated Phase 2 outputs separate from the committed results:

```bash
python -m water_network_ai.benchmark fetch --raw replica/phase2/raw
python -m water_network_ai.benchmark prepare --raw replica/phase2/raw --prepared replica/phase2/prepared
python -m water_network_ai.benchmark evaluate --prepared replica/phase2/prepared --results replica/phase2/results
```

Follow the individual phase reports for generation, freeze, evaluation,
simulation and confirmation commands. RC3 is a prospective fixed-policy
confirmation; do not tune on its frozen blind results. A new study requires
a new protocol and output path.

### Browser and offline preview verification

```bash
python -m pip install ".[web,browser,test]"
python -m playwright install chromium
python -m water_network_ai.webapp --port 8767
```

With the local server running, use another activated terminal:

```bash
python scripts/monitor_browser_test.py --url http://127.0.0.1:8767 --out browser-results/regression
python scripts/monitor_theme_test.py --url http://127.0.0.1:8767 --preview preview/Water_Network_AI_Monitoring_Preview.html --out browser-results/theme
python scripts/monitor_scale_test.py --out browser-results/scale
```

Regenerate the standalone HTML to a temporary path for a byte-level comparison:

```bash
python scripts/make_static_preview.py --output browser-results/preview.html
```

### Continuous integration and release evidence

The validated RC3 source and its Windows line-ending fix were merged in
[PR #2](https://github.com/mahmmooudian/water-network-ai-analyzer/pull/2).
The old V1 history is preserved. The merged source differed by zero files
from the approved test-branch content at merge time.

| Actual CI run | Result |
|---|---|
| [Experimental branch push](https://github.com/mahmmooudian/water-network-ai-analyzer/actions/runs/53037994594) | 5/5 successful |
| [Pull request checks](https://github.com/mahmmooudian/water-network-ai-analyzer/actions/runs/53038935477) | 5/5 successful |
| [Post-merge main qualification](https://github.com/mahmmooudian/water-network-ai-analyzer/actions/runs/53039244123) | 5/5 successful |

The five-job matrix verifies the Linux reference lock and packaged wheel,
Ubuntu Python 3.11 and 3.13, Windows Python 3.12, and actual browser interaction,
appearance and offline display workload. The Windows public test log reported
132 passing tests, three expected data-only skips and 219 matching artifact
hashes. The original failed Windows run is preserved in GitHub Actions; a
root-level `.gitattributes` correction preserves the exact committed evidence
bytes while keeping source line endings deterministic. No evidence checks were
disabled.

These are software qualification results for the RC3 research candidate.
The separate V1 GitHub release remains historical; merging V2 does not turn
the research candidate into a certified production release.

## Engineering Trade-offs and Scientific Boundaries

| Finding or boundary | Consequence |
|---|---|
| Aggregate protocols use simulated data and small sets of benchmark domains | No observed utility/field validation |
| Source-specific learned correction underperforms harmonic on held topology | Do not assume universal graph-neural superiority |
| Fresh ky10 anomalies and D-town calibration failure | Support/envelope checks do not certify calibration |
| RC3 clean graph coverage is 86.11%, below nominal 90% | Retain the negative finding; larger intervals are not automatically useful |
| Moderate-noise directional significance with descriptive mean interval crossing zero | Do not infer significant mean superiority |
| Controlled numerical tests are passive artificial cases | Do not generalize acceptance to other hydraulic systems |
| Offline rendered fixtures are fabricated | No live telemetry, network solver latency or field-scale claim |
| API is local and read-only | No claim of production remote service security or equipment integration |

Future research: independent authorized aggregate field evaluation, additional
independent graph families, stable calibration under domain shift, and
independent acceptance studies with appropriately licensed data. The private
aggregate evaluator is tested on invented fixtures only; availability is not
evidence of field performance. Read the [field validation protocol](docs/FIELD_VALIDATION_PROTOCOL.md).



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
| [RC2 scientific hardening](docs/RC2_SCIENTIFIC_HARDENING.md) / [RC3 confirmation](docs/RC3_CONFIRMATORY.md) | Independent graph trials, directional inference and renderer qualification |
| [Field evidence protocol](docs/FIELD_VALIDATION_PROTOCOL.md) | Scope and remaining independent field-evaluation gate |
| [Previous checkpoints](docs/V2_CHECKPOINT_HISTORY.md) / [V1 README](docs/V1_README.md) | Earlier commands and original baseline |

## References and Citation

1. Truong et al., *DiTEC-WDN: A Large-Scale Dataset of Hydraulic Scenarios across Multiple Water Distribution Networks*, Scientific Data 12, 1733 (2025). [DOI](https://doi.org/10.1038/s41597-025-06026-0) · [Dataset](https://huggingface.co/datasets/rugds/ditec-wdn)
2. Kipf and Welling, *Semi-Supervised Classification with Graph Convolutional Networks*, ICLR (2017). [Paper](https://arxiv.org/abs/1609.02907)
3. Hamilton, Ying and Leskovec, *Inductive Representation Learning on Large Graphs*, NeurIPS (2017). [Paper](https://proceedings.neurips.cc/paper_files/paper/2017/hash/5dd9db5e033da9c6fb5ba83c7a7ebea9-Abstract.html)
4. Truong et al., *Graph Neural Networks for Pressure Estimation in Water Distribution Systems* (2023). [Paper](https://arxiv.org/abs/2311.10579)
5. [WNTR SI unit documentation](https://usepa.github.io/WNTR/units.html)

Full scientific references and protocol-specific source attribution appear in
the engineering reports. Cite this software through [CITATION.cff](CITATION.cff)
and acknowledge the DiTEC-WDN authors when using the derived evidence.

## Research Boundaries and License

The code is MIT-licensed. Public DiTEC-derived aggregates are attributed to the original authors under CC BY 4.0; see [third-party data](THIRD_PARTY_DATA.md). The included graph and replay data are artificial. No raw individual source pressures, field topology, operational inputs, or private trained assets are redistributed. Independently validate any new dataset and do not use this demonstration for operational decisions.

---

## Author

**Amir Mohammad Mahmoudian**

AI/ML Engineering · Computer Science · Systems Theory

[GitHub](https://github.com/mahmmooudian) ·
[Portfolio](https://mahmmooudian.github.io/) ·
[Hugging Face](https://huggingface.co/Mahmmooudian)

Related research: [Type² Uncertainty Lab](https://github.com/mahmmooudian/type2-uncertainty-lab)
and [Med-AGCNet V2](https://github.com/mahmmooudian/Med-AGCNet-V2).

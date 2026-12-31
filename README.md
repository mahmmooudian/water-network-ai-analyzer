# Water Network AI Analyzer V2

### Hydraulic Intelligence Research Workbench for Pressure Estimation, Graph Learning and Uncertainty Quantification

**Industrial AI · Graph Neural Networks · Time-Series Forecasting · Hydraulic Verification · Scientific Evaluation**

[![Python](https://img.shields.io/badge/Python-3.11--3.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Graph Learning](https://img.shields.io/badge/Graph%20Learning-GCN%20%2B%20GraphSAGE-176B82)](#9-graph-neural-network-architecture)
[![Data](https://img.shields.io/badge/Dataset-DiTEC--WDN-2563EB)](https://huggingface.co/datasets/rugds/ditec-wdn)
[![WNTR](https://img.shields.io/badge/Simulation-WNTR%20%2F%20EPANET-0284C7)](#23-independent-numerical-verification)
[![FastAPI](https://img.shields.io/badge/FastAPI-Read--only%20API-009688?logo=fastapi&logoColor=white)](#30-programmatic-api)
[![Version](https://img.shields.io/badge/Version-2.0.0rc3-blue)](CITATION.cff)
[![CI](https://github.com/mahmmooudian/water-network-ai-analyzer/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/mahmmooudian/water-network-ai-analyzer/actions/workflows/ci.yml)
[![License](https://img.shields.io/github/license/mahmmooudian/water-network-ai-analyzer)](LICENSE)
[![Research](https://img.shields.io/badge/Status-Research%20Implementation-7C3AED)](docs/RC3_CONFIRMATORY.md)

---

## 1. Executive Summary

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

The project is an integrated experimental framework rather than a standalone regression script. Its core contribution is the explicit separation of supervised aggregate forecasting, artificial graph reconstruction, uncertainty assessment, independent numerical evidence and the user-facing replay.

Three distinct evidence paths are combined in one software architecture:

- Simulation-derived public pressure-summary experiments with scenario-level separation.
- Artificial graph studies with controlled comparator families and independent graph draws.
- Analytical and numerical verification on separately constructed passive synthetic cases.

The monitoring workspace exposes recorded evidence without substituting predictions for measurements.

> Research-use-only implementation. The project has not been validated on an operating network and is not intended for operational decisions, control or safety certification.

---

## 2. Research at a Glance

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

---

## 3. Key Experimental Results

### 3.1 Aggregate Pressure Performance

| Metric | Frozen confirmation result |
|---|---:|
| Reserved known-network scenarios | 300 |
| Reconstruction reference MAE | 1.1921 m |
| Reconstruction selected MAE | 0.4001 m |
| Reconstruction scenario coverage | 93.3% |
| Forecast reference MAE | 1.0568 m |
| Forecast selected MAE | 0.7675 m |
| Forecast scenario coverage | 88.7% |

Both selected point estimators improve the matched reference on the reserved known-network scenarios. The forecasting interval does not reach the nominal 90% scenario-coverage target.

### 3.2 Node-Level Reconstruction

| Evaluation domain | Harmonic MAE (m) | GraphSAGE-harmonic MAE (m) | Relative hybrid improvement |
|---|---:|---:|---:|
| Mild profile, known topology | 0.0229 | 0.0232 | Negative |
| Weighted profile, known topology | 0.3835 | 0.1947 | +49.23% |
| Weighted profile, unseen topology | 0.3694 | 0.4604 | -24.62% |

A learned model is not treated as automatically superior to harmonic interpolation.

### 3.3 Numerical Verification and Software Qualification

| Metric | Recorded result |
|---|---:|
| Distinct qualifying passive cases | 96 |
| Independent solver evaluations | 192/192 accepted |
| Direct cross-solver case comparisons | 96/96 passed |
| Fault injections withheld | 552/552 |
| Maximum pressure discrepancy vs analytic reference | 5.208 mm |
| Full local tests | 135/135 |
| Public CI tests | 132 passed; 3 expected data-only skips |
| Full / public checksums verified | 227 / 219 |
| Pre-merge push and pull request checks | 10/10 |
| RC3 post-merge main checks | 5/5 |

These numbers measure separate validation dimensions and must not be combined into a single accuracy score.

### 3.4 Research Interpretation

The application demonstrates reproducible synthetic research, controlled comparison against simple references, explicit uncertainty and tested software packaging.

However:

- The neural correction deteriorates on unseen topology.
- Aggregate coverage under fresh simulated domain shift may collapse.
- The RC3 clean simultaneous graph coverage is 86.11%, below the intended 90%.
- A directional significance result does not establish a significant average effect.
- Artificial numerical agreement is not physical validation.

The remaining scientific limitations are retained in the published evidence.

---

## 4. Table of Contents

- [Research Motivation](#5-research-motivation)
- [Research Objectives](#6-research-objectives)
- [System Architecture](#7-system-architecture)
- [Aggregate Machine Learning Architecture](#8-aggregate-machine-learning-architecture)
- [Graph Neural Network Architecture](#9-graph-neural-network-architecture)
- [Fixed-Policy Noise-Aware Reconstruction](#10-fixed-policy-noise-aware-reconstruction)
- [Dataset and Data Integrity](#11-dataset-and-data-integrity)
- [Data Processing Pipeline](#12-data-processing-pipeline)
- [Experimental Protocol](#13-experimental-protocol)
- [Training and Evaluation](#14-training-and-evaluation)
- [Evaluation Metrics](#15-evaluation-metrics)
- [Recorded Benchmark Results](#16-recorded-benchmark-results)
- [Controlled Model Comparisons](#17-controlled-model-comparisons)
- [Baseline Architectures](#18-baseline-architectures)
- [Computational Complexity](#19-computational-complexity)
- [Statistical Analysis](#20-statistical-analysis)
- [Uncertainty Calibration](#21-uncertainty-calibration)
- [Generalization Analysis](#22-generalization-analysis)
- [Independent Numerical Verification](#23-independent-numerical-verification)
- [Research Figures](#24-research-figures)
- [Software Architecture](#25-software-architecture)
- [Repository Structure](#26-repository-structure)
- [Technology Stack](#27-technology-stack)
- [Installation](#28-installation)
- [Usage](#29-usage)
- [Programmatic API](#30-programmatic-api)
- [Testing and Quality Assurance](#31-testing-and-quality-assurance)
- [Reproducibility](#32-reproducibility)
- [Research Artifacts](#33-research-artifacts)
- [Research Limitations](#34-research-limitations)
- [Future Research Directions](#35-future-research-directions)
- [Ethical Considerations](#36-ethical-considerations)
- [Related Research](#37-related-research)
- [Citation](#38-citation)
- [Release History](#39-release-history)
- [Author](#40-author)
- [License](#41-license)

---

## 5. Research Motivation

Water-network pressure research faces interacting challenges in measurement availability, temporal dependence, graph representation, numerical consistency and model uncertainty.

A model that predicts a pressure summary accurately on one simulated distribution may not transfer to a new topology or scenario regime. Random row-level splits can also make related observations appear independent.

The design therefore distinguishes four questions:

1. Can simple historical or contemporaneous measurements predict an aggregate quantity?
2. Does a graph-aware method improve hidden-node reconstruction compared with a classical graph reference?
3. Are its intervals reliable at the group level, including under distribution shift?
4. Can separately generated simulation evidence satisfy a predeclared numerical acceptance protocol?

The objective is not to maximize a single favorable metric. It is to establish which claims are supported by controlled evidence and which are not.

---

## 6. Research Objectives

1. Establish an explicit, testable domain contract with units and finite-data validation.
2. Build a reproducible CPU-first experimental pipeline.
3. Use deterministic scenario-disjoint and held-network partitions.
4. Compare classical, tree-based, residual and graph-learning models.
5. Separate fitting, selection, calibration and held-out evaluation.
6. Assess generalization and retain adverse outcomes.
7. Quantify uncertainty at scenario and graph cluster levels.
8. Compare observations, forecasts and reconstructed values without conflating tasks.
9. Verify artificial passive numerical cases against a separate analytic reference.
10. Detect invalid, incomplete and stale evidence.
11. Evaluate display performance without claiming full hydraulic throughput.
12. Provide a read-only local application with traceable recorded results.
13. Document dependencies, assumptions, data attribution and reproducibility.
14. Provide independently inspectable GitHub Actions results.

Software correctness, numerical consistency, model quality, calibration and field validity are separate research objectives.

---

## 7. System Architecture

### 7.1 Research Workflow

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

### 7.2 Architectural Layers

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

### 7.3 Evidence Flow

```mermaid
flowchart TD
    A["Simulation-derived aggregate pressure"] --> B["Scenario-grouped evidence"]
    C["Artificial graph experiment"] --> D["Frozen node-estimation evidence"]
    E["Independent passive numerical case"] --> F["Numerical acceptance evidence"]
    G["Separate fictional replay"] --> H["Typed local data catalog"]
    B --> H
    D --> H
    F --> H
    H --> I["Read-only research workspace"]
```

The three research paths produce recorded results and cannot promote an unverified replay to independently accepted numerical evidence.

---

## 8. Aggregate Machine Learning Architecture

### 8.1 Task Definition and Features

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

### 8.2 Residual Model Formulation

The offset-equivariant residual architecture centers level features around a simple reference and learns target residuals rather than absolute values. Its candidate model space preserves the reference as a valid outcome.

For a direct estimator, the predicted level is the learned function of the raw features. For a residual estimator, the output is the reference plus a weighted correction. The direct and residual options are compared under the same scenario grouping.

The residual ensemble averages the output of independently initialized MLP members. Training and scaling are local to the fit partition. Validation chooses a family and a blend weight; the reserve and external labels are not used for this choice.

In the known-domain selection the objective is mean validation-domain MAE. For transfer the objective is minimax source-domain relative error followed by mean relative error and blend weight. This is a conservative selection procedure, not a guarantee that an unseen network will behave like the sources.

### 8.3 Measured Implementation Boundary

The aggregate experiments are implemented in [phase3.py](water_network_ai/benchmark/phase3.py) and the [baseline evaluator](water_network_ai/benchmark/evaluate.py). They predict documented aggregate targets. The original 120-row regression smoke check is a software execution check, not a comparable empirical benchmark.

---

## 9. Graph Neural Network Architecture

### 9.1 Graph Representation and Features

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

### 9.2 Message-Passing and Hybrid Design

The graph model family combines shared weights with an observed-boundary mask. A GCN uses symmetric normalized aggregation. Mean-SAGE combines the current embedding with an aggregate of adjacent embeddings. The hybrid learns a residual around harmonic head interpolation.

The hidden-node labels are used for training and scoring, not as inference inputs. A mask ensures observed entries are copied from the observations. The mild and weighted profiles have a matched comparator set within each profile; the second profile changes simulated distributions and is not an isolated edge-weight ablation.

The complete implementation and benchmark definitions are linked in [gnn_model.py](water_network_ai/benchmark/gnn_model.py) and [gnn_evaluate.py](water_network_ai/benchmark/gnn_evaluate.py).

### 9.3 Training Configuration

| Parameter | Recorded graph-study configuration |
|---|---|
| Hidden units | 32, 16 |
| Activation | ReLU |
| Optimizer | Adam |
| Learning rate | 0.003 |
| L2 | 0.0001 |
| Fixed epochs | 80 |
| Batch size | 32 graph snapshots |
| Seeds | 42, 43, 44 |
| Inference ensemble | Average across three fits |
| Observed values | Copy exactly; loss and scoring only over hidden labels |

The benchmark contains four neural families, three seeds and two profiles, yielding 24 neural fits. The implementation uses shared graph operators and explicit finite-difference gradient tests. Transfer to arbitrary graph sizes is not established by this 16-junction study.

---

## 10. Fixed-Policy Noise-Aware Reconstruction

### 10.1 Motivation and Sequential Studies

The first graph-learning evaluation exposed poor external transfer. RC2 investigates three separately frozen studies over newly generated artificial graph instances rather than retuning the old held-out graphs.

| RC2 study | Candidate focus | Key conclusion |
|---|---|---|
| Spectral | Laplacian regularization and ridge residual | Underperformed after shift |
| Inferred spread | Observed spread, robust centering and simple references | Noisy error improved in some cases; clean estimates deteriorated |
| Declared synthetic noise | Prespecified injected-noise stratum | Simple harmonic/mean-head policy retained |

Results from different trials cannot be treated as matched ablations because the graph draws differ.

### 10.2 Frozen Policy

The third RC2 protocol distinguishes declared artificial measurement-noise levels rather than attempting to infer unknown sensor reliability. At zero injected noise, the policy retains the harmonic estimator; at the two tested nonzero levels, it uses the mean-head comparator. Unknown noise and unsupported feature descriptions are withheld in the RC2 research policy.

RC3 prospectively fixes this choice, without choosing a new candidate on its blind graphs. The selected policy is conditional on known synthetic metadata, not a real sensor-management system.

### 10.3 Independent Confirmation

The RC3 trial uses 60 graph draws, 24 calibration and 36 blind. The blind set comprises 432 simulated scenarios. Both observation fractions and three noise conditions are repeated within graph. Each graph, not each masked observation or time point, is the statistical sampling unit.

The quantitative outcome is reported in Sections 16 and 20. Evidence paths are [RC2 report](docs/RC2_SCIENTIFIC_HARDENING.md) and [RC3 report](docs/RC3_CONFIRMATORY.md).

---

## 11. Dataset and Data Integrity

### 11.1 Primary Simulation-Derived Dataset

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

### 11.2 Initial Network Subset

| Public simulated benchmark | Scenarios | Hourly states | Junctions |
|---|---:|---:|---:|
| CTOWN | 1,000 | 24,000 | 388 |
| ky14 | 1,000 | 24,000 | 377 |
| ky5 | 1,000 | 24,000 | 420 |
| Total | 3,000 | 72,000 | 1,185 |

The fresh Phase 3 domains add ky10 and D-town for a total of five simulated benchmark networks. Public data originate from the DiTEC-WDN corpus and the project distributes derived summaries and checksummed metadata.

See [dataset card](docs/PHASE2_DATASET_CARD.md) and [source manifest](protocol/phase2_sources.json). The original source arrays are not bundled.

### 11.3 Artificial Graph Data

| Study | Independent graph draws | Scenarios | Snapshots |
|---|---:|---:|---:|
| Initial and weighted profiles | 12 | 1,200 | 7,200 |
| RC2 trials | 54 | 1,620 | 6,480 |
| RC3 confirmation | 60 | 720 | 2,880 |

The protocols differ and must not be aggregated as though the samples were drawn from a common distribution. No real topology, equipment identifier or field reading is part of these graph fixtures.

### 11.4 Data Governance

The pipeline requires explicit source revision and hash, unique scenario/time keys, validated shape, complete expected time grid and disjoint observed/hidden groups. Raw individual node matrices and operational information are excluded. The DiTEC-derived evidence is licensed separately under CC BY 4.0, with original authors and modifications documented in [THIRD_PARTY_DATA.md](THIRD_PARTY_DATA.md).

---

## 12. Data Processing Pipeline

### 12.1 Source Validation and Feature Construction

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

### 12.2 Leakage Prevention

The observed subset is fixed using a content-independent procedure; no pressure labels influence selection. A state input and hidden-mean label refer to the same snapshot. Forecast windows require a strictly later target and six observed prior values from the same scenario. Group splitting precedes fitting of scaling, imputation or estimators.

The complete benchmark does not reinterpret a scenario identifier as absolute chronological time. Training, selection, calibration and confirmation each have independent roles. A previously examined test partition is not described as untouched.

### 12.3 Stored Artifacts

Derived feature tables are stored in Parquet with Zstandard compression; metrics are evaluated in float64. Experiment CSVs and manifests store provenance and results separately from models. Bundled replay data use JSON schema validation and byte-level integrity checks. Source control attributes preserve these bytes across Windows and Linux.

---

## 13. Experimental Protocol

### 13.1 Aggregate Grouping

| Partition | Original three-network scenarios | Role |
|---|---:|---|
| Training | 1,800 | Fit transforms and estimators |
| Selection | 225 | Phase 3 model and blend choice |
| Calibration | 225 | Phase 3 interval calibration |
| Earlier test | 450 | Exploratory evaluation |
| Reserve | 300 | First confirmation in Phase 3 |
| Fresh ky10 | 1,000 | Entirely unseen domain |
| Fresh D-town | 1,000 | Independent follow-up without retuning |

Phase 2 compares 2 tasks × 4 folds × 7 variants (56 runs); Phase 3 records 84 family/partition fits (98 estimator fits including members).

### 13.2 Graph Profile Split

| Group per graph profile | Scenario count |
|---|---:|
| Source training | 180 |
| Source selection | 30 |
| Selection-only graph | 50 |
| Source calibration | 30 |
| Selection graph calibration | 50 |
| Source test | 60 |
| Entirely unseen test graphs | 200 |

All model families within a profile use the same observation masks. Fraction conditions and times are clustered within scenario. Independent graph draws in later RC2 and RC3 protocols are different sampling units.

### 13.3 RC3 Confirmation Design

| Design factor | Scope |
|---|---:|
| Calibration graph draws | 24 |
| Blind graph draws | 36 |
| Scenarios per graph | 12 |
| Snapshots per scenario | 4 |
| Observation fractions | 25%, 50% |
| Noise conditions (m) | 0, 0.25, 0.75 |
| Blind paired cells | 2,592 |

The calibration freeze precedes blind generation. The paired graph-macro sign test is prespecified for the two noisy comparisons. A graph-level conformal score covers all the required hidden observations within a graph. Cells and individual readings are not treated as independent data.

---

## 14. Training and Evaluation

### 14.1 Model Training Workflow

Fitting, selection, calibration and final evaluation are distinct stages. Candidate preprocessing fits only training rows. Selection uses the prespecified validation objective.

Classical and neural configurations use fixed hyperparameters rather than an unconstrained test-set search. All random-seed choices are recorded. The three-seed residual MLP uses 32 and 16 hidden units, Adam and a predetermined iteration cap; some fits reached the cap, and convergence is not asserted.

### 14.2 Frozen Selection and Calibration

The selected family, blending weight, calibration values and relevant source artifacts are recorded as manifests. The evaluation path checks frozen evidence instead of silently retraining a different candidate or changing its interval.

For the initial and weighted graph profiles, weights are stored as NumPy artifacts. No held-target topology participates in fitting. The RC3 fixed policy has no learned architecture search in that trial.

### 14.3 Final Evaluation

Score each candidate on the allowed held-out observations. Compare to the corresponding reference under the same partition and measurement conditions. Record MAE, RMSE, tail error, bias, group coverage and interval width as applicable. Save failures and all protocol-relevant results. Interpret simulator checks separately from ML prediction error.

---

## 15. Evaluation Metrics

### 15.1 Mean Absolute Error

For target values $y_i$ and predictions $\hat y_i$:

$$
\mathrm{MAE}=\frac{1}{N}\sum_{i=1}^{N}|y_i-\hat y_i|
$$

MAE is reported in metres of pressure head.

### 15.2 Root Mean Squared Error

$$
\mathrm{RMSE}=\sqrt{\frac{1}{N}\sum_i(y_i-\hat y_i)^2}
$$

RMSE emphasizes larger errors.

### 15.3 Coefficient of Determination

$$
R^2=1-\frac{\sum_i(y_i-\hat y_i)^2}{\sum_i(y_i-\bar y)^2}
$$

R² is not a calibration metric and can be negative. This score is not sufficient to establish transfer performance.

### 15.4 Bias and Tail Error

$$
\mathrm{Bias}=\frac{1}{N}\sum_i(\hat y_i-y_i)
$$

A signed bias diagnoses directional error; the 95th percentile of absolute errors complements the mean by measuring a tail statistic.

### 15.5 Simultaneous Coverage and Interval Width

$$
\mathrm{Coverage}=\frac{1}{G}\sum_{g=1}^{G}\mathbf{1}\left\{\forall i\in g: L_i\le y_i\le U_i\right\}
$$

$$
\mathrm{Width}=\frac{1}{N}\sum_i(U_i-L_i)
$$

Groups are scenarios or independent graphs depending on the protocol. Row-level coverage does not imply simultaneous group coverage.

### 15.6 Relative Improvement and Paired Differences

$$
\mathrm{Reduction}=100\frac{\mathrm{MAE}_{ref}-\mathrm{MAE}_{candidate}}{\mathrm{MAE}_{ref}}
$$

The paired difference is candidate MAE minus reference MAE. A negative difference favors the candidate. Relative improvements are conditional on the reported reference and domain.

---

## 16. Recorded Benchmark Results

### 16.1 Phase 2 Baseline Comparison

| Phase 2 family | Reconstruction test MAE (m) | Forecast test MAE (m) |
|---|---:|---:|
| Training mean | 18.325 | 18.005 |
| Task-specific reference | 1.203 | 0.905 |
| Ridge | 0.557 | **0.765** |
| HistGradientBoosting | **0.543** | 0.809 |
| XGBoost (3-seed mean) | 0.559 | 0.877 |

### 16.2 Phase 3 Reserve Confirmation

| Task | Reference MAE | Phase 2 family MAE | Phase 3 MAE | Scenario coverage |
|---|---:|---:|---:|---:|
| Reconstruction | 1.192 | 0.503 | 0.400 | 93.3% |
| Forecast | 1.057 | 0.883 | 0.768 | 88.7% |

The reserve was evaluated for the first time in Phase 3. It is no longer an untouched test set for future tuning.

### 16.3 Graph Learning Results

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

### 16.4 RC2 Sequential Trials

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

### 16.5 RC3 Fixed-Policy Confirmation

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

### 16.6 Summary of Result Scope

All values are conditional on simulation or artificial experiments. Each study's sampling unit, baseline and target differ. Performance on operating infrastructure is not established.

---

## 17. Controlled Model Comparisons

### 17.1 Matched Reference Families

The same-profile comparison includes pressure mean, head mean, harmonic head, Ridge residual, MLP, GCN, Mean-SAGE and SAGE-harmonic. This is a model family comparison under a shared protocol; it is not a parameter-matched isolated component ablation.

The neural family that benefits most in a particular known-domain experiment is not assumed to provide the same benefit under shift.

### 17.2 Noise Stress on Known and Unseen Graphs

| Profile / domain | Model | Noisy MAE (m) | Noisy simultaneous coverage |
|---|---|---:|---:|
| Mild known | Harmonic | 0.1317 | 28.3% |
| Mild known | SAGE-harmonic | 0.1317 | 28.3% |
| Mild unseen | Harmonic | 0.1409 | 72.2% |
| Mild unseen | SAGE-harmonic | 0.1409 | 72.2% |
| Weighted known | Harmonic | 0.4181 | 90.8% |
| Weighted known | SAGE-harmonic | 0.2572 | 86.7% |
| Weighted unseen | Harmonic | 0.4483 | 91.8% |
| Weighted unseen | SAGE-harmonic | 0.4963 | 74.0% |

The injected noise affects observed synthetic values only. Calibration remains frozen on clean conditions. The degraded interval results are retained.

### 17.3 Sequential Independent RC2 Study Results

| Trial | Declared noise (m) | Harmonic MAE | Selected MAE | Adaptive coverage |
|---|---:|---:|---:|---:|
| Spectral | 0 | 0.011753 | 0.013888 | 95.0% |
| Spectral | 0.25 | 0.141313 | 0.233437 | 30.6% |
| Spectral | 0.75 | 0.408571 | 0.684095 | 25.3% |
| Inferred spread | 0 | 0.012567 | 0.074067 | 58.1% |
| Inferred spread | 0.25 | 0.140282 | 0.124793 | 80.6% |
| Inferred spread | 0.75 | 0.410872 | 0.242991 | 91.1% |
| Declared noise | 0 | 0.004868 | 0.004868 | 94.2% |
| Declared noise | 0.25 | 0.124093 | 0.082590 | 80.0% |
| Declared noise | 0.75 | 0.367682 | 0.194881 | 88.9% |

The later trials were motivated by earlier results and generated new graph instances. These are transparent sequential studies, not a single matched factorial experiment.

---

## 18. Baseline Architectures

### 18.1 Aggregate Baselines

| Family | Purpose |
|---|---|
| Training mean | Establish a constant predictor using train labels alone |
| Observed-sensor mean | Simple contemporaneous reconstruction reference |
| Persistence | Carry the final observed historical aggregate forward |
| Ridge | Regularized linear comparator |
| HistGradientBoosting | Nonlinear CPU tree ensemble |
| XGBoost | Histogram-based gradient boosting with prespecified seeds |
| Residual MLP ensemble | Nonlinear correction around a simple reference |

The reference always remains eligible in model selection.

### 18.2 Graph Baselines

| Family | Graph information | Learned correction |
|---|---|---|
| Pressure mean | No | No |
| Head mean | Elevation-adjusted observations | No |
| Harmonic head | Graph Laplacian and observed boundary | No |
| Ridge | Observed-only features | Linear |
| MLP | Observed-only features | Neural |
| GCN | Symmetric normalized adjacency | Neural |
| Mean-SAGE | Shared neighboring aggregation | Neural |
| SAGE-harmonic | Harmonic anchor plus graph aggregation | Neural |

Use the classical, weighted or learned comparator supported by the specific research protocol; these are not operational decision rules.

---

## 19. Computational Complexity

### 19.1 Recorded Graph Model Capacity

| Candidate | Trainable parameters |
|---|---:|
| Ridge | 6 |
| MLP | 737 |
| GCN | 737 |
| Mean-SAGE | 1,409 |
| SAGE-harmonic | 1,473 |

No parameter count alone establishes latency or memory efficiency.

### 19.2 Sparse Numerical Kernel

| Metric on abstract 4,096-node graph | Recorded RC2 measurement |
|---|---:|
| Edges | 5,460 |
| Sparse adjacency bytes | 147,428 |
| Dense adjacency bytes | 134,217,728 |
| Median kernel time | 4.24 ms |
| P95 kernel time | 4.45 ms |
| Dense/sparse numerical parity in tested smaller fixtures | < 4.1e-14 |

Results are local CPU mathematical-kernel measurements over synthetic vectors; adjacency storage is not total process memory, and kernel timings are not end-to-end hydraulic throughput. See [sparse scaling CSV](results/hardening_declared/sparse_scaling.csv).

### 19.3 Actual Display Workload

| Fixture nodes | Links | Assets | Replay median (ms) | Replay P95 (ms) | CSV rows |
|---:|---:|---:|---:|---:|---:|
| 100 | 143 | 243 | 33.35 | 34.60 | 6,075 |
| 500 | 735 | 1,235 | 40.30 | 69.00 | 30,875 |
| 1,000 | 1,479 | 2,479 | 67.15 | 113.50 | 61,975 |

All three fixtures passed with zero browser errors and no HTTP(S) requests.
These figures are observed CPU Chromium replay-display measurements on
fabricated UI-only values, not hydraulic simulation timing, field system
throughput or a city-scale operating claim.

### 19.4 Measurement Boundaries

The renderer test measures actual interaction processing on display-only fixtures. The mathematical kernel and browser measurements address separate computational units. Neither is a field deployment benchmark. Performance can change with OS, hardware, input shape, browser, BLAS or dependency versions.

---

## 20. Statistical Analysis

### 20.1 Statistical Objectives

Paired comparisons distinguish observed differences from uncertainty about the experimental distribution. Sampling units are explicit: scenarios for fixed-domain experiments and independent graph draws for RC3. Neither node counts nor repeated times are independent graph replications.

### 20.2 Bootstrap Intervals

| Comparison | Sampling design | Replicates |
|---|---|---:|
| Phase 2 | Scenario-cluster, within-network descriptive bootstrap | 300 |
| Phase 3 | Scenario-cluster, stratified by network | 1,000 |
| Initial GNN profiles | Paired scenario bootstrap stratified by graph | 1,500 |
| RC3 | Independent graph-cluster descriptive bootstrap | 20,000 |

Confidence intervals conditional on fixed graphs are not generalization intervals over all possible topologies.

### 20.3 Graph Hybrid Paired Comparison

| Profile | Domain | Candidate minus harmonic MAE (m) | Descriptive 95% interval (m) |
|---|---|---:|---|
| Mild | Known | +0.00031 | [0.00025, 0.00037] |
| Mild | Unseen | +0.00037 | [0.00033, 0.00040] |
| Weighted | Known | -0.18879 | [-0.21919, -0.16049] |
| Weighted | Unseen | +0.09094 | [0.07376, 0.10828] |

The intervals retain the known-domain benefit and unseen-domain deterioration; they are descriptive under the fixed profiles.

### 20.4 RC2 Exact Paired Diagnostics

For the third RC2 trial, the two adjusted sign-flip p-values are 0.09375 and 0.0625. Neither reaches 0.05. The small six-graph blind sample does not establish significance.

### 20.5 RC3 Confirmatory Sign Test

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

### 20.6 Multiple-Comparison Correction and Interpretation

RC3 prespecifies a two-sided exact sign test for the two nonzero noise comparisons and adjusts the two p-values using Holm's procedure.

Directional wins are 32 of 36 and 35 of 36. The adjusted p-values support the directional hypotheses on the artificial generator distribution. At moderate noise the descriptive mean-delta interval crosses zero, so significant mean superiority is not established. No arbitrary topology or field generalization follows.

---

## 21. Uncertainty Calibration

### 21.1 Group-Level Split Conformal Method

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

### 21.2 Aggregate Calibration Results

| Task / fresh set | Candidate | Scenario coverage | Row coverage | Mean width (m) |
|---|---|---:|---:|---:|
| State reserve | Selected | 93.3% | 98.3% | 2.79 |
| State reserve | Reference | 95.0% | 98.4% | 5.26 |
| Forecast reserve | Selected | 88.7% | 97.9% | 15.09 |
| Forecast reserve | Reference | 89.7% | 98.1% | 17.67 |
| State external ky10 | Selected | 0.0% | 0.0% | 5.95 |
| Forecast external ky10 | Selected | 0.0% | 2.3% | 41.95 |

Nominal coverage is 90% at the scenario level. The fresh external results illustrate calibration failure even when an interval was generated.

### 21.3 RC2 Supported Subset and Abstention

| Noise (m) | Overall adaptive coverage | In-support fraction | In-support coverage | Adaptive width (m) |
|---|---:|---:|---:|---:|
| 0 | 94.17% | 45.28% | 98.77% | 0.3051 |
| 0.25 | 80.00% | 58.89% | 93.40% | 0.7505 |
| 0.75 | 88.89% | 58.89% | 95.75% | 2.0521 |

Conditional coverage is purchased by abstaining on 41–55% of cases. It may not be generalized to all inputs, and accepted values remain unverified estimates.

### 21.4 RC3 Simultaneous Graph Coverage

| Noise (m) | Covered / 36 | Empirical graph coverage | Exact 95% binomial CI | Scenario coverage | Mean width (m) |
|---|---:|---:|---|---:|---:|
| 0 | 31 | 86.11% | [70.5%, 95.3%] | 92.25% | 0.953 |
| 0.25 | 35 | 97.22% | [85.5%, 99.9%] | 99.19% | 3.549 |
| 0.75 | 36 | 100.0% | [90.3%, 100%] | 100.0% | 7.403 |

The 23rd-ranked score from 24 calibration graphs sets the nominal 90% graph-level interval within each declared synthetic stratum. Empirical clean graph coverage misses the target. High noise coverage comes with wide intervals and cannot be interpreted as operational suitability.

---

## 22. Generalization Analysis

### 22.1 Aggregate Transfer

In Phase 2, validation-selected learned candidates deteriorate against simple references on unseen networks. In Phase 3, the fresh ky10 contains extreme finite simulated pressures; state MAE is 6260.671 m and forecast MAE 797.377 m, each matching the selected reference, with zero scenario coverage. D-town state coverage is 2.2% even though all scenarios pass the source descriptor envelope. These are adverse results, not hidden or excluded successes.

### 22.2 Held-Topology Graph Results

| Weighted profile | Harmonic MAE (m) | Hybrid MAE (m) |
|---|---:|---:|
| Known source test | 0.3835 | 0.1947 |
| Fully unseen graphs | 0.3694 | 0.4604 |

The performance reversal supports domain-aware caution. The calibrated weighted hybrid covers 74.25% of unseen scenarios compared with harmonic 91.00%, and its unseen-topology mean error is higher.

### 22.3 Perturbed Aggregate Inputs

| Reserve task | Condition | Selected MAE (m) | Scenario coverage |
|---|---|---:|---:|
| State | Clean | 0.400 | 93.3% |
| State | Synthetic common noise 0.15 m | 0.423 | 83.3% |
| State | Synthetic offset +0.50 m | 0.612 | 77.3% |
| Forecast | Clean | 0.768 | 88.7% |
| Forecast | Synthetic common noise 0.15 m | 0.806 | 64.3% |
| Forecast | Synthetic offset +0.50 m | 1.021 | 60.3% |

These are documented perturbations on artificial aggregates, not field sensor performance. Clean calibration remains frozen.

---

## 23. Independent Numerical Verification

### 23.1 Numerical Acceptance and Evidence Contracts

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

### 23.2 Controlled Synthetic Acceptance Results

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

### 23.3 Cross-Solver Checks

| Quantity | Maximum direct discrepancy |
|---|---:|
| Head | 1.436e-5 m |
| Pressure | 1.166e-5 m |
| Flow | 8.048e-9 m³/s |
| Demand | 8.048e-9 m³/s |

The two solver engines share physical assumptions. Direct agreement is not a field measurement or physical calibration result.

### 23.4 Integrity and Failure Handling

The initial default convergence path yielded one rejected case despite returning a converged status. The corrected audit retained the failure, preserved the acceptance criteria and repeated the numerical comparison. An earlier overlapping attempt was retained but excluded from the independent count.

The 23-category fault-injection matrix includes malformed axes and labels, missing evidence, nonfinite values, inconsistent units, stale payloads and out-of-tolerance results. All 552 injections were withheld from the qualifying numerical display path. The demonstration replay and model estimates are never promoted into verified evidence on numerical output alone.

---

## 24. Research Figures

### 24.1 Scenario-Grouped Aggregate Benchmark

Phase 2 compares matched model families on held scenarios.

![Scenario-Grouped Aggregate Benchmark](results/phase2/scenario_grouped_mae.png)

### 24.2 Aggregate Confirmation Results

Phase 3 reserve comparison using fresh known-network scenarios.

![Aggregate Confirmation Results](results/phase3/known_confirmation.png)

### 24.3 External Transfer Results

Fresh simulated-domain error is retained rather than hidden.

![External Transfer Results](results/phase3/transfer_confirmation.png)

### 24.4 Calibration under Perturbations

Scenario coverage varies under controlled synthetic feature perturbations.

![Calibration under Perturbations](results/phase3/conformal_coverage.png)

### 24.5 Artificial Graph Profiles

Abstract graph families are constructed for the benchmark; no actual location is present.

![Artificial Graph Profiles](results/gnn_comparison/abstract_topologies.png)

### 24.6 Graph Model Comparison

Known and unseen profiles demonstrate a transfer-performance reversal.

![Graph Model Comparison](results/gnn_comparison/model_comparison.png)

### 24.7 Noise Response

Artificial observed-input stress comparisons.

![Noise Response](results/gnn_comparison/noise_comparison.png)

### 24.8 Numerical Acceptance

Errors normalized to fixed artificial-case acceptance tolerances.

![Numerical Acceptance](results/phase4_figures/tolerance_margin.png)

### 24.9 Numerical Remediation

Original detected discrepancy and correction retained.

![Numerical Remediation](results/phase4_figures/fork_remediation.png)

### 24.10 RC3 Evidence Panel

Actual application screenshot of recorded confirmatory evidence.

![RC3 Evidence Panel](docs/screenshots/rc3_evidence.jpg)

---

## 25. Software Architecture

### 25.1 Monitoring Workbench

![Night-mode actual dashboard](docs/screenshots/network_dark.jpg)

The bundled network contains 51 fictional assets (22 nodes and 29 links), three profiles and 25 snapshots. Inspect all equipment, step through simulated hours, show pressure/head/demand/flow layers and reading labels, review asset connections and descriptive statistics, compare aligned scenario traces, search the asset register and export CSV files. Benchmark charts distinguish recorded model estimates from numerical verification. No live equipment connection or commands exist.

![Scenario comparison](docs/screenshots/comparison_dark.jpg)

### 25.2 Workspace Capabilities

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

### 25.3 Validation and Provenance

The API catalog exposes only the bundled artificial simulation and sampled research results. It validates hashes, strict response schemas and identifiers before loading the data. Research, replay and numerical acceptance are separate views of different evidence. No equipment commands or live telemetry are available.

### 25.4 Engineering Principles

- Modular research and UI layers with a stable platform boundary.
- Deterministic, finite data contracts and explicit units.
- Read-only local workspace.
- Failure-preserving evidence interpretation.
- Offline preview with no HTTP(S) requests.
- Repeatable tests and packaging across documented operating systems.

---

## 26. Repository Structure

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

---

## 27. Technology Stack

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

---

## 28. Installation

### 28.1 Clone and Create a Virtual Environment

For local use: use an isolated Python 3.11–3.13 environment.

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

### 28.2 Install the Package

```bash
python -m pip install ".[web]"
```

For benchmark and desktop development, install the relevant optional extras:

```bash
python -m pip install ".[web,test,desktop,hydraulics,benchmark]"
```

### 28.3 Recorded CPU Reference Environment

For the exact tested Linux x86_64 / CPython 3.12 CPU environment:

```bash
python -m pip install -r requirements-cpu-tested.txt
python -m pip install --no-deps .
python -m pip check
python scripts/run_release_tests.py --profile public
```

---

## 29. Usage

### 29.1 No-Install Offline Preview

**No installation:** download the repository or release source archive and open `preview/Water_Network_AI_Monitoring_Preview.html` in a local browser. It includes the complete synthetic replay and does not request HTTP(S) resources.

### 29.2 Start the Monitoring Application

```bash
python -m water_network_ai.webapp --open
```

Visit http://127.0.0.1:8080. Windows users can launch using [start_dashboard.bat](start_dashboard.bat) after dependencies are installed. Linux and macOS users can use [start_dashboard.sh](start_dashboard.sh).

Replay supports three fictional scenarios, historical navigation, view layers, per-asset inspection and CSV exports. It does not connect to equipment.

### 29.3 CLI Smoke Check

```bash
python -m water_network_ai --smoke-test
```

This checks the separate toy regression execution path rather than reproducing the full research benchmark.

### 29.4 Browser Validation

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

---

## 30. Programmatic API

### 30.1 Read-only Service Contract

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

### 30.2 Local Catalog Example

The catalog and evidence endpoints expose recorded artificial results. The OpenAPI JSON is available for local schema inspection. CSV output contains scope and evidence status. The service binds to the loopback interface and is not presented as a public internet API.

---

## 31. Testing and Quality Assurance

### 31.1 Regression Test Profiles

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

### 31.2 Measured Test Coverage

| Verification suite | Result |
|---|---|
| Full Linux source tests with separate aggregate data | 135/135 |
| Public source profile | 132 passed; 3 expected skips |
| Full integrity | 227 hashes |
| Public integrity | 219 hashes; 8 intentionally absent Parquet resources |
| Research records reconciled | 52 |
| Desktop/mobile browser interaction | 19 test groups |
| Appearance checks | 9 groups; 20 sampled contrast ratios |
| Actual renderer scalability | 3 fixtures |
| Offline preview | No HTTP(S) requests |
| Built wheel and installed smoke test | Successful |
| GitHub Actions RC3 post-merge | 5/5 successful jobs |

These results refer to documented tested environments and protocol boundaries.

### 31.3 Continuous Integration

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

### 31.4 Validation Boundaries

The original Windows checkout converted line endings and caused bundled evidence hash failures. The problem was corrected with repository-level attributes, and the exact scientific files remained unchanged. The subsequent Windows/Linux jobs and separate PR checks passed. The prior failed run remains visible; no integrity checks were suppressed.

---

## 32. Reproducibility

### 32.1 Available Reproduction Components

Prespecified JSON protocols, input manifests, frozen model selection, trained numerical artifacts, experiment tables, documentation and source tests are included. Code and summary evidence can be inspected without refitting models.

### 32.2 Original Preparation and Independent Replication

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

### 32.3 RC3 Public and Full Profiles

Public reproduction does not require the eight separate aggregate Parquet files. For the full profile, prepare or extract them at the exact manifest paths and use:

```bash
python scripts/run_release_tests.py --profile full
python scripts/verify_release_evidence.py --profile full
```

The full profile rejects every skip. These scripts verify stored evidence and regression properties; they do not re-run every model fit.

### 32.4 Reproducibility Levels

| Level | Action | What is established |
|---|---|---|
| Presentation | Launch offline preview | Access to recorded simulated evidence |
| Public software | Execute public regression and audit | Present source artifacts, checks and package behavior |
| Complete software | Install separately prepared aggregate data; execute full profile | Full software/integrity tests |
| Scientific replication | Use fresh controlled outputs and protocol-specific scripts | Independent experimental reproduction subject to setup and data access |

A reproducible result under the recorded synthetic experiment does not constitute an independent field trial.

---

## 33. Research Artifacts

### 33.1 Engineering Documentation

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

### 33.2 Recorded Results and Statistical Evidence

| Directory or artifact | Purpose |
|---|---|
| [Phase 2 results](results/phase2/) | Baseline comparison and transfer evidence |
| [Phase 3 results](results/phase3/) | Aggregate reserve, paired comparison, calibration and support |
| [Graph comparison](results/gnn_comparison/) | Model families, held-topology and paired graph-study diagnostics |
| [Phase 4 results](results/phase4/) and [fresh suite](results/phase4_fresh/) | Numerical acceptance and fault checks |
| [RC2 declared-noise evidence](results/hardening_declared/) | Frozen candidate, calibration, paired diagnostics and scaling |
| [RC3 confirmation](results/rc3_confirmatory/) | Frozen policy, blind-cell metrics, graph sign tests and coverage |
| [RC3 evidence audit](docs/RC3_EVIDENCE_AUDIT.json) | Full hash and result reconciliation |
| [RC3 load evidence](docs/RC3_UI_SCALE_TEST.json) | Actual renderer stress results |

Artifact directories accompany the measured results; earlier rejected experiments remain recorded.

---

## 34. Research Limitations

### 34.1 Scientific and Engineering Boundaries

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

### 34.2 Data and External Validity

The corpus subset is not a population sample of real water systems. The held benchmark domains contain extreme or miscalibrated simulated aggregate values. No actual utility source was provided; no field performance is claimed.

### 34.3 Calibration Under Shift

RC3 clean whole-graph empirical coverage is below 90%; high-noise intervals are wide; RC2 abstains for a substantial share of inputs. Coverage conditions require exchangeability. No uncertainty framework establishes safe operation.

### 34.4 Architectural Superiority

A more complex architecture is not intrinsically better. GraphSAGE-harmonic deteriorates on held topologies and classical references win in some settings; RC3's fixed estimator is not a GNN architecture claim.

### 34.5 Numerical and Verification Limits

Independent numerical verification applies to passive artificial cases under their documented assumptions. It is not validation of arbitrary active components, real-network operations, transient hydraulics or other physical regimes.

### 34.6 Deployment and Interface Limits

UI fixtures are synthetic display loads only. Sampled contrast checks are not comprehensive accessibility certification. The loopback-only application is not a remotely connected, multi-tenant operational service.

---

## 35. Future Research Directions

- Acquire an authorized, anonymized independent aggregate field benchmark and freeze an appropriate evaluation plan.
- Use more independent artificial graph families and prespecified paired comparisons.
- Investigate calibration under distribution shift and uncertainty in observed noise metadata.
- Measure full workload scalability separately from numerical-kernel and UI-only timing.
- Pursue independent review and replication of the numerical acceptance studies.
- Expand documentation and tests based on reproduced failures.

Each is a prospective research direction, not a completed result. A change in target domain requires separate evaluation rather than extrapolation from RC3.

---

## 36. Ethical Considerations

This repository is an academic research and simulation workbench. It is not a system for monitoring, commanding or making decisions about an actual water-distribution network.

No operational topology, device credentials, locations, field readings or control interfaces are redistributed. The field-evidence protocol is aggregate-only and requires authorized offline inputs; its test fixtures are invented. Source data attribution is maintained. Invalid or missing evidence is withheld rather than labeled verified. Negative performance and calibration results must remain visible.

Results should be communicated with the provenance, uncertainty and study limitations intact. Researchers must obtain appropriate permissions before collecting or sharing new data.

---

## 37. Related Research

1. Truong et al., *DiTEC-WDN: A Large-Scale Dataset of Hydraulic Scenarios across Multiple Water Distribution Networks*, Scientific Data 12, 1733 (2025). [DOI](https://doi.org/10.1038/s41597-025-06026-0) · [Dataset](https://huggingface.co/datasets/rugds/ditec-wdn)
2. Kipf and Welling, *Semi-Supervised Classification with Graph Convolutional Networks*, ICLR (2017). [Paper](https://arxiv.org/abs/1609.02907)
3. Hamilton, Ying and Leskovec, *Inductive Representation Learning on Large Graphs*, NeurIPS (2017). [Paper](https://proceedings.neurips.cc/paper_files/paper/2017/hash/5dd9db5e033da9c6fb5ba83c7a7ebea9-Abstract.html)
4. Truong et al., *Graph Neural Networks for Pressure Estimation in Water Distribution Systems* (2023). [Paper](https://arxiv.org/abs/2311.10579)
5. [WNTR SI unit documentation](https://usepa.github.io/WNTR/units.html)

---

## 38. Citation

If you use this software in academic or engineering research, cite its version and the corresponding underlying dataset where relevant.

```bibtex
@software{mahmoudian_water_network_ai_analyzer_v2,
  author  = {Mahmoudian, Amir Mohammad},
  title   = {Water Network AI Analyzer V2},
  version = {2.0.0rc3},
  year    = {2026},
  url     = {https://github.com/mahmmooudian/water-network-ai-analyzer}
}
```

See [CITATION.cff](CITATION.cff) for structured software citation. Acknowledge the DiTEC-WDN authors and the original DOI for all relevant derived evidence; see [THIRD_PARTY_DATA.md](THIRD_PARTY_DATA.md).

---

## 39. Release History

### 39.1 V1.0.0 - Original Engineering Baseline

The original project and its history are preserved. The historical implementation is documented in [V1 README](docs/V1_README.md).

### 39.2 V2 Research Checkpoints

| Checkpoint | Engineering contribution |
|---|---|
| Phase 1 | Modular foundation and validation guards |
| Phase 2 | Public simulation-derived benchmark and scenario splits |
| Phase 3 | Residual ensemble, group-level calibration and failed transfer |
| Phase 3B | Independent GNN comparative study |
| Phase 4 | Numerical acceptance and fault detection |
| Phase 5 | Local read-only monitoring workspace |
| Phase 6 / RC1 | Release qualification, wheel, evidence audit |
| RC2 | Sequential independent graph studies and sparse mathematical kernel |
| RC3 | Frozen-policy confirmation, display workload and final qualification |

See [checkpoint history](docs/V2_CHECKPOINT_HISTORY.md) and the dated phase reports.

### 39.3 V2.0.0rc3 - Research Release Candidate

The reviewed RC3 source was published to an experimental branch. Following Windows byte-integrity correction and ten successful push/PR checks, [PR #2](https://github.com/mahmmooudian/water-network-ai-analyzer/pull/2) merged the exact tested contents into main. The [post-merge CI](https://github.com/mahmmooudian/water-network-ai-analyzer/actions/runs/53039244123) passed all five jobs.

The V2 candidate version remains 2.0.0rc3, documented separately from the historical V1 GitHub release. No production certification, stable V2 tag or external validation is implied.

---

## 40. Author

### Amir Mohammad Mahmoudian

AI/ML Engineering · Computer Science · Systems Theory

### 40.1 Professional Links

- [GitHub](https://github.com/mahmmooudian)
- [Portfolio](https://mahmmooudian.github.io/)
- [LinkedIn](https://www.linkedin.com/in/amirmohmmadmahmoudian/)
- [Hugging Face](https://huggingface.co/Mahmmooudian)

### 40.2 Related Projects

- [Med-AGCNet V2](https://github.com/mahmmooudian/Med-AGCNet-V2): experimental deep learning framework for medical-imaging research.
- [Type² Uncertainty Lab](https://github.com/mahmmooudian/type2-uncertainty-lab): fuzzy inference and uncertainty research platform.

---

## 41. License

Code is released under the [MIT License](LICENSE). Public simulation-derived DiTEC evidence is subject to CC BY 4.0 attribution, as documented in [THIRD_PARTY_DATA.md](THIRD_PARTY_DATA.md). Artificial graph and replay artifacts are synthetic. See [SECURITY.md](SECURITY.md) for scope and responsible reporting.

The research information is provided as-is for academic and experimental use, without field-validity or operational-safety warranties.

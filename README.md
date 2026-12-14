<div align="center">

# 💧 Water Network AI Analyzer

### Intelligent Pressure Prediction & Surrogate-Based PRV Optimization

**Industrial AI · Machine Learning · Optimization · Hydraulic Engineering**

[![CI](https://github.com/mahmmooudian/water-network-ai-analyzer/actions/workflows/ci.yml/badge.svg)](https://github.com/mahmmooudian/water-network-ai-analyzer/actions)
![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![Tests](https://img.shields.io/badge/Tests-12%2F12_Passed-success)
![XGBoost](https://img.shields.io/badge/ML-XGBoost-orange)
![Optimization](https://img.shields.io/badge/Optimization-PSO-blueviolet)
![Hydraulics](https://img.shields.io/badge/Hydraulics-WNTR%20%2F%20EPANET-blue)
![License](https://img.shields.io/badge/License-MIT-green)

An Industrial AI engineering platform integrating
leakage-aware machine learning, surrogate-based optimization,
and physics-based hydraulic simulation for water distribution analysis.

[Overview](#overview) ·
[Architecture](#system-architecture) ·
[Results](#verified-validation-results) ·
[Documentation](#engineering-documentation) ·
[Quick Start](#quick-start)

</div>

---

## Overview

Water Network AI Analyzer is an applied AI research and engineering
platform designed to support pressure prediction and optimization
of Pressure Reducing Valve (PRV) settings.

The platform combines three distinct analytical workflows:

- Machine learning-based pressure prediction.
- Surrogate-based Particle Swarm Optimization.
- Independent WNTR / EPANET hydraulic simulation.

The system is intended for engineering decision support,
not autonomous infrastructure control.

---

## Engineering Highlights

| Capability | Implementation |
|---|---|
| Predictive modeling | XGBoost regression |
| Multi-target prediction | MultiOutputRegressor |
| Missing-value handling | Distance-weighted KNN |
| Outlier handling | Fold-local IQR clipping |
| Hyperparameter tuning | RandomizedSearchCV |
| Optimization | Particle Swarm Optimization |
| Hydraulic analysis | WNTR / EPANET |
| Desktop interface | Tkinter |
| Visualization | Matplotlib |
| Model persistence | Joblib |
| Automated testing | Python unittest |
| Continuous integration | GitHub Actions |

---

## System Architecture

```mermaid
flowchart TD
    U[Engineering User] --> G[Desktop Application]

    G --> D[Data Management]
    G --> M[Machine Learning]
    G --> P[PRV Optimization]
    G --> H[Hydraulic Simulation]

    D --> M
    M --> P

    M --> V[Visualization and Export]
    P --> V
    H --> V
```

The project maintains a clear distinction between
data-driven predictions and physics-based hydraulic simulation.

For detailed architectural documentation, see
[System Architecture](docs/architecture.md).

---

## Machine Learning Pipeline

```mermaid
flowchart TD
    A[Raw Operational Dataset] --> B[Schema Validation]
    B --> C[Remove Missing Targets]
    C --> D[Train and Test Split]

    D --> E[Training Pipeline]
    E --> F[KNN Imputation]
    F --> G[IQR Clipping]
    G --> H[XGBoost Regression]
    H --> I[Cross-Validation]
    I --> J[Holdout Evaluation]
```

Preprocessing transformations are fitted within the training
pipeline to prevent holdout statistics from influencing
imputation and clipping thresholds.

### Model Evaluation

The application provides:

- MAE
- RMSE
- R-squared
- MAPE
- Per-target performance
- Feature importance
- Actual-versus-predicted analysis

---

## Surrogate-Based Optimization

The optimizer uses two learned relationships.

```mermaid
flowchart LR
    A[PRV Settings] --> B[Downstream Model]
    D[Demand] --> B

    B --> C[Downstream Pressures]
    C --> E[Critical Pressure Model]
    D --> E

    E --> F[Critical Pressures]
```

Particle Swarm Optimization evaluates candidate PRV settings
through the learned pressure models.

```mermaid
flowchart TD
    A[Initialize Swarm] --> B[Candidate PRV Settings]
    B --> C[Predict Pressures]
    C --> D[Evaluate Objective]
    D --> E[Update Particle Bests]
    E --> F{Converged or Iteration Limit?}
    F -->|No| G[Update Swarm]
    G --> B
    F -->|Yes| H[Best Candidate]
```

### Optimization Objectives

- Pressure-range violation penalties
- Preferred-pressure deviation
- Sequential control stability
- Historical reference deviation

The search space is derived from historical PRV observations
and configured operating bounds.

These objectives provide engineering-aware optimization,
but do not guarantee physical feasibility.

---

## Hydraulic Simulation

```mermaid
flowchart LR
    A[EPANET INP] --> B[WNTR Network Model]
    B --> C[EPANET Simulator]
    C --> D[Node Pressures]
    D --> E[Engineering Visualization]
```

The hydraulic simulation workflow operates independently
from the surrogate-based optimization loop.

The current implementation does not execute EPANET during
individual PSO particle evaluations.

---

## Verified Validation Results

### Synthetic Machine Learning and PSO Benchmark

| Metric | Verified Result |
|---|---:|
| Critical Pressure Model R-squared | 0.9720 |
| Critical Pressure Model RMSE | 0.7371 |
| PSO Objective Score | 0.7723 |

### Automated Engineering Validation

| Validation Check | Result |
|---|---|
| Python syntax | PASS |
| Dependency validation | PASS |
| ML and PSO smoke test | PASS |
| Schema detection tests | 4/4 |
| Data preprocessing tests | 4/4 |
| PSO unit tests | 4/4 |
| **Total unit tests** | **12/12 passed** |

These results were obtained using deterministic synthetic
test data, not an operational water infrastructure benchmark.

[Verified CI Run](https://github.com/mahmmooudian/water-network-ai-analyzer/actions/runs/49371579517)

[Detailed Experimental Results](results/README.md)

---

## Continuous Integration

```mermaid
flowchart LR
    A[GitHub Push] --> B[Syntax Check]
    B --> C[Dependencies]
    C --> D[Smoke Test]
    D --> E[Unit Tests]
```

GitHub Actions automatically validates the application through
source compilation, dependency checks, synthetic model execution,
PSO evaluation and automated unit tests.

---

## Engineering Documentation

| Document | Description |
|---|---|
| [System Architecture](docs/architecture.md) | Runtime design, components, data flows and execution |
| [Research Methodology](docs/methodology.md) | Mathematical models and experimental methodology |
| [Architecture Decision Records](docs/adr/README.md) | 14 documented engineering decisions |
| [Experimental Results](results/README.md) | Verified metrics, test evidence and reproducibility |
| [Dataset Documentation](data/README.md) | Dataset structure and publication considerations |

---

## Project Structure

```text
water-network-ai-analyzer/
├── .github/
│   └── workflows/
│       └── ci.yml
├── data/
├── docs/
│   ├── adr/
│   │   └── README.md
│   ├── architecture.md
│   └── methodology.md
├── gui/
├── hydraulics/
├── models/
├── optimization/
├── results/
├── tests/
│   └── test_core.py
├── visualization/
├── config.py
├── main.py
├── requirements.txt
├── LICENSE
└── README.md
```

The current executable application is implemented in `main.py`.
Separate domain modules are also maintained in the repository.

---

## Dataset Schema

Supported dataset naming conventions include:

| Feature Group | Example |
|---|---|
| PRV settings | `PRV-1` |
| Downstream pressure | `J-101-B` |
| Critical pressure | `J-201` |
| Demand | `Demand`, `P-676` |

The system detects supported column patterns dynamically.

Actual infrastructure datasets are not required to run
the synthetic validation workflow.

---

## Quick Start

### Clone the Repository

```bash
git clone https://github.com/mahmmooudian/water-network-ai-analyzer.git
cd water-network-ai-analyzer
```

### Create a Virtual Environment

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Linux / macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### Launch the Desktop Application

```bash
python main.py
```

### Run the Synthetic Smoke Test

```bash
python main.py --smoke-test
```

### Run Automated Unit Tests

```bash
python -m unittest discover -s tests -v
```

---

## Engineering Principles

- Leakage-aware machine learning.
- Reproducible experiments.
- Transparent model evaluation.
- Data-driven optimization bounds.
- Explicit separation of statistical and physical models.
- Synthetic testing for public reproducibility.
- Confidential infrastructure data protection.

---

## Limitations

- Surrogate predictions require engineering validation.
- PSO does not guarantee global optimality.
- Pressure penalties do not guarantee physical feasibility.
- Current regression validation uses shuffled data splitting.
- Hydraulic simulation is outside the PSO evaluation loop.
- Real-time SCADA integration is not implemented.
- Comprehensive hydraulic and GUI integration testing
  remains future work.

The project is a research and decision-support platform,
not a validated autonomous infrastructure controller.

---

## Roadmap

- [x] Dynamic dataset schema detection
- [x] XGBoost regression pipeline
- [x] Multi-output prediction
- [x] Surrogate-based PSO
- [x] Independent hydraulic simulation
- [x] Automated unit testing
- [x] Continuous integration
- [x] Engineering architecture documentation
- [ ] Extended integration tests
- [ ] Temporal and network-group validation
- [ ] Uncertainty estimation
- [ ] Physics-in-the-loop optimization
- [ ] Real-world comparative benchmarks

---

## Author

**Amir Mohammad Mahmoudian**

AI Engineer | Machine Learning | Industrial AI | Optimization

[GitHub](https://github.com/mahmmooudian) ·
[LinkedIn](https://www.linkedin.com/in/amirmohmmadmahmoudian/) ·
[Portfolio](https://mahmmooudian.github.io/)

## License

This project is released under the [MIT License](LICENSE).

---

<div align="center">

### Machine Learning × Optimization × Hydraulic Engineering

Building intelligent engineering decision-support systems.

**If you find this project useful, consider giving it a ⭐.**

</div>

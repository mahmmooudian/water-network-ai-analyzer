# System Architecture

## 1. Architecture Overview

Water Network AI Analyzer is a desktop-based Industrial AI
decision-support system combining machine learning, surrogate-based
optimization, and independent hydraulic simulation.

The architecture intentionally separates predictive models
from physics-based hydraulic simulation.

```mermaid
flowchart TD
    U[Engineering User] --> GUI[Tkinter Desktop Interface]

    GUI --> D[Data Management]
    GUI --> ML[Machine Learning]
    GUI --> O[PRV Optimization]
    GUI --> H[Hydraulic Simulation]

    D --> ML
    ML --> O

    ML --> V[Visualization and Export]
    O --> V
    H --> V
```

## 2. Current Runtime Architecture

The primary application entry point is `main.py`.

The operational runtime currently contains the core application
classes within this file. Separate domain modules are also
present in the repository.

```mermaid
flowchart TD
    M[main.py] --> A[AppConfig]
    M --> G[WaterNetworkApp]

    G --> C[CSVService]
    G --> S[SchemaDetector]
    G --> R[XGBoostRegressionService]
    G --> P[SurrogatePSOOptimizer]
    G --> W[WNTRService]
    G --> F[PlotFactory]
```

| Component | Responsibility |
|---|---|
| `AppConfig` | Central runtime configuration |
| `CSVService` | Dataset loading and persistence |
| `SchemaDetector` | Semantic column detection and validation |
| `WaterNetworkData` | Raw data and detected schema |
| `IQRClipper` | Training-local outlier clipping |
| `XGBoostRegressionService` | Regression training, evaluation and prediction |
| `SurrogatePSOOptimizer` | Population-based PRV optimization |
| `WNTRService` | Independent hydraulic simulation |
| `PlotFactory` | Engineering visualizations |
| `WaterNetworkApp` | Desktop workflow orchestration |

## 3. Repository Organization

| Directory | Responsibility |
|---|---|
| `data/` | Schema and preprocessing modules |
| `models/` | Critical and downstream pressure models |
| `optimization/` | PSO implementation |
| `hydraulics/` | WNTR hydraulic simulation adapter |
| `visualization/` | Plotting utilities |
| `gui/` | Modular desktop interface |
| `tests/` | Automated unit tests |
| `docs/` | Engineering documentation |
| `results/` | Experimental result documentation |
| `.github/workflows/` | Continuous integration |

The modular implementation and the self-contained runtime
currently coexist. Full runtime migration to the modular
structure remains a potential future development task.

## 4. Data Processing Architecture

```mermaid
flowchart TD
    A[CSV Dataset] --> B[CSVService]
    B --> C[SchemaDetector]

    C --> D[PRV Settings]
    C --> E[Downstream Pressures]
    C --> F[Critical Pressures]
    C --> G[Demand]

    D --> H[Optimization Inputs]
    E --> I[Regression Inputs]
    F --> I
    G --> I
    G --> H
```

The application detects network variables using supported
column naming patterns instead of requiring a fixed number
of valves or pressure targets.

Required variables are validated before training or optimization.

## 5. Machine Learning Architecture

```mermaid
flowchart TD
    A[Validated Dataset] --> B[Numeric Conversion]
    B --> C[Remove Missing Targets]
    C --> D[Train and Test Split]

    D --> E[Training Partition]
    D --> F[Holdout Partition]

    E --> G[KNN Imputation]
    G --> H[IQR Clipping]
    H --> I[XGBoost Regression]

    I --> J[Cross-Validation]
    J --> K[Selected Model]

    K --> L[Holdout Evaluation]
    F --> L
    L --> M[RegressionResult]
```

### Design Principles

- Missing feature values are imputed using distance-weighted KNN.
- Missing target rows are excluded.
- Preprocessing is fitted within the scikit-learn pipeline.
- IQR thresholds are learned from training data.
- Multi-output regression supports multiple pressure targets.
- Hyperparameter tuning uses RandomizedSearchCV when eligible.
- Holdout data is excluded from model fitting and tuning.

The current implementation uses shuffled train/test splitting
and K-Fold cross-validation. Temporal or network-group
validation should be considered when operational data requires it.

## 6. Surrogate Model Architecture

The optimization workflow combines two learned regression models.

```mermaid
flowchart LR
    A[PRV Settings] --> M1[Downstream Model]
    B[Demand] --> M1

    M1 --> C[Downstream Pressures]

    C --> M2[Critical Pressure Model]
    B --> M2

    M2 --> D[Critical Pressures]
```

### Downstream Surrogate

Inputs:

- Historical PRV settings
- System demand

Outputs:

- Downstream pressure estimates

### Critical Pressure Surrogate

Inputs:

- Downstream pressures
- System demand

Outputs:

- Critical-point pressure estimates

Both models are data-driven approximations. Their predictions
must not be interpreted as direct hydraulic solver results.

## 7. Particle Swarm Optimization Architecture

```mermaid
flowchart TD
    A[Historical Dataset] --> B[Train Surrogates]
    A --> C[Derive PRV Bounds]
    B --> D[Initialize Swarm]
    C --> D

    D --> E[Candidate Settings]
    E --> F[Predict Pressures]
    F --> G[Evaluate Objective]
    G --> H[Update Personal and Global Best]

    H --> I{Iterations Complete?}
    I -->|No| J[Update Velocity and Position]
    J --> E
    I -->|Yes| K[Optimized Settings]
```

The optimization objective combines:

| Objective Component | Default Weight |
|---|---:|
| Pressure violation penalty | 50.00 |
| Preferred pressure deviation | 0.15 |
| Sequential control stability | 0.10 |
| Historical reference deviation | 0.03 |

The configured pressure thresholds and PRV bounds are research
defaults and require domain-specific validation before real
infrastructure deployment.

## 8. Sequential Optimization

```mermaid
sequenceDiagram
    participant H as Historical Data
    participant P as PSO Optimizer
    participant M as Surrogate Models
    participant R as OptimizationResult

    loop Each Selected Period
        H->>P: Demand and reference settings
        P->>M: Evaluate candidate settings
        M-->>P: Predicted pressures
        P->>P: Update swarm and objective
        P->>R: Store optimized period
        Note over P: Previous settings inform next period
    end
```

The application optimizes selected sequential periods,
using previous settings to calculate the stability penalty.

Each period stores optimized settings, predicted downstream
and critical pressures, objective value, and convergence history.

## 9. Hydraulic Simulation Architecture

```mermaid
flowchart TD
    A[EPANET INP File] --> B[WNTRService]
    B --> C[WaterNetworkModel]
    C --> D[EPANET Simulator]
    D --> E[Pressure Time Series]
    E --> F[Node Selection]
    F --> G[Visualization]
```

Hydraulic simulation is independent of the surrogate-based
optimization process.

The current PSO implementation does not execute EPANET
inside the particle evaluation loop.

## 10. Desktop Execution and Concurrency

```mermaid
sequenceDiagram
    participant U as User
    participant G as Tkinter UI
    participant W as Worker Thread
    participant S as Engineering Services

    U->>G: Start analysis
    G->>W: Launch background task
    W->>S: Execute computation
    S-->>W: Result or exception
    W-->>G: Schedule UI callback
    G-->>U: Display result or error
```

Long-running operations use background worker threads.
UI updates are scheduled through the Tkinter event loop.

A working-state flag prevents overlapping background operations.

## 11. Model Persistence

```mermaid
flowchart LR
    A[Trained Pipeline] --> B[Joblib Serialization]
    C[Feature and Target Names] --> B
    D[Evaluation Metrics] --> B
    B --> E[Local Model File]
    E --> F[Restore Model]
    F --> G[Prediction]
```

Persisted models include the fitted pipeline, feature names,
target names, and evaluation metrics.

Only trusted local model files should be loaded. Joblib
serialization is not a security boundary for untrusted files.

## 12. Continuous Integration

```mermaid
flowchart TD
    A[Push or Pull Request] --> B[Python Syntax Validation]
    B --> C[Dependency Installation]
    C --> D[Dependency Validation]
    D --> E[Headless Smoke Test]
    E --> F[Automated Unit Tests]

    F --> G{Validation Result}
    G -->|Pass| H[Successful CI]
    G -->|Fail| I[Review Failure Logs]
```

The validation workflow uses public dependencies and
synthetic test data. Confidential infrastructure datasets
are not required.

## 13. Architectural Limitations

- No real-time SCADA or IoT integration.
- No autonomous infrastructure control.
- No EPANET-in-the-loop PSO.
- Limited automated coverage of GUI and hydraulic simulation.
- Current regression validation is primarily random-holdout based.
- Separate module integration requires additional validation.
- Surrogate optimization requires independent engineering review.
- Historical network datasets and infrastructure files
  must not be published without authorization.

## 14. Architecture Roadmap

- Consolidate the runtime and modular implementations.
- Expand integration and hydraulic validation tests.
- Introduce temporal and grouped validation strategies.
- Evaluate alternative regression and optimization approaches.
- Add uncertainty estimation and out-of-distribution detection.
- Investigate physics-in-the-loop optimization.
- Expand reproducible benchmark experiments.

---

**Author:** Amir Mohammad Mahmoudian

**Project:** Water Network AI Analyzer

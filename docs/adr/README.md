# Architecture Decision Records

## Water Network AI Analyzer

This document retrospectively records the architectural decisions
reflected in the current implementation.

## Decision Index

| ID | Architecture Decision | Status |
|---|---|---|
| ADR-001 | Desktop-based application | Implemented |
| ADR-002 | Dynamic dataset schema detection | Implemented |
| ADR-003 | Exclusion of missing targets | Implemented |
| ADR-004 | Leakage-aware preprocessing pipeline | Implemented |
| ADR-005 | XGBoost regression | Implemented |
| ADR-006 | Multi-output pressure prediction | Implemented |
| ADR-007 | Reproducible model validation | Implemented |
| ADR-008 | Two-stage surrogate architecture | Implemented |
| ADR-009 | Particle Swarm Optimization | Implemented |
| ADR-010 | Historical PRV operating bounds | Implemented |
| ADR-011 | Sequential stability-aware optimization | Implemented |
| ADR-012 | Independent hydraulic simulation | Implemented |
| ADR-013 | Background computation | Implemented |
| ADR-014 | Synthetic testing and continuous integration | Implemented |

---

## ADR-001: Desktop-Based Application

### Context

Engineering users require an interactive environment for local
data loading, model development, optimization and visualization.

### Decision

Use Python with Tkinter as the primary desktop interface.

### Alternatives

- Command-line application
- Web dashboard
- Notebook-based workflow

### Consequences

- Supports local operation.
- Reduces server-side deployment requirements.
- Requires a graphical desktop environment for interactive use.

---

## ADR-002: Dynamic Dataset Schema Detection

### Context

Water network datasets may contain different numbers of valves,
measurement points and naming conventions.

### Decision

Detect column roles dynamically using semantic naming patterns.

### Alternatives

- Fixed dataset schema
- Manual feature assignment
- Network-specific hardcoded configuration

### Consequences

- Supports multiple dataset structures.
- Reduces the need for network-specific code changes.
- Requires validation of ambiguous column names.

---

## ADR-003: Exclusion of Missing Targets

### Context

Missing pressure targets cannot be treated as reliable
supervised-learning labels.

### Decision

Exclude observations with missing target values.

### Alternatives

- Mean target imputation
- Model-based target imputation

### Consequences

- Avoids introducing artificial regression labels.
- May reduce the number of usable training observations.
- Missingness bias remains a potential concern.

---

## ADR-004: Leakage-Aware Preprocessing Pipeline

### Context

Fitting preprocessing transformations before validation
can introduce information leakage.

### Decision

Integrate KNN imputation and IQR clipping into the
scikit-learn training pipeline.

```mermaid
flowchart LR
    A[Training Features] --> B[KNN Imputation]
    B --> C[IQR Clipping]
    C --> D[XGBoost]
```

### Consequences

- Preprocessing is fitted within the training context.
- Cross-validation fits transformations independently.
- Imputation quality depends on feature scale and data quality.

---

## ADR-005: XGBoost Regression

### Context

Water-network pressure prediction involves potentially
nonlinear relationships between operational variables.

### Decision

Use XGBoost regression as the primary predictive model.

### Alternatives

- Linear regression
- Random Forest
- Support Vector Regression
- Neural networks

### Consequences

- Supports nonlinear tabular regression.
- Provides feature-importance information.
- Requires hyperparameter and dataset-specific validation.

---

## ADR-006: Multi-Output Pressure Prediction

### Context

An engineering dataset can contain multiple critical
pressure targets.

### Decision

Use MultiOutputRegressor with XGBoost for multi-target
regression tasks.

### Consequences

- Supports multiple pressure observations.
- Allows individual target-level evaluation.
- Independent estimators do not explicitly model all
  dependencies between targets.

---

## ADR-007: Reproducible Model Validation

### Context

Stochastic training and optimization require reproducible
experimental configurations.

### Decision

Use a fixed random seed, holdout evaluation and
cross-validation within the training workflow.

### Consequences

- Improves experimental reproducibility.
- Supports transparent model evaluation.
- Shuffled validation may be insufficient for correlated
  spatial or temporal observations.
- Temporal and grouped validation remain future extensions.

---

## ADR-008: Two-Stage Surrogate Architecture

### Context

Directly estimating critical pressures from valve settings
may obscure intermediate pressure relationships.

### Decision

Separate the prediction process into downstream and
critical-pressure surrogate models.

```mermaid
flowchart LR
    A[PRV Settings and Demand] --> B[Downstream Model]
    B --> C[Downstream Pressures]
    C --> D[Critical Model]
    D --> E[Critical Pressures]
```

### Consequences

- Provides interpretable intermediate predictions.
- Allows separate evaluation of surrogate stages.
- Prediction errors can propagate between models.

---

## ADR-009: Particle Swarm Optimization

### Context

The surrogate-based optimization objective is nonlinear,
and pressure control involves multiple decision variables.

### Decision

Use Particle Swarm Optimization to explore candidate
PRV configurations.

### Alternatives

- Genetic algorithms
- Grid search
- Differential evolution
- Gradient-based optimization

### Consequences

- Does not require objective derivatives.
- Supports population-based search.
- Does not guarantee global optimality.
- Computational performance depends on swarm configuration.

---

## ADR-010: Historical PRV Operating Bounds

### Context

Arbitrary valve bounds may produce unrealistic candidate
settings outside historical operating regions.

### Decision

Derive PRV search ranges from historical observations
and configured operating limits.

### Consequences

- Constrains the candidate decision space.
- Reduces arbitrary extrapolation.
- Does not guarantee hydraulic feasibility.

---

## ADR-011: Sequential Stability-Aware Optimization

### Context

Independent period-by-period optimization may produce
large changes in valve settings.

### Decision

Include previous-period settings and historical references
in the optimization objective.

```mermaid
flowchart LR
    A[Previous Settings] --> D[Objective]
    B[Candidate Settings] --> D
    C[Historical Reference] --> D
    D --> E[Optimization Score]
```

### Consequences

- Discourages abrupt control changes.
- Incorporates sequential operating context.
- Introduces a trade-off between pressure targets
  and control stability.

---

## ADR-012: Independent Hydraulic Simulation

### Context

Machine-learning model predictions are not equivalent
to direct physical hydraulic calculations.

### Decision

Keep WNTR and EPANET simulation separate from the
surrogate-based PSO evaluation loop.

```mermaid
flowchart TD
    A[Engineering Analysis] --> B[Surrogate Optimization]
    A --> C[Hydraulic Simulation]
    B --> D[Predicted Results]
    C --> E[Physics-Based Results]
    D --> F[Engineering Review]
    E --> F
```

### Consequences

- Preserves the distinction between statistical and
  physics-based results.
- Avoids repeated hydraulic solver execution during PSO.
- Optimized settings require independent hydraulic validation.
- Physics-in-the-loop optimization remains future work.

---

## ADR-013: Background Computation

### Context

Model training and optimization can block the desktop
application event loop.

### Decision

Execute long-running operations in worker threads and
schedule UI updates through the Tkinter event loop.

### Consequences

- Improves application responsiveness.
- Separates computation from UI updates.
- Requires careful management of shared application state.

---

## ADR-014: Synthetic Testing and Continuous Integration

### Context

Operational water infrastructure datasets may be confidential
or unavailable in public development environments.

### Decision

Use deterministic synthetic data for smoke tests and
automated unit tests through GitHub Actions.

### Consequences

- Supports repeatable public validation.
- Avoids publishing confidential network data.
- Provides automatic regression checks.
- Synthetic success does not establish operational reliability.

---

## Future Architecture Decisions

The following decisions remain open:

- Consolidation of the self-contained and modular runtimes.
- Temporal and spatial validation strategies.
- Physics-in-the-loop optimization.
- Predictive uncertainty estimation.
- Comparative optimization benchmarks.
- Secure model artifact handling.
- Expanded hydraulic and GUI integration testing.

---

**Author:** Amir Mohammad Mahmoudian

**Project:** Water Network AI Analyzer

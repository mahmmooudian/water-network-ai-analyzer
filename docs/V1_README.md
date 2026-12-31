<div align="center">

# Water Network AI Analyzer

### Intelligent Pressure Prediction & Surrogate-Based PRV Optimization

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-F59E0B?style=for-the-badge)
![Scikit-Learn](https://img.shields.io/badge/Scikit_Learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![PSO](https://img.shields.io/badge/Particle_Swarm_Optimization-6D28D9?style=for-the-badge)
![WNTR](https://img.shields.io/badge/WNTR_%2F_EPANET-0284C7?style=for-the-badge)

[![CI](https://github.com/mahmmooudian/water-network-ai-analyzer/actions/workflows/ci.yml/badge.svg)](https://github.com/mahmmooudian/water-network-ai-analyzer/actions)
![Version](https://img.shields.io/github/v/release/mahmmooudian/water-network-ai-analyzer)
![Tests](https://img.shields.io/badge/Verified_Unit_Tests-12%2F12-success)
![Status](https://img.shields.io/badge/Status-Engineering_Research_Platform-blue)
![License](https://img.shields.io/github/license/mahmmooudian/water-network-ai-analyzer)

**Industrial AI | Machine Learning | Surrogate Modeling |
Metaheuristic Optimization | Hydraulic Engineering**

An inspectable engineering decision-support platform integrating
data-driven pressure prediction, leakage-aware machine learning,
surrogate-based valve optimization, and independent hydraulic simulation
for water distribution network analysis.

[Architecture](#high-level-architecture) ·
[Methodology](#technical-methodology) ·
[Optimization](#surrogate-based-prv-optimization) ·
[Hydraulics](#hydraulic-simulation) ·
[Validation](#verified-validation-results) ·
[Documentation](#engineering-documentation) ·
[Installation](#quick-start)

</div>

---

## Executive Summary

Water Network AI Analyzer is an applied Industrial AI and engineering
research platform designed to investigate data-driven approaches
to pressure prediction and valve configuration optimization
in water distribution networks.

The system combines three complementary analytical paradigms:

1. Supervised machine learning for pressure prediction.
2. Surrogate-based Particle Swarm Optimization for exploring
   candidate Pressure Reducing Valve configurations.
3. Independent physics-based hydraulic simulation using WNTR
   and EPANET.

Rather than directly executing hydraulic simulations inside
every optimization iteration, the current optimization workflow
uses learned pressure relationships as computational surrogates.

The platform is designed around the following engineering objectives:

- Dynamic identification of network-related variables.
- Leakage-aware feature preprocessing.
- Reproducible regression experiments.
- Multi-target pressure prediction.
- Engineering-aware optimization objectives.
- Sequential valve-setting analysis.
- Transparent experimental evaluation.
- Separate statistical and physics-based analytical boundaries.

The current system is a local desktop research application,
not a validated autonomous infrastructure controller.

---

## Engineering Problem

Water distribution networks involve interacting hydraulic,
operational, and demand-related variables.

Changes in one valve configuration can influence pressures
at multiple locations throughout a network.

Traditional fixed-setting approaches may not explicitly
account for changing operational conditions.

The project investigates how historical operational data
and learned pressure relationships can support offline
engineering analysis.

| Engineering Challenge | Implemented Response |
|---|---|
| Heterogeneous network datasets | Dynamic semantic schema detection |
| Missing input measurements | Distance-weighted KNN imputation |
| Extreme feature observations | Training-local IQR clipping |
| Nonlinear pressure relationships | XGBoost regression |
| Multiple pressure targets | MultiOutputRegressor |
| Expensive repeated hydraulic calculations | Learned pressure surrogates |
| Large valve configuration search spaces | Particle Swarm Optimization |
| Pressure-range deviations | Soft objective penalties |
| Abrupt valve-setting changes | Sequential stability penalty |
| Limited operational interpretability | Engineering visualization and exports |
| Need for independent physical analysis | WNTR / EPANET simulation |
| Reproducibility requirements | Fixed random seeds and automated validation |

Each mechanism addresses a particular engineering concern,
but its effectiveness depends on representative data,
experimental design, and independent domain validation.

---

## High-Level Architecture

```mermaid
flowchart TB

    subgraph INPUT["01 - Engineering Inputs"]
        CSV["Operational CSV Dataset"]
        INP["EPANET INP Network"]
        USER["Engineering User"]
    end

    subgraph DATA["02 - Data Management"]
        LOADER["CSV Service"]
        SCHEMA["Dynamic Schema Detection"]
        VALID["Structural Validation"]
        STORE["Water Network Data"]

        LOADER --> SCHEMA --> VALID --> STORE
    end

    subgraph ML["03 - Predictive Modeling"]
        SPLIT["Train / Holdout Split"]
        KNN["KNN Imputation"]
        IQR["IQR Clipping"]
        XGB["XGBoost Regression"]
        EVAL["Model Evaluation"]
        MODEL["Trained Regression Pipeline"]

        SPLIT --> KNN --> IQR --> XGB
        XGB --> EVAL
        XGB --> MODEL
    end

    subgraph OPT["04 - Surrogate Optimization"]
        DOWN["Downstream Pressure Model"]
        CRIT["Critical Pressure Model"]
        BOUNDS["Historical PRV Bounds"]
        SWARM["Particle Swarm Optimization"]
        OBJECTIVE["Engineering Objective"]
        BEST["Optimized Candidate Settings"]

        DOWN --> SWARM
        CRIT --> SWARM
        BOUNDS --> SWARM
        SWARM --> OBJECTIVE
        OBJECTIVE --> SWARM
        SWARM --> BEST
    end

    subgraph HYD["05 - Independent Hydraulic Analysis"]
        WNTR["WNTR Network Model"]
        EPANET["EPANET Simulator"]
        PRESSURE["Node Pressure Time Series"]

        WNTR --> EPANET --> PRESSURE
    end

    subgraph OUTPUT["06 - Engineering Outputs"]
        PLOTS["Analytical Visualization"]
        EXPORT["CSV Export"]
        PERSIST["Model Persistence"]
        LOGS["Application Logs"]
        GUI["Tkinter Desktop Application"]
    end

    CSV --> LOADER
    STORE --> SPLIT
    STORE --> BOUNDS
    STORE --> DOWN
    STORE --> CRIT

    INP --> WNTR

    EVAL --> PLOTS
    BEST --> PLOTS
    BEST --> EXPORT
    MODEL --> PERSIST
    PRESSURE --> PLOTS

    USER --> GUI
    PLOTS --> GUI
    LOGS --> GUI

    classDef input fill:#334155,stroke:#94a3b8,color:#ffffff
    classDef data fill:#1e3a8a,stroke:#60a5fa,color:#ffffff
    classDef ml fill:#164e63,stroke:#22d3ee,color:#ffffff
    classDef optimization fill:#4c1d95,stroke:#a78bfa,color:#ffffff
    classDef hydraulic fill:#78350f,stroke:#fbbf24,color:#ffffff
    classDef output fill:#14532d,stroke:#4ade80,color:#ffffff

    class CSV,INP,USER input
    class LOADER,SCHEMA,VALID,STORE data
    class SPLIT,KNN,IQR,XGB,EVAL,MODEL ml
    class DOWN,CRIT,BOUNDS,SWARM,OBJECTIVE,BEST optimization
    class WNTR,EPANET,PRESSURE hydraulic
    class PLOTS,EXPORT,PERSIST,LOGS,GUI output
```

The architecture represents logical application layers.

The active runtime remains self-contained in `main.py`,
while separate domain-oriented modules are also maintained
in the repository.

Detailed design:
[System Architecture](docs/architecture.md)

---

## System Characteristics

| Dimension | Implementation |
|---|---|
| Application type | Industrial AI research platform |
| Execution environment | Local Python desktop application |
| User interface | Tkinter and ttk |
| Data ingestion | CSV |
| Schema strategy | Semantic column detection |
| Regression algorithm | XGBoost |
| Multi-output strategy | Independent target estimators |
| Feature preprocessing | KNN imputation and IQR clipping |
| Hyperparameter search | RandomizedSearchCV |
| Validation strategy | Shuffled holdout and K-Fold validation |
| Optimization algorithm | Particle Swarm Optimization |
| Optimization environment | Learned pressure surrogates |
| Hydraulic engine | WNTR / EPANET |
| Model persistence | Joblib |
| Visualization | Matplotlib |
| Automated testing | Python unittest |
| Continuous integration | GitHub Actions |
| Application maturity | Engineering research and decision support |

---

## Technical Methodology

### 1. Data Ingestion

The application accepts structured CSV files containing
water-network-related operational measurements.

The CSV service attempts the following encodings:

- UTF-8 with BOM
- UTF-8
- CP1252
- Latin-1

The loader validates that the file exists, contains observations,
and contains at least two columns.

Column names are normalized by removing surrounding whitespace.

```mermaid
flowchart LR
    A["CSV File"] --> B["Encoding Detection"]
    B --> C["Pandas DataFrame"]
    C --> D["Structural Validation"]
    D --> E["Schema Detection"]
    E --> F["WaterNetworkData"]
```

The loaded data is retained in a structured application object
alongside its detected schema and source path.

### 2. Dataset Schema Detection

The application identifies analytical variable groups
through supported column naming conventions.

| Variable Group | Example | Role |
|---|---|---|
| PRV settings | `PRV-1` | Candidate control input |
| Downstream pressures | `J-101-B` | Intermediate pressure response |
| Critical pressures | `J-201` | Prediction target |
| Demand | `Demand` | Operating condition |
| Legacy demand | `P-676` | Supported dataset convention |

The system does not require a fixed number of PRVs,
downstream nodes, or critical pressure targets.

Additional columns that do not match supported analytical
roles are retained as ignored columns.

#### PRV Detection

PRV columns are detected through the presence of the
`PRV` token in their names.

Names containing status, identifier, or name markers
are excluded from PRV-setting detection.

#### Downstream Pressure Detection

Supported patterns include:

```text
*-B
*_B
after_valve
after valve
downstream
```

#### Critical Pressure Detection

Supported patterns include:

```text
J-*
critical*
critical_point*
```

#### Demand Detection

Supported examples include:

```text
P-676
Demand
Deby
Flow
Total_Demand
```

The legacy `P-676` convention receives priority when present.

### 3. Dataset Validation

Critical-pressure model training requires:

- Downstream pressure features.
- At least one critical pressure target.
- A detected demand variable.

PRV optimization additionally requires historical
PRV-setting columns.

The appropriate schema is validated before computational
workflows are started.

---

## Machine Learning Pipeline

### 1. Numeric Feature Preparation

Selected feature and target columns are converted into
numeric representations.

Invalid numeric entries are converted to missing values.

During model training, positive and negative infinity
are also replaced with missing values.

### 2. Target Quality Management

Rows with incomplete target observations are excluded.

The application does not artificially impute regression
targets.

This preserves the distinction between observed labels
and estimated feature values.

The system also rejects features containing entirely
missing training observations at the dataset-validation stage.

### 3. Missing-Value Imputation

Missing feature observations are processed using
distance-weighted KNN imputation.

For an observed feature j, a weighted neighbor estimate
can be expressed as:

```math
\hat{x}_{ij}
=
\frac{\sum_{k\in\mathcal{N}_{i,j}}w_{ik}x_{kj}}
{\sum_{k\in\mathcal{N}_{i,j}}w_{ik}}
```

where the weights are determined by neighbor distances.

| Parameter | Default |
|---|---|
| Imputer | KNNImputer |
| Neighbors | 5 |
| Weighting | Distance |

The implementation delegates neighbor selection and
missing-aware distance handling to scikit-learn.

The active pipeline does not apply StandardScaler.

Consequently, KNN distances may be sensitive to
differences in feature magnitudes.

### 4. Training-Local Outlier Clipping

The IQRClipper estimates feature-specific quartiles:

```math
IQR_j=Q_{3,j}-Q_{1,j}
```

The lower threshold is:

```math
L_j=Q_{1,j}-1.5IQR_j
```

The upper threshold is:

```math
U_j=Q_{3,j}+1.5IQR_j
```

Feature observations are transformed through clipping:

```math
x'_{ij}=\min(U_j,\max(L_j,x_{ij}))
```

Unlike row-removal-based outlier filtering, clipping
preserves the number of feature observations.

The thresholds are fitted within the training pipeline.

Constant features retain their fitted constant range.

### 5. Leakage-Aware Training Architecture

```mermaid
flowchart TD

    A["Validated Dataset"] --> B["Numeric Conversion"]
    B --> C["Exclude Missing Targets"]
    C --> D["Train / Holdout Split"]

    D --> TRAIN["Training Partition"]
    D --> TEST["Holdout Partition"]

    subgraph PIPE["Training Pipeline"]
        KNN["Fit KNN Imputer"]
        IQR["Fit IQR Clipper"]
        XGB["Fit XGBoost"]

        KNN --> IQR --> XGB
    end

    TRAIN --> KNN

    XGB --> CV["Randomized Cross-Validation"]
    CV --> BEST["Selected Fitted Pipeline"]

    TEST --> PRED["Holdout Prediction"]
    BEST --> PRED

    PRED --> EVAL["Evaluation Metrics"]

    classDef training fill:#1e3a8a,stroke:#60a5fa,color:#ffffff
    classDef evaluation fill:#14532d,stroke:#4ade80,color:#ffffff

    class TRAIN,KNN,IQR,XGB,CV,BEST training
    class TEST,PRED,EVAL evaluation
```

The preprocessing components are fitted within
scikit-learn pipelines.

During cross-validation, each fold fits its own imputation
and clipping transformations.

Holdout observations do not determine imputation
statistics, IQR bounds, or hyperparameter selection.

The current shuffled split does not automatically prevent
leakage associated with temporal dependencies or
correlated network locations.

Temporal and grouped validation remain important
research extensions.

---

## Predictive Modeling

### 1. XGBoost Regression

The primary predictive algorithm is XGBoost regression.

Its additive tree-ensemble representation can be expressed as:

```math
\hat{y}_i=\sum_{k=1}^{K}f_k(x_i)
```

where each function represents a regression tree.

A conventional regularized boosting objective is:

```math
\mathcal{L}
=
\sum_{i=1}^{n}l(y_i,\hat{y}_i)
+
\sum_{k=1}^{K}\Omega(f_k)
```

The project uses the XGBoost implementation rather than
implementing gradient boosting from scratch.

### 2. Base Estimator Configuration

| Setting | Implementation |
|---|---|
| Objective | `reg:squarederror` |
| Evaluation metric | `rmse` |
| Tree method | `hist` |
| Random state | 42 |
| Estimator jobs | 1 |

Parallel hyperparameter search may use additional
available CPU resources.

No GPU is required by the current default configuration.

### 3. Multi-Output Regression

For multiple pressure targets, the implementation uses:

```python
MultiOutputRegressor(
    XGBRegressor(...)
)
```

The multi-target formulation is:

```math
\hat{\mathbf{y}}
=
[f_1(X),f_2(X),\ldots,f_m(X)]
```

Separate estimators predict individual targets while
sharing the prepared feature representation.

This allows target-level evaluation, but does not
explicitly model all statistical dependencies between
pressure targets.

### 4. Hyperparameter Optimization

The application uses RandomizedSearchCV.

| Parameter | Candidate Values |
|---|---|
| Number of estimators | 100, 160, 240, 320, 450 |
| Maximum depth | 2, 3, 4, 5, 6, 8 |
| Learning rate | 0.015, 0.03, 0.05, 0.08, 0.12 |
| Subsample | 0.70, 0.80, 0.90, 1.00 |
| Column subsample | 0.70, 0.80, 0.90, 1.00 |
| Minimum child weight | 1, 2, 4, 6 |
| L1 regularization | 0, 0.001, 0.01, 0.1 |
| L2 regularization | 0.5, 1, 2, 5, 10 |

Default training configuration:

| Parameter | Default |
|---|---:|
| Test fraction | 0.20 |
| Minimum labeled rows | 12 |
| Maximum training candidates | 50,000 |
| Maximum CV folds | 5 |
| Randomized search iterations | 14 |
| Random state | 42 |

When observations exceed the configured maximum,
a reproducible subset is sampled before splitting.

Cross-validation folds are adjusted according
to the available training observations.

Hyperparameter tuning is performed only when the
training-data eligibility conditions are satisfied.

Otherwise, the base pipeline is fitted directly.

---

## Model Evaluation

The regression service reports aggregate and
target-specific performance measurements.

### Mean Absolute Error

```math
MAE=\frac{1}{n}\sum_{i=1}^{n}|y_i-\hat{y}_i|
```

### Root Mean Squared Error

```math
RMSE=
\sqrt{
\frac{1}{n}
\sum_{i=1}^{n}(y_i-\hat{y}_i)^2
}
```

### Coefficient of Determination

```math
R^2=
1-
\frac{
\sum_{i=1}^{n}(y_i-\hat{y}_i)^2
}{
\sum_{i=1}^{n}(y_i-\bar{y})^2
}
```

### Mean Absolute Percentage Error

```math
MAPE=
\frac{100}{|S|}
\sum_{i\in S}
\left|
\frac{y_i-\hat{y}_i}{y_i}
\right|
```

where S contains target observations with non-negligible
absolute values.

For multi-output regression, the application reports
aggregate metrics and per-target MAE, RMSE and R-squared.

### Feature Importance

The application extracts XGBoost feature importance.

For multi-output models, available importance vectors
are averaged across individual trained estimators.

Feature importance is a model-specific diagnostic
and must not be interpreted as causal evidence.

### Regression Result Contract

| Field | Description |
|---|---|
| Pipeline | Fitted preprocessing and regression |
| Feature names | Ordered input schema |
| Target names | Ordered output schema |
| Metrics | Aggregate evaluation |
| Per-target metrics | Target-level evaluation |
| Feature importance | Model-specific importance |
| Best parameters | Selected search configuration |
| CV score | Best cross-validation score |
| Training seconds | Observed training duration |
| Holdout predictions | Actual and predicted arrays |
| Test indices | Holdout observation identifiers |

---

## Surrogate-Based PRV Optimization

### 1. Optimization Problem Definition

The optimization workflow explores candidate
Pressure Reducing Valve configurations.

Let the decision vector be:

```math
\mathbf{v}
=
[v_1,v_2,\ldots,v_m]
```

where m is the number of detected PRV-setting variables.

Let d denote a selected operating-demand condition.

The system evaluates each candidate using two
learned pressure relationships.

### 2. Downstream Pressure Surrogate

The first model predicts downstream pressures from
historical valve settings and demand.

```math
\hat{\mathbf{p}}_d
=
f_{\theta}(\mathbf{v},d)
```

Inputs:

- Candidate PRV settings.
- Demand or flow-related operating conditions.

Outputs:

- Predicted downstream pressure vector.

### 3. Critical Pressure Surrogate

The second model predicts critical-point pressures
from downstream pressure estimates and demand.

```math
\hat{\mathbf{p}}_c
=
g_{\phi}(\hat{\mathbf{p}}_d,d)
```

The combined surrogate relationship is:

```math
\hat{\mathbf{p}}_c
=
g_{\phi}(f_{\theta}(\mathbf{v},d),d)
```

```mermaid
flowchart LR

    VALVES["Candidate PRV Settings"] --> DOWN["Downstream Surrogate"]
    DEMAND["Operating Demand"] --> DOWN

    DOWN --> PRESSURE["Downstream Pressure Vector"]

    PRESSURE --> CRITICAL["Critical Pressure Surrogate"]
    DEMAND --> CRITICAL

    CRITICAL --> OUTPUT["Critical Pressure Vector"]

    PRESSURE --> OBJECTIVE["Optimization Objective"]
    OUTPUT --> OBJECTIVE

    classDef input fill:#334155,stroke:#94a3b8,color:#ffffff
    classDef model fill:#164e63,stroke:#22d3ee,color:#ffffff
    classDef prediction fill:#14532d,stroke:#4ade80,color:#ffffff
    classDef objective fill:#4c1d95,stroke:#a78bfa,color:#ffffff

    class VALVES,DEMAND input
    class DOWN,CRITICAL model
    class PRESSURE,OUTPUT prediction
    class OBJECTIVE objective
```

Separate model instances preserve different
input and output feature spaces.

Prediction errors can propagate from the downstream
surrogate to the critical-pressure surrogate.

The combined relationship therefore requires independent
validation in addition to individual regression metrics.

---

## Particle Swarm Optimization

PSO is used as a derivative-free population-based
search method.

Each particle represents a candidate PRV-setting vector.

### 1. Particle Velocity

The particle velocity is updated using:

```math
\mathbf{u}_i^{t+1}
=
w_t\mathbf{u}_i^t
+
c_1r_1(\mathbf{b}_i-\mathbf{x}_i^t)
+
c_2r_2(\mathbf{g}-\mathbf{x}_i^t)
```

Where:

- x represents the current particle position.
- u represents the particle velocity.
- b represents the personal best position.
- g represents the global best position.
- w represents inertia.
- c1 and c2 represent acceleration coefficients.
- r1 and r2 represent sampled random components.

### 2. Particle Position

```math
\mathbf{x}_i^{t+1}
=
\mathbf{x}_i^t+\mathbf{u}_i^{t+1}
```

Candidate positions are clipped to valve-specific bounds.

Particle velocities are also clipped according to
the configured fraction of the allowed search range.

### 3. Inertia Schedule

The runtime decreases inertia linearly across
the configured optimization iterations.

```math
w_t
=
w_{\max}
-
(w_{\max}-w_{\min})
\frac{t}{\max(1,T-1)}
```

This balances broader exploration during early iterations
with more localized search during later iterations.

It is a configured optimization strategy,
not a guarantee of convergence to a global optimum.

### 4. PSO Execution Workflow

```mermaid
flowchart TD

    A["Validate PRV Bounds"] --> B["Initialize Particle Population"]
    B --> C["Evaluate Learned Pressure Models"]
    C --> D["Calculate Candidate Objective"]
    D --> E["Initialize Personal and Global Best"]

    E --> F["Update Inertia"]
    F --> G["Update Particle Velocity"]
    G --> H["Clip Velocity"]
    H --> I["Update Candidate Position"]
    I --> J["Clip Candidate Position"]
    J --> K["Evaluate Objective"]
    K --> L["Update Personal and Global Best"]
    L --> M{"Iteration Limit Reached?"}

    M -->|No| F
    M -->|Yes| N["Return Best Candidate"]
    N --> O["Pressure Estimates and Convergence History"]

    classDef operation fill:#1e3a8a,stroke:#60a5fa,color:#ffffff
    classDef decision fill:#78350f,stroke:#fbbf24,color:#ffffff
    classDef result fill:#14532d,stroke:#4ade80,color:#ffffff

    class B,C,D,E,F,G,H,I,J,K,L operation
    class M decision
    class N,O result
```

The active implementation runs the configured number
of iterations rather than applying a separate
early-convergence termination condition.

### 5. Default Optimization Configuration

| Parameter | Default |
|---|---:|
| Number of particles | 36 |
| Number of iterations | 70 |
| Maximum inertia | 0.90 |
| Minimum inertia | 0.40 |
| Cognitive coefficient | 1.70 |
| Social coefficient | 1.90 |
| Velocity fraction | 0.20 |
| Random state | 42 |
| Maximum sequential periods | 24 |

These values are configurable research defaults.

Their optimality has not been established through
a formal comparative optimization benchmark.

---

## Engineering Objective Function

The optimization objective combines several
pressure-management considerations.

The general objective is:

```math
J(\mathbf{v})
=
\lambda_1J_{\mathrm{violation}}
+
\lambda_2J_{\mathrm{target}}
+
\lambda_3J_{\mathrm{stability}}
+
\lambda_4J_{\mathrm{reference}}
```

where each term represents a distinct optimization penalty.

### 1. Pressure Violation Penalty

For a predicted pressure p, define:

```math
e_{\mathrm{low}}
=
\max(p_{\min}-p,0)
```

```math
e_{\mathrm{high}}
=
\max(p-p_{\max},0)
```

The aggregate penalty is:

```math
J_{\mathrm{violation}}
=
\frac{1}{n_p}
\sum_{j=1}^{n_p}
\left(
e_{\mathrm{low},j}^{2}
+
e_{\mathrm{high},j}^{2}
\right)
```

The pressure vector includes downstream predictions
and valid critical-pressure predictions when available.

### 2. Preferred Pressure Penalty

```math
J_{\mathrm{target}}
=
\frac{1}{n_p}
\sum_{j=1}^{n_p}
(p_j-p_{\mathrm{target}})^2
```

This term discourages unnecessarily large deviations
from the configured preferred-pressure representation.

### 3. Sequential Stability Penalty

```math
J_{\mathrm{stability}}
=
\frac{1}{m}
\sum_{j=1}^{m}
(v_j-v_{j,t-1})^2
```

The stability penalty is applied when previous-period
settings are available.

### 4. Historical Reference Penalty

```math
J_{\mathrm{reference}}
=
\frac{1}{m}
\sum_{j=1}^{m}
(v_j-v_{j,\mathrm{ref}})^2
```

The reference penalty discourages excessive deviation
from historical reference settings.

### 5. Default Objective Weights

| Objective Component | Symbol | Weight |
|---|---|---:|
| Pressure violation | λ1 | 50.00 |
| Preferred pressure deviation | λ2 | 0.15 |
| Sequential stability | λ3 | 0.10 |
| Historical reference deviation | λ4 | 0.03 |

### 6. Configured Pressure Parameters

| Parameter | Research Default |
|---|---:|
| Minimum pressure representation | 10 |
| Maximum pressure representation | 60 |
| Preferred pressure representation | 30 |
| Minimum PRV setting | 10 |
| Maximum PRV setting | 60 |

These parameters belong to the software's experimental
configuration.

They are not universal operational pressure recommendations.

Pressure-related constraints are implemented as soft
objective penalties rather than certified hydraulic constraints.

---

## Data-Driven PRV Bounds

The optimization search dimension is derived from detected
PRV columns.

Historical observations are used to estimate
valve-specific operating ranges.

For sufficient observed values, the application calculates:

```math
q_{\mathrm{low}}=Q_{0.01}(\mathbf{v})
```

```math
q_{\mathrm{high}}=Q_{0.99}(\mathbf{v})
```

A spread term is defined as:

```math
s=\max(q_{\mathrm{high}}-q_{\mathrm{low}},1)
```

The observed interval is expanded using a margin
of eight percent of the estimated spread.

The interval is then constrained by configured
PRV-setting limits.

When insufficient observations are available,
configured global limits are used.

Very narrow ranges receive an additional adjustment.

```mermaid
flowchart TD
    A["Historical PRV Observations"] --> B{"Sufficient Observations?"}
    B -->|Yes| C["Estimate 1st and 99th Percentiles"]
    C --> D["Apply Spread Margin"]
    D --> E["Intersect Configured Limits"]
    E --> F["Adjust Narrow Range"]

    B -->|No| G["Configured Fallback Bounds"]

    F --> H["Candidate Search Bounds"]
    G --> H

    H --> I["PSO Bound Validation"]
```

Derived bounds improve the relationship between the search
space and observed operating conditions.

They do not guarantee that candidates are physically feasible,
safe, or suitable for real network operation.

---

## Sequential Optimization

The active runtime supports sequential optimization
across selected dataset rows or assumed operating periods.

The maximum default number of selected periods is 24.

The actual selectable count is limited by the
available dataset rows.

```mermaid
sequenceDiagram

    actor Engineer
    participant UI as Desktop Application
    participant ML as Regression Services
    participant PSO as Surrogate Optimizer
    participant OUT as OptimizationResult

    Engineer->>UI: Start optimization
    UI->>ML: Train downstream surrogate
    UI->>ML: Train critical surrogate
    UI->>UI: Derive PRV bounds

    loop Each Selected Period
        UI->>PSO: Demand and historical reference
        PSO->>ML: Evaluate candidate settings
        ML-->>PSO: Predicted pressures
        PSO->>PSO: Evaluate objective and update swarm
        PSO-->>UI: Best candidate and convergence
        UI->>OUT: Store period result
        Note over UI,PSO: Previous settings inform next period
    end

    UI-->>Engineer: Results and analytical plots
```

For the offline historical analysis workflow,
missing demand and reference values may be interpolated
across available observations.

Interpolation in this context is not a real-time
forecasting method and may use later observations.

Each period returns:

- Demand.
- Candidate PRV settings.
- Predicted downstream pressures.
- Predicted critical pressures.
- Objective value.
- Convergence history.

The sequential workflow does not implement a verified
closed-loop control system.

---

## Hydraulic Simulation

The application supports independent hydraulic analysis
using WNTR and the EPANET simulator.

The active runtime loads a user-supplied INP file:

```python
network = wntr.network.WaterNetworkModel(inp_path)
simulator = wntr.sim.EpanetSimulator(network)
results = simulator.run_sim()
```

The node pressure results are extracted into
a pandas DataFrame.

```mermaid
flowchart LR

    A["EPANET INP File"] --> B["WNTR WaterNetworkModel"]
    B --> C["EPANET Simulator"]
    C --> D["Node Pressure Results"]
    D --> E["Optional Node Filtering"]
    E --> F["Simulation Time Index"]
    F --> G["Pressure Time-Series Plot"]

    classDef input fill:#334155,stroke:#94a3b8,color:#ffffff
    classDef simulation fill:#78350f,stroke:#fbbf24,color:#ffffff
    classDef result fill:#14532d,stroke:#4ade80,color:#ffffff

    class A input
    class B,C simulation
    class D,E,F,G result
```

Simulation timestamps are converted from seconds
to hours for display.

When a dataset schema is available, the application
can request matching critical-point node identifiers.

### Architectural Boundary

```mermaid
flowchart TD

    A["Water Network Analysis"] --> B["Data-Driven Workflow"]
    A --> C["Physics-Based Workflow"]

    B --> D["XGBoost Surrogates"]
    D --> E["Particle Swarm Optimization"]
    E --> F["Estimated Pressure Responses"]

    C --> G["EPANET Network Model"]
    G --> H["Hydraulic Simulation"]
    H --> I["Simulated Pressure Responses"]

    F --> J["Offline Engineering Interpretation"]
    I --> J
```

The hydraulic simulation path does not currently
apply every PSO-generated candidate inside EPANET.

Direct physics-in-the-loop optimization is
a future research direction.

---

## Desktop Application Architecture

The active application uses Tkinter and ttk.

### Application Views

| View | Responsibility |
|---|---|
| Overview | Dataset and schema summary |
| Data | Data inspection and editing |
| Model | Training, evaluation and prediction |
| Optimization | Sequential PRV optimization |
| Log | Operational messages and diagnostics |

Additional application actions provide downstream
pressure analysis and independent hydraulic simulation.

### Data Management

- Load CSV datasets.
- Detect supported network variables.
- Inspect data tables.
- Edit individual cells.
- Save updated datasets.

### Machine Learning

- Train critical-pressure models.
- Evaluate regression performance.
- Inspect per-target metrics.
- Analyze feature importance.
- Generate manual predictions.
- Save and restore fitted models.

### Optimization

- Train pressure surrogates.
- Derive valve-specific bounds.
- Select sequential periods.
- Execute Particle Swarm Optimization.
- Inspect convergence.
- Analyze candidate settings and pressure estimates.
- Export results to CSV.

### Hydraulic Analysis

- Load EPANET INP files.
- Execute independent simulation.
- Select supported network nodes.
- Visualize pressure time series.

---

## Application State Management

Data changes can invalidate previously learned
model relationships.

The current application resets its model services
and optimization state when a new dataset is loaded
or an existing dataset cell is edited.

```mermaid
stateDiagram-v2

    [*] --> NoData

    NoData --> DataLoaded: Load CSV
    DataLoaded --> ModelTrained: Train Model
    ModelTrained --> PredictionAvailable: Predict
    ModelTrained --> OptimizationAvailable: Optimize

    PredictionAvailable --> DataLoaded: Edit or Replace Data
    OptimizationAvailable --> DataLoaded: Edit or Replace Data
    ModelTrained --> DataLoaded: Edit or Replace Data

    NoData --> [*]
    DataLoaded --> [*]
    ModelTrained --> [*]
```

This state invalidation helps prevent accidental reuse
of previously trained models after explicit dataset changes.

The diagram represents the main logical lifecycle.
It is not a formal state-machine implementation.

---

## Background Computation and Error Handling

Long-running model training, optimization and simulation
operations execute in background worker threads.

```mermaid
sequenceDiagram

    actor User
    participant UI as Tkinter UI
    participant WORKER as Background Thread
    participant SERVICE as Analytical Service
    participant LOG as Application Logger

    User->>UI: Start Operation
    UI->>UI: Check Working State
    UI->>WORKER: Start Background Task

    WORKER->>SERVICE: Execute Analysis

    alt Successful Execution
        SERVICE-->>WORKER: Result
        WORKER-->>UI: Schedule Success Callback
        UI-->>User: Display Result
    else Failed Execution
        SERVICE-->>WORKER: Exception
        WORKER->>LOG: Record Failure
        WORKER-->>UI: Schedule Error Callback
        UI-->>User: Display Error
    end
```

A working-state flag is used to reject overlapping
background analytical tasks through the task dispatcher.

Tkinter callbacks are scheduled through the
main event loop.

The current implementation does not provide a complete
task-cancellation or persistent job-execution subsystem.

---

## Model Persistence

Trained regression pipelines can be serialized
using Joblib.

```mermaid
flowchart LR

    A["Fitted Pipeline"] --> D["Model Artifact"]
    B["Feature and Target Names"] --> D
    C["Aggregate Metrics"] --> D

    D --> E["Restore Pipeline"]
    E --> F["Validated Prediction Input"]
    F --> G["Pressure Prediction"]
```

Persisted payloads include:

- Fitted preprocessing and regression pipeline.
- Ordered input feature names.
- Ordered output target names.
- Aggregate evaluation metrics.

Detailed holdout arrays, feature-importance information,
and complete experiment records are not all persisted
in the current model payload.

Only trusted local Joblib artifacts should be loaded.

---

## Engineering Visualization and Export

The application exposes analytical plots
through Matplotlib.

| Visualization | Purpose |
|---|---|
| Actual vs predicted | Regression performance inspection |
| Feature importance | Relative model-feature importance |
| Pressure distributions | Downstream descriptive analysis |
| Optimization summary | Candidate pressure and setting analysis |
| PSO convergence | Best-objective evolution |
| Hydraulic pressure series | Simulated node-pressure behavior |

The optimization result can be exported into a CSV file
containing fields such as:

```text
Hour
Demand
Objective
Downstream_Min
Downstream_Mean
Downstream_Max
PRV::<valve_name>
Downstream::<node_name>
Critical::<node_name>
```

The full set of dynamically generated columns depends
on the detected dataset schema.

No confidential operational data or network-specific
benchmark files are included in the repository.

---

## Observability

The application records local operation logs in:

```text
water_network_analyzer.log
```

Logging covers activities including:

- Dataset loading.
- Dataset saving.
- Regression training.
- Model operation diagnostics.
- Background computation failures.

The desktop interface also provides status messages,
training summaries and error dialogs.

This is local application observability rather than
a distributed production monitoring infrastructure.

---

## Verified Validation Results

The following values were obtained from the verified
GitHub Actions execution on the main branch.

### Synthetic Dataset Configuration

| Property | Value |
|---|---:|
| Observations | 120 |
| PRV-setting variables | 2 |
| Downstream pressure targets | 2 |
| Critical pressure targets | 2 |
| Demand variables | 1 |
| Random seed | 42 |

The synthetic dataset is generated by the existing
headless smoke test.

It uses controlled algebraic pressure relationships,
Gaussian perturbations, missing values and an extreme
feature observation to exercise the analytical pipeline.

### Reduced Smoke-Test Configuration

| Parameter | Value |
|---|---:|
| Randomized search iterations | 2 |
| Cross-validation folds | 3 |
| PSO particles | 8 |
| PSO iterations | 8 |

The reduced configuration supports practical
continuous integration execution.

### Machine Learning Results

| Metric | Verified Synthetic Result |
|---|---:|
| Critical Pressure Model R-squared | 0.9720 |
| Critical Pressure Model RMSE | 0.7371 |
| PSO Objective Score | 0.7723 |

The PSO objective value represents the synthetic
optimization problem under its configured objective.

It is not a percentage improvement or a measured
real-network hydraulic efficiency gain.

### Automated Unit Test Results

| Test Category | Passed | Total |
|---|---:|---:|
| Dataset schema detection | 4 | 4 |
| Data preprocessing | 4 | 4 |
| Particle Swarm Optimization | 4 | 4 |
| **Total** | **12** | **12** |

```mermaid
pie showData
    title Verified Unit Test Distribution
    "Schema Detection" : 4
    "Preprocessing" : 4
    "PSO" : 4
```

### Validation Output

```text
SMOKE TEST PASSED
Critical model RMSE: 0.7371
Critical model R2:   0.9720
PSO score:           0.7723

Ran 12 tests
OK
```

### Verification Evidence

- [Successful main-branch CI run](https://github.com/mahmmooudian/water-network-ai-analyzer/actions/runs/49374491743)
- [Detailed Experimental Results](results/README.md)
- [Official Release v1.0.0](https://github.com/mahmmooudian/water-network-ai-analyzer/releases/tag/v1.0.0)

The reported results establish successful software
execution and synthetic model behavior.

They do not establish predictive accuracy,
hydraulic feasibility, or operational safety
on a real water distribution network.

---

## Continuous Integration Architecture

```mermaid
flowchart TD

    A["GitHub Push or Pull Request"] --> B["Checkout Repository"]
    B --> C["Python Syntax Validation"]
    C --> D{"Syntax Valid?"}

    D -->|No| F["Validation Failure"]
    D -->|Yes| E["Install Dependencies"]

    E --> G["Dependency Consistency Check"]
    G --> H["Execute ML and PSO Smoke Test"]
    H --> I["Run Automated Unit Tests"]
    I --> J{"Validation Successful?"}

    J -->|No| F
    J -->|Yes| K["Successful CI Run"]

    classDef success fill:#14532d,stroke:#4ade80,color:#ffffff
    classDef failure fill:#7f1d1d,stroke:#f87171,color:#ffffff

    class K success
    class F failure
```

The GitHub Actions workflow runs on Ubuntu
with Python 3.11.

The validation environment installs the required
scientific, machine-learning and hydraulic libraries.

It validates Python syntax, dependency consistency,
the synthetic end-to-end workflow and unit tests.

The full GUI and actual EPANET simulation behavior
are not exercised by the current synthetic test suite.

---

## Reproducibility

The main runtime uses a default random seed of 42.

This configuration influences:

- Training subset sampling.
- Train and holdout splitting.
- K-Fold shuffling.
- Randomized hyperparameter selection.
- XGBoost training.
- PSO initialization.

The verified CI run used the following installed
core dependency versions:

| Dependency | Observed Version |
|---|---|
| Python | 3.11 series |
| NumPy | 2.4.6 |
| pandas | 3.1.2 |
| Scikit-learn | 1.9.1 |
| XGBoost | 3.2.0 |
| WNTR | 1.5.0 |
| Joblib | 1.6.0 |
| Matplotlib | 3.11.2 |

These are observed CI environment versions,
not the project's pinned dependency constraints.

The current `requirements.txt` does not enforce
an exact dependency lock.

Exact reproduction across machines and dependency versions
is therefore not guaranteed.

---

## Computational Complexity

Let:

- N denote the number of usable observations.
- F denote the number of input features.
- M denote the number of PRV decision variables.
- P denote the swarm population.
- T denote the optimization iteration count.
- H denote the number of sequential periods.

| Operation | Scaling Consideration |
|---|---|
| Dense feature storage | O(NF) |
| KNN imputation | Depends on training size and feature dimension |
| IQR fitting | Per-feature quantile computation |
| Regression tuning | Candidate configurations × CV folds |
| Multi-output regression | Separate estimator per target |
| Particle storage | O(PM) |
| Swarm position updates | O(TPM) per period |
| Surrogate objective evaluation | Depends on fitted model inference |
| Sequential optimization | Repeated optimization across H periods |

For the current PSO implementation, each period evaluates
a population at initialization and during each iteration,
followed by a final best-candidate evaluation.

A conceptual candidate evaluation count is:

```math
N_{\mathrm{eval}}
=
H[P(T+1)+1]
```

This excludes the cost of model training and
additional result-processing predictions.

The implementation evaluates particle populations
through vectorized predictor interfaces.

Actual execution time depends on data dimensions,
regression model complexity, CPU resources,
and library implementations.

No formal runtime scalability benchmark has been
reported for large operational networks.

---

## Engineering Trade-offs

| Engineering Decision | Benefit | Limitation |
|---|---|---|
| Tkinter desktop interface | Local interactive operation | Desktop environment required |
| Semantic schema detection | Flexible dataset structure | Naming ambiguity remains possible |
| KNN imputation | Uses nearby observed samples | Sensitive to feature scales |
| IQR clipping | Robust feature transformation | May suppress extreme but valid observations |
| XGBoost regression | Nonlinear tabular modeling | Dataset-specific reliability |
| MultiOutputRegressor | Multiple pressure targets | Independent target estimators |
| Randomized search | Bounded parameter exploration | No exhaustive optimality guarantee |
| Shuffled validation | Reproducible initial evaluation | Temporal dependence not explicitly addressed |
| Two-stage surrogates | Inspectable intermediate responses | Error propagation between stages |
| PSO | Derivative-free candidate search | No global optimality guarantee |
| Historical bounds | Search informed by observations | No physical feasibility guarantee |
| Soft pressure penalties | Flexible objective design | Constraints may still be violated |
| Independent WNTR simulation | Clear physical-model boundary | Not integrated into the PSO inner loop |
| Joblib persistence | Reusable fitted pipelines | Untrusted serialization must be avoided |
| Synthetic CI tests | Repeatable software validation | No operational reliability guarantee |

See:
[Architecture Decision Records](docs/adr/README.md)

---

## Repository Structure

```text
water-network-ai-analyzer/
|
|-- main.py
|-- config.py
|-- requirements.txt
|-- README.md
|-- LICENSE
|-- .gitignore
|
|-- data/
|   |-- README.md
|   |-- schema.py
|   `-- preprocessing.py
|
|-- models/
|   |-- critical_pressure.py
|   `-- downstream_pressure.py
|
|-- optimization/
|   `-- pso.py
|
|-- hydraulics/
|   `-- wntr_runner.py
|
|-- visualization/
|   `-- plots.py
|
|-- gui/
|   `-- app.py
|
|-- tests/
|   `-- test_core.py
|
|-- results/
|   `-- README.md
|
|-- docs/
|   |-- architecture.md
|   |-- methodology.md
|   `-- adr/
|       `-- README.md
|
`-- .github/
    `-- workflows/
        `-- ci.yml
```

### Implementation Boundaries

| File or Module | Responsibility |
|---|---|
| `main.py` | Active self-contained application runtime |
| `config.py` | Configuration for the separate modular design |
| `data/` | Domain-specific data and preprocessing modules |
| `models/` | Regression model abstractions |
| `optimization/` | Modular PSO implementation |
| `hydraulics/` | Extended hydraulic simulation adapter |
| `visualization/` | Reusable analytical plotting utilities |
| `gui/` | Separate modular desktop application |
| `tests/` | Tests of the active core runtime |

The separate domain-oriented modules and the self-contained
runtime currently coexist.

The repository does not yet establish the separate module
graph as the fully validated active application runtime.

Consolidating these implementations without losing
existing capabilities remains a future engineering task.

---

## Technology Stack

| Layer | Technologies |
|---|---|
| Programming language | Python |
| Data handling | pandas |
| Numerical computation | NumPy |
| Machine learning | Scikit-learn, XGBoost |
| Optimization | Custom PSO implementation |
| Hydraulic analysis | WNTR, EPANET |
| Desktop interface | Tkinter, ttk |
| Visualization | Matplotlib |
| Persistence | Joblib |
| Configuration | Python dataclasses |
| Concurrency | Python threads |
| Testing | unittest |
| Continuous integration | GitHub Actions |
| Documentation | Markdown, Mermaid |

---

## Quick Start

### 1. Clone the Repository

```bash
git clone https://github.com/mahmmooudian/water-network-ai-analyzer.git
cd water-network-ai-analyzer
```

### 2. Create a Virtual Environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

Windows Command Prompt:

```cmd
python -m venv .venv
.venv\Scripts\activate.bat
```

Linux / macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

Windows PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Linux / macOS:

```bash
python -m pip install -r requirements.txt
```

The desktop interface requires a Python installation
with Tk support.

Some Linux distributions may require additional
system Tk packages.

### 4. Launch the Application

Windows:

```powershell
.\.venv\Scripts\python.exe main.py
```

Linux / macOS:

```bash
python main.py
```

The desktop application opens with the data-management,
prediction, optimization and hydraulic-analysis workflows.

### 5. Run the Synthetic Smoke Test

```bash
python main.py --smoke-test
```

No operational water-network dataset is required.

### 6. Run Automated Unit Tests

```bash
python -m unittest discover -s tests -v
```

### 7. Validate Dependencies

```bash
python -m pip check
```

### 8. Validate Python Syntax

```bash
python -m compileall -q .
```

---

## Engineering Documentation

| Document | Technical Coverage |
|---|---|
| [System Architecture](docs/architecture.md) | Runtime design, components, model boundaries and execution flows |
| [Research Methodology](docs/methodology.md) | Mathematical definitions and experimental methodology |
| [Architecture Decision Records](docs/adr/README.md) | 14 retrospective engineering decisions |
| [Experimental Results](results/README.md) | Verified metrics, automated tests and reproducibility |
| [Dataset Documentation](data/README.md) | Dataset requirements and supported naming conventions |
| [GitHub Actions](.github/workflows/ci.yml) | Automated validation workflow |

---

## Security and Trust Boundaries

```mermaid
flowchart LR

    subgraph LOCAL["Local Application"]
        USER["Authorized User"]
        DATA["Local Dataset"]
        ML["Regression Services"]
        PSO["Optimization"]
        GUI["Desktop Interface"]

        DATA --> ML --> PSO
        USER --> GUI
    end

    subgraph ARTIFACTS["Local Artifacts"]
        MODEL["Trusted Model Files"]
        RESULTS["CSV Exports"]
        INP["Authorized INP Files"]
        LOG["Application Logs"]
    end

    MODEL --> ML
    PSO --> RESULTS
    INP --> GUI
    ML --> LOG
```

The current analytical workflow operates locally
without requiring a hosted language-model service.

Operational datasets and INP files can contain
sensitive infrastructure information.

Only authorized datasets, trusted model files,
and appropriately reviewed network models should be used.

The application does not currently implement:

- User authentication and authorization.
- Multi-tenant isolation.
- Encrypted persistent artifact storage.
- Signed model artifacts.
- Network-level access control.
- Formal infrastructure safety enforcement.

Repository ignore rules provide some protection
against accidental inclusion of local datasets,
hydraulic files and model artifacts.

They do not replace a complete data-security policy,
credential management strategy,
or engineering review.

---

## Engineering Principles

### Reproducible Experiments

Use identifiable configuration settings, controlled
randomness and transparent validation procedures.

### Leakage-Aware Modeling

Fit learned preprocessing transformations
within the relevant training context.

### Explicit Model Boundaries

Distinguish statistical pressure prediction
from physical hydraulic simulation.

### Engineering-Aware Optimization

Represent pressure deviations, stability
and historical references as separate objective terms.

### Transparent Evaluation

Expose multiple metrics, diagnostics and
measured software-validation results.

### State Consistency

Invalidate trained models and optimization results
after explicit dataset modifications.

### Evidence Over Speculation

Report verified synthetic results separately
from unverified operational performance claims.

### Responsible Infrastructure Analysis

Treat candidate optimization outputs as
offline research evidence requiring engineering review.

---

## Current Limitations

- Dataset-specific surrogate calibration.
- Potential propagation of pressure prediction errors.
- Sensitivity of KNN distances to feature scaling.
- Shuffled rather than temporal or grouped validation.
- No formal large-network scalability benchmark.
- No guaranteed global PSO optimum.
- Soft rather than certified hydraulic constraints.
- Incomplete handling and verification of invalid
  critical-pressure predictions within optimization.
- No direct EPANET-in-the-loop PSO.
- No verified autonomous control or SCADA integration.
- Limited automated GUI and hydraulic simulation coverage.
- No comprehensive dependency lock.
- Coexistence of self-contained and modular implementations.
- No published real-network benchmark in this repository.

These limitations are stated explicitly
to distinguish current functionality from proposed work.

---

## Research and Engineering Roadmap

```mermaid
flowchart LR

    A["Current Engineering Baseline"] --> B["Runtime Consolidation"]
    B --> C["Expanded Integration Tests"]
    C --> D["Temporal and Grouped Validation"]
    D --> E["Comparative Optimization"]
    E --> F["Hydraulic-in-the-Loop Research"]
    F --> G["Extended Engineering Validation"]

    classDef present fill:#14532d,stroke:#4ade80,color:#ffffff
    classDef future fill:#334155,stroke:#94a3b8,color:#ffffff

    class A present
    class B,C,D,E,F,G future
```

### Implemented Foundation

- [x] Dynamic dataset schema detection.
- [x] Leakage-aware preprocessing.
- [x] XGBoost predictive modeling.
- [x] Multi-output regression.
- [x] Randomized hyperparameter search.
- [x] Two-stage pressure surrogate design.
- [x] Particle Swarm Optimization.
- [x] Sequential stability-aware optimization.
- [x] Independent hydraulic simulation.
- [x] Tkinter desktop interaction.
- [x] Model persistence.
- [x] Analytical visualization and CSV export.
- [x] Automated unit testing.
- [x] Continuous integration.
- [x] Engineering documentation.
- [x] Architecture decision records.
- [x] Official GitHub release.

### Future Engineering Work

- [ ] Consolidate the runtime and domain modules.
- [ ] Expand end-to-end and integration tests.
- [ ] Add independently verified hydraulic test fixtures.
- [ ] Establish temporal validation protocols.
- [ ] Introduce grouped network validation.
- [ ] Compare surrogate model alternatives.
- [ ] Compare PSO with optimization baselines.
- [ ] Evaluate optimization sensitivity and robustness.
- [ ] Add predictive uncertainty estimation.
- [ ] Investigate physics-informed modeling.
- [ ] Investigate physics-in-the-loop optimization.
- [ ] Establish dependency locking.
- [ ] Expand reproducible benchmark artifacts.
- [ ] Explore network monitoring integration
      under independently validated conditions.

These items describe proposed future work,
not currently implemented capabilities.

---

## Author

**Amir Mohammad Mahmoudian**

AI Engineer focused on:

- Industrial Artificial Intelligence.
- Applied Machine Learning.
- Intelligent Optimization.
- AI Systems Engineering.
- Data-Driven Engineering Decision Support.

[GitHub](https://github.com/mahmmooudian) |
[LinkedIn](https://www.linkedin.com/in/amirmohmmadmahmoudian/) |
[Portfolio](https://mahmmooudian.github.io/)

---

## License

This project is released under the MIT License.

See [LICENSE](LICENSE) for usage and distribution terms.

---

<div align="center">

### Predict. Analyze. Optimize. Validate.

**Machine Learning × Optimization × Hydraulic Engineering**

Building inspectable, reproducible and responsible
intelligent engineering systems.

If you find this project useful, consider giving it a star.

</div>

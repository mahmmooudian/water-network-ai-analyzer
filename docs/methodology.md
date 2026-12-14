# Research and Engineering Methodology

## 1. Research Objective

Water Network AI Analyzer investigates data-driven approaches
for pressure prediction and optimization of pressure reducing
valve (PRV) settings in water distribution networks.

The system combines:

- Supervised machine learning
- Leakage-aware feature preprocessing
- Surrogate-based optimization
- Particle Swarm Optimization
- Independent hydraulic simulation

The platform is designed for engineering research and
decision support rather than autonomous network control.

## 2. Research Workflow

```mermaid
flowchart TD
    A[Operational Dataset] --> B[Schema Validation]
    B --> C[Feature and Target Selection]
    C --> D[Model Development]
    D --> E[Holdout Evaluation]
    E --> F[Surrogate Optimization]
    F --> G[Engineering Analysis]
    G --> H[Result Interpretation]
```

## 3. Dataset Structure

| Variable Group | Description |
|---|---|
| PRV settings | Historical valve control settings |
| Downstream pressures | Pressures measured after valves |
| Critical pressures | Pressures at selected network points |
| Demand | Flow or demand-related operating conditions |

The system detects supported column naming conventions
dynamically and validates the data required by each workflow.

## 4. Data Quality and Preprocessing

### Numeric Conversion

Selected features and targets are converted to numeric values.
Invalid numeric entries are represented as missing values.

### Missing Targets

Rows with incomplete target observations are excluded.

Targets are not imputed because this would introduce
artificial regression labels.

### Missing Features

Distance-weighted KNN imputation is used inside
the scikit-learn training pipeline.

Default configuration:

| Parameter | Value |
|---|---|
| Neighbors | 5 |
| Weighting | Distance |

KNN distances may be sensitive to differences in feature scale
and should be evaluated on representative datasets.

### Outlier Treatment

The interquartile range is calculated as:

$$
IQR = Q_3-Q_1
$$

Lower and upper clipping thresholds:

$$
L=Q_1-1.5IQR
$$

$$
U=Q_3+1.5IQR
$$

Feature values outside these thresholds are clipped.

Clipping parameters are fitted within the training pipeline,
including individual cross-validation folds.

```mermaid
flowchart LR
    A[Raw Features] --> B[KNN Imputation]
    B --> C[IQR Clipping]
    C --> D[XGBoost]
```

## 5. Experimental Validation

The default holdout split is:

| Partition | Proportion |
|---|---:|
| Training | 80% |
| Testing | 20% |

A fixed random seed of 42 is used for reproducibility.

The current implementation uses shuffled holdout splitting
and shuffled K-Fold cross-validation.

```mermaid
flowchart TD
    A[Validated Observations] --> B[Training Partition]
    A --> C[Holdout Partition]

    B --> D[Cross-Validation]
    D --> E[Hyperparameter Selection]
    E --> F[Refitted Pipeline]

    F --> G[Final Holdout Evaluation]
    C --> G
```

Preprocessing transformations are fitted only within
the appropriate training context.

The current methodology does not guarantee independence
between observations from related network locations or
adjacent time periods.

Temporal splitting and grouped validation remain important
extensions for operational datasets.

## 6. XGBoost Regression

The primary predictive algorithm is XGBoost regression.

For a single target:

$$
\hat{y}=f(X)
$$

For multiple pressure targets:

$$
\hat{\mathbf{y}}
=
[f_1(X),f_2(X),\ldots,f_m(X)]
$$

The implementation uses MultiOutputRegressor for
multi-target prediction.

Hyperparameter tuning uses RandomizedSearchCV with negative
root mean squared error as the scoring function.

The default configuration allows up to five cross-validation
folds and 14 randomized parameter combinations, subject to
training-data eligibility.

## 7. Model Evaluation

### Mean Absolute Error

$$
MAE=\frac{1}{n}\sum_{i=1}^{n}|y_i-\hat{y}_i|
$$

### Root Mean Squared Error

$$
RMSE=\sqrt{\frac{1}{n}
\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}
$$

### Coefficient of Determination

$$
R^2=1-
\frac{\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}
{\sum_{i=1}^{n}(y_i-\bar{y})^2}
$$

### Mean Absolute Percentage Error

$$
MAPE=\frac{100}{|S|}
\sum_{i\in S}
\left|\frac{y_i-\hat{y}_i}{y_i}\right|
$$

where S contains observations with non-negligible
absolute target values.

The application provides aggregate metrics, per-target
MAE, RMSE and R-squared, feature importance, and
actual-versus-predicted analysis.

## 8. Surrogate Modeling

Two regression relationships are used during optimization.

### Downstream Pressure Model

$$
\hat{\mathbf{p}}_d=f(\mathbf{v},d)
$$

### Critical Pressure Model

$$
\hat{\mathbf{p}}_c=g(\hat{\mathbf{p}}_d,d)
$$

Where:

- v represents candidate PRV settings.
- d represents demand.
- p_d represents downstream pressures.
- p_c represents critical-point pressures.

```mermaid
flowchart LR
    A[Valve Settings] --> B[Downstream Surrogate]
    D[Demand] --> B
    B --> C[Predicted Downstream Pressure]
    C --> E[Critical Surrogate]
    D --> E
    E --> F[Predicted Critical Pressure]
```

Prediction errors may propagate between the two models.
Combined surrogate performance therefore requires
independent validation.

## 9. Particle Swarm Optimization

PSO searches for candidate valve configurations that minimize
the configured engineering objective.

The velocity update is:

$$
v_i^{t+1}
=
w_tv_i^t+
c_1r_1(p_i-x_i^t)+
c_2r_2(g-x_i^t)
$$

The position update is:

$$
x_i^{t+1}=x_i^t+v_i^{t+1}
$$

Positions and velocities are clipped to their
configured operating bounds.

```mermaid
flowchart TD
    A[Initialize Particles] --> B[Evaluate Objective]
    B --> C[Update Personal Best]
    C --> D[Update Global Best]
    D --> E[Update Velocity]
    E --> F[Update Position]
    F --> G{Stop?}
    G -->|No| B
    G -->|Yes| H[Best Candidate]
```

### Default PSO Configuration

| Parameter | Value |
|---|---:|
| Particles | 36 |
| Iterations | 70 |
| Maximum inertia | 0.90 |
| Minimum inertia | 0.40 |
| Cognitive coefficient | 1.70 |
| Social coefficient | 1.90 |
| Velocity fraction | 0.20 |
| Maximum sequential periods | 24 |

These are configurable research defaults, not universally
optimal parameters.

## 10. Optimization Objective

The objective combines pressure violation, target pressure,
stability and historical-reference penalties.

$$
J=
\lambda_1J_{violation}
+\lambda_2J_{target}
+\lambda_3J_{stability}
+\lambda_4J_{reference}
$$

| Component | Default Weight |
|---|---:|
| Pressure violation | 50.00 |
| Target pressure | 0.15 |
| Stability | 0.10 |
| Historical reference | 0.03 |

The pressure-related components are calculated using
predicted downstream pressures and valid critical-point
predictions when available.

The default pressure interval is 10 to 60, with a preferred
target of 30 in the configured pressure representation.

These constraints are soft objective penalties and do not
guarantee physically feasible operation.

## 11. Data-Driven PRV Bounds

Historical PRV settings are used to estimate operating ranges.

The runtime implementation uses the first and ninety-ninth
percentiles of observed settings, with an additional margin
of eight percent of the estimated spread.

The resulting ranges are constrained by configured PRV limits.

This reduces arbitrary search-space selection but cannot
guarantee physical or operational feasibility.

## 12. Sequential Optimization

The application optimizes selected periods sequentially.

For historical offline analysis, missing demand and reference
settings may be interpolated across available observations.

Previous optimized settings are passed to subsequent periods
to calculate the stability penalty.

```mermaid
flowchart LR
    A[Period 1] --> B[Period 2]
    B --> C[Period 3]
    C --> D[Remaining Periods]
```

This is not a demand-forecasting pipeline or a validated
real-time controller.

## 13. Hydraulic Simulation

The system supports loading an EPANET INP file through WNTR.

```mermaid
flowchart LR
    A[INP File] --> B[WNTR Network]
    B --> C[EPANET Simulation]
    C --> D[Node Pressure Results]
```

The simulation path operates independently from the
surrogate optimizer.

Hydraulic verification of optimized settings requires
additional domain-specific validation.

## 14. Automated Verification

The continuous integration workflow includes:

- Python syntax validation
- Dependency installation and consistency checks
- Deterministic ML and PSO smoke testing
- Schema detection tests
- Preprocessing tests
- PSO behavior and reproducibility tests

### Verified Synthetic Smoke Test

| Metric | Observed Result |
|---|---:|
| Critical model RMSE | 0.7371 |
| Critical model R-squared | 0.9720 |
| PSO objective score | 0.7723 |
| Automated unit tests | 12/12 passed |

[Verification run](https://github.com/mahmmooudian/water-network-ai-analyzer/actions/runs/49371579517)

These results apply only to the synthetic test scenarios.
They are not evidence of performance on a real water network.

## 15. Methodological Limitations

- Dependence on historical data quality.
- Potential propagation of surrogate prediction errors.
- No direct hydraulic simulation within the PSO loop.
- No guarantee of global optimality.
- Soft pressure constraints do not guarantee feasibility.
- Limited evaluation of temporal generalization.
- No uncertainty quantification in the current workflow.
- No validated real-time deployment.

## 16. Future Research

- Temporal and network-group cross-validation.
- Physics-informed learning.
- Hydraulic-in-the-loop optimization.
- Surrogate uncertainty estimation.
- Comparative optimization benchmarks.
- Robustness and sensitivity analysis.
- Real-world hydraulic validation under authorized conditions.

---

**Author:** Amir Mohammad Mahmoudian

**Project:** Water Network AI Analyzer

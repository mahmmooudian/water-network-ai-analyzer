# Experimental Results and Engineering Validation

## 1. Overview

This document presents verified engineering validation
results for the Water Network AI Analyzer.

The reported experiments use deterministic synthetic data
to verify application behavior without exposing confidential
water distribution network information.

## 2. Validation Dashboard

| Validation Area | Result |
|---|---|
| Python source syntax | PASS |
| Dependency consistency | PASS |
| Headless ML smoke test | PASS |
| PSO smoke test | PASS |
| Automated unit tests | 12/12 passed |

## 3. Experimental Configuration

### Synthetic Dataset

| Property | Configuration |
|---|---:|
| Observations | 120 |
| PRV variables | 2 |
| Downstream pressure targets | 2 |
| Critical pressure targets | 2 |
| Random seed | 42 |

The synthetic dataset incorporates nonlinear model
evaluation workflows, missing feature values and an
extreme PRV feature value.

The synthetic data is generated locally by the existing
headless smoke test.

```mermaid
flowchart TD
    A[Synthetic Network Dataset] --> B[Schema Detection]
    B --> C[Preprocessing Pipeline]
    C --> D[XGBoost Training]
    D --> E[Pressure Prediction]
    E --> F[PSO Optimization]
    F --> G[Validation Assertions]
```

## 4. Machine Learning Results

The following values were observed in the verified
GitHub Actions validation run.

| Evaluation Metric | Observed Value |
|---|---:|
| Critical model RMSE | 0.7371 |
| Critical model R-squared | 0.9720 |

The results demonstrate model behavior on the
synthetic test dataset only.

They must not be interpreted as measured predictive
accuracy on an operational water distribution network.

## 5. PSO Results

| Validation Metric | Observed Result |
|---|---:|
| Synthetic PSO objective score | 0.7723 |
| Candidate output dimensions | PASS |
| Pressure output dimensions | PASS |
| Finite objective validation | PASS |
| Convergence history validation | PASS |

The objective score is specific to the configured
synthetic optimization problem.

It is not a percentage improvement or a measured
hydraulic efficiency gain.

## 6. Automated Unit Test Results

| Test Category | Passed | Total |
|---|---:|---:|
| Schema detection | 4 | 4 |
| Data preprocessing | 4 | 4 |
| Particle Swarm Optimization | 4 | 4 |
| **Total** | **12** | **12** |

### Schema Detection

- Network column recognition
- Legacy demand column priority
- Required-column validation
- PRV requirement validation

### Preprocessing

- Fitting requirement enforcement
- Outlier clipping
- Constant-feature handling
- Preservation of fitted thresholds during transformation

### Particle Swarm Optimization

- Required decision variables
- Invalid-bound rejection
- Convergence and bound handling
- Deterministic behavior under a fixed seed

## 7. Continuous Integration Evidence

Verified workflow execution:

[GitHub Actions - Validation Run](https://github.com/mahmmooudian/water-network-ai-analyzer/actions/runs/49371579517)

Observed smoke-test output:

```text
SMOKE TEST PASSED
Critical model RMSE: 0.7371
Critical model R2:   0.9720
PSO score:           0.7723
```

Observed unit-test summary:

```text
Ran 12 tests
OK
```

## 8. Reproducing the Results

Install the project dependencies:

```bash
python -m pip install -r requirements.txt
```

Validate source syntax:

```bash
python -m compileall -q .
```

Run the synthetic smoke test:

```bash
python main.py --smoke-test
```

Run automated unit tests:

```bash
python -m unittest discover -s tests -v
```

The exact numeric results may vary with dependency versions,
hardware and execution environments.

## 9. Experimental Evidence Boundaries

| Evidence Category | Status |
|---|---|
| Synthetic model validation | Verified |
| Synthetic PSO evaluation | Verified |
| Unit-test execution | Verified |
| Real-network predictive benchmark | Not reported here |
| Hydraulic feasibility of optimized settings | Not established by CI |
| Real-time operational deployment | Not validated |

## 10. Visualization Capabilities

The application supports engineering visualizations such as:

- Actual versus predicted pressure plots
- Feature-importance analysis
- PSO convergence curves
- Optimized PRV settings
- Pressure prediction summaries
- Hydraulic pressure time series

These visualizations are available through the application.
They are not generated as benchmark artifacts by the current CI.

## 11. Data Privacy

Operational datasets, hydraulic network files, trained artifacts
and infrastructure-specific results should only be published
when their disclosure is authorized.

Synthetic validation is used to support reproducibility
without exposing confidential infrastructure information.

## 12. Future Experimental Work

- Baseline versus optimized pressure comparison
- Temporal holdout benchmarks
- Multi-network generalization
- Surrogate uncertainty estimation
- PSO versus alternative optimizer benchmarks
- Sensitivity and robustness analysis
- Independent hydraulic feasibility validation
- Expanded integration testing

---

**Author:** Amir Mohammad Mahmoudian

**Project:** Water Network AI Analyzer

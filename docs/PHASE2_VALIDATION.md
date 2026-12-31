# Water Network AI Analyzer V2
## Phase 2 — Public dataset, leakage audit and scientific baseline benchmark

**Prepared for:** Amir Mohammad Mahmoudian
**Date:** 31 December 2026
**Release checkpoint:** 2.0.0a2 · local development branch
**Scope:** Public simulated aggregate-pressure research only

### Executive conclusion

Phase 2 moves the project beyond the 120-row toy regression smoke test. The original Phase 1 application and tests remain intact. A separate reproducible data and evaluation package now analyzes a pinned, publicly licensed DiTEC-WDN subset with 3,000 independent simulated scenarios and 72,000 pressure snapshots. It compares five baseline model families under both scenario-disjoint and entirely network-held-out validation, producing 56 model-fold-seed runs.

The main result is scientifically important: predictive models improve the simple references when evaluated on new scenarios from known networks, yet validation-selected models frequently deteriorate on an unseen network. This is a negative generalization result, not a reason to hide failures behind a high R². Future advanced algorithms must prove incremental value against these references on truly independent data.

## 1. Public data provenance and data quality

Source: Truong et al., DiTEC-WDN, Scientific Data (2025), DOI 10.1038/s41597-025-06026-0. Original dataset card: https://huggingface.co/datasets/rugds/ditec-wdn. License CC BY 4.0. The pinned revision is 9a30ccd6309c03f524c0a4b5f5e6eb10b8b577c9. It supplies simulations, not water-utility telemetry. The official dataset documentation explains that timestamps within a scenario are correlated and scenarios originate from separate simulated configurations.

The benchmark deliberately selects three 24-hour datasets with manageable pressure-only parquet shards. The original 221,939,396 downloaded bytes are verified against SHA-256 and exact sizes; only aggregate derived features and labels are distributed. See the source manifest, dataset card and prepared-data manifest for exact provenance.

| Network | Scenarios | Snapshots | Junctions | Observed / hidden | Values checked |
|---|---:|---:|---:|---:|---:|
| CTOWN | 1,000 | 24,000 | 388 | 78 / 310 | 9,312,000 |
| ky14 | 1,000 | 24,000 | 377 | 76 / 301 | 9,048,000 |
| ky5 | 1,000 | 24,000 | 420 | 84 / 336 | 10,080,000 |
| Total | 3,000 | 72,000 | 1,185 | 238 / 947 | 28,440,000 |

**Audit results:** zero missing pressure values, zero infinite pressure values, zero duplicate scenario/time identifiers, zero exact duplicate full pressure states across scenarios, and complete 24-hour grids. Sensor/hidden junction sets have zero intersection. Full dataset rebuilding from raw source reproduced all four derived parquet hashes and both manifests byte-for-byte.

The original data are source simulation outputs; the selected junction summaries are synthetic. Pressure errors are reported in meters of pressure head following source/WNTR SI conventions, not a measured field-network unit calibration. Two networks share the broader KY benchmark family; this small subset cannot establish population-level network transfer.

## 2. Literature-grounded task design

### Track A — contemporaneous reconstruction

Given summaries from a fixed observed junction subset, predict the simultaneous mean pressure across remaining hidden junctions. The sensor partition is determined by content-independent hashing, not the pressure values. Features are mean, standard deviation, q10, median and q90 of observed pressure. No target or network/scenario identifier enters the model features. The reference is the observed-subset mean.

### Track B — one-hour aggregate forecasting

For each simulated scenario, compute the full-junction mean. Predict the next-hour aggregate using six previous hours: lag 1, lag 2, lag 4, lag 6, historical six-hour mean and standard deviation. The naive reference is persistence. 24 snapshots yield 18 forecast windows per scenario, or 54,000 windows. The historical aggregate is assumed observed; this is not future pressure inference at unseen individual nodes.

```text
Raw public pressure shards (pinned bytes + SHA-256)
                    |
     Exact scenario/time and finite-value validation
                    |
       Junction selection via source metadata
              /                         \
   Sensor aggregates               Historical aggregates
  -> hidden mean                   -> next-hour mean
              \                         /
          Frozen scenario group partitions
           train / validation / test / reserve
                    |
       CPU baseline families + independent folds
                    |
   Measured errors, selection, paired group evidence
```

## 3. Evaluation protocol and leakage controls

The pre-defined JSON protocol fixes source revision, feature definitions, seed, sensor fraction, split ratios, models, XGBoost seed list, validation metric and bootstrap settings.

| Partition | Per network (groups) | All networks (groups) | State rows | Forecast rows |
|---|---:|---:|---:|---:|
| Training | 600 | 1,800 | 43,200 | 32,400 |
| Validation | 150 | 450 | 10,800 | 8,100 |
| Test | 150 | 450 | 10,800 | 8,100 |
| Reserved | 100 | 300 | 7,200 | 5,400 |

All samples in a scenario stay in one partition. Scenario ID is an identifier, never treated as a global timeline. Rows of the same trajectory cannot leak into both training and test. Forecast features use only earlier timestamps from the same scenario; window formation cannot cross scenario boundaries. A frozen checksum-backed split manifest is audited before fitting. Reserve data are kept separate and zero reserve rows enter Phase 2 model training, validation or test. Their labels are not distributed in the benchmark review data bundle.

**Scenario-grouped:** train and validate on disjoint scenarios from all three networks, then measure new held-out scenarios of the same networks.

**Leave-network-out (three folds):** fit on the training scenarios of two networks, validate on those same two networks' separate validation scenarios, and evaluate the held network's designated test scenarios. No observations from that network enter train or validation in its fold. Each held-network fold has 1,200 training, 300 validation and 150 test scenario groups.

Scientific boundary: this is a scenario-grouped offline test with causal within-scenario windows, not chronological field-telemetry evaluation. Previously reviewed Phase 2 test results cannot be reused as an untouched final confirmation set for tuned Phase 3 models. Maintain the reserved scenarios and select an additional entirely untouched network for a prospective transfer test.

Split precedes any fitting, scaling or model selection. Baseline hyperparameters are fixed; no hyperparameter tuning uses test outcomes. XGBoost uses three prespecified seeds and its family-level metrics are averages across those seeds. The candidate family is selected by mean validation MAE, never lowest test error.

## 4. Models and reproducible CPU setup

| Model | Implementation | Evaluation count per fold |
|---|---|---:|
| Training mean | Constant from training labels only | 1 |
| Simple reference | Sensor mean or persistence | 1 |
| Ridge | Train-fitted StandardScaler + L2 linear model, alpha 10 | 1 |
| HistGB | Histogram gradient boosting, 120 iterations, learning rate .08, 31 leaves | 1 |
| XGBoost | Histogram trees, 120 trees, max depth 4, learning rate .08; seeds 42/43/44 | 3 |

2 tasks × 4 folds × 7 predetermined variants = 56 runs, each evaluated on validation and test. Every run records MAE, RMSE, R², 95th-percentile absolute error, bias, training/prediction time, and group-cluster percentile bootstrap bounds. Model family selection uses validation only. The matched reference comparison is exploratory and conditional on the benchmark networks: 300 scenario-cluster bootstrap draws, grouped within network, no individual-row independence claim or multiplicity-adjusted superiority claim.

Environment: Linux x86_64, CPython 3.12.16, NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0, XGBoost CPU 3.5.0, PyArrow 25.0.1. Models use CPU only. All 56 printed validation and test MAE pairs matched to five decimals across two independent executions. Timings vary and are not production latency guarantees.

## 5. Scenario-held-out empirical results

The following test results use new scenarios from networks represented in training. XGBoost metrics shown are means across three fixed seeds.

| State reconstruction | Val MAE | Test MAE | Test RMSE | Test R² | P95 abs. error |
|---|---:|---:|---:|---:|---:|
| Training mean | 18.099 | 18.325 | 22.437 | -0.0024 | 43.636 |
| Sensor mean | 1.221 | 1.203 | 1.516 | 0.9954 | 2.692 |
| Ridge | 0.559 | 0.557 | 0.764 | 0.9988 | 1.547 |
| HistGB | 0.533 | 0.543 | 0.743 | 0.9989 | 1.507 |
| XGBoost | 0.565 | 0.559 | 0.767 | 0.9988 | 1.600 |

| One-hour forecast | Val MAE | Test MAE | Test RMSE | Test R² | P95 abs. error |
|---|---:|---:|---:|---:|---:|
| Training mean | 17.487 | 18.005 | 21.992 | -0.0029 | 42.420 |
| Persistence | 1.041 | 0.905 | 2.128 | 0.9906 | 3.917 |
| Ridge | 0.867 | 0.765 | 1.876 | 0.9927 | 3.066 |
| HistGB | 0.891 | 0.809 | 1.873 | 0.9927 | 3.409 |
| XGBoost | 0.956 | 0.877 | 1.954 | 0.9921 | 3.608 |

![Scenario-grouped mean absolute errors](results/phase2/scenario_grouped_mae.png)

Figure 1. Scenario-grouped model family comparison. Lower is better. The training-mean reference is included in the table and annotated off scale in the figure. The validation-selected HistGB state model improves over the sensor mean by 54.83% in this task; Ridge forecast MAE improves over persistence by 15.40%. Both findings are task- and protocol-specific.

## 6. Leave-network-out transfer: the harder test

| Held network | State selected | State candidate / reference MAE | Forecast selected | Forecast candidate / reference MAE |
|---|---|---:|---|---:|
| CTOWN | HistGB | 3.480 / 2.278 | Ridge | 0.221 / 0.058 |
| ky14 | HistGB | 0.782 / 0.682 | HistGB | 0.879 / 0.750 |
| ky5 | Ridge | 0.849 / 0.648 | Ridge | 1.612 / 1.905 |

![Validation-selected candidates versus references](results/phase2/transfer_paired_delta.png)

Figure 2. Exploratory paired scenario-cluster bootstrap. Delta MAE = candidate minus simple reference; negative favors candidate, positive favors reference. Intervals are conditional on the observed benchmark networks. Selected models lose to the sensor-mean reference on all three held-network state folds and to persistence on two of three forecasting folds.

| Track / holdout | Delta MAE (m) | 95% paired bootstrap interval | Interpretation |
|---|---:|---|---|
| State / scenario-grouped | -0.659 | [-0.689, -0.632] | Candidate improves |
| State / CTOWN | +1.202 | [1.038, 1.369] | Reference better |
| State / ky14 | +0.100 | [0.047, 0.154] | Reference better |
| State / ky5 | +0.200 | [0.149, 0.252] | Reference better |
| Forecast / scenario-grouped | -0.139 | [-0.162, -0.116] | Candidate improves |
| Forecast / CTOWN | +0.162 | [0.143, 0.180] | Reference better |
| Forecast / ky14 | +0.129 | [0.038, 0.207] | Reference better |
| Forecast / ky5 | -0.293 | [-0.349, -0.249] | Candidate improves |

Interpretation: high within-network R² does not imply robustness on a new network. Even a much simpler reference is competitive. The small set of benchmark networks and post-comparison diagnostic prohibit general claims. Phase 3 will investigate topology-aware learning, uncertainty estimates, and distribution-shift detection; advanced models must be benchmarked rather than presumed superior.

## 7. Software quality and reproducibility

**51/51 tests passed** (35 Phase 1 and 16 Phase 2). The added tests cover source checksum validation, shape and complete grid checks, deterministic sensor partitions, duplicate pressure-state detection, scenario partition disjointness, held-network exclusion, temporal gap handling, strict earlier-only features, protected reserve exclusion, and reproducible grouped confidence intervals. Source and prepared manifest hashes are checked; output generation was independently repeated and matched byte-for-byte. No raw data or per-node outputs are shipped.

Files included in the source checkpoint: protocol/phase2.json; protocol/phase2_sources.json; benchmark source package; source and split manifests under benchmarks/phase2; measured baseline_runs.csv, network_metrics.csv, paired_comparisons.csv and compressed scenario_metrics.csv under results/phase2; selected_by_validation.json and run_manifest.json; charts and the test log.

The separate aggregate data archive contains the two benchmark parquet tables and manifests (no blind reserve). With raw sources or the derived benchmark data, the project can rerun the measured evaluation.

Reproduce:

```bash
python -m pip install -r requirements-cpu-tested.txt
python -m pip install --no-deps .
python -m water_network_ai.benchmark fetch
python -m water_network_ai.benchmark prepare
python -m water_network_ai.benchmark evaluate
python scripts/plot_phase2.py
python -m unittest discover -s tests -v
```

## 8. Acceptance decision and remaining constraints

| Gate | Phase 2 status | Evidence |
|---|---|---|
| G0 legacy stability | PASS | Phase 1 tests retained |
| G1 canonical foundation | PASS | Package and regressions retained |
| G2 leakage-aware split | PASS for new benchmark path | Scenario-level, held-network and causal window checks |
| G3 baseline evidence | PASS for scoped benchmark | 56 runs, 8 task/protocol folds, real public-source simulation data |
| G4 physical verification | PENDING | No candidate settings verified; only Phase 1 toy solver adapter |
| G5 calibrated uncertainty | PENDING | Phase 3 research hypothesis |
| G6 product/API/UI | PENDING | Desktop remains compatibility adapter |
| G7 publication | PENDING | Local checkpoint for review; main GitHub branch unchanged |

This milestone does not establish node-level pressure reconstruction, direct PRV model improvement, hydraulic safety certification, real operational forecasting or production deployment. All measured results are aggregate outcomes on synthetic public models. It deliberately excludes actual network data, topology disclosure and control connectivity. The V1 random-split desktop model is retained as a separate historical workflow; it should not be conflated with the new grouped benchmark.

**Review decision:** Phase 2 is ready for owner review. Stop before Phase 3. The next phase should preserve baseline and test evidence, compare more advanced scientific model families, and use a reserved/independent confirmation protocol.

### References

1. Truong et al. (2025), DiTEC-WDN, Scientific Data 12, 1733: https://doi.org/10.1038/s41597-025-06026-0
2. DiTEC dataset card and license: https://huggingface.co/datasets/rugds/ditec-wdn
3. DiTEC project documentation and scenario definition: https://ditec-project.github.io/DiTEC_WDN_dataset/
4. WNTR pressure-head units: https://usepa.github.io/WNTR/units.html
5. scikit-learn cross-validation for grouped and temporal data: https://scikit-learn.org/stable/modules/cross_validation.html

Derived aggregate pressure table attribution: DiTEC-WDN authors, CC BY 4.0; changes include selection of three public simulated sources, junction-level aggregation, predefined sensor masks and causal windows. No claim is made over source data ownership.

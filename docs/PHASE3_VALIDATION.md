# Water Network AI Analyzer V2
## Phase 3 — Robust learning, transfer and uncertainty
**Technical research checkpoint | Amir Mohammad Mahmoudian | 31 December 2026**

### Executive verdict
A CPU-first residual architecture was compared with direct regressors and a simple reference. A three-seed residual neural ensemble was selected for known-network aggregate inference. A source-domain minimax policy independently selected whether to use a learned correction or the conservative reference for previously unseen networks. The frozen choices, including failure to justify learned cross-network transfer in several cases, are reported without selecting on the confirmation targets.

| Task | Confirmation | Ref MAE (m) | Phase 3 MAE (m) | Scenario coverage |
| --- | --- | --- | --- | --- |
| state | Reserve | 1.192 | 0.4 | 93.3% |
| state | Fresh ky10 | 6260.671 | 6260.671 | 0.0% |
| forecast | Reserve | 1.057 | 0.768 | 88.7% |
| forecast | Fresh ky10 | 797.377 | 797.377 | 0.0% |

### What is implemented
- Residual Ridge, HistGradientBoosting, and a 3-seed 32x16 MLP ensemble, direct baseline models, and conservative convex blends.
- Nested source-network validation with worst-domain relative MAE as the transfer objective; a reference is a valid model choice.
- Scenario-level split conformal uncertainty (nominal 90% simultaneous within-scenario coverage), independent calibration and explicit stress tests.
- Two new simulated networks, ky10 and D-town, held out in entirety (D-town is a follow-up after the ky10 anomaly), plus the first evaluation of the existing 300 reserved scenarios.
- 84 family/partition fits (98 actual estimator fits including ensemble members), 180 metric cells, and 70/70 local unit tests. Candidate choice and calibration agree exactly across separate freeze and evaluation runs.

**Critical evidence:** ky10 contains extreme, finite aggregate pressures and 0% scenario coverage; no field validity can be inferred. A separate follow-up on D-town confirmed that even apparently in-support inputs can have severe state-interval miscalibration. The original negative result is retained.

**Scope:** aggregate simulated pressure only, not individual-node prediction, operational optimization or field certification. Forecasts assume historical whole-network mean observations; inference from sparse telemetry is not established. The canonical application's legacy hydraulic functions were not replaced.


## 1. Experimental design and data integrity
The Phase 2 data consist of three public benchmark networks with 1,000 scenarios each and 24 hourly states per scenario. Phase 3 adds the pinned ky10 pressure shard (174,058,616 bytes, 24,000 states, 18,000 causal windows, 22,080,000 pressure values audited). Zero missing or infinite values, duplicate scenario-time keys, exact full-state cross-scenario duplicates, or observed/hidden junction overlap were detected in the fresh shard.

| Partition | Scenarios | Role |
| --- | --- | --- |
| Train | 1800 | Fit only |
| Selection | 225 | 75 per original network; select models and blends |
| Calibration | 225 | Remaining 75 per network; no model selection |
| Earlier test | 450 | Previously used; exploratory comparisons |
| Fresh reserve | 300 | First model evaluation; known network |
| Fresh ky10 | 1000 | All scenarios; completely absent from training/selection/calibration |

### Tasks and leakage safeguards
State reconstruction: predict the hidden-junction mean from contemporaneous summary statistics of a deterministic 20% observed-junction subset. Forecast: predict the next whole-network mean from six consecutive prior hourly means, with lag 1, 2, 4 and 6 and rolling mean/std. Target values, network identifiers and scenario identifiers do not enter model inputs.

The SHA-256-verified data and frozen protocol are checked before evaluation. All windows from one scenario stay within a single split. For a leave-network-out fold, the held network is absent from all fitting, model choice and calibration. The entirely new ky10 network has no model-fit or calibration role. Reserve and external data received schema/quality checks; their model outcomes were not consulted before freezing.

### Prespecified candidate selection
The 16 options comprise the simple reference and five learned families, each blended at 0.25, 0.50 or 1.00. Known-network selection minimizes the mean validation-network MAE. Transfer selection holds out each available source network in turn, trains on the remaining source networks, and calculates its validation MAE relative to the reference. It minimizes the worst ratio, then the mean ratio, then blend weight. No target-network tuning is performed.


## 2. Model mechanics and known-network performance
### Offset-equivariant residual learning
Let r denote sensor mean (state) or last observed mean (forecast). For each level-type feature x_j, construct z_j = x_j - r; standard deviation features are preserved. The reference column itself is removed from z. Fit f(z) to y - r. Predict y_hat = r + w f(z), with blend weight w. Direct regressors instead predict y from the original features. When all level features and the reference shift together by c, the residual model's point prediction shifts by c, while its residual features remain unchanged. This is a mathematical architectural property, not a hydraulic conservation constraint.

Ridge alpha=10; HistGB 120 iterations, learning rate 0.08, 31 leaves, L2=1. Neural ensemble: 32 and 16 hidden ReLU units, Adam, learning rate 0.002, L2=0.01, batch 256, max 140 epochs, seeds 42/43/44; predictions averaged. 14 of the 42 individual MLP fits reached the iteration cap, so convergence is not asserted. Scaling is fit inside the training pipeline. CPU only, no GPU.

| Task | Evaluation | Ref | Phase 2 family | Phase 3 | Ref gain |
| --- | --- | --- | --- | --- | --- |
| state | previous test | 1.203 | 0.543 | 0.445 | +63.0% |
| state | fresh reserve | 1.192 | 0.503 | 0.400 | +66.4% |
| forecast | previous test | 0.905 | 0.765 | 0.644 | +28.8% |
| forecast | fresh reserve | 1.057 | 0.883 | 0.768 | +27.4% |

![Known-network MAE](../results/phase3/known_confirmation.png)

Earlier test results are exploratory because Phase 2 informed the redesign. Reserve results are genuine first model evaluations of new scenarios in the original networks. MAE units are metres. Phase 2 family is a matched refit: direct HistGB for state and direct Ridge for forecasting. It is not an assertion that the full earlier model-selection protocol was repeated on fresh data.


## 3. Transfer to unseen networks
| Task | Held network | Frozen policy | Ref MAE | Phase 2 MAE | Phase 3 MAE |
| --- | --- | --- | --- | --- | --- |
| state | CTOWN | reference@0 | 2.278 | 3.480 | 2.278 |
| state | ky14 | reference@0 | 0.682 | 0.782 | 0.682 |
| state | ky5 | reference@0 | 0.648 | 2.059 | 0.648 |
| state | ky10 (fresh) | reference@0 | 6260.671 | 6209.626 | 6260.671 |
| forecast | CTOWN | residual_ridge@1 | 0.058 | 0.221 | 0.072 |
| forecast | ky14 | reference@0 | 0.750 | 0.605 | 0.750 |
| forecast | ky5 | reference@0 | 1.905 | 1.612 | 1.905 |
| forecast | ky10 (fresh) | reference@0 | 797.377 | 730.568 | 797.377 |

![Transfer MAE](../results/phase3/transfer_confirmation.png)

The conservative policy can legitimately equal the reference: this avoids deploying a learned correction whose transfer benefit is unsupported on source-domain validation. Equality is not a learned-model accuracy improvement. ky10 is a new network from the same public simulation collection, not an independently acquired field dataset or evidence of broad distributional validity.


## 4. External anomaly, follow-up and paired evidence
### Root-cause diagnostic (after frozen evaluation)
ky10 exhibits extreme finite simulated values: median hidden mean = -5,650.11 m, median sensor mean = -11,366.61 m, unlike the original networks whose aggregate minima/maxima are roughly 5–138 m. This cannot be treated as physically credible operating pressure without source investigation. The original external evaluation was retained with 0% all-times coverage, not silently filtered or corrected.

A follow-up protocol was frozen before retrieving D-town: same reference choice, source calibration, and training-only direct comparator. The source feature range guard uses original training minima/maxima padded by 10% of range and flags any scenario with an out-of-range row. It yielded the following diagnostics (not a production safety guarantee).

| Task | Network | Frozen MAE (m) | Scenario coverage | Scenario support |
| --- | --- | --- | --- | --- |
| state | ky10 | 6260.67 | 0.0% | 0.0% |
| forecast | ky10 | 797.38 | 0.0% | 0.0% |
| state | D-town | 2.733 | 2.2% | 100.0% |
| forecast | D-town | 0.117 | 100.0% | 100.0% |

D-town state coverage remains only 2.2% even though 100% of its scenarios are within the source envelope; forecast coverage is 100% with an overly broad 41.95 m interval. Therefore min/max guards can flag gross outliers but cannot certify calibration, and unknown-network predictions must retain explicit uncertainty warnings. The supplementary D-town pressure shard is pinned and independently hash-verified. No model or calibration retuning was performed.

### Paired confirmation comparisons
| Task | Fresh set | Control | Delta MAE | 95% cluster CI |
| --- | --- | --- | --- | --- |
| state | reserve | reference | -0.792 | [-0.828, -0.759] |
| state | reserve | phase 2 | -0.103 | [-0.131, -0.075] |
| state | external | reference | +0.000 | [+0.000, +0.000] |
| state | external | phase 2 | +51.046 | [+49.421, +52.493] |
| forecast | reserve | reference | -0.289 | [-0.332, -0.254] |
| forecast | reserve | phase 2 | -0.115 | [-0.136, -0.096] |
| forecast | external | reference | +0.000 | [+0.000, +0.000] |
| forecast | external | phase 2 | +66.809 | [+61.664, +71.644] |

Delta = selected MAE minus matched control MAE; lower is better. Scenario bootstrap, 1,000 draws stratified by network, is descriptive and conditional on these benchmark networks, not an independent estimate of variation across all water systems. A zero delta means identical predictions. No familywise significance or general superiority claim.


## 5. Uncertainty: scenario-level conformal calibration
For each calibration scenario g define S_g = max_t |y_gt - y_hat_gt|. With n calibration scenarios and alpha=0.10, choose the kth order statistic of these scores with k=ceil((n+1)(1-alpha)). Return the interval [y_hat-q, y_hat+q]. Known-network radii are computed separately from its own calibration scenarios (n=75 each). Transfer uses the maximum of the independent source-network radii; this precaution is not a theoretical coverage guarantee for a new network. For 75 calibration scenarios, k=69. Under scenario-level exchangeability, the corresponding finite-sample coverage pertains to the entire scenario trajectory, not independent hourly rows.

| Task | Fresh set | Model | Scenario cov. | Row cov. | Width (m) |
| --- | --- | --- | --- | --- | --- |
| state | reserve | selected | 93.3% | 98.3% | 2.79 |
| state | reserve | reference | 95.0% | 98.4% | 5.26 |
| state | reserve | phase 2 | 94.0% | 98.9% | 3.92 |
| state | external | selected | 0.0% | 0.0% | 5.95 |
| state | external | reference | 0.0% | 0.0% | 5.95 |
| state | external | phase 2 | 0.0% | 0.0% | 5.59 |
| forecast | reserve | selected | 88.7% | 97.9% | 15.09 |
| forecast | reserve | reference | 89.7% | 98.1% | 17.67 |
| forecast | reserve | phase 2 | 87.3% | 96.7% | 16.82 |
| forecast | external | selected | 0.0% | 2.3% | 41.95 |
| forecast | external | reference | 0.0% | 2.3% | 41.95 |
| forecast | external | phase 2 | 0.0% | 2.5% | 40.62 |

Scenario coverage requires *every* time point in that scenario to fall inside the interval. Row coverage is a separate diagnostic; width and interval score measure sharpness. Overly broad intervals can produce high coverage while being uninformative. Coverage under shift is a measured diagnostic only.

![Coverage under perturbation](../results/phase3/conformal_coverage.png)


## 6. Stress tests, reproducibility and next engineering gates
| Task | Fresh set | Perturbation | MAE (m) | Scenario cov. |
| --- | --- | --- | --- | --- |
| state | reserve | clean | 0.400 | 93.3% |
| state | reserve | noise 0.15 m | 0.423 | 83.3% |
| state | reserve | offset +0.5 m | 0.612 | 77.3% |
| state | external | clean | 6260.671 | 0.0% |
| state | external | noise 0.15 m | 6260.671 | 0.0% |
| state | external | offset +0.5 m | 6260.171 | 0.0% |
| forecast | reserve | clean | 0.768 | 88.7% |
| forecast | reserve | noise 0.15 m | 0.806 | 64.3% |
| forecast | reserve | offset +0.5 m | 1.021 | 60.3% |
| forecast | external | clean | 797.377 | 0.0% |
| forecast | external | noise 0.15 m | 797.375 | 0.0% |
| forecast | external | offset +0.5 m | 797.366 | 0.0% |

Stress tests coherently add a seeded Gaussian common offset (std 0.15 m) or fixed +0.50 m offset to level features within each row, leaving target and dispersion features unchanged. These are controlled synthetic aggregate-input perturbations, not a physical sensor-noise simulation. The clean calibration interval is not retuned for perturbations.

### Reproduction
Use Python 3.12 with the documented CPU lock, install the package and unpack Phase 2 benchmark data plus the Phase 3 confirmation data at the project root. Run:

```
python -m water_network_ai.benchmark.phase3 freeze
python -m water_network_ai.benchmark.phase3 evaluate
python scripts/summarize_phase3.py
python -m unittest discover -s tests -v
```

A frozen-selection manifest records the source partitions, chosen candidates and calibration radii; evaluating with a different freeze fails. Exact measured CSVs and source hashes accompany the code. Phase 2 and Phase 3 data retain DiTEC CC BY 4.0 attribution. No raw per-junction measurements, topology or operational data are packaged. Follow-up reproduction: fetch the pinned D-town shard from protocol/phase3_followup.json and run `python scripts/followup_phase3.py --raw <path>`. The measured support and follow-up CSVs are bundled. The benchmark archives were extracted together and all 70 tests passed again. The 300 reserve scenarios have now been used for confirmation and must not be presented as untouched in future work.


## 7. Engineering gates, limitations and monitoring
The following are acceptance gates, not completed capabilities. Cross-network calibration has failed: revisiting model design and investigating simulator validity will require new data and untouched test domains. Known-network performance is promising but limited to aggregate public simulation. The new support guard is a diagnostic flag, not permission to trust an unknown network.

Phase 4: independent numerical validation on controlled public simulations, reproducibility and explicit failure handling. Phase 5: build/validate offline analytical monitoring with simulated network overview, asset/time-series views, data provenance, scenario replay and uncertainty indicators. Preserve clear distinction between simulated and measured quantities. Graph-based or physics-informed modeling needs a new separately designed node-level benchmark and validation, not a retrofit of these aggregate metrics. New independent networks and field data would be required for stronger generalization claims. V2 remains a development checkpoint; public main unchanged.

### References (primary sources)
DiTEC-WDN: https://doi.org/10.1038/s41597-025-06026-0 and https://huggingface.co/datasets/rugds/ditec-wdn (revision 9a30ccd6309c03f524c0a4b5f5e6eb10b8b577c9).
Barber, Candès, Ramdas and Tibshirani, Conformal prediction beyond exchangeability: https://arxiv.org/abs/2202.13415.
Cini et al., Relational Conformal Prediction for Correlated Time Series, ICML 2025: https://proceedings.mlr.press/v267/cini25a.html (related work; this implementation uses simpler scenario-max split conformal, not their model).

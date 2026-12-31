# RC2 — independent scientific hardening

**Water Network AI Analyzer V2.0.0rc2** | Amir Mohammad Mahmoudian
**Scope:** research only, entirely artificial passive toy graphs. Not field
data, not infrastructure assessment, not operational control or certification.

## Motivation

RC1's strict review identified poor cross-topology transfer, weak uncertainty
under distribution shifts and limited numerical scaling tests. Rather than
tuning the old held-out topologies, RC2 uses three separate studies: a
spectral estimator screen, noise-aware inferred-spread study, and a
declared-noise confirmation. Each uses four train graphs, four selection
graphs, four calibration graphs, and six untouched blind graph instances.
Each graph has 30 synthetic scenarios of four snapshots, two observation
fractions (25%, 50%) and three measurement-noise stress levels (0, 0.25,
0.75 m). Sensor noise affects only observed values. Hidden truth is read only
for supervised fitting, selection, calibration and held-out scoring.

Across all three studies: 54 independent artificial graph instances, 1,620
scenarios, 6,480 snapshots. Blind subsets total 18 graph instances, 540
scenarios, 2,160 snapshots, and 3,240 paired scenario/fraction/noise evaluations.
Graph sizes range from 14 to 65 in hydraulic toy experiments. No actual
network topology appears. The separate sparse benchmark is mathematical only.

Each protocol was committed before generating its blind graphs. Development
data hashes, frozen choice, calibration values and results are bound by
SHA-256. Blind data is generated after freeze. Later experiments were
motivated by earlier negative results and use fresh graph instances;
this transparent sequence is not a single prespecified confirmatory trial.

## Estimators and selection

Harmonic interpolation is the Dirichlet graph baseline. The first study
compares normalized Laplacian precision Q=(L+τI)^k (k=1,2) and a ridge
residual with fixed shrinkage over observed-only graph features. Minimax
selection uses worst graph mean MAE ratio to harmonic, then macro regret.
The harmonic candidate is always eligible. The second study includes soft
observed anchors, robust centering and mean/median head. An observed-spread
class threshold comes only from training clean scenarios. All measurement
stress conditions participate in selection and calibration.

The third study replaces inferred spread class with explicitly **declared
synthetic injection sigma**. A separate estimator is frozen per declared
level. Harmonic is retained for σ=0; the head mean is selected for σ=0.25
and 0.75. These levels are test metadata, not an estimated real sensor error.
Unknown levels are withheld. There is no operational inference interface.

## Results

Table entries are equal-weight mean MAE across graph/fraction conditions;
coverage is scenario-max (all hidden nodes and all four times).

| Trial | σ | Harmonic MAE | Selected MAE | Fixed coverage | Adaptive coverage |
|---|---:|---:|---:|---:|---:|
| Spectral | 0 | .011753 | .013888 | 94.4% | 95.0% |
| Spectral | .25 | .141313 | .233437 | 0.8% | 30.6% |
| Spectral | .75 | .408571 | .684095 | 0.0% | 25.3% |
| Inferred spread | 0 | .012567 | .074067 | 63.1% | 58.1% |
| Inferred spread | .25 | .140282 | .124793 | 84.7% | 80.6% |
| Inferred spread | .75 | .410872 | .242991 | 83.3% | 91.1% |
| Declared noise | 0 | .004868 | .004868 | 86.7% | 94.2% |
| Declared noise | .25 | .124093 | .082590 | 76.1% | 80.0% |
| Declared noise | .75 | .367682 | .194881 | 91.4% | 88.9% |

Do not compare trials as matched experiments; distinct graphs and seeds were
used. The spectral trial lost under shift despite its frozen validation
selection. The inferred-spread policy improved noisy MAE but incorrectly
classified some clean unfamiliar graphs, leading to major clean degradation.
The declared-noise policy preserves clean harmonic performance by design
and improves noisy MAE by 33.44% and 47.00% on the six new graph instances.

### Statistical assessment and abstention

Descriptive graph-cluster bootstrap intervals and exact paired sign-flip
diagnostics use six graph groups for trial 3, not individual nodes as independent
observations. For the two noisy comparisons, Holm-adjusted p-values are
0.09375 and 0.0625; neither is below .05. The measured reductions are evidence
for this toy experiment, not proof of statistical superiority.

Scenario-max normalized split conformal uses worst calibration-graph quantiles
within declared noise and sensor-fraction strata. Under topology shift, the
target 90% coverage is not guaranteed:

| σ | Overall adaptive coverage | In-support fraction | In-support coverage | Adaptive width (overall, m) |
|---|---:|---:|---:|---:|
| 0 | 94.17% | 45.28% | 98.77% | .3051 |
| .25 | 80.00% | 58.89% | 93.40% | .7505 |
| .75 | 88.89% | 58.89% | 95.75% | 2.0521 |

In-support results summarize a subset selected by an empirical calibration
descriptor envelope; high conditional coverage is purchased by abstention
on 41–55% of cases and cannot establish reliable field performance. The
research policy withholds numeric output for unknown declared noise, missing
calibration or out-of-support descriptors. Even accepted estimates are
labeled ESTIMATE_UNVERIFIED. Overall unfiltered failure rates remain visible.

## CPU scaling

Dense numerical kernels were measured on independent abstract graphs up to
512 nodes. A SciPy CSR/LU implementation of the soft spectral estimator
matches the dense algorithm to less than 4.1e-14 on the measured parity
problems, preserving observed entries. For 4,096 abstract nodes (5,460 edges),
the sparse adjacency used 147,428 bytes versus 134,217,728 dense bytes
(adjacency storage only, not full process memory). Median 4.24 ms and p95
4.45 ms for four synthetic signal vectors over seven repetitions in the
CPU workspace. These numbers measure a sparse algebra kernel, not end-to-end
EPANET, real network analytics or browser throughput. Exact timing varies.

## Dashboard and reproducibility

Evidence & QA now displays nine additional measured hardening summary rows
from the three trials, with overall and in-support metrics. No previous
synthetic replay or frozen evidence was changed. New measured data is stored
as checksum-bound artificial NPZ/CSV artifacts. The local read-only app and
standalone HTML include the results. Reproduction commands:

    python -m water_network_ai.benchmark.hardening generate-development --base <new-path> --out <new-output>
    python -m water_network_ai.benchmark.hardening freeze --base <new-path> --out <new-output>
    python -m water_network_ai.benchmark.hardening generate-blind --base <new-path> --out <new-output>
    python -m water_network_ai.benchmark.hardening evaluate --base <new-path> --out <new-output>

For the second/third protocols, use the robust module and develop/freeze/blind/evaluate
in a new directory. For trial 3 pass --protocol protocol/hardening_declared.json.
Do not overwrite frozen output or generate blind data before freezing. Reproduce
descriptive analysis with hardening_evidence.py and benchmark_sparse_graph.py.
The audit verifies all frozen data and 9 UI records; run full release tests and
evidence audit as described in Phase 6.

## Remaining gates

Native Windows, real-world external field data, actual large-network UI and
independent peer review remain unverified. The old public main is unchanged.
Remote CI remains an explicit publication gate. No universal ML superiority
or operational deployment is claimed. No attempt was made to make any
control system or provide real infrastructure advice.

## RC2 release acceptance

Fresh isolated Linux CPU install of the pinned dependency set succeeded;
the installed wheel/CLI smoke test passed. The complete suite passed 129/129
tests with no skips, including 12 additional hardening tests. Evidence audit:
159 hashes checked and 49 dashboard records reconciled, including 9 new rows.
Browser interaction and theme suites passed with zero page errors and offline
HTML made zero HTTP(S) requests. The GitHub Windows/CI matrix is still pending.

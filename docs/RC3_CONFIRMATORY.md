# RC3 — fixed-policy confirmation and UI scalability

**Water Network AI Analyzer V2.0.0rc3** | Amir Mohammad Mahmoudian
**Research scope only.** This study uses simulated artificial graphs and a
fabricated browser workload; no actual topology, field measurements or
actuator interface is used.

## Prespecified confirmation

RC2 had only six blind graph instances in its final trial: the two Holm-adjusted
sign-flip results were not significant. RC3 freezes the RC2 declared-noise
policy unmodified: harmonic at sigma zero and mean-head at declared sigma
0.25 and 0.75 m. The protocol and code were committed before calibration or
blind data generation. No model selection or tuning occurs in this trial.

60 newly generated graph instances: 24 calibration and 36 blind. Each is one
independent graph draw from the same declared synthetic mixture of six
abstract families and 16–65 junctions, with separate seeds, geometry and
12 artificial EPANET scenarios of four snapshots. Totals: 720 scenarios,
2,880 snapshots; 432 blind scenarios, 1,728 blind snapshots; 2,592 paired
blind scenario/fraction/noise cells. Both observation fractions (25%, 50%)
and all three prespecified noise conditions are repeated within each graph,
not counted as independent graph samples. The full calibration and frozen
quantile manifest was saved before the blind graphs were generated.

## Directional statistical evidence

Primary endpoint: two-sided exact sign test of paired graph-macro MAE
differences for each prespecified noisy level, Holm adjustment over two tests.
A directional win is not the same as a significant mean difference.
The 20,000-replicate graph-cluster bootstrap interval is descriptive.

| Declared synthetic noise | Harmonic MAE (m) | Fixed policy MAE (m) | Relative reduction | Graph wins / losses / ties | Holm p | Descriptive mean delta 95% interval (m) |
|---|---:|---:|---:|---|---:|---|
| 0 | .010285 | .010285 | 0% | 0 / 0 / 36 | 1 | [0,0] |
| .25 | .125904 | .104346 | 17.12% | 32 / 4 / 0 | 1.94e-6 | [-.04936,.01787] |
| .75 | .373758 | .208478 | 44.22% | 35 / 1 / 0 | 2.15e-9 | [-.19078,-.13204] |

The prespecified directional hypotheses are supported in both noisy conditions
within the generator distribution. The moderate-noise mean difference is
not established by its descriptive confidence interval (four graphs
underperform, including larger absolute errors); retain this distinction.
There is no claim of universal GNN superiority; the retained policy is a
simple noise-conditional estimator.

## Graph-level simultaneous uncertainty

Within each known injected-noise stratum, the calibration score is the
maximum across all hidden nodes, times, scenarios and both observation
fractions for a single graph. 24 independent calibration graphs give the
23rd-ranked split-conformal score for the nominal 90% graph-coverage target.
The fixed and observed-only normalized scores are kept separately. The
exchangeability condition is restricted to the documented artificial mixture;
arbitrary real network shift, unknown noise or dependence invalidates it.

| σ (m) | Adaptive whole-graph coverage | Exact 95% binomial CI | Adaptive scenario coverage | Mean adaptive width (m) |
|---|---:|---|---:|---:|
| 0 | 31/36 = 86.11% | [70.5%,95.3%] | 92.25% | .953 |
| .25 | 35/36 = 97.22% | [85.5%,99.9%] | 99.19% | 3.549 |
| .75 | 36/36 = 100% | [90.3%,100%] | 100% | 7.403 |

The observed clean whole-graph coverage falls below 90% and is explicitly
retained. High coverage in noisy cases comes at the cost of wider intervals;
7.403 m average width in the high-noise stress condition is not necessarily
useful for an operational tolerance. The empirical confidence bounds also
matter: moderate-noise graph coverage cannot be claimed as proven >=90%
from just this trial. Unknown declared noise is outside scope. Prior RC2
unsupported-input withholding and adverse results remain unchanged.

## Actual browser renderer stress test

The actual native HTML/CSS/JS monitoring workspace was exercised with three
generated **display-only** data fixtures (not hydraulic simulations). It
renders all graph elements, navigates the inspector, paginates a 100-row
asset register, changes theme, steps through 25 snapshots and downloads a
complete CSV. Counters are dynamic; summary statistics use immutable
scenario caching, and flow maximum avoids flattened argument expansion.
All three fixtures passed. No external requests or page errors.

| Fixture junctions | Links | Assets | Complete CSV rows |
|---:|---:|---:|---:|
| 100 | 143 | 243 | 6,075 |
| 500 | 735 | 1,235 | 30,875 |
| 1,000 | 1,479 | 2,479 | 61,975 |

Timings from the actual Chromium run are retained in the RC3 UI scale JSON.
This is an offline Workbench rendering/interaction load test with fabricated
values; not network-solver scalability, live telemetry throughput, or visual
readability of every label in a real city-scale map. It does not validate
hydraulics of the workload. RC2 separate sparse math benchmark remains intact.

## Field-validation and deployment gates

A review of public literature did not establish an authorized, matching
independent field reconstruction dataset. DiTEC-WDN itself is simulated;
a field-pressure study's measurements are available by request rather than
a ready public matching dataset. See [FIELD_VALIDATION_PROTOCOL.md](FIELD_VALIDATION_PROTOCOL.md).
No external request was made. An anonymized aggregate validation schema and
private evaluator were implemented and tested on invented values only.
No field performance is claimed. The GitHub Actions matrix now includes
the browser stress test in addition to earlier regression and compatibility
checks. Remote CI requires an approved branch publication.

## Reproduction

For a fresh independent trial use a new protocol/output path; never overwrite
the frozen evidence. Existing artifacts can be reconciled using
`python scripts/verify_release_evidence.py --profile full`. Full release tests
include added graph-grouping, freeze/data hash, schema and anonymous aggregate
fixtures. The public profile permits only the three earlier aggregate-data
skips. Reproduce the browser load check with
`python scripts/monitor_scale_test.py --out /tmp/ui-scale` (Chromium required).

Recorded CSV, freeze manifest, checksum audit and test/browser output accompany
this report. None of these checks establishes field validity or production
certification.

## RC3 release qualification

135/135 full tests passed in the isolated Linux reference environment, including
six new test methods covering graph grouping, fixed policy, checksum boundaries,
coverage and anonymous aggregate fixtures. 227 artifact hashes checked and 52
displayed benchmark records reconciled. The installed RC3 wheel has consistent
version metadata, passes CLI smoke and dependency checks, and contains the
three new confirmatory records. Preview generation is byte reproducible. The
regular browser/appearance regressions pass in addition to all three UI stress
fixtures. Windows and remote GitHub CI remain pending publication.

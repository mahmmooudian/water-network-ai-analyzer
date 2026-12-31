# Water Network AI Analyzer V2
## Phase 1 — Engineering foundation and validation report

**Prepared for:** Amir Mohammad Mahmoudian
**Date:** 31 December 2026
**Release checkpoint:** 2.0.0a1, development branch
**Baseline source:** 8dab7d7e61344fde53101f5a8055da11b15b3741

### Executive verdict

Phase 1 establishes the canonical application package, preserves the previous working entry point, fixes specific numerical evidence failures discovered in the audit, and adds regression and integration tests. This is a bounded engineering milestone. The scientific performance of real networks and the feasibility of any optimized settings have not been established. The public V1 branch has not been modified; this checkpoint is prepared for review before Phase 2.

## 1. Delivered architecture

The former runtime placed approximately 1,925 lines in `main.py`, while a second set of domain-specific modules existed but was not integrated. V2 assigns one active implementation to each module. The historical standalone modules and original README are retained for traceability under `legacy/v1_modular/` and `docs/V1_README.md`. The original Git commit also remains intact.

```
main.py / python -m water_network_ai
              |
             CLI
              |
  Desktop adapter (legacy presentation only)
    |             |               |
 Data / Schema   Models        Offline analysis
    |             |               |
 Contracts + strict numerical evidence validation
    |                             |
 Training-local preprocessing   Independent solver adapter
    |                             |
  Model / plot / export artifacts, labeled by evidence scope
```

| Module | Responsibility |
|---|---|
| contracts.py | Configuration validation, schema, model results and export contracts |
| validation.py | Finite scalar/vector/matrix evidence and typed errors |
| data.py | CSV loading and header/schema validation |
| preprocessing.py | Fold-local IQR semantics and feature-count checks |
| models.py | Training, prediction, metrics and explicitly trusted local persistence |
| optimization.py | Preserved legacy surrogate experiment with fail-closed result handling |
| hydraulics.py | Independent WNTR/EPANET adapter with isolated working files |
| plots.py | Numerical analysis visualizations |
| desktop.py | Compatibility GUI adapter, no independent model implementation |
| cli.py | CLI and deterministic synthetic smoke-test entry point |

The installable package uses `pyproject.toml`, provides a console script and `python -m water_network_ai`, and does not import the desktop toolkit on core-model import. GUI and WNTR are optional extras. Legacy `python main.py --smoke-test` remains supported.

## 2. Critical fixes

| Finding | Before | Phase 1 correction | Verification |
|---|---|---|---|
| Duplicate runtime | Standalone modules and monolithic entry point coexisted | Canonical installable package; legacy source explicitly archived | Canonical import tests and package installation |
| Critical prediction NaN | Invalid critical output was omitted; optimizer still returned finite apparent success | Required prediction evidence must have correct dimensions and be finite; invalid evidence raises a typed error | Multiple rejected NaN, infinity, empty, and malformed test cases |
| Invalid downstream result | A non-finite matrix could lead to an invalid returned objective | Reject invalid surrogate output and non-finite objective values | Negative-input tests |
| Export misalignment | Zipping names and values could silently omit data | Explicit names, shapes, finite values and required critical columns validated before export | Regression tests for missing, non-finite and misaligned columns |
| Ambiguous claim | Surrogate output could be interpreted as a verified hydraulic result | Exported results labeled SURROGATE_ONLY_UNVERIFIED | Export contract test |
| CSV and ML inputs | Duplicate headers or overlapping target/feature names could propagate | Reject ambiguous headers, feature and target identity overlap, empty prediction rows | Data and training contract tests |
| Fold-local feature identity | Missing-all feature in a training fold could shrink transformed arrays | Preserve transformed feature count; verify input dimensions and numerical clipping | Missing-in-fold regression test |
| Unsafe deserialization | Untrusted joblib load could be invoked without explicit trust | Default-deny model load unless trusted=True; GUI displays a trust warning | Mocked load is never reached for untrusted artifact |
| Solver evidence | Temporary files were shared; partial requested series accepted | Isolated temporary workspace, convergence-error propagation, required series and finite-output checks | Integration test on a tiny entirely synthetic network |

The legacy surrogate algorithm and training protocol were preserved intentionally during this milestone. Replacing them now would confound the refactor with a scientific methodology change.

## 3. Independent measured verification

### 3.1 Test suite

All tests ran against the actual V2 source checkout in a Linux CPython 3.12.16 CPU environment.

| Test group | Passed | Interpretation |
|---|---:|---|
| Original V1 unit tests | 12 / 12 | Existing tested behavior preserved |
| New foundation tests | 23 / 23 | Validation, data/schema, model persistence, regression, package, plotting and offline simulation |
| Total | **35 / 35** | No failures or skips in the measured run |

The measured suite took approximately 2.24 seconds. Time is environment-specific; it is not claimed as deployment latency.

### 3.2 Entry-point parity

| Smoke run | Critical RMSE | Critical R² | PSO toy score | Status |
|---|---:|---:|---:|---|
| V1 independent audit baseline | 0.6917 | 0.9753 | 0.6290 | PASS |
| V2 compatibility main.py | 0.6917 | 0.9753 | 0.6290 | PASS |
| V2 python -m package | 0.6917 | 0.9753 | 0.6290 | PASS |
| V2 installed wheel outside source checkout | 0.6917 | 0.9753 | 0.6290 | PASS |

This consistency supports numerical parity after modularization. The test uses the existing deterministic 120-row synthetic dataset. It is not evidence of improved real-network modeling, and the objective value is not a percentage savings or hydraulic verification result.

### 3.3 Independent solver adapter test

A tiny network was constructed entirely in software for the test, with no operating-site data. WNTR 1.5.0 imported successfully; the adapter returned finite pressure values for the requested demonstration series. It rejected a missing requested series, and temporary solver outputs did not remain in the input directory. This proves the adapter's basic execution and error boundary on the synthetic test, not any field-network feasibility.

### 3.4 Package and source quality

A universal Python source wheel was built, installed outside the source directory, imported successfully, and used to execute the smoke test. Pyflakes reported no findings in the active runtime, compatibility entry point and new test file. The source compiler also passes. A new GitHub Actions CPU foundation workflow is prepared; remote CI is **not yet triggered** because the checkpoint has not been pushed during review.

## 4. Reproducibility

The measured Linux CPU dataset and outputs are reproducible without confidential data. The resolved reference environment includes 21 pinned packages in `requirements-cpu-tested.txt`. Core versions:

| Dependency | Measured version |
|---|---|
| CPython | 3.12.16 |
| NumPy | 2.3.5 |
| pandas | 2.2.3 |
| scikit-learn | 1.8.0 |
| XGBoost CPU | 3.5.0 |
| WNTR | 1.5.0 |
| SciPy | 1.17.0 |
| NetworkX | 3.7 |
| matplotlib | 3.10.8 |

Reproduction commands:

```bash
python -m pip install -r requirements-cpu-tested.txt
python -m pip install --no-deps .
python -m unittest discover -s tests -v
python -m water_network_ai --smoke-test
```

The CPU lock is specific to the tested Linux Python environment. Windows dependency resolution, GUI rendering and remote CI require independent validation. The original Tkinter desktop adapter remains importable but was not visually smoke-tested; no display server was available. GUI migration to the new web interface is deferred to the product phase.

## 5. Acceptance gate status

| Gate | Current status | Evidence |
|---|---|---|
| G0 — Preserve baseline | PASS | 12 original tests and matching baseline smoke outputs |
| G1 — Canonical package and strict evidence | PASS for measured Phase 1 scope | 35 passing tests; package wheel and adapter integration |
| G2 — Independent data splits | PENDING Phase 2 | Current legacy model still uses random holdout and shuffled cross-validation |
| G3 — Matched scientific benchmarks | PENDING Phase 2–3 | No new generalization claim in Phase 1 |
| G4 — Independent simulated verification of proposed states | PARTIAL FOUNDATION | Simulator adapter tested, not integrated as a proposal acceptance gate |
| G5 — Uncertainty calibration | PENDING Phase 3 | Not implemented or claimed |
| G6 — Product/API/UI | PENDING Phase 5 | Existing desktop import tested; no new UI |
| G7 — Public release | PENDING FINAL REVIEW | Local source and reports prepared; V1 remains public and unchanged |

## 6. Next phase

Phase 2 should establish data provenance, versioned benchmark manifests, quality checks, independent scenario/network grouping and actual chronological split protocols where valid. Use a bounded public benchmark subset. Predefine model comparisons and never evaluate a temporal model on arbitrary static snapshots. Only after those guarantees are verified should advanced graph and uncertainty-aware methods be added.

**Review decision:** Phase 1 is ready for owner review as a local engineering checkpoint. It does not claim a final product quality score. Do not progress to the next stage until this checkpoint has been reviewed.

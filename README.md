# Water Network AI Analyzer V2

### Hydraulic Intelligence Research Workbench · Phase 1 Foundation

> **Status: development checkpoint (2.0.0a1).** The canonical runtime has been modularized and fail-closed numerical validation added. This is an offline research application, not a controller, verified hydraulic optimization system, or field-certified decision aid.

**Author:** Amir Mohammad Mahmoudian
**Baseline:** v1 repository commit `8dab7d7e61344fde53101f5a8055da11b15b3741`

## Motivation

The first version integrates multioutput XGBoost pressure surrogates, training-local preprocessing, a reproducible synthetic smoke test, a legacy surrogate search experiment, and independent WNTR/EPANET simulation. V2 improves the reliability and scientific evidence of the system incrementally rather than asserting unverified model superiority.

The [Phase 0 review](docs/V2_ARCHITECTURE_REVIEW.md) compares established hydraulic platforms and recent scientific work and establishes acceptance gates. The original documentation is preserved as a [V1 baseline reference](docs/V1_README.md).

## Canonical architecture

```text
water_network_ai/
  contracts.py       Explicit configuration, data and result contracts
  validation.py      Strict shape, finite-value and missing-evidence validation
  data.py            CSV ingestion and schema inference
  preprocessing.py   Training-local IQR clipping
  models.py          Canonical regression service, trusted artifact persistence
  optimization.py    Legacy surrogate experiment (unverified)
  hydraulics.py      Independent offline WNTR/EPANET adapter
  plots.py           Analysis plots
  desktop.py         Existing Tkinter adapter
  cli.py             Application entry point and reproducible synthetic smoke test
```

The old duplicate modular source is preserved in `legacy/v1_modular/` for reference only. The original V1 commit and main branch are untouched during the Phase 1 checkpoint. `main.py` is a thin compatibility entry point.

## Install and run

Create an isolated virtual environment with Python 3.11–3.13.

```bash
python -m pip install ".[desktop,hydraulics]"
python main.py --smoke-test
python -m water_network_ai --smoke-test
python -m unittest discover -s tests -v
```

Tk support is an OS-level optional prerequisite for the legacy desktop interface. To run that interface:

```bash
python -m water_network_ai --log-file water_network_analyzer.log
```

For exact replication of the **measured Linux CPython 3.12 CPU environment** (including the CPU-specific XGBoost wheel):

```bash
python -m pip install -r requirements-cpu-tested.txt
python -m pip install --no-deps .
```

The wheel package was built and tested locally; platform-specific Windows validation remains future work. The tested lock is platform-specific and not asserted as a verified Windows install.

## Numerical evidence contracts

- Duplicate and empty input headers, overlapping feature/target names, missing labels and malformed matrices are checked explicitly.
- A non-finite or incorrectly shaped required predictor result raises an exception: it cannot silently switch off critical-pressure evidence.
- Exports validate names and dimensions and carry `SURROGATE_ONLY_UNVERIFIED`. A finite surrogate score is not a hydraulic feasibility certificate.
- Model deserialization is restricted to explicitly trusted local joblib artifacts.
- Independent simulator work files are isolated; empty or non-finite results and unresolved requested series are rejected. The small simulated network used in tests is entirely synthetic.

## Validation

`tests/test_core.py` preserves the original tests. `tests/test_foundation.py` adds regression tests for observed V1 failures, model persistence, package imports, shape and finite validation, and an isolated synthetic network simulator exercise. See [Phase 1 validation](docs/PHASE1_VALIDATION.md) for measured results and limitations.

## Scientific boundaries

- The existing baseline still uses randomized holdout and shuffled cross-validation. A frozen temporal/network-group benchmark protocol is planned for Phase 2.
- No operational network performance, physical feasibility of proposed settings, external generalization, or autonomous control is established.
- Public examples use synthetic or licensed public data only. Keep authorized private network inputs and run outputs local. No SCADA or device write integration is included.
- The next phase focuses on scientific dataset manifests and leakage-aware grouped/time-aware evaluation, after review of this checkpoint.

## License

See `LICENSE`. Historic source and documentation are retained for attribution. No field datasets or network operational details are published.

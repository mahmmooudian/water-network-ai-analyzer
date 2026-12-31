# Phase 6 — release qualification | 2.0.0rc1

**Prepared for Amir Mohammad Mahmoudian** · 31 December 2026

## Decision and release boundary

This is a locally qualified **research release candidate**. All scientific
evidence retains its original synthetic scope; no new field validation,
cross-network superiority or operating-system compatibility is asserted.
Publication and actual GitHub Actions execution are separate gates. The
existing public main branch and V1 history have not been changed.

## Findings fixed in this phase

| Finding observed | Remediation |
|---|---|
| Module version a2 / package a9 / API a8 disagreed | Single package version source, imported by API/catalog and wheel metadata; regression test |
| CPU XGBoost distribution did not satisfy generic package requirement | Platform-marked Linux x86_64 CPU distribution, portable fallback elsewhere |
| Clean WNTR 1.5.0 install imported undeclared six | Explicit hydraulics extra dependency; pinned six 1.17.0 |
| Standalone test script could not import the legacy main wrapper | Resolve source root intentionally; full and public profiles gate skips |
| Overlapping CI files and incomplete reference dependency set | One workflow, reference wheel, compatibility matrix, browser tests and evidence verification |
| Read-only server trusted arbitrary Host headers | Allow localhost and 127.0.0.1; unit check rejects an external Host header |
| Standalone preview generated into a fixed sibling folder | Explicit output option, deterministic byte comparison |
| Earlier README emphasized incremental checkpoint | Professional English project overview, measured evidence, links, install and scope |
| Missing release-level attribution/security/citation | Dedicated data license, security statement and citation metadata |

## Observed independent execution

Fresh Linux x86_64 CPython 3.12.16 virtual environment with **41 pinned
runtime/test dependencies** (including WNTR, CPU XGBoost, web and browser
dependencies). Installed the built wheel separately. Dependency resolver
reported no broken requirements. Invoked the installed CLI from outside
the checkout: smoke-test passed, synthetic critical model RMSE 0.6917 m,
R² 0.9753 (not field performance and not an operating recommendation).

| Check | Result |
|---|---|
| Full source with Phase 2/3 separate aggregates | 117/117 tests passed, no skips |
| Public-source snapshot without aggregate parquet | 114 passed, 3 expected skips, no failures |
| Full integrity audit | 73 SHA-256 checks; 12 aggregate and 28 graph records reconciled |
| Public-source integrity audit | 65 SHA-256 checks; 8 expected absent parquet files |
| Browser regression | 19 interaction groups; 1440×1000 desktop and 390×844 mobile |
| Theme validation | 9 groups, 20 sampled contrasts, minimum 4.74:1 |
| Offline HTML | 0 HTTP(S) requests in theme test; zero page errors |
| Wheel | Version, installed package assets, read-only typed API and CLI smoke checked |
| Source scan | No high-confidence secret-pattern matches in scoped text scan; no tracked raw INP, parquet or key files |

The clean-install failure was diagnosed and fixed, not suppressed. Public
profile skips **only** three specific tests for separately delivered aggregate
data: Phase 2 prepared benchmark, Phase 3 reserve and Phase 3 external data.
The full profile rejects all skips. The eight parquet files are aggregate
features/targets, not raw node matrices. This check reconciles stored evidence,
not a newly repeated model training experiment.

## Reproducibility walkthrough

1. Extract the release source archive. For no-install review, open
   `preview/Water_Network_AI_Monitoring_Preview.html` directly.
2. Create a Python 3.12 virtual environment. Linux x86_64 reference:
   `python -m pip install -r requirements-cpu-tested.txt`, then
   `python -m pip install --no-deps .` and `python -m pip check`.
3. Run `python scripts/run_release_tests.py --profile public` and
   `python scripts/verify_release_evidence.py --profile public`.
4. For the full test profile, extract the separately delivered Phase 2 benchmark
   and Phase 3 confirmation data archives into the repository root. Their
   expected paths and hashes are already committed. Run both scripts with
   `--profile full`. No hidden operational dataset is required.
5. Launch `python -m water_network_ai.webapp --open`. To check browser UI,
   install Playwright Chromium, run the local app on port 8767 and execute
   `scripts/monitor_browser_test.py` and `scripts/monitor_theme_test.py` with
   `--url http://127.0.0.1:8767`, output directories, and the latter's
   `--preview preview/Water_Network_AI_Monitoring_Preview.html` option.
6. Rebuild via `python -m pip wheel --no-deps --wheel-dir dist .`.

See adjacent text/JSON logs and the original Phase 2–5 research reports.
The CI workflow is configured for the pinned Linux reference, Ubuntu
3.11/3.13 and Windows 3.12 compatibility, plus browser and wheel artifacts.
It has **not yet run remotely on this release candidate**. Local Linux
checks do not substitute for Windows execution or GitHub Actions results.

## Publication gate

Preserve V1 main and history. After owner approval, upload the release
candidate to a non-main enhancement branch, validate the GitHub Actions
matrix, fix any observed errors, and review the diff before merging/tagging.
Do not present the matrix as passing until runs complete. A source and
wheel can be distributed as a local candidate while that gate is pending.

## Scientific and operational limitations

- Aggregate studies are 5,000 public simulated scenarios, not field samples.
  Held-domain calibration failed; unknown-domain uncertainty is not reliable.
- Weighted GraphSAGE-harmonic outperformed harmonic only in the examined
  known-network domain and underperformed it on unseen graph topologies.
- Numerical checks apply to 96 passive artificial cases, not arbitrary
  active equipment configurations. The 51-asset monitoring network is a
  separate unverified simulation.
- No SCADA, telemetry service, actuators, autonomous control, operational
  safety certification or field validation. Do not use for real decisions.
- Browser contrast checks sample 20 combinations and are not comprehensive
  accessibility certification. Larger-scale UI performance and actual native
  Windows installation remain unverified.

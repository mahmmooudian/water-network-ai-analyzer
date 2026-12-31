# Water Network AI Analyzer V2
## Phase 4 — Numerical verification and fail-closed evidence
**Engineering acceptance checkpoint | Amir Mohammad Mahmoudian | 31 December 2026**

### Executive verdict
The controlled passive-simulation acceptance suite passes **192/192** solver evaluations across 96 distinct synthetic scenarios and six analytical topology families, after explicit remediation of a detected convergence discrepancy. Each solver is compared to an independently calculated closed-form reference, and the solver pair is also compared directly.

| Acceptance gate | Result |
| --- | --- |
| Remediated original suite | 96/96 engine evaluations passed |
| Corrected independent confirmation | 96/96 engine evaluations passed |
| Cross-solver agreement | 96/96 case comparisons passed |
| Failure injection | 552/552 malformed/unverified/stale inputs withheld |
| Integrated tests | 102/102 passed |
| Reproducibility | Identical decisions; numerical replay within 1.5e-14 |

Across the two final suites, maximum pressure error against the independent analytical reference was 5.208 mm (limit 25 mm). Maximum cross-solver pressure discrepancy was 0.01166 mm; mass-balance residuals were assessed separately from agreement. These numbers belong only to the defined artificial passive-network cases.

The Phase 4 acceptance module now verifies content-bound evidence and prevents missing, malformed or stale numerical results from being displayed as verified. It deliberately keeps model estimates distinct from simulation and numerical assurance.

**Limitations:** no field validation, no actual network topology, no actuation or equipment control, no certification for pumps, tanks, valve behavior, pressure-dependent demand, water quality, transient hydraulics or arbitrary networks. Phase 3/3B findings on unseen-domain ML accuracy remain unresolved. Numerical agreement does not establish machine-learning model generalization or operational safety.


## 1. Independent verification design
The six case families are elementary passive synthetic systems (single link, series, fork, parallel, diamond and reversed edge orientation). Eight randomized configurations per family, six hourly snapshots each. The remediated suite and newly generated confirmation suite have 48 configurations each. A zero-demand time point in the single-link case and reversed link conventions test boundary behavior; the topology is intentionally small and abstract.

### Three independently evaluated paths
1. EPANET 2.2 through WNTR uses the compiled toolkit, with convergence errors raised explicitly.
2. WNTRSimulator uses the WNTR Newton implementation, a different numerical engine employing the same physical equations.
3. Closed-form reference uses topology-specific conservation and passive resistance equations evaluated independently in NumPy. For each case the solution is proven internally consistent by incidence-matrix mass balance and signed energy differences.

The analytic reference is a check on implementation rather than a field ground truth. The Hazen-Williams textbook coefficient is rounded independently; small differences from library constants are expected. Both simulators share physical assumptions, so agreement is numerical evidence, not independent physical calibration.

### Acceptance protocol (fixed before first run)
| Metric | Limit | EPANET max | WNTR max |
| --- | --- | --- | --- |
| head_m | 2.500e-02 | 5.201e-03 | 5.208e-03 |
| pressure_m | 2.500e-02 | 5.200e-03 | 5.208e-03 |
| flow_m3s | 2.000e-06 | 9.025e-08 | 8.942e-08 |
| demand_m3s | 2.000e-07 | 8.048e-09 | 8.674e-19 |
| mass_m3s | 2.000e-06 | 8.048e-09 | 9.758e-19 |
| energy_m | 2.500e-02 | 4.748e-03 | 4.756e-03 |
| head_pressure_m | 5.000e-05 | 8.014e-06 | 3.553e-15 |

All units are explicit SI (metres of head, cubic metres per second, seconds). Pass requires every criterion to hold simultaneously and the supplied time grid/identifiers to match exactly. Flow balance, head/pressure/elevation consistency, boundary head and prescribed demand are checked, not merely pressure agreement. No thresholds were relaxed after the initial failed evaluation.


## 2. Measured numerical results
![Error normalized to the predeclared tolerance](../results/phase4_figures/tolerance_margin.png)

![Maximum error by abstract topology family](../results/phase4_figures/family_pressure.png)

Every remediated and corrected independent case passes both numerical engines and their pairwise comparison. A lower normalized error is better; a value of 1 is the fixed acceptance limit. In the first plot tiny nonzero values reflect numerical precision. Numerical agreement is conditional on the narrowly defined artificial passive, demand-driven simulations.

### Cross-solver maxima
| Quantity | Maximum absolute discrepancy |
| --- | --- |
| head_m | 1.436e-05 |
| pressure_m | 1.166e-05 |
| flow_m3s | 8.048e-09 |
| demand_m3s | 8.048e-09 |

Solver execution times are recorded per case in the CSV. Timings are local toy-simulation measurements, not a latency benchmark for arbitrary graph sizes or the future UI.


## 3. Defect discovery, remediation and independence audit
The initial default-Newton run was rejected in one case (fork-04) despite a returned converged status. Flow and demand discrepancies exceeded their fixed absolute tolerances. The original 95/96 pass result and rejection reasons are retained. No results were silently filtered.

| Metric | Initial failed case | After remediation | Fixed limit |
| --- | --- | --- | --- |
| flow_m3s | 2.512e-06 | 8.674e-19 | 2.000e-06 |
| demand_m3s | 2.512e-06 | 8.674e-19 | 2.000e-07 |
| mass_m3s | 8.467e-07 | 2.168e-19 | 2.000e-06 |
| pressure_m | 3.230e-03 | 3.230e-03 | 2.500e-02 |

![Detected defect and numerical remediation](../results/phase4_figures/fork_remediation.png)

For the controlled Newton verification path, its convergence tolerance was tightened from 1e-6 to 1e-9. The acceptance tolerances remained identical, and both engines were rerun on every original case. All 96/96 evaluations then passed.

### Corrected independent confirmation
During the independence audit, an adjacent-seed preliminary run was found to share 41 exact synthetic configurations with the original suite (42 seed positions overlapped). That trial is retained in the evidence directory but **excluded** from any independent-validation claim. A disjoint seed range and parameter fingerprint audit were established before running the corrected confirmation.

| Novelty check | Result |
| --- | --- |
| Original distinct fingerprints | 48 |
| Corrected fresh distinct fingerprints | 48 |
| Seed intersection | 0 |
| Exact configuration intersection | 0 |
| Corrected independent solver acceptance | 96/96 |

This corrects the preliminary progress interpretation: the final fresh suite, not the earlier adjacent-seed run, provides the independent test. The audit proves exact configuration disjointness, not broad representativeness of other physical systems.


## 4. Strict rejection and failure handling
The new numerical evidence contract checks structure before computing discrepancies. It requires exact expected time grid and unique asset labels, finite numeric arrays and explicit units. The independently calculated reference is checked for internal consistency as well as provenance. The solver's convergence status alone cannot qualify evidence. An accepted audit is bound to SHA-256 hashes of the candidate, reference, engine and synthetic case parameters. Changed data invalidate the display payload; this is content-integrity binding, not cryptographic authentication of an external party.

| Fault class | Injections | Blocked |
| --- | --- | --- |
| case_provenance | 24 | 24 |
| convergence_failure | 24 | 24 |
| demand_bias | 24 | 24 |
| duplicate_column | 24 | 24 |
| duplicate_time | 24 | 24 |
| empty_pressure | 24 | 24 |
| finite_reference_inconsistent | 24 | 24 |
| flow_bias | 24 | 24 |
| head_bias | 24 | 24 |
| incomplete_time | 24 | 24 |
| inf_flow | 24 | 24 |
| missing_candidate | 24 | 24 |
| missing_node | 24 | 24 |
| missing_reference | 24 | 24 |
| nan_pressure | 24 | 24 |
| nonnumeric_head | 24 | 24 |
| pressure_bias | 24 | 24 |
| reference_corrupted | 24 | 24 |
| reference_same_engine | 24 | 24 |
| shifted_time | 24 | 24 |
| stale_audit_payload | 24 | 24 |
| unsupported_engine | 24 | 24 |
| wrong_units | 24 | 24 |

Each fault is exercised on one representative per family for both solvers and both qualifying suites: 23 categories x 6 families x 2 engines x 2 suites = 552 injections. Every one was rejected or explicitly unverified, and all were withheld from the verified-data display path. Missing reference and unsupported domains are unverified, not numerical failure.


## 5. Model evidence separation and reproduction
| Status | Meaning | Display contract |
| --- | --- | --- |
| VERIFIED_SYNTHETIC_NUMERICAL | Controlled simulation passed independent numerical checks | May display with synthetic provenance |
| REJECTED_INVALID_EVIDENCE | Missing or inconsistent values, invalid schema, bound violation | No verified series returned |
| UNVERIFIED_NO_INDEPENDENT_REFERENCE | No accepted independent comparator or outside protocol | Show reason, withhold verified series |
| ESTIMATE_UNVERIFIED | Model output only, including in validated research domains | Never label as hydraulic certificate |

The legacy EPANET adapter now rejects nonconverged, incomplete, misaligned, nonfinite or unnamed series and explicitly marks its returned pressure frame as *unverified simulation*. A separate estimate audit rejects nonfinite, malformed and crossing intervals; a valid numeric model estimate is still not numerically certified. This resolves a key future-monitoring risk: a graph prediction, simulator output and independently checked synthetic output are distinct evidence types.

### Reproduce
Use the existing CPU reference lock, WNTR 1.5.0, Python 3.12.16. From repository root:

```
python scripts/audit_phase4_independence.py
python -m water_network_ai.benchmark.phase4 \
  --protocol protocol/phase4_remediated.json
python -m water_network_ai.benchmark.phase4 \
  --protocol protocol/phase4_fresh.json \
  --out results/phase4_fresh
python -m unittest discover -s tests -v
```

Both final test suites were replayed: all acceptance decisions and reference fingerprints matched. Maximum reported metric difference was below 1.5e-14 (in each metric's own SI units); 24/96 candidate hashes changed in each suite at machine precision. Runtime and raw candidate hashes are not required to be bitwise reproducible. The replay comparison is included. Complete CSVs, rejected fault reasons, fingerprints, manifests, protocol and tests are provided. Original default-solver and adjacent-seed trial evidence is separately retained and clearly excluded from the final independent count.

### Phase 5 recommended engineering gates
Proceed to local, read-only analytical monitoring: simulated graph overview, asset views, pressure/flow series, timeline playback, comparison and uncertainty panels, strict provenance, and visible rejection/error states. Never quietly convert an unverified prediction into a trusted simulation or a security/operational recommendation. Large-network performance, platform-specific Windows QA and field-model calibration remain unverified.

### Primary references
US EPA, EPANET 2.2 User Manual: https://nepis.epa.gov/Exe/ZyPURL.cgi?Dockey=P10113EM.TXT.
US EPA, WNTR hydraulic simulation: https://usepa.github.io/WNTR/hydraulics.html.
WNTR EpanetSimulator: https://usepa.github.io/WNTR/apidoc/wntr.sim.epanet.EpanetSimulator.html.
WNTRSimulator: https://usepa.github.io/WNTR/apidoc/wntr.sim.core.WNTRSimulator.html.

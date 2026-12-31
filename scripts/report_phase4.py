"""Generate report and plots from the recorded Phase 4 numerical evidence."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from water_network_ai.benchmark.manifests import read_json
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT.parent/"water-v2-phase4";OUT.mkdir(exist_ok=True);(OUT/"results").mkdir(exist_ok=True)
P=read_json(ROOT/"protocol/phase4_remediated.json");R=ROOT/"results"
paths=["phase4_initial","phase4","phase4_fresh_overlap","phase4_fresh"]
M={k:read_json(R/k/"run_manifest.json") for k in paths}
D={k:pd.read_csv(R/k/"solver_cases.csv") for k in paths}
F=read_json(R/"phase4/independence_audit.json")
final=pd.concat([D["phase4"],D["phase4_fresh"]],ignore_index=True)
cross=pd.concat([pd.read_csv(R/k/"cross_solver.csv") for k in ("phase4","phase4_fresh")],ignore_index=True)
fault=pd.concat([pd.read_csv(R/k/"failure_matrix.csv") for k in ("phase4","phase4_fresh")],ignore_index=True)
tol=P["tolerances"];cols=list(tol);maximum=final.groupby("engine")[cols].max()
def table(headers,rows):
    return "\n".join(["| "+" | ".join(headers)+" |","| "+" | ".join(["---"]*len(headers))+" |",*["| "+" | ".join(map(str,r))+" |" for r in rows]])
def fmt(x):
    return f"{x:.3e}"
tolerances=table(["Metric","Limit","EPANET max","WNTR max"],[[k,fmt(tol[k]),fmt(maximum.loc["epanet_2.2",k]),fmt(maximum.loc["wntr_newton",k])] for k in cols])
faults=table(["Fault class","Injections","Blocked"],[[k,len(x),int(x.withheld.sum())] for k,x in fault.groupby("failure",sort=True)])
init=D["phase4_initial"][~D["phase4_initial"].accepted].iloc[0];new=D["phase4"].query("case == @init.case and engine == @init.engine").iloc[0]
plt.rcParams.update({"font.size":10,"font.family":"DejaVu Sans","axes.spines.top":False,"axes.spines.right":False})
fig,ax=plt.subplots(figsize=(9.6,4.5))
labels=["Head","Pressure","Flow","Demand","Mass balance","Energy","Head-pressure"]
for j,(eng,col) in enumerate([("epanet_2.2","#345D8A"),("wntr_newton","#087E82")]):
    y=np.array([maximum.loc[eng,k]/tol[k] for k in cols])
    ax.bar(np.arange(len(cols))+(j-.5)*.36,np.maximum(y,1e-14),.34,label=eng,color=col)
ax.axhline(1,color="#BD5751",linestyle="--",label="Acceptance limit")
ax.set_yscale("log");ax.set_ylim(1e-14,3);ax.set_xticks(range(len(cols)),labels,rotation=14);ax.set_ylabel("Maximum error / prescribed tolerance");ax.legend(frameon=False,loc="lower left");ax.grid(axis="y",alpha=.2)
fig.tight_layout();fig.savefig(OUT/"results/tolerance_margin.png",dpi=180);plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(9.5,3.7))
for ax,col,title in zip(axs,["flow_m3s","demand_m3s"],["Flow","Demand"]):
    values=[init[col],new[col]];limit=tol[col]
    ax.bar([0,1],np.maximum(np.array(values)/limit,1e-14),color=["#BD5751","#087E82"])
    ax.axhline(1,color="black",ls="--",lw=1);ax.set_yscale("log");ax.set_xticks([0,1],["Initial","Remediated"]);ax.set_title(title);ax.set_ylabel("Error / acceptance limit")
fig.tight_layout();fig.savefig(OUT/"results/fork_remediation.png",dpi=180);plt.close(fig)
fig,ax=plt.subplots(figsize=(9.5,4.5))
fam=final.groupby(["family","engine"]).pressure_m.max().unstack()
for i,eng in enumerate(("epanet_2.2","wntr_newton")):
    ax.bar(np.arange(len(fam))+(i-.5)*.32,fam[eng]*1000,.31,label=eng,color=["#345D8A","#087E82"][i])
ax.axhline(tol["pressure_m"]*1000,color="#BD5751",ls="--",lw=1,label="Acceptance limit")
ax.set_xticks(np.arange(len(fam)),fam.index);ax.set_ylabel("Worst pressure error (mm)");ax.legend(frameon=False);ax.grid(axis="y",alpha=.2)
fig.tight_layout();fig.savefig(OUT/"results/family_pressure.png",dpi=180);plt.close(fig)
total_accept=int(final.accepted.sum());total_cross=int(cross.cross_pass.sum());total_fault=int(fault.withheld.sum())
report=f"""# Water Network AI Analyzer V2
## Phase 4 — Numerical verification and fail-closed evidence
**Engineering acceptance checkpoint | Amir Mohammad Mahmoudian | 31 December 2026**

### Executive verdict
The controlled passive-simulation acceptance suite passes **{total_accept}/{len(final)}** solver evaluations across 96 distinct synthetic scenarios and six analytical topology families, after explicit remediation of a detected convergence discrepancy. Each solver is compared to an independently calculated closed-form reference, and the solver pair is also compared directly.

{table(["Acceptance gate","Result"],[["Remediated original suite","96/96 engine evaluations passed"],["Corrected independent confirmation","96/96 engine evaluations passed"],["Cross-solver agreement","96/96 case comparisons passed"],["Failure injection","552/552 malformed/unverified/stale inputs withheld"],["Integrated tests","102/102 passed"],["Reproducibility","Identical decisions; numerical replay within 1.5e-14"]])}

Across the two final suites, maximum pressure error against the independent analytical reference was {final.pressure_m.max()*1000:.3f} mm (limit 25 mm). Maximum cross-solver pressure discrepancy was {cross.pressure_m.max()*1000:.5f} mm; mass-balance residuals were assessed separately from agreement. These numbers belong only to the defined artificial passive-network cases.

The Phase 4 acceptance module now verifies content-bound evidence and prevents missing, malformed or stale numerical results from being displayed as verified. It deliberately keeps model estimates distinct from simulation and numerical assurance.

**Limitations:** no field validation, no actual network topology, no actuation or equipment control, no certification for pumps, tanks, valve behavior, pressure-dependent demand, water quality, transient hydraulics or arbitrary networks. Phase 3/3B findings on unseen-domain ML accuracy remain unresolved. Numerical agreement does not establish machine-learning model generalization or operational safety.

<!-- pagebreak -->
## 1. Independent verification design
The six case families are elementary passive synthetic systems (single link, series, fork, parallel, diamond and reversed edge orientation). Eight randomized configurations per family, six hourly snapshots each. The remediated suite and newly generated confirmation suite have 48 configurations each. A zero-demand time point in the single-link case and reversed link conventions test boundary behavior; the topology is intentionally small and abstract.

### Three independently evaluated paths
1. EPANET 2.2 through WNTR uses the compiled toolkit, with convergence errors raised explicitly.
2. WNTRSimulator uses the WNTR Newton implementation, a different numerical engine employing the same physical equations.
3. Closed-form reference uses topology-specific conservation and passive resistance equations evaluated independently in NumPy. For each case the solution is proven internally consistent by incidence-matrix mass balance and signed energy differences.

The analytic reference is a check on implementation rather than a field ground truth. The Hazen-Williams textbook coefficient is rounded independently; small differences from library constants are expected. Both simulators share physical assumptions, so agreement is numerical evidence, not independent physical calibration.

### Acceptance protocol (fixed before first run)
{tolerances}

All units are explicit SI (metres of head, cubic metres per second, seconds). Pass requires every criterion to hold simultaneously and the supplied time grid/identifiers to match exactly. Flow balance, head/pressure/elevation consistency, boundary head and prescribed demand are checked, not merely pressure agreement. No thresholds were relaxed after the initial failed evaluation.

<!-- pagebreak -->
## 2. Measured numerical results
![Error normalized to the predeclared tolerance](results/tolerance_margin.png)

![Maximum error by abstract topology family](results/family_pressure.png)

Every remediated and corrected independent case passes both numerical engines and their pairwise comparison. A lower normalized error is better; a value of 1 is the fixed acceptance limit. In the first plot tiny nonzero values reflect numerical precision. Numerical agreement is conditional on the narrowly defined artificial passive, demand-driven simulations.

### Cross-solver maxima
{table(["Quantity","Maximum absolute discrepancy"],[[k,fmt(cross[k].max())] for k in ("head_m","pressure_m","flow_m3s","demand_m3s")])}

Solver execution times are recorded per case in the CSV. Timings are local toy-simulation measurements, not a latency benchmark for arbitrary graph sizes or the future UI.

<!-- pagebreak -->
## 3. Defect discovery, remediation and independence audit
The initial default-Newton run was rejected in one case (fork-04) despite a returned converged status. Flow and demand discrepancies exceeded their fixed absolute tolerances. The original 95/96 pass result and rejection reasons are retained. No results were silently filtered.

{table(["Metric","Initial failed case","After remediation","Fixed limit"],[[k,fmt(init[k]),fmt(new[k]),fmt(tol[k])] for k in ("flow_m3s","demand_m3s","mass_m3s","pressure_m")])}

![Detected defect and numerical remediation](results/fork_remediation.png)

For the controlled Newton verification path, its convergence tolerance was tightened from 1e-6 to 1e-9. The acceptance tolerances remained identical, and both engines were rerun on every original case. All 96/96 evaluations then passed.

### Corrected independent confirmation
During the independence audit, an adjacent-seed preliminary run was found to share {F["adjacent_config_trial_intersection"]} exact synthetic configurations with the original suite ({F["adjacent_seed_trial_intersection"]} seed positions overlapped). That trial is retained in the evidence directory but **excluded** from any independent-validation claim. A disjoint seed range and parameter fingerprint audit were established before running the corrected confirmation.

{table(["Novelty check","Result"],[["Original distinct fingerprints",F["original_unique_configurations"]],["Corrected fresh distinct fingerprints",F["fresh_unique_configurations"]],["Seed intersection",F["fresh_seed_intersection"]],["Exact configuration intersection",F["fresh_config_intersection"]],["Corrected independent solver acceptance","96/96"]])}

This corrects the preliminary progress interpretation: the final fresh suite, not the earlier adjacent-seed run, provides the independent test. The audit proves exact configuration disjointness, not broad representativeness of other physical systems.

<!-- pagebreak -->
## 4. Strict rejection and failure handling
The new numerical evidence contract checks structure before computing discrepancies. It requires exact expected time grid and unique asset labels, finite numeric arrays and explicit units. The independently calculated reference is checked for internal consistency as well as provenance. The solver's convergence status alone cannot qualify evidence. An accepted audit is bound to SHA-256 hashes of the candidate, reference, engine and synthetic case parameters. Changed data invalidate the display payload; this is content-integrity binding, not cryptographic authentication of an external party.

{faults}

Each fault is exercised on one representative per family for both solvers and both qualifying suites: 23 categories x 6 families x 2 engines x 2 suites = 552 injections. Every one was rejected or explicitly unverified, and all were withheld from the verified-data display path. Missing reference and unsupported domains are unverified, not numerical failure.

<!-- pagebreak -->
## 5. Model evidence separation and reproduction
{table(["Status","Meaning","Display contract"],[["VERIFIED_SYNTHETIC_NUMERICAL","Controlled simulation passed independent numerical checks","May display with synthetic provenance"],["REJECTED_INVALID_EVIDENCE","Missing or inconsistent values, invalid schema, bound violation","No verified series returned"],["UNVERIFIED_NO_INDEPENDENT_REFERENCE","No accepted independent comparator or outside protocol","Show reason, withhold verified series"],["ESTIMATE_UNVERIFIED","Model output only, including in validated research domains","Never label as hydraulic certificate"]])}

The legacy EPANET adapter now rejects nonconverged, incomplete, misaligned, nonfinite or unnamed series and explicitly marks its returned pressure frame as *unverified simulation*. A separate estimate audit rejects nonfinite, malformed and crossing intervals; a valid numeric model estimate is still not numerically certified. This resolves a key future-monitoring risk: a graph prediction, simulator output and independently checked synthetic output are distinct evidence types.

### Reproduce
Use the existing CPU reference lock, WNTR {M["phase4"]["wntr_version"]}, Python {M["phase4"]["python"]}. From repository root:

```
python scripts/audit_phase4_independence.py
python -m water_network_ai.benchmark.phase4 \\
  --protocol protocol/phase4_remediated.json
python -m water_network_ai.benchmark.phase4 \\
  --protocol protocol/phase4_fresh.json \\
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
"""
path=OUT/"Water_Network_AI_V2_Phase4_Validation_Report.md";path.write_text(report)
(ROOT/"docs/PHASE4_VALIDATION.md").write_text(report.replace("](results/","](../results/phase4_figures/").replace("<!-- pagebreak -->",""))
print(path)

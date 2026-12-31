"""Build GNN research report directly from frozen measured artifacts."""
from pathlib import Path
import shutil
import pandas as pd
from water_network_ai.benchmark.manifests import read_json
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT.parent/"water-v2-gnn";R=ROOT/"results/gnn_comparison"
OUT.mkdir(exist_ok=True);(OUT/"results").mkdir(exist_ok=True)
for f in ["model_comparison.png","noise_comparison.png","abstract_topologies.png"]:shutil.copy2(R/f,OUT/"results"/f)
M=pd.read_csv(R/"macro_metrics.csv");P=pd.read_csv(R/"paired_bootstrap.csv")
def table(head,rows):
    return "\n".join(["| "+" | ".join(head)+" |","| "+" | ".join(["---"]*len(head))+" |",*["| "+" | ".join(map(str,r))+" |" for r in rows]])
def value(profile,part,family,noise=0.):
    v=M[(M.profile==profile)&(M.partition==part)&(M.family==family)&(M.noise==noise)];assert len(v)==1
    return v.iloc[0]
def gain(p,part):
    a=value(p,part,"harmonic_head").mae;b=value(p,part,"sage_harmonic").mae;return 100*(1-b/a)
f1=read_json(ROOT/"results/gnn/frozen_selection.json");f2=read_json(ROOT/"results/gnn_weighted/frozen_selection.json")
summ=[];coverage=[];stress=[];paired=[];families=["pressure_mean","head_mean","harmonic_head","ridge_residual","mlp","gcn","sage","sage_harmonic"]
for profile in ("mild","weighted"):
    for part in ("test","unseen"):
        b=value(profile,part,"harmonic_head");n=value(profile,part,"sage_harmonic")
        summ.append([profile,part,f"{b.mae:.4f}",f"{n.mae:.4f}",f"{gain(profile,part):+.2f}%"])
        for fam in ("harmonic_head","sage_harmonic"):
            a=value(profile,part,fam);q=value(profile,part,fam,.25)
            coverage.append([profile,part,fam.replace("_"," "),f"{a.coverage*100:.2f}%",f"{a.width:.3f}"])
            stress.append([profile,part,fam.replace("_"," "),f"{q.mae:.4f}",f"{q.coverage*100:.1f}%"])
        row=P[(P.profile==profile)&(P.partition==part)&(P.reference=="harmonic_head")].iloc[0]
        paired.append([profile,part,f"{row.delta:+.5f}",f"[{row.lower:+.5f}, {row.upper:+.5f}]"])
fullrows=[]
for fam in families:
    fullrows.append([fam.replace("_"," "),f"{f1['selection_mae'][fam]:.4f}",f"{value('mild','test',fam).mae:.4f}",f"{value('mild','unseen',fam).mae:.4f}",f"{f2['selection_mae'][fam]:.4f}",f"{value('weighted','test',fam).mae:.4f}",f"{value('weighted','unseen',fam).mae:.4f}"])
w=pd.read_csv(ROOT/"results/gnn_weighted/test_metrics.csv");w=w[(w.partition=="unseen")&(w.noise==0)&w.family.isin(["harmonic_head","sage_harmonic"])]
diag=[]
for (graph,frac),g in w.groupby(["graph","fraction"]):
    g=g.set_index("family");diag.append([graph, f"{frac*100:.0f}%",f"{g.loc['harmonic_head','mae']:.3f}",f"{g.loc['sage_harmonic','mae']:.3f}",f"{g.loc['harmonic_head','scenario_coverage']*100:.0f}%",f"{g.loc['sage_harmonic','scenario_coverage']*100:.0f}%"])
report=f"""# Water Network AI Analyzer V2
## Phase 3B — Independent graph learning benchmark
**Research and engineering checkpoint | Amir Mohammad Mahmoudian | 31 December 2026**

### Executive verdict
Graph Neural Networks were implemented from first principles and tested on two separate, entirely artificial hydraulic benchmark profiles, with independent source-scenario splits, unseen topologies, sensor masks and uncertainty calibration. The first profile showed no learned advantage over classical graph interpolation. The second, more variable weighted profile showed a strong in-domain benefit from GraphSAGE with a harmonic residual anchor, but it failed to establish cross-network superiority.

{table(["Profile","Test domain","Harmonic MAE (m)","Hybrid MAE (m)","Hybrid gain"],summ)}

**Decision:** keep classical harmonic interpolation as the robust reference and the hybrid GraphSAGE model as a research-stage candidate for validated source domains. Do not automatically apply the neural correction to unseen topology, or describe it as a verified real-network digital twin. Use explicit domain warnings and independently validated uncertainty before presenting predictions in the future monitoring UI.

### Verified work
- 12 independent synthetic graph instances across 2 profiles, 1,200 scenarios and 7,200 hourly pressure snapshots; 115,200 simulated junction pressure values.
- 8 model families per profile, 24 neural-network fits (4 architectures x 3 seeds x 2 profiles), 2 ridge fits, and 320 test metric cells including sensor noise.
- 3 source graph families, 1 selection/calibration-only family and 2 totally unseen test graph families per profile. No test-domain model calibration or learning.
- 84/84 unit and integration tests pass, including permutation-equivariance, numerical gradients, masked-label leakage checks, connected graphs and artifact round-trip.

**Scope:** 16-junction artificial graphs, not actual water distribution assets. This is an offline node-pressure reconstruction experiment, not actuation, leakage localization, forecasting or field validation. Model complexity is justified only if the measured performance supports it.

<!-- pagebreak -->
## 1. Protocol and independent data design
The simulation generator uses EPANET through WNTR on wholly constructed, abstract connected graphs. Each graph instance has 100 independent scenario configurations and six hourly snapshots. Synthetic pressure labels are checked for shape, finiteness and the prespecified toy range. No operational or location data are used. Graph files and trained parameters are hash-verified, and no pickle loading is used.

{table(["Group per profile","Scenarios","Role"],[["Source train (3 graphs)",180,"Fit only"],["Source selection",30,"Candidate choice"],["Selection-only graph",50,"Candidate choice"],["Source calibration",30,"Independent interval calibration"],["Selection graph calibration",50,"Independent interval calibration"],["Source test",60,"Fresh scenarios; known topology"],["Unseen test (2 graphs)",200,"Entirely unseen topology"]])}

![Abstract synthetic topology patterns](results/abstract_topologies.png)

Mild profile: unweighted graphs, small head variation. Weighted follow-up: newly generated instances, more varied pressure losses, graph edge-weight proxy from static abstract properties; wheel mesh and branch mesh are new test topologies. It was deliberately added after the mild result and frozen before its own test. It is not a matched ablation isolating edge weighting from changed simulated distribution.

Each scenario has independent random 25% and 50% observed-node masks. A mask is fixed over its six times; the same observation masks are used by all models. Both versions remain within one scenario cluster during splitting and bootstrap analysis.

<!-- pagebreak -->
## 2. Architectures and model selection
### Strong reference models
Pressure mean is the average measured pressure. Head mean accounts for elevation: h = p + z, then infer p_hat = mean(h_observed) - z. Graph harmonic interpolation solves the graph Laplacian Dirichlet problem for unobserved head values given the observed head boundary. It uses only observed head and topology. In the weighted profile, the graph edge weights are simple dimensionless static proxies; the Laplacian solve is not an EPANET hydraulic feasibility certificate. Ridge and MLP use the same observed-only nodal features without adjacency message passing.

### Neural candidates
GCN computes B = D^(-1/2)(A+I)D^(-1/2), then each layer transforms B X. GraphSAGE-style mean aggregation concatenates the node representation and its normalized weighted neighbor mean before a shared dense layer. Both use 32 and 16 ReLU hidden units. Hybrid SAGE estimates a residual around harmonic head interpolation, augmented with its offset from the head-mean reference. This explicit physics-motivated anchor is not a full physics-informed loss. All observed measurements are copied exactly at inference; scores and training loss use hidden labels only.

{table(["Family","Learned parameters","Graph input","Anchor"],[["Ridge","6","No","Head mean"],["MLP","737","Identity","Head mean"],["GCN","737","Symmetric normalized","Head mean"],["Mean-SAGE","1,409","Neighbor mean","Head mean"],["SAGE-harmonic","1,473","Neighbor mean","Harmonic head"]])}

Per neural family: 80 fixed epochs, 32 graph snapshots per batch, Adam learning rate 0.003, L2=0.0001, three seeds (42, 43, 44), averaged predictions. Nodal features consist of observation mask, observed head residual (zero at hidden nodes), centered elevation, observed mean and observed standard deviation; hybrid adds the harmonic offset. No target values, identifiers or hidden pressures enter features. The explicit backpropagation gradients have been checked against finite differences.

The frozen selected model minimizes mean validation MAE across four graph domains and two observation fractions. Calibration occurs on disjoint scenarios, and weights are frozen and hashed before all source-test and unseen evaluation. Mild selection: {f1["selected"]}; weighted selection: {f2["selected"]}. The 4 neural families are inductive operators with shared weights and permutation-equivariant layers, but all tested graphs have only 16 junctions; size-generalization is untested.

<!-- pagebreak -->
## 3. Measured performance (clean observations)
{table(["Model","Mild val","Mild test","Mild unseen","Weighted val","Weighted test","Weighted unseen"],fullrows)}

![Model comparison](results/model_comparison.png)

MAE in metres, macro average over graph and sensor density (each cell has equal weight). Validation columns determine the family: the subsequent test columns never choose a winner. Mild-profile learned residuals are comparable to or worse than strong classical references. Its near-zero residual scale and fixed regularization make it an especially weak setting for showing a neural benefit; the independent weighted follow-up provides a more demanding test. A gain in one profile does not isolate a weighting effect because the data distributions differ.

<!-- pagebreak -->
## 4. Transfer and scenario-paired evidence
### Hybrid versus harmonic head interpolation
{table(["Profile","Domain","Delta MAE (m)","95% paired cluster CI"],paired)}

Delta = hybrid minus harmonic. Paired scenario bootstrap with 1,500 draws stratifies by graph and averages both masks within the resampled scenario. These intervals are descriptive, conditional on the fixed benchmark graphs; they are not generalization intervals across all topology families.

The weighted study achieved {gain('weighted','test'):.2f}% lower MAE than harmonic interpolation on new scenarios of known graphs. On its two fully unseen graphs, MAE was instead {-gain('weighted','unseen'):.2f}% higher. The learned correction introduces topology/domain-specific bias. The source-only validation did not predict this failure. It is evidence for a conservative domain-specific policy, not a claim that graph neural models universally outperform classical methods.

### Weighted profile, unseen topology and sensor fraction
{table(["Graph","Observed","Harmonic MAE","Hybrid MAE","Harm. cov.","Hybrid cov."],diag)}

The easy wheel-mesh case is particularly revealing: the harmonic reference is already accurate, while the learned correction worsens MAE. Branch mesh poses stronger error and calibration challenges. Even a successful averaged known-domain model does not justify confident single-graph predictions under shift. No held-out topology was used to retune either model.

### Proposed integration policy (not production-certified)
The monitoring interface should distinguish measured observations, classical interpolation and neural estimates. Preserve the reference for unsupported domains and label neural estimates experimental. Require target-domain validation and clearly visible uncertainty status. Do not automatically switch based solely on a favorable score in this benchmark, or treat a large interval as proof of safety.

<!-- pagebreak -->
## 5. Uncertainty and sensor-noise evaluation
For each calibration scenario use its maximum absolute error across all hidden junctions and six times at a fixed sensor fraction. With n independent scenario groups and alpha=0.10 the conformal radius is the ceil((n+1)(1-alpha))-th order statistic; the interval is y_hat +/- radius. Source-specific radii use 10 calibration groups, so the order statistic is the maximum. Unseen graphs use the largest calibration radius among the source and selection-calibration domains. Coverage transfer is not guaranteed.

{table(["Profile","Domain","Model","All-node/time cov.","Width (m)"],coverage)}

{table(["Profile","Domain","Model","Noisy MAE (m)","Noisy cov."],stress)}

The stress test adds independent zero-mean Gaussian noise (sigma=0.25 m) only to observed pressure inputs; targets and masks remain fixed. The clean radii are not recalibrated. Known weighted-profile hybrid has better clean coverage/sharpness tradeoffs than many baselines; on unseen profiles its coverage fails to meet the 90% target. This disqualifies an unqualified calibrated-uncertainty claim across unseen graphs. High node coverage can coexist with low scenario-wide coverage.

<!-- pagebreak -->
## 6. Reproducibility and engineering recommendation
![Sensitivity to measurement noise](results/noise_comparison.png)

Source and frozen artifacts include model definitions, NumPy weights, fit logs, per-seed scores, per-network/per-mask metrics, per-scenario paired results, and data generation manifests. Reproduction in the CPU reference environment:

```
python -m water_network_ai.benchmark.gnn_data
python -m water_network_ai.benchmark.gnn_evaluate freeze
python -m water_network_ai.benchmark.gnn_evaluate evaluate
python -m unittest discover -s tests -v
```

The weighted profile uses the same two commands with `--protocol protocol/gnn_weighted.json --base benchmarks/gnn_weighted --out results/gnn_weighted --model-protocol protocol/gnn_weighted_model.json` (generator takes --protocol and --out only). A freeze refuses to overwrite existing frozen choices; use a separate output directory to repeat training. Evaluation loads hash-verified frozen weights.

### Next gates
Phase 4: independent numerical verification and explicit failure handling in offline simulations. Phase 5: visual monitoring dashboard with an honest provenance and uncertainty layer. For later GNN research: larger independent synthetic graph families, sparse message passing, controlled edge-weight ablations, noise-aware training, repeated graph-level—not only scenario-level—experiments, and calibration conditional on relevant domain. These remain proposed tasks, not completed results.

### Primary references
Kipf and Welling, Semi-Supervised Classification with Graph Convolutional Networks (ICLR 2017): https://arxiv.org/abs/1609.02907.
Hamilton, Ying and Leskovec, Inductive Representation Learning on Large Graphs (NeurIPS 2017): https://proceedings.neurips.cc/paper_files/paper/2017/hash/5dd9db5e033da9c6fb5ba83c7a7ebea9-Abstract.html.
Truong et al., Graph Neural Networks for Pressure Estimation in Water Distribution Systems (2023): https://arxiv.org/abs/2311.10579. Related research; its performance is not claimed here.
Hajgató et al., Reconstructing nodal pressures in water distribution systems with graph neural networks: https://arxiv.org/abs/2104.13619.
"""
path=OUT/"Water_Network_AI_V2_GNN_Validation_Report.md";path.write_text(report)
(ROOT/"docs/PHASE3B_GNN_VALIDATION.md").write_text(report.replace("](results/","](../results/gnn_comparison/").replace("<!-- pagebreak -->",""))
print(path)

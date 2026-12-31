# Water Network AI Analyzer V2
## Phase 3B — Independent graph learning benchmark
**Research and engineering checkpoint | Amir Mohammad Mahmoudian | 31 December 2026**

### Executive verdict
Graph Neural Networks were implemented from first principles and tested on two separate, entirely artificial hydraulic benchmark profiles, with independent source-scenario splits, unseen topologies, sensor masks and uncertainty calibration. The first profile showed no learned advantage over classical graph interpolation. The second, more variable weighted profile showed a strong in-domain benefit from GraphSAGE with a harmonic residual anchor, but it failed to establish cross-network superiority.

| Profile | Test domain | Harmonic MAE (m) | Hybrid MAE (m) | Hybrid gain |
| --- | --- | --- | --- | --- |
| mild | test | 0.0229 | 0.0232 | -1.36% |
| mild | unseen | 0.0275 | 0.0279 | -1.34% |
| weighted | test | 0.3835 | 0.1947 | +49.23% |
| weighted | unseen | 0.3694 | 0.4604 | -24.62% |

**Decision:** keep classical harmonic interpolation as the robust reference and the hybrid GraphSAGE model as a research-stage candidate for validated source domains. Do not automatically apply the neural correction to unseen topology, or describe it as a verified real-network digital twin. Use explicit domain warnings and independently validated uncertainty before presenting predictions in the future monitoring UI.

### Verified work
- 12 independent synthetic graph instances across 2 profiles, 1,200 scenarios and 7,200 hourly pressure snapshots; 115,200 simulated junction pressure values.
- 8 model families per profile, 24 neural-network fits (4 architectures x 3 seeds x 2 profiles), 2 ridge fits, and 320 test metric cells including sensor noise.
- 3 source graph families, 1 selection/calibration-only family and 2 totally unseen test graph families per profile. No test-domain model calibration or learning.
- 84/84 unit and integration tests pass, including permutation-equivariance, numerical gradients, masked-label leakage checks, connected graphs and artifact round-trip.

**Scope:** 16-junction artificial graphs, not actual water distribution assets. This is an offline node-pressure reconstruction experiment, not actuation, leakage localization, forecasting or field validation. Model complexity is justified only if the measured performance supports it.


## 1. Protocol and independent data design
The simulation generator uses EPANET through WNTR on wholly constructed, abstract connected graphs. Each graph instance has 100 independent scenario configurations and six hourly snapshots. Synthetic pressure labels are checked for shape, finiteness and the prespecified toy range. No operational or location data are used. Graph files and trained parameters are hash-verified, and no pickle loading is used.

| Group per profile | Scenarios | Role |
| --- | --- | --- |
| Source train (3 graphs) | 180 | Fit only |
| Source selection | 30 | Candidate choice |
| Selection-only graph | 50 | Candidate choice |
| Source calibration | 30 | Independent interval calibration |
| Selection graph calibration | 50 | Independent interval calibration |
| Source test | 60 | Fresh scenarios; known topology |
| Unseen test (2 graphs) | 200 | Entirely unseen topology |

![Abstract synthetic topology patterns](../results/gnn_comparison/abstract_topologies.png)

Mild profile: unweighted graphs, small head variation. Weighted follow-up: newly generated instances, more varied pressure losses, graph edge-weight proxy from static abstract properties; wheel mesh and branch mesh are new test topologies. It was deliberately added after the mild result and frozen before its own test. It is not a matched ablation isolating edge weighting from changed simulated distribution.

Each scenario has independent random 25% and 50% observed-node masks. A mask is fixed over its six times; the same observation masks are used by all models. Both versions remain within one scenario cluster during splitting and bootstrap analysis.


## 2. Architectures and model selection
### Strong reference models
Pressure mean is the average measured pressure. Head mean accounts for elevation: h = p + z, then infer p_hat = mean(h_observed) - z. Graph harmonic interpolation solves the graph Laplacian Dirichlet problem for unobserved head values given the observed head boundary. It uses only observed head and topology. In the weighted profile, the graph edge weights are simple dimensionless static proxies; the Laplacian solve is not an EPANET hydraulic feasibility certificate. Ridge and MLP use the same observed-only nodal features without adjacency message passing.

### Neural candidates
GCN computes B = D^(-1/2)(A+I)D^(-1/2), then each layer transforms B X. GraphSAGE-style mean aggregation concatenates the node representation and its normalized weighted neighbor mean before a shared dense layer. Both use 32 and 16 ReLU hidden units. Hybrid SAGE estimates a residual around harmonic head interpolation, augmented with its offset from the head-mean reference. This explicit physics-motivated anchor is not a full physics-informed loss. All observed measurements are copied exactly at inference; scores and training loss use hidden labels only.

| Family | Learned parameters | Graph input | Anchor |
| --- | --- | --- | --- |
| Ridge | 6 | No | Head mean |
| MLP | 737 | Identity | Head mean |
| GCN | 737 | Symmetric normalized | Head mean |
| Mean-SAGE | 1,409 | Neighbor mean | Head mean |
| SAGE-harmonic | 1,473 | Neighbor mean | Harmonic head |

Per neural family: 80 fixed epochs, 32 graph snapshots per batch, Adam learning rate 0.003, L2=0.0001, three seeds (42, 43, 44), averaged predictions. Nodal features consist of observation mask, observed head residual (zero at hidden nodes), centered elevation, observed mean and observed standard deviation; hybrid adds the harmonic offset. No target values, identifiers or hidden pressures enter features. The explicit backpropagation gradients have been checked against finite differences.

The frozen selected model minimizes mean validation MAE across four graph domains and two observation fractions. Calibration occurs on disjoint scenarios, and weights are frozen and hashed before all source-test and unseen evaluation. Mild selection: harmonic_head; weighted selection: sage_harmonic. The 4 neural families are inductive operators with shared weights and permutation-equivariant layers, but all tested graphs have only 16 junctions; size-generalization is untested.


## 3. Measured performance (clean observations)
| Model | Mild val | Mild test | Mild unseen | Weighted val | Weighted test | Weighted unseen |
| --- | --- | --- | --- | --- | --- | --- |
| pressure mean | 2.1130 | 2.1758 | 2.1164 | 1.9466 | 2.1144 | 2.4732 |
| head mean | 0.0453 | 0.0444 | 0.0383 | 0.7959 | 0.8222 | 0.4220 |
| harmonic head | 0.0229 | 0.0229 | 0.0275 | 0.3628 | 0.3835 | 0.3694 |
| ridge residual | 0.0455 | 0.0439 | 0.0398 | 0.7480 | 0.8017 | 0.4829 |
| mlp | 0.0468 | 0.0458 | 0.0400 | 0.6924 | 0.6418 | 0.8521 |
| gcn | 0.0468 | 0.0458 | 0.0400 | 0.4099 | 0.4045 | 0.5419 |
| sage | 0.0467 | 0.0457 | 0.0399 | 0.3264 | 0.2723 | 0.6667 |
| sage harmonic | 0.0233 | 0.0232 | 0.0279 | 0.2005 | 0.1947 | 0.4604 |

![Model comparison](../results/gnn_comparison/model_comparison.png)

MAE in metres, macro average over graph and sensor density (each cell has equal weight). Validation columns determine the family: the subsequent test columns never choose a winner. Mild-profile learned residuals are comparable to or worse than strong classical references. Its near-zero residual scale and fixed regularization make it an especially weak setting for showing a neural benefit; the independent weighted follow-up provides a more demanding test. A gain in one profile does not isolate a weighting effect because the data distributions differ.


## 4. Transfer and scenario-paired evidence
### Hybrid versus harmonic head interpolation
| Profile | Domain | Delta MAE (m) | 95% paired cluster CI |
| --- | --- | --- | --- |
| mild | test | +0.00031 | [+0.00025, +0.00037] |
| mild | unseen | +0.00037 | [+0.00033, +0.00040] |
| weighted | test | -0.18879 | [-0.21919, -0.16049] |
| weighted | unseen | +0.09094 | [+0.07376, +0.10828] |

Delta = hybrid minus harmonic. Paired scenario bootstrap with 1,500 draws stratifies by graph and averages both masks within the resampled scenario. These intervals are descriptive, conditional on the fixed benchmark graphs; they are not generalization intervals across all topology families.

The weighted study achieved 49.23% lower MAE than harmonic interpolation on new scenarios of known graphs. On its two fully unseen graphs, MAE was instead 24.62% higher. The learned correction introduces topology/domain-specific bias. The source-only validation did not predict this failure. It is evidence for a conservative domain-specific policy, not a claim that graph neural models universally outperform classical methods.

### Weighted profile, unseen topology and sensor fraction
| Graph | Observed | Harmonic MAE | Hybrid MAE | Harm. cov. | Hybrid cov. |
| --- | --- | --- | --- | --- | --- |
| branch_mesh | 25% | 0.864 | 0.928 | 96% | 38% |
| branch_mesh | 50% | 0.579 | 0.543 | 68% | 59% |
| wheel_mesh | 25% | 0.017 | 0.269 | 100% | 100% |
| wheel_mesh | 50% | 0.018 | 0.102 | 100% | 100% |

The easy wheel-mesh case is particularly revealing: the harmonic reference is already accurate, while the learned correction worsens MAE. Branch mesh poses stronger error and calibration challenges. Even a successful averaged known-domain model does not justify confident single-graph predictions under shift. No held-out topology was used to retune either model.

### Proposed integration policy (not production-certified)
The monitoring interface should distinguish measured observations, classical interpolation and neural estimates. Preserve the reference for unsupported domains and label neural estimates experimental. Require target-domain validation and clearly visible uncertainty status. Do not automatically switch based solely on a favorable score in this benchmark, or treat a large interval as proof of safety.


## 5. Uncertainty and sensor-noise evaluation
For each calibration scenario use its maximum absolute error across all hidden junctions and six times at a fixed sensor fraction. With n independent scenario groups and alpha=0.10 the conformal radius is the ceil((n+1)(1-alpha))-th order statistic; the interval is y_hat +/- radius. Source-specific radii use 10 calibration groups, so the order statistic is the maximum. Unseen graphs use the largest calibration radius among the source and selection-calibration domains. Coverage transfer is not guaranteed.

| Profile | Domain | Model | All-node/time cov. | Width (m) |
| --- | --- | --- | --- | --- |
| mild | test | harmonic head | 97.50% | 0.597 |
| mild | test | sage harmonic | 97.50% | 0.596 |
| mild | unseen | harmonic head | 89.75% | 1.067 |
| mild | unseen | sage harmonic | 89.75% | 1.066 |
| weighted | test | harmonic head | 93.33% | 7.890 |
| weighted | test | sage harmonic | 92.50% | 4.975 |
| weighted | unseen | harmonic head | 91.00% | 13.639 |
| weighted | unseen | sage harmonic | 74.25% | 8.616 |

| Profile | Domain | Model | Noisy MAE (m) | Noisy cov. |
| --- | --- | --- | --- | --- |
| mild | test | harmonic head | 0.1317 | 28.3% |
| mild | test | sage harmonic | 0.1317 | 28.3% |
| mild | unseen | harmonic head | 0.1409 | 72.2% |
| mild | unseen | sage harmonic | 0.1409 | 72.2% |
| weighted | test | harmonic head | 0.4181 | 90.8% |
| weighted | test | sage harmonic | 0.2572 | 86.7% |
| weighted | unseen | harmonic head | 0.4483 | 91.8% |
| weighted | unseen | sage harmonic | 0.4963 | 74.0% |

The stress test adds independent zero-mean Gaussian noise (sigma=0.25 m) only to observed pressure inputs; targets and masks remain fixed. The clean radii are not recalibrated. Known weighted-profile hybrid has better clean coverage/sharpness tradeoffs than many baselines; on unseen profiles its coverage fails to meet the 90% target. This disqualifies an unqualified calibrated-uncertainty claim across unseen graphs. High node coverage can coexist with low scenario-wide coverage.


## 6. Reproducibility and engineering recommendation
![Sensitivity to measurement noise](../results/gnn_comparison/noise_comparison.png)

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

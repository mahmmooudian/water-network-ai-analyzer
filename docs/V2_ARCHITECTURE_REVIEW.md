# Water Network AI Analyzer V2
## Phase 0 — International benchmark review, engineering gap analysis and target architecture

**Prepared for:** Amir Mohammad Mahmoudian
**Review date:** 31 December 2026
**Baseline reviewed:** `mahmmooudian/water-network-ai-analyzer`, commit `8dab7d7e61344fde53101f5a8055da11b15b3741`
**Status:** Technical design and implementation plan; proposed algorithms and acceptance gates are not measured V2 results.

### Executive conclusion

The existing project has a valuable engineering premise: use historical observations to fit pressure surrogates, use an optimizer to explore candidate PRV settings, and make independent hydraulic simulations available to an engineer. The main risks are not insufficient algorithm count or interface polish. They are statistical dependence, cascade error, absence of physically validated candidate results, failure handling, and fragmented code ownership.

V2 should be a **local-first, offline hydraulic research and decision-support workbench**, not an autonomous controller or a replacement for licensed hydraulic engineering judgment. Its distinguishing contribution should be a *reproducible, uncertainty-aware, topology-conscious analysis workflow with an independent physical verification boundary*. Keep the original project and evidence visible; do not claim commercial equivalence, clinical-style certification, or universal model superiority.

The recommended engineering strategy is a modular monolith plus isolated compute workers. This provides disciplined interfaces, a single source of truth and manageable deployment on the owner's CPU-only hardware, with optional accelerators for research models. Microservices, GPU-only models, and LLM-based controllers are not justified as intrinsic quality improvements.

## 1. Review method and comparison boundaries

This is a documentary capability comparison of products, reference solvers, open-source frameworks, benchmark resources and selected research publications; it is not a controlled head-to-head speed/accuracy benchmark of proprietary tools. Vendor features below are attributed to official documentation. Relevant papers were selected for topical alignment (hydraulic pressure/state inference, graph-aware physical learning, generalization) and recency; not by reported headline performance. Different papers use different protocols, so their numerical results cannot be ranked directly.

The V1 audit combines source inspection, documented CI results and an independent local CPU rerun. The public repository intentionally excludes operational infrastructure datasets. Public simulated benchmarks and independent future validation must remain clearly separated from confidential real-network measurements.

## 2. International reference landscape

| Reference | Category | Capabilities documented | What V2 should learn | Boundary |
|---|---|---|---|---|
| EPA / OWA EPANET [1,2] | Reference numerical engine | Pipe-network hydraulic analysis, extended-period simulation, nodal pressures and link flows; open toolkit | Use a recognized solver as independent reference instead of treating learned pressures as physical truth | Simulation accuracy depends on inputs and calibration; not measured field truth |
| EPA / Sandia WNTR [3,4] | Open-source analytical framework | Python model objects, EPANET compatibility, demand-driven and pressure-dependent hydraulics, standard SI representation | Typed simulator adapters, canonical units, isolated runs, explicit solver status | V2 should focus on legitimate offline analysis; no connection to actual control infrastructure |
| Bentley OpenFlows Water / WaterGEMS [5,6] | Commercial engineering suite | Hydraulic modeling, scenario management and calibration against measured observations | Adopt scenario management, independent verification and transparent comparison workflows | No claim of equivalence or reverse-engineering proprietary algorithms |
| Autodesk InfoWater Pro [7,8] | Commercial GIS-centric suite | GIS-linked model building, scenario management and model calibration | Coordinated map, table, time-series and scenario views; documented calibration | Full ArcGIS integration and licensed assets are out of scope |
| OpenWaterAnalytics EPyT [9] | Open-source Python binding | Programmatic EPANET interface | Compare adapter interoperability and reproducible input/output contracts | Avoid creating duplicate competing solvers; WNTR remains primary adapter |
| WaterBenchmarkHub [10] | Research infrastructure | Catalog of reusable WDN benchmark resources | Versioned benchmark manifests, license and provenance, shared evaluation protocol | Catalog entry is not proof of applicability to every task |
| DiTEC-WDN [11,12] | Public research dataset | 36 networks, 1,000 simulated steady-state scenarios per network | Public cross-network generalization benchmark; streamed, limited subsets at first | Synthetic steady state, not a chronological operational record; never claim real telemetry or temporal testing from it |

### 2.1 Implications for positioning

EPANET/WNTR are the numerical and data foundations; commercial products define workflow expectations such as map-led inspection and calibrated scenario analysis; recent research informs surrogate algorithms. None establishes that merely replacing XGBoost with a larger neural network improves this specific application.

V2's credible differentiators are: transparent matched baselines, explicit uncertainty and abstention, evidence-backed scientific reporting, separation between learned inference and numerical verification, local execution, portable tests, and a professional accessible interface. Do not try to clone every enterprise feature. Scope matters more than an enormous feature list.

## 3. Recent scientific directions (2024–2026)

| Study or method | Research finding relevant to V2 | Decision for V2 |
|---|---|---|
| Ashraf et al., Physics-Informed Graph Neural Networks for Water Distribution Systems, 2024 [13] | Physics-informed message passing is a research direction for hydraulic state approximation | Research comparator, not default; compare on public benchmark states |
| Graph Neural Networks for Pressure Estimation in Water Distribution Systems, 2024 [14] | Combines simulation-based data with topology-aware GNNs and tests generalization under uncertainty | Compare node-graph models on network-held-out tests, if topology and labels available |
| Towards transferable metamodels for WDS with edge-based GNNs, 2024 [15] | Represents link-level processes and evaluates transfer to unseen networks | Consider edge-aware inductive bias rather than flat column encoding alone |
| Graph neural networks for hydraulic predictions incorporating sensor data and physical constraints, 2025 [16] | Integrates sparse observation initialization and physical constraints | Evaluate as an optional topology-aware research track; avoid assuming reported accuracy transfers |
| Heterogeneous graph neural networks enhance pressure estimation, 2025 [17] | Distinguishes network element types rather than treating all entities identically | Typed node/link representations are preferable for a graph candidate; account for heterogeneous data |
| PhiGIP, Water Research, 2026 [18] | Physics-informed graph inference and prediction for joint global state estimation; lightweight research direction | Useful horizon: separate static state inference from forecasting, test both independently |
| Chronos open forecasting models [19] | Recent probabilistic forecasting foundation models support covariates and multi-step quantiles | Optional experimental temporal comparator only for actual ordered series, resource and license compatible; never forced into static state estimation |
| TabPFN [20] | Tabular foundation models provide another candidate family, but CPU guidance and model licensing are important | Optional small-data research track after baseline suite; local CPU limits and terms must be checked |

### 3.1 Algorithm selection by question, not hype

**Static hydraulic state inference:** fit direct pressure predictors from eligible features and, separately, reproduce the existing two-stage cascade. Compare persistence/reference where meaningful, Ridge regression, Random Forest, histogram gradient boosting, XGBoost, LightGBM/CatBoost where installation and measured performance justify them. The simplest validated model that satisfies safety and accuracy gates is the preferred default. Estimate errors per node and network, not only a global R².

**Topology-aware inference:** implement a lightweight graph model only after the benchmark has explicit network graphs and independent splits. Compare ordinary graph message passing and an edge/heterogeneous model where data supports it; treat physical-consistency objectives as hypotheses. The reference solver remains the independent verifier. A physically inspired training loss is not proof of physically valid output.

**Temporal demand/pressure forecasting:** only use actual chronologically indexed time series with an explicit forecasting horizon and past-only features. Compare naive seasonal/last-observation, linear lag regression and boosted trees, then compact TCN or attention-based candidates. Evaluate a foundation model separately if the CPU cost and license are acceptable. Do not train a temporal model on shuffled DiTEC steady-state snapshots. Calibrate empirical predictive intervals on validation blocks; report their width and coverage under distribution shift without promising unconditional guarantees.

**Offline proposal evaluation:** retain PSO as the legacy reference rather than treating it as established optimal. A purely simulated experimental comparison may evaluate reference search strategies under identical computational budgets, but independent reference-solver evaluation, input validation, and explicit failure states control acceptance. Compare the study's quality, reproducibility and resource use rather than generating recommendations for real infrastructure. No autonomous operation, SCADA integration, or controls over any physical network are in V2's scope.

## 4. V1 strengths and observed gaps

**Measured independent smoke run:** 12/12 original unit tests passed. A deterministic 120-observation synthetic smoke test also passed. With the local installed versions (XGBoost CPU 3.5.0; NumPy 2.3.5; pandas 2.2.3; scikit-learn 1.8.0), recorded RMSE was 0.6917 and R² 0.9753 for the critical-pressure synthetic regression. The existing repo documents 0.7371 RMSE and 0.9720 R² in a prior CI environment. These differences are not a documented improvement; dependency versions and environments differ. No field-network accuracy is established by either result.

| ID | Evidence from V1 | Consequence | V2 engineering remedy | Priority |
|---|---|---|---|---|
| A01 | `main.py` ~1,925 lines holds the active runtime; separate domain modules also exist; imports of `data.preprocessing`, `models.critical_pressure`, and `gui.app` directly failed with relative-import errors in the review checkout | Divergent runtime paths, hard-to-test ownership and inconsistent behavior | Installable package with explicit domain/application/infrastructure adapters; one implementation per contract; compatibility entry point | P0 |
| A02 | `train_test_split(shuffle=True)` and shuffled `KFold` in active training service | Temporal or related-sample dependence can bias test scores | Frozen chronological or group split manifest where appropriate; fold-local preprocessing; explicit scenario/group identifiers | P0 |
| A03 | Critical surrogate is conditioned on observed downstream pressure at training/test; deployed cascade consumes *predicted* downstream pressure | Individual model errors do not establish end-to-end accuracy | Evaluate direct vs cascade vs oracle-input diagnostic on identical held-out data; disclose end-to-end error | P0 |
| A04 | Optimizer's callback silently ignores non-finite critical predictions; toy regression test verified same output as no critical callback | Apparent success masks invalid evidence | Fail-closed typed validation; clear invalid/unverified state; block candidate acceptance if requisite prediction/reference evidence is missing | P0 |
| A05 | Independent WNTR simulation path exists but is not a required validation gate | Surrogate success is not hydraulic feasibility | Isolated, reference-solver verification for public benchmark analysis, explicit convergence/units/schema/failure statuses; no physical control claims | P0 |
| A06 | Historical bounds and soft pressure penalties rely on configuration defaults | Constraints and evidence may be misinterpreted | Explicit constraints defined and reviewed for each offline benchmark; no universal validity assumed; mark outputs provisional unless independently examined | P0 |
| A07 | Requirements file lists unpinned packages; synthetic scores varied between environments | Weak exact reproducibility | Lock CPU environment, lock separately optional extras, provenance for each run, record platform/version/seed | P1 |
| A08 | Only 12 narrow unit tests; no integrated GUI-to-model-to-simulation check | Unknown edge-condition behavior | Unit, integration, property, negative-input, benchmark regression and browser E2E coverage; prioritize failure modes rather than test count | P1 |
| A09 | Imputation and IQR clipping are training-local, but distance-based imputation can depend on variable scale | Reproducibility and robustness risks | Compare median/native missing-data approaches with scaled fold-local KNN; missingness report and preserved feature identity | P1 |
| A10 | Model loading uses joblib/pickle-compatible serialization | Untrusted model files may execute code | Trusted local artifacts only; manifest, hashes, explicit model versions; safe formats where compatible | P1 |
| A11 | Only tiny synthetic source evidence; no independent network-held-out protocol | Generalization, robustness, calibration not established | Public benchmark subsets with frozen manifest; multiple networks; repeated matched seeds; no operational datasets published | P0 |
| A12 | Tkinter desktop UI and static reports are difficult to audit across scenarios | Limited analysis ergonomics and accessibility | Modern responsive dashboard with data quality, experiment status, comparative plots, source links, scenario exports | P2 |

**Preserve:** automatic schema recognition, observed-target filtering, training-local preprocessing, common ML API, multioutput models, transparent metric computation, background worker intent, CSV export, reproducible smoke tests, methodology documentation, confidentiality of operational data, and the original PSO baseline/results.

## 5. Architecture Decision Record (ADR-001)

### Decision: modular monolith, isolated research workers

```
UI / Research Dashboard / CLI
          |
   Typed application API
          |
  Job orchestrator + progress + run registry
          |
 +-----------------+----------------+------------------+
 | Data contracts  | Predictor lab  | Reference solver |
 | split manifests | model registry | isolated adapter |
 | quality reports | uncertainty    | validation gate  |
 +-----------------+----------------+------------------+
          |
 Offline benchmark comparison and evidence reports
          |
 Human engineering review (no actuation)
```

**Domain:** immutable data contracts; scenario and run identity; units and finite-value validation; state transitions; model and simulator interfaces; acceptance policy. No dependencies on web/UI/ML implementation in the domain.

**Application:** orchestration, read-only analysis, run registry, progress, cancellation, artifact publication, error propagation. Long jobs must run outside the HTTP event loop. Jobs and outputs must retain identity and provenance.

**Infrastructure:** pandas/Arrow-based data adapter, deterministic split manifests, NumPy/scikit-learn/XGBoost, optional research graph adapter, WNTR/EPANET adapter, SQLite experiment metadata, Parquet/JSON-based evidence, structured logs. No always-on remote infrastructure required initially. Add Postgres or a durable queue only when concurrency or multi-user requirements are established.

**Presentation:** FastAPI + typed Pydantic contracts; Next.js/TypeScript interface, reusable accessible components, plot library, public demo configured exclusively for public synthetic/simulated data. Offline local mode is primary. Restrict upload sizes, validate content, limit compute and avoid serializing private operational data to public logs.

**Interfaces:** a prediction is not a successful research outcome unless it has valid shape, ordered feature and target identity, units, finite values, run provenance and explicit evaluation status. Independent solver results have their own convergence/error and input checks. No software endpoint writes to physical devices.

### Why not microservices first?

The current system is a single-owner local research project, not an established multi-tenant service. Microservices would add deployment complexity, distributed failure modes and resource consumption. A modular monolith with explicit dependency boundaries can later split where measured workload justifies it. It is stronger to verify the boundaries than to increase service count.

## 6. Pre-registered experiment design

1. **Dataset tracks:** legacy toy smoke (not scientific evidence); public steady-state DiTEC subsets, with a small initial CPU budget and multiple independent network groups; separate public simulated chronological series for temporal evaluation only if suitable. Clearly document source license, network split, data definition, units and scenario schema.
2. **Split freeze:** use scenario/network grouped splitting for static snapshots; temporal blocked evaluation for ordered data. Hold final test back until the complete protocol is fixed. Do not choose model, thresholds or calibrators on the final test.
3. **Model comparisons:** matched feature sets, training partitions, evaluation metrics, and prespecified computational budget. Compare simple linear and tree baselines, V1 cascade/direct alternatives, then topology-aware candidate. Report measured negative outcomes.
4. **Metrics:** RMSE, MAE, R² and per-target errors with units, per-network aggregation, upper-tail error, interval coverage and width, abstention frequency, CPU latency and memory. Do not reduce performance to one metric. Report confidence intervals with dependence-aware grouping where sample size permits.
5. **Validation:** reference-solver comparisons on public simulation workflows; compare convergence/status and numeric consistency. Clearly separate physically verified simulated states from real-world calibrated observations. Do not infer field safety from simulation success.
6. **Reproducibility:** store source versions, hashes, frozen split identifiers, seed, environment lock, model parameters, elapsed time, table outputs and exact run status. Keep raw authorized private inputs local; share only authorized public result artifacts.

### Acceptance gates (proposed)

| Gate | Criterion | Evidence required |
|---|---|---|
| G0 | Baseline preserved; reproducible 12-test suite and synthetic smoke | CI + local run, environment versions |
| G1 | Package boundaries import cleanly and one canonical implementation; invalid or missing evidence is explicitly rejected | Regression tests for known V1 failures; API and import checks |
| G2 | Held-out scenarios and network groups are disjoint by construction; no test tuning | Split audit and deterministic hashes |
| G3 | Actual matched baseline results and cascade evaluation reported | Metric tables, seed results, per-network and per-target metrics |
| G4 | Independent simulated evidence for any reported verified state; failures never mislabeled as accepted | Reference-solver check and invalid-case regression tests |
| G5 | Predictive intervals and abstention are measured and clearly scoped | Calibration, interval coverage and width on untouched data |
| G6 | Dashboard workflow and accessibility tested, including error/loading states; CPU metrics reported | API integration + browser E2E + profiling |
| G7 | All reproducible documentation, public demo limits and code/data licenses verified | README, methods, result files, manifest, CI release checks |

These are acceptance requirements, not achieved scores or promises of superiority. Include confidence and limitations explicitly if a gate cannot be met. Since V1 is trained on toy data in public CI, a numerical accuracy target should be predeclared after selecting benchmark context and error tolerances; an arbitrary R² threshold would be misleading.

## 7. Implementation sequence

**Phase 0 (this review):** compare international practices, select architecture, record verified gaps, and preregister evaluation.

**Phase 1 (foundation):** create separate development branch; retain legacy artifacts. Extract one canonical domain contract, add fail-closed finite/shape validation and regression tests, then consolidate modules and import path. Establish lock files and test entry points. Do not redesign GUI before these are stable.

**Phase 2 (data and evaluation):** implement immutable benchmark manifests, split/quality checks, matched models and evidence registry; run CPU-first public data subsets. No private data required.

**Phase 3 (scientific models):** evaluate direct versus cascade, compare tabular ensemble and topology models, calibrate empirical intervals; retain the strongest validated candidate, not necessarily newest model.

**Phase 4 (independent numerical validation):** establish public simulated verification and failure handling, reference results, reproducible proof of analysis boundaries. No real-world actuation.

**Phase 5 (product):** implement typed local API, dashboard, accessible project workflows, CPU profiling, cancellation, export and visual evidence. Test end-to-end.

**Phase 6 (release):** audit claims; deliver technical docs and comparative results, CI passed, and optional public demonstration on controlled public data. Preserve existing Git history and user privacy. Do not publish any confidential operational data or unsupported results.

## 8. Source register

1. US EPA, EPANET: https://www.epa.gov/water-research/epanet
2. OpenWaterAnalytics, EPANET: https://github.com/OpenWaterAnalytics/EPANET
3. US EPA, WNTR overview: https://usepa.github.io/WNTR/overview.html
4. WNTR hydraulics and units: https://usepa.github.io/WNTR/hydraulics.html ; https://usepa.github.io/WNTR/units.html
5. Bentley OpenFlows Water: https://www.bentley.com/en/products/openflows-water/
6. Bentley hydraulic calibration formulation: https://docs.bentley.com/LiveContent/web/OpenFlows%20Water%20-%20WaterGEMS-v2026/Help/en/topics/1481463/GUID-84481A85-9D4E-46A4-AEB3-03643EA79B44.html
7. Autodesk InfoWater Pro: https://www.autodesk.com/products/infowater-pro/overview
8. Autodesk hydraulic model calibration: https://www.autodesk.com/support/technical/article/caas/sfdcarticles/sfdcarticles/How-to-calibrate-a-hydraulic-model-in-InfoWater-Pro.html
9. OpenWaterAnalytics EPyT: https://github.com/OpenWaterAnalytics/EPyT
10. WaterBenchmarkHub: https://waterbenchmarkhub.readthedocs.io/en/latest/
11. DiTEC-WDN, Scientific Data (2025): https://doi.org/10.1038/s41597-025-06026-0
12. DiTEC dataset documentation: https://ditec-project.github.io/DiTEC_WDN_dataset/
13. Physics-Informed Graph Neural Networks for Water Distribution Systems (2024): https://arxiv.org/abs/2403.18570
14. Graph Neural Networks for Pressure Estimation in Water Distribution Systems (2024): https://doi.org/10.1029/2023WR036741
15. Towards transferable metamodels for water distribution systems with edge-based graph neural networks (2024): https://doi.org/10.1016/j.watres.2024.121933
16. Graph neural networks for hydraulic predictions in water distribution networks: incorporating sensor data and physical constraints (2025): https://www.sciencedirect.com/science/article/pii/S2589914725001471
17. Heterogeneous graph neural networks enhance pressure estimation in water distribution networks (2025): https://www.sciencedirect.com/science/article/pii/S0043135425007511
18. Physics-informed graph inference and prediction for global state estimation in water distribution networks (2026): https://www.sciencedirect.com/science/article/pii/S0043135426010651
19. Amazon Science, Chronos forecasting official repository: https://github.com/amazon-science/chronos-forecasting
20. Prior Labs, TabPFN official repository: https://github.com/PriorLabs/TabPFN
21. scikit-learn group and time-aware cross-validation: https://scikit-learn.org/stable/modules/cross_validation.html
22. V1 source and documented results: https://github.com/mahmmooudian/water-network-ai-analyzer ; https://github.com/mahmmooudian/water-network-ai-analyzer/tree/main/results ; https://github.com/mahmmooudian/water-network-ai-analyzer/actions/runs/49371579517

**Scope declaration:** This review and future implementation focus on engineering research, legitimate pressure estimation, quality validation and decision support in controlled/offline public simulated benchmark environments. Do not include real infrastructure access, autonomous equipment commands, sensitive topology disclosure, or claims of operational certification.

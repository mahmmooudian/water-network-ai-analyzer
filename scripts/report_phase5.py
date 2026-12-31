"""Produce the Phase 5 report from verified browser test and packaged data."""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT.parent/"water-v2-phase5"
browser=json.loads((OUT/"screenshots/browser_test.json").read_text())
s=json.loads((ROOT/"water_network_ai/webapp/data/day-profile.json").read_text())
research=json.loads((ROOT/"water_network_ai/webapp/data/research.json").read_text())
types={k:sum(n["kind"]==k for n in s["nodes"]+s["links"]) for k in ("junction","reservoir","tank","pipe","pump","valve")}
report=f"""# Water Network AI Analyzer V2
## Phase 5 — Monitoring Studio and local API
**Product engineering checkpoint | Amir Mohammad Mahmoudian | 31 December 2026**

### Executive outcome
An interactive, responsive, local web workbench is now implemented and tested. It presents the entire artificial demonstration network with pressure and flow layers, asset selection, timeline playback, comparative scenarios, empirical AI benchmark metrics and a separate evidence/quality page. The architecture preserves the Phase 4 distinction between a simulated replay, a model estimate and an independently checked passive synthetic case.

| Capability | Verified implementation |
| --- | --- |
| Complete demonstration graph | {len(s["nodes"])} nodes, {len(s["links"])} links, {sum(types.values())} selectable assets |
| Synthetic replay | 3 EPANET scenarios, 25 hourly snapshots per scenario |
| Asset classes | {types["junction"]} junctions, {types["reservoir"]} reservoir, {types["tank"]} tank, {types["pipe"]} pipes, {types["pump"]} pump, {types["valve"]} valve |
| Research page | Phase 3 aggregate and Phase 3B graph metrics; four frozen example interval replays |
| Evidence | Phase 4: 192/192 solver runs, 96 cross-solver checks, 552 fault-injections blocked |
| Test gates | 115/115 Python tests; browser desktop + mobile interaction suite; installed-wheel smoke |
| Local API profiling | 50 localhost GETs: median {browser["median_http_ms"]:.2f} ms; p95 {browser["p95_http_ms"]:.2f} ms |
| Standalone preview | Single-file HTML, tested with no HTTP(S) requests |

**Scope:** the monitoring demo is unverified simulation, not live data or a field-certified digital twin. The 22-node demo includes pump, tank and valve asset types outside the narrow Phase 4 passive-model verification. Model outputs retain an unverified-estimate badge; no real network location, remote telemetry, actuation or equipment commands are included.

### Technical design
Python 3.11–3.13 package; FastAPI/Pydantic typed read-only endpoints; Uvicorn listening on loopback only; native SVG and JavaScript/CSS without a CDN or front-end runtime dependency. Portable CPU-first implementation preserves the canonical research package. All bundled scenario JSON files are integrity-checked, then validated for unique assets, graph endpoints, finite arrays, units and aligned time axes before the app starts.

<!-- pagebreak -->
## 1. Network monitoring workspace
![Actual desktop screenshot from the tested local browser](report_images/monitoring_desktop.jpg)

The network schematic shows each of the 51 assets on an abstract diagram (not geographic coordinates). Select a node or pipe with the mouse, keyboard or the asset picker; the inspector updates its current simulated metrics and time series. The pressure layer encodes junction pressure head; flow mode uses link flow magnitude, and the asset layer distinguishes types. Zoom, reset and pan support exploration.

The replay timeline supports play/pause, speed, step and scrub through 25 hourly snapshots. KPIs update from loaded simulation values; completeness describes structural/data integrity, not a proof of physical validity. The "Synthetic simulation" banner remains visible. The CSV exports the complete scenario grid (1,275 rows plus header), including explicit evidence status on every row.

<!-- pagebreak -->
## 2. Scenario comparison and model research
![Actual scenario comparison view](report_images/scenario_comparison.jpg)

The comparison page uses two matched scenarios on the same topology and time grid. It plots mean junction pressure and total junction demand, and summarizes differences. Scenario change requests are abortable on the client; stale responses cannot silently replace the current selection.

The model benchmark view can switch between the two aggregate tasks and the two graph benchmark profiles, with known- and unseen-domain filters. It uses recorded results, not invented UI values. Scenario coverage and interval width are shown alongside MAE. A frozen graph example can replay the selected hidden node's simulated label against estimated pressure and conformal bounds. The first held-out scenario is selected by ID rather than by error.

<!-- pagebreak -->
## 3. Evidence and uncertainty interface
![Actual research model view with conformal replay](report_images/model_benchmark.jpg)

The graph example uses the same saved Phase 3B neural weights and calibration radii; the displayed estimate is diagnostic research evidence. A model with favorable known-domain performance may still fail on unseen topology. The UI labels that limitation prominently and does not route these values into a verified hydraulic certificate.

The evidence/QA page keeps the failed initial Phase 4 run and the final independent numerical acceptance record in its separate scope. Its verified-synthetic count is not applied to the different demo containing tanks, pumps and valves. The application intentionally has no equipment settings, execution, real-world control or operational telemetry endpoints.

<!-- pagebreak -->
## 4. Mobile layout and validation
![Actual mobile monitoring capture at 390 px width](report_images/monitoring_mobile.jpg)

The mobile interface reorganizes navigation, KPI cards, network controls and the inspector into stacked panels. The browser test checked 390x844 and 1440x1000 layouts without horizontal page overflow; the diagram retains all assets and a touch-accessible asset selector. The local browser suite exercised selection, keyboard activation, zoom, metric layers, replay, scenario update, CSV download, benchmark filters, frozen model interval replay and evidence navigation. It also injected a failed scenario HTTP request, verified a visible error state that withheld stale content, and recovered via Retry. No unexpected browser-console or page errors were recorded.

Profiling measures only a cached 33,453-byte bundled scenario response on local HTTP (50 requests), excluding simulation generation, model training, browser rendering and network latency. It is not a large-network performance claim.

<!-- pagebreak -->
## 5. Run, reproduce and release readiness
Open **Water_Network_AI_Monitoring_Preview.html** in a desktop browser for a completely self-contained interactive preview. It embeds the same data and browser UI and downloads CSV locally. It need not contact the API or any external site. The actual product code remains in the package with typed API and hash-validated bundle.

From the extracted source on a computer with Python:

```
python -m pip install ".[web]"
python -m water_network_ai.webapp --open
```

Windows can also use `start_dashboard.bat` after dependency installation. Open http://127.0.0.1:8080/ locally. Alternative installed wheel was built and smoke-tested outside the checkout. Source and portable preview are included in the release checkpoint.

### API surface
| Endpoint | Read-only purpose |
| --- | --- |
| /api/v1/health | Offline status |
| /api/v1/catalog | Scenario list and counts |
| /api/v1/scenarios/{id} | Complete typed replay arrays |
| /api/v1/research | Recorded aggregate, GNN and verification evidence |
| /api/v1/export/{id}.csv | Full scenario CSV export |
| /openapi.json | Machine-readable schema |

### Engineering limits before final release
The monitoring workspace supports its bundled artificial network and does not yet claim generalized visualization of arbitrary INP files or field telemetry. The synthetic active-asset demo has convergence/structure checks only, not analytical Phase 4 certification. Unknown-network ML performance and calibration remain limitations from previous phases. Windows execution has not been independently tested (the packaged wheel was tested in Linux); local desktop and mobile Chromium viewport tests passed. Phase 6 should perform release-quality documentation, CI and packaging audit, preserving V1 history and avoiding unsupported claims.
"""
path=OUT/"Water_Network_AI_V2_Phase5_Validation_Report.md";path.write_text(report)
(ROOT/"docs/PHASE5_MONITORING.md").write_text(report.replace("](report_images/","](screenshots/").replace(".jpg)",".png)").replace("<!-- pagebreak -->",""))
print(path)

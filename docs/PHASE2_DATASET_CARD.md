# Phase 2 dataset card: DiTEC aggregate pressure

## Source and license

Truong, H., Tello, A., Lazovik, A., and Degeler, V. (2025), *DiTEC-WDN: A Large-Scale Dataset of Hydraulic Scenarios across Multiple Water Distribution Networks*, Scientific Data 12, 1733.
DOI: https://doi.org/10.1038/s41597-025-06026-0

Dataset: https://huggingface.co/datasets/rugds/ditec-wdn
Pinned revision: `9a30ccd6309c03f524c0a4b5f5e6eb10b8b577c9`
License: CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).

The source authors describe data as simulation-generated; hydraulic parameters were resynthesized rather than taken from operating networks. Their scenarios are independent configurations, with temporally related hourly snapshots within each scenario. The Phase 2 subset uses three 24-hour public datasets. Pressure-head reporting follows the source study's meter convention and WNTR's SI pressure-head units (https://usepa.github.io/WNTR/units.html).

## Derived artifact and changes

The raw pressure parquet resources are fetched using the pinned URLs, exact byte sizes, and SHA-256 in `protocol/phase2_sources.json`. Raw pressure matrices, individual node identifiers, coordinates, topology, and network configuration metadata are not redistributed. Junction identifiers from source metadata are used only in memory to establish an explicit and reproducible observed/held-out partition. The shipped derived data comprises aggregate pressure features, aggregate labels, public simulated benchmark names, scenario IDs and step indices. No actual operational data is included.

### State reconstruction

For each source network, choose ceil(0.2 × junction count) observed junctions using a stable hash of the predefined seed, public benchmark name and junction identifier; no pressure value enters selection. The hidden set is the exact complement. Every snapshot is represented using the observed mean, standard deviation, 10th percentile, median and 90th percentile. The label is the **mean of the hidden junction pressures**, not each junction's pressure. The naive reference is the observed-junction mean.

### Temporal forecasting

Within each independent simulated scenario, compute the mean across all junctions. With six prior hourly observations available, predict the next-hour aggregate using t−1, t−2, t−4, t−6, and the mean and standard deviation of the preceding six hours. The reference repeats the last observed aggregate. This assumes historical network aggregate is observed; it does not estimate an unmonitored individual junction. At no point is a scenario ID interpreted as calendar time. The target time is strictly after the latest feature time; windows cannot cross a scenario boundary.

For storage, derived numerics are converted from float64 to float32 and written as Zstandard-compressed parquet. Metrics are evaluated in float64. Source values are audited in float64 before conversion.

## Quality and split

- 3 public simulated networks; 1,000 scenarios per network; 24 hourly pressure snapshots per scenario.
- 72,000 snapshots and 54,000 six-history, one-hour-ahead forecast windows.
- 28,440,000 junction-pressure values checked; no NaN, infinity, duplicate scenario/time keys or exact duplicate full pressure snapshots across scenarios in this subset.
- Every scenario has every expected index from 0 through 23.
- For each network, 600/150/150/100 scenario groups are assigned train/validation/test/locked reserve with a deterministic seed and content-independent group hashing. Assignment manifest is checksummed. All rows belonging to one scenario remain together.
- For leave-network-out, one network is omitted entirely from fitting and validation, and the held network's designated 150 test scenarios are assessed. Its other scenario groups are not used in that fold.
- Reserve aggregate rows exist in the reproducible local preparation output but are excluded from all Phase 2 evaluations and from the separately delivered benchmark data archive. They are not a replacement for a genuinely new network in independent future validation.

## Limits and appropriate use

The 3 networks are a small, resource-bounded subset of a much larger 36-network corpus. Two KY networks arise from the same broader benchmark family; results are not representative of all network distributions. Simulated head distributions, static inputs, and sensor aggregates differ across networks. Both tasks predict aggregate quantities; neither establishes node-level error, field validity, hydraulic feasibility of settings, or operational control. No model is authorized to actuate anything.

## Attribution of derived data

This aggregate table was created for Water Network AI Analyzer V2 from DiTEC-WDN under CC BY 4.0 and is a modified derivative consisting of selected pressure summaries and labels. Attribute the original authors and DOI above. The project code retains its separate repository license. The derived parquet files are reproduced with the source manifest and preparation command. No new claim is made over the underlying DiTEC dataset.

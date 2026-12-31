# Field evidence: remaining research gate

No field telemetry is bundled or analyzed by this project. The DiTEC-WDN
source paper explicitly describes synthetic simulation data and the constraints
on sharing real distribution-network models:
https://doi.org/10.1038/s41597-025-06026-0.
A published field-pressure methodology reports that the underlying measurements
are available on request (https://doi.org/10.1016/j.wri.2024.100255); it is not an
open, matched reconstruction ground-truth source for this study. No request to
a utility or author was sent.

A credible next validation needs authorized, offline, anonymized aggregate
field targets and independently produced predictions, with a frozen evaluation
plan and multiple independent time groups. Do not send or publish network
coordinates, device identifiers, individual-node readings, topology, real-time
timestamps, control settings or credentials. The research owner should retain
the original measurements privately. This aggregate-only test cannot certify
node-level reconstruction or operational safety.

The optional private evaluation utility accepts exactly:

    evaluation_group,relative_step,actual_m,reference_m,estimate_m,lower_m,upper_m

Group IDs must be pseudonyms of the form G-0001; relative steps nonnegative
integers. No dates or identifiers from the field. All columns refer to aggregate
pressure-head targets and estimates in metres. Use only independent,
authorized offline evaluation groups, not data used to fit or calibrate the
model. The evaluator checks finite values, uniqueness, shape and interval
ordering and outputs only equal-group macro MAE/RMSE, descriptive paired
bootstrap and simultaneous group coverage. Source permission, independence,
group choice and legitimate field context still require human review.

    python -m water_network_ai.benchmark.field_evidence authorized_aggregate.csv --authorized-aggregate-research --output private_summary.json

No field data are available for this project now, so the new evaluator is
tested solely using invented fixtures. Do not imply its existence is evidence of
field performance.

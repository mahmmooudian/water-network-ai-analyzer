"""Read recorded fixed-policy qualification evidence for the local UI."""
from pathlib import Path
import csv
ROOT=Path(__file__).resolve().parents[2]
def summarize(root=ROOT):
    d=root/"results/rc3_confirmatory"
    def rows(path):
        with path.open(newline="") as f:return list(csv.DictReader(f))
    coverage={float(x["noise"]):x for x in rows(d/"interval_statistics.csv")}
    records=[]
    for r in rows(d/"paired_graph_statistics.csv"):
        c=coverage[float(r["noise"])]
        records.append(dict(noise_m=float(r["noise"]),graphs=int(r["graphs"]),wins=int(r["wins"]),losses=int(r["losses"]),ties=int(r["ties"]),harmonic_mae=float(r["harmonic_mae"]),selected_mae=float(r["selected_mae"]),holm_p=float(r["holm_p"]),adaptive_graph_coverage=float(c["adaptive_graph_coverage"]),adaptive_scenario_coverage=float(c["adaptive_scenario_coverage"]),adaptive_width_m=float(c["adaptive_width_m"])))
    return records

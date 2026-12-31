"""Summarize recorded, independent synthetic trials and paired diagnostics."""
from pathlib import Path
import csv
import itertools
import math
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
TRIALS=("hardening","hardening_robust","hardening_declared")

def summarize(root=ROOT):
    records=[]
    for trial in TRIALS:
        frame=pd.read_csv(root/"results"/trial/"macro_summary.csv")
        for row in frame.to_dict("records"):
            s=row.get("supported_coverage")
            records.append(dict(trial=trial,noise_m=float(row["noise"]),harmonic_mae=float(row["harmonic_mae"]),selected_mae=float(row["selected_mae"]),fixed_coverage=float(row["fixed_coverage"]),adaptive_coverage=float(row["adaptive_coverage"]),fixed_width=float(row["fixed_width"]),adaptive_width=float(row["adaptive_width"]),support_rate=float(row["support_rate"]),supported_coverage=float(s) if s is not None and math.isfinite(s) else None))
    return records

def paired(root=ROOT):
    """Descriptive bootstrap at graph level and exact paired sign flips."""
    frame=pd.read_csv(root/"results/hardening_declared/blind_scenario_metrics.csv")
    g=frame.groupby(["noise","graph"])[["harmonic_mae","selected_mae"]].mean().reset_index()
    rng=np.random.default_rng(17231);rows=[]
    for noise,v in g.groupby("noise"):
        diff=(v.selected_mae-v.harmonic_mae).to_numpy()
        draws=diff[rng.integers(len(diff),size=(20000,len(diff)))].mean(1)
        observed=abs(diff.mean())
        candidates=[abs((diff*np.array(s)).mean()) for s in itertools.product((-1,1),repeat=len(diff))]
        p=float(np.mean(np.array(candidates)>=observed-1e-15))
        rows.append(dict(noise=float(noise),graph_groups=len(diff),mean_delta_m=float(diff.mean()),ci_low=float(np.quantile(draws,.025)),ci_high=float(np.quantile(draws,.975)),signflip_p=p))
    # Holm across the two noisy comparisons; zero-noise is identical by design.
    comparison=[r for r in rows if r["noise"]>0];ranked=sorted(comparison,key=lambda r:r["signflip_p"]);prev=0.
    for i,r in enumerate(ranked):
        prev=max(prev,min(1.,r["signflip_p"]*(len(ranked)-i)));r["holm_p"]=prev
    for r in rows:r.setdefault("holm_p",1.)
    return rows

if __name__=="__main__":
    path=ROOT/"results/hardening_declared/paired_graph_diagnostics.csv"
    items=paired()
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(items[0]),lineterminator="\n");writer.writeheader();writer.writerows(items)
    print(pd.DataFrame(items).to_string(index=False))

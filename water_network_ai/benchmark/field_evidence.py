"""Private aggregate-only validation of authorized, offline research predictions.

No location, topology, sensor identifiers, time stamps, network commands,
or individual-node analysis. The output never contains individual records.
"""
import argparse
import csv
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd
COLUMNS=("evaluation_group","relative_step","actual_m","reference_m","estimate_m","lower_m","upper_m")

def evaluate_aggregate_records(path):
    with Path(path).open(newline="",encoding="utf-8") as f:
        reader=csv.DictReader(f)
        if tuple(reader.fieldnames or ())!=COLUMNS:raise ValueError("Use only the exact anonymized aggregate research schema")
        rows=list(reader)
    if not rows:raise ValueError("Empty evidence")
    if any(set(r)!=set(COLUMNS) or any(v is None for v in r.values()) for r in rows):raise ValueError("Unexpected row shape")
    table=pd.DataFrame(rows)
    # Deliberately restrict group IDs to random pseudonyms and relative indices.
    if not table.evaluation_group.map(lambda x:bool(re.fullmatch(r"G-[0-9]{4,8}",x or ""))).all():raise ValueError("Use anonymous G-numbers only")
    numeric=table[list(COLUMNS[1:])].apply(pd.to_numeric,errors="raise")
    if not np.isfinite(numeric.to_numpy(float)).all():raise ValueError("Nonfinite data")
    if not ((numeric.relative_step>=0)&(numeric.relative_step==numeric.relative_step.astype(int))).all():raise ValueError("Use nonnegative relative integer steps, no dates")
    table[list(COLUMNS[1:])]=numeric
    if table.duplicated(["evaluation_group","relative_step"]).any():raise ValueError("Duplicate evaluation rows")
    if not ((table.lower_m<=table.estimate_m)&(table.estimate_m<=table.upper_m)).all():raise ValueError("Invalid prediction interval")
    groups=[]
    for _,g in table.groupby("evaluation_group"):
        err=np.abs(g.estimate_m-g.actual_m);ref=np.abs(g.reference_m-g.actual_m)
        groups.append((float(err.mean()),float(ref.mean()),float(np.mean(err**2)),float(((g.actual_m>=g.lower_m)&(g.actual_m<=g.upper_m)).all()),float((g.upper_m-g.lower_m).mean())))
    a=np.array(groups);count=len(a);diff=a[:,0]-a[:,1];rng=np.random.default_rng(847)
    boot=diff[rng.integers(count,size=(10000,count))].mean(1) if count>=2 else None
    return {"scope":"Authorized anonymized aggregate evaluation; source authorization not established by schema; no field certification","groups":count,"records":len(table),"estimate_macro_mae_m":float(a[:,0].mean()),"reference_macro_mae_m":float(a[:,1].mean()),"macro_rmse_m":float(np.sqrt(a[:,2].mean())),"paired_macro_delta_m":float(diff.mean()),"descriptive_group_bootstrap_95ci_m":[float(x) for x in np.quantile(boot,[.025,.975])] if boot is not None else None,"group_simultaneous_coverage":float(a[:,3].mean()),"average_width_m":float(a[:,4].mean())}

if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("csv",type=Path);a.add_argument("--output",type=Path);a.add_argument("--authorized-aggregate-research",action="store_true",help="Confirm data is authorized and contains only anonymized aggregate research values.")
    v=a.parse_args()
    if not v.authorized_aggregate_research:a.error("Confirm authorization before reading the supplied file.")
    text=json.dumps(evaluate_aggregate_records(v.csv),indent=2,allow_nan=False)
    if v.output:v.output.write_text(text+"\n")
    print(text)

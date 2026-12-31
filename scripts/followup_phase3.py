"""Follow-up after ky10 anomaly: freeze unchanged policy, audit second unseen network."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from water_network_ai.benchmark.manifests import read_json,write_json,sha256_file
from water_network_ai.benchmark.phase3 import prepare_external,load_external,load_reserve,fit_family,coverage
from water_network_ai.benchmark.evaluate import load_benchmark,metrics
from water_network_ai.benchmark.support import SupportEnvelope
ROOT=Path(__file__).resolve().parents[1];R=ROOT/"results/phase3"
def main():
    a=argparse.ArgumentParser();a.add_argument("--raw",type=Path,required=True);args=a.parse_args()
    p=read_json(ROOT/"protocol/phase3_followup.json");p2=read_json(ROOT/"protocol/phase2.json")
    frozen=R/"frozen_selection.json"
    if sha256_file(frozen)!=p["original_frozen_selection_sha256"]:raise ValueError("Original frozen protocol changed")
    freeze=read_json(frozen)
    out=ROOT/"benchmarks/phase3/followup"
    out.mkdir(parents=True,exist_ok=True)
    sources=out/"source.json";write_json(sources,[p["source"]])
    prepare_external(args.raw,out,p2,sources)
    rows=[];support_rows=[];bounds=[]
    for track,cfg in p2["tracks"].items():
        base=ROOT/"benchmarks/phase2";frame=load_benchmark(base,track,p2);train=frame[frame.partition=="train"]
        envelope=SupportEnvelope.fit(train,cfg["features"])
        for col,lo,hi in zip(cfg["features"],envelope.lower,envelope.upper):bounds.append(dict(track=track,feature=col,lower=lo,upper=hi))
        f=next(x for x in freeze["selection"] if x["track"]==track and x["fold"]=="external")
        if f["candidate"]!="reference@0":raise ValueError("Follow-up requires original reference policy")
        external=load_external(out,track,p2,{"external_network":p["new_network"]})
        original=load_external(ROOT/"benchmarks/phase3",track,p2,{"external_network":"ky10_1GB_24H"})
        reserve=load_reserve(base,track,p2)
        for name,g in (("known_reserve",reserve),("ky10_original",original),("d-town_followup",external)):
            accepted=envelope.accepts(g[cfg["features"]].to_numpy(float))
            z=g[["network","scenario_id"]].copy();z["accepted"]=accepted
            scenario=z.groupby(["network","scenario_id"]).accepted.all()
            group_support=float(scenario.mean());row_support=float(accepted.mean())
            y=g[cfg["target"]].to_numpy(float)
            support_rows.append(dict(track=track,partition=name,row_acceptance=row_support,scenario_acceptance=group_support,rows=len(g),groups=len(scenario),target_min=float(y.min()),target_median=float(np.median(y)),target_max=float(y.max()),reference_median=float(g[cfg["reference"]].median())))
            if name=="d-town_followup":
                r=g[cfg["reference"]].to_numpy(float)
                model=fit_family(train,cfg,"direct_histgb" if track=="state" else "direct_ridge",[42,43,44])
                for label,pred in (("selected",r),("phase2_family",model.predict(g))):
                    q=max(f["radii"][label].values());rad=np.full(len(g),q)
                    rows.append(dict(track=track,network=p["new_network"],variant=label,**metrics(y,pred),**coverage(g,y,pred,rad,.10)))
    pd.DataFrame(rows).to_csv(R/"followup_metrics.csv",index=False,float_format="%.9g")
    pd.DataFrame(support_rows).to_csv(R/"support_diagnostics.csv",index=False,float_format="%.9g")
    pd.DataFrame(bounds).to_csv(R/"support_bounds.csv",index=False,float_format="%.9g")
    print(pd.DataFrame(rows).to_string(index=False));print(pd.DataFrame(support_rows).to_string(index=False))
if __name__=="__main__":main()

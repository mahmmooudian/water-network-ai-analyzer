"""Fixed RC2 policy, larger independent synthetic graph confirmation."""
from __future__ import annotations
import argparse
import math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from .hardening import dataset, generate, ROOT
from .hardening_robust import estimator,metrics,scale
from .phase3 import conformity_q
from .manifests import read_json,write_json,canonical_hash,sha256_file

PFILE=ROOT/"protocol/rc3_confirmatory.json"
BASE=ROOT/"benchmarks/rc3_confirmatory";OUT=ROOT/"results/rc3_confirmatory"
def key(x):return f"{x:g}"
def family(p,noise):
    if noise not in p["noise_m"]:raise ValueError("Declared synthetic noise level not registered")
    return p["fixed_policy"][key(noise)]

def freeze(p,base,out):
    if (out/"freeze.json").exists() or (base/"blind"/"manifest.json").exists():raise ValueError("Freeze must precede blind generation")
    qs={};records=[]
    for noise in p["noise_m"]:
        for item in dataset(p,base,"calibration",noise):
            mae,m,q=metrics(item,estimator(item,family(p,noise)))
            records.append(dict(graph=item["graph"],noise=noise,fraction=item["fraction"],scenario=item["scenario"],mae=mae,max_error=m,max_normalized=q))
    df=pd.DataFrame(records)
    groups=df.groupby(["noise","graph"]).agg(max_error=("max_error","max"),max_normalized=("max_normalized","max")).reset_index()
    for noise,v in groups.groupby("noise"):
        q1=conformity_q(v.max_error.to_numpy(),p["alpha"]);q2=conformity_q(v.max_normalized.to_numpy(),p["alpha"])
        qs[key(noise)]={"fixed":q1,"adaptive":q2,"calibration_graphs":len(v),"rank":math.ceil((len(v)+1)*(1-p["alpha"]))}
    out.mkdir(parents=True,exist_ok=True);df.to_csv(out/"calibration_scenarios.csv",index=False);groups.to_csv(out/"calibration_graphs.csv",index=False)
    f={"protocol_hash":canonical_hash(p),"calibration_manifest_hash":sha256_file(base/"calibration"/"manifest.json"),"calibration_rows_hash":sha256_file(out/"calibration_scenarios.csv"),"fixed_policy":p["fixed_policy"],"quantiles":qs,"scope":p["scope"]}
    write_json(out/"freeze.json",f);print("FROZEN",qs,flush=True)

def paired_stats(frame):
    graphs=frame.groupby(["noise","graph"])[["harmonic_mae","selected_mae"]].mean().reset_index()
    rng=np.random.default_rng(721304);rows=[]
    for noise,v in graphs.groupby("noise"):
        d=(v.selected_mae-v.harmonic_mae).to_numpy();nz=d[np.abs(d)>1e-14];wins=int((nz<0).sum());losses=int((nz>0).sum())
        pval=binomtest(wins,len(nz),.5).pvalue if len(nz) else 1.
        samples=d[rng.integers(len(d),size=(20000,len(d)))].mean(1)
        base=float(v.harmonic_mae.mean());sel=float(v.selected_mae.mean())
        rows.append(dict(noise=float(noise),graphs=len(d),wins=wins,losses=losses,ties=len(d)-len(nz),harmonic_mae=base,selected_mae=sel,relative_improvement_pct=100*(1-sel/base) if base else 0.,mean_delta_m=float(d.mean()),ci_low=float(np.quantile(samples,.025)),ci_high=float(np.quantile(samples,.975)),sign_p=pval))
    ordered=sorted([r for r in rows if r["noise"]>0],key=lambda r:r["sign_p"]);prev=0.
    for i,r in enumerate(ordered):prev=max(prev,min(1.,r["sign_p"]*(len(ordered)-i)));r["holm_p"]=prev;r["significant_improvement"]=bool(prev<.05 and r["mean_delta_m"]<0)
    for r in rows:r.setdefault("holm_p",1.);r.setdefault("significant_improvement",False)
    return pd.DataFrame(rows)

def interval_stats(frame):
    graphs=frame.groupby(["noise","graph"]).agg(fixed_graph_covered=("fixed_covered","all"),adaptive_graph_covered=("adaptive_covered","all")).reset_index()
    rows=[]
    for noise,f in frame.groupby("noise"):
        g=graphs[graphs.noise==noise];n=len(g);success=int(g.adaptive_graph_covered.sum())
        ci=binomtest(success,n).proportion_ci(confidence_level=.95,method="exact")
        rows.append(dict(noise=float(noise),graph_count=n,adaptive_graph_success=success,fixed_graph_coverage=float(g.fixed_graph_covered.mean()),adaptive_graph_coverage=float(g.adaptive_graph_covered.mean()),graph_ci_low=float(ci.low),graph_ci_high=float(ci.high),fixed_scenario_coverage=float(f.fixed_covered.mean()),adaptive_scenario_coverage=float(f.adaptive_covered.mean()),fixed_width_m=float(f.fixed_width.mean()),adaptive_width_m=float(f.adaptive_width.mean())))
    return pd.DataFrame(rows)

def evaluate(p,base,out):
    f=read_json(out/"freeze.json")
    if canonical_hash(p)!=f["protocol_hash"] or sha256_file(base/"calibration"/"manifest.json")!=f["calibration_manifest_hash"] or sha256_file(out/"calibration_scenarios.csv")!=f["calibration_rows_hash"] or f["fixed_policy"]!=p["fixed_policy"]:raise ValueError("Freeze integrity failure")
    records=[]
    for noise in p["noise_m"]:
        cut=f["quantiles"][key(noise)]
        for item in dataset(p,base,"blind",noise):
            selected=estimator(item,family(p,noise));base_mae,_,_=metrics(item,item["harm"]);mae,m,q=metrics(item,selected)
            records.append(dict(graph=item["graph"],family=item["kind"],n=len(item["mask"]),scenario=item["scenario"],fraction=item["fraction"],noise=noise,estimator=family(p,noise),harmonic_mae=base_mae,selected_mae=mae,fixed_covered=m<=cut["fixed"],adaptive_covered=q<=cut["adaptive"],fixed_width=2*cut["fixed"],adaptive_width=float(2*cut["adaptive"]*scale(item).mean())))
    frame=pd.DataFrame(records);frame.to_csv(out/"blind_scenarios.csv",index=False)
    stats=paired_stats(frame);stats.to_csv(out/"paired_graph_statistics.csv",index=False)
    intervals=interval_stats(frame);intervals.to_csv(out/"interval_statistics.csv",index=False)
    print(stats.to_string(index=False),flush=True);print(intervals.to_string(index=False),flush=True)
    files=("calibration_scenarios.csv","calibration_graphs.csv","blind_scenarios.csv","paired_graph_statistics.csv","interval_statistics.csv")
    write_json(out/"run_manifest.json",{"freeze_sha256":sha256_file(out/"freeze.json"),"blind_manifest_sha256":sha256_file(base/"blind"/"manifest.json"),"files":{k:sha256_file(out/k) for k in files},"blind_graph_count":len(p["graphs"]["blind"]),"blind_scenario_count":len(p["graphs"]["blind"])*p["scenarios_per_graph"],"paired_cells":len(frame),"scope":p["scope"]})

def main():
    a=argparse.ArgumentParser();a.add_argument("action",choices=["calibrate-data","freeze","blind-data","evaluate"]);a.add_argument("--protocol",type=Path,default=PFILE);a.add_argument("--base",type=Path,default=BASE);a.add_argument("--out",type=Path,default=OUT);v=a.parse_args();p=read_json(v.protocol)
    if v.action=="calibrate-data":generate(p,v.base,["calibration"])
    elif v.action=="freeze":freeze(p,v.base,v.out)
    elif v.action=="blind-data":
        if not (v.out/"freeze.json").exists():raise ValueError("Freeze before blind generation")
        generate(p,v.base,["blind"])
    else:evaluate(p,v.base,v.out)
if __name__=="__main__":main()

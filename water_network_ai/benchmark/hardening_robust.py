"""Fresh confirmation of noise-aware abstract graph smoothing. No operational use."""
from __future__ import annotations
import argparse
from pathlib import Path
import time
import numpy as np
import pandas as pd
from .hardening import dataset,generate,laplacian,make_graph,conditional,ROOT
from .phase3 import conformity_q
from .manifests import read_json,write_json,sha256_file,canonical_hash

PFILE=ROOT/"protocol/hardening_robust.json";BASE=ROOT/"benchmarks/hardening_robust";OUT=ROOT/"results/hardening_robust"

def soft(a,z,obs,mask,order,tau,mu):
    """Regularized graph smoother with soft observed anchors and robust center."""
    a=np.asarray(a,float);z=np.asarray(z,float);mask=np.asarray(mask,bool);obs=np.asarray(obs,float)
    if not mask.any() or mask.all() or obs.ndim!=2 or obs.shape[1]!=len(z) or not np.isfinite(obs[:,mask]).all():raise ValueError("Invalid observations")
    if a.shape!=(len(z),len(z)) or not np.isfinite(a).all() or np.any(a<0) or not np.allclose(a,a.T) or np.any(np.diag(a)) or order not in (1,2) or not np.isfinite([tau,mu]).all() or tau<=0 or mu<=0:raise ValueError("Invalid graph or coefficients")
    L=laplacian(a)/max(float(a.sum(1).mean()),1e-8);Q=L+tau*np.eye(len(z))
    if order==2:Q=Q@Q
    Q=Q+mu*np.diag(mask.astype(float))
    head=obs[:,mask]+z[mask];center=np.median(head,axis=1,keepdims=True)
    rhs=np.zeros_like(obs);rhs[:,mask]=mu*(head-center)
    pred=np.linalg.solve(Q,rhs.T).T+center-z
    pred[:,mask]=obs[:,mask]
    if not np.isfinite(pred).all():raise ValueError("Nonfinite estimate")
    return pred

def estimator(item,family):
    if family=="harmonic":return item["harm"]
    if family in ("head-mean","head-median"):
        head=item["obs"][:,item["mask"]]+item["z"][item["mask"]]
        center=np.mean(head,axis=1) if family=="head-mean" else np.median(head,axis=1)
        pred=center[:,None]-item["z"]
        return np.where(item["mask"],item["obs"],pred)
    if family.startswith("soft-"):
        _,o,tau,mu=family.split("-")
        return soft(item["a"],item["z"],item["obs"],item["mask"],int(o),float(tau),float(mu))
    raise ValueError("Unknown estimator")

def spread(item):
    return float(np.mean(np.std(item["obs"][:,item["mask"]]+item["z"][item["mask"]],axis=1)))

def cls(item,threshold,noise=0.,mode="inferred"):
    if mode=="declared":
        if noise not in (0.,.25,.75):raise ValueError("Unknown declared synthetic noise level")
        return f"sigma-{noise:g}"
    if mode!="inferred":raise ValueError("Unknown classification mode")
    return "quiet" if spread(item)<=threshold else "dispersed"
def names(p):return ["harmonic","head-mean","head-median"]+[f"soft-{o}-{tau}-{mu}" for o,tau,mu in p["soft_candidates"]]
def scale(item):
    head=item["obs"][:,item["mask"]]+item["z"][item["mask"]];sd=np.std(head,axis=1,keepdims=True)
    # The observed-only factor scales with measurement spread and graph uncertainty.
    return np.maximum(.025,sd/np.sqrt(head.shape[1]))*(1+item["scales"]/np.maximum(.10,sd))
def metrics(item,pred):
    err=np.abs(pred[:,~item["mask"]]-item["target"][:,~item["mask"]])
    return float(err.mean()),float(err.max()),float((err/scale(item)).max())

def freeze(p,base,out):
    if (out/"freeze.json").exists() or (base/"blind"/"manifest.json").exists():raise ValueError("Freeze must precede blind generation")
    threshold=float(np.quantile([spread(x) for x in dataset(p,base,"train")],p["clean_spread_quantile"]))
    selection=[]
    for noise in p["noise_m"]:
        for item in dataset(p,base,"selection",noise):
            for fam in names(p):
                mae,_,_=metrics(item,estimator(item,fam))
                selection.append(dict(graph=item["graph"],noise=noise,scenario=item["scenario"],fraction=item["fraction"],inferred_class=cls(item,threshold,noise,p.get("classification","inferred")),family=fam,mae=mae))
    frame=pd.DataFrame(selection);chosen={};scores={}
    for category,g in frame.groupby("inferred_class"):
        m=g.groupby(["graph","noise","family"]).mae.mean().unstack()
        ratios=m.div(m.harmonic.clip(lower=1e-9),axis=0)
        scores[category]={name:{"worst_ratio":float(ratios[name].max()),"macro_ratio":float(ratios[name].mean())} for name in ratios}
        chosen[category]=min(scores[category],key=lambda k:(scores[category][k]["worst_ratio"],scores[category][k]["macro_ratio"],k))
    for category in (("sigma-0","sigma-0.25","sigma-0.75") if p.get("classification")=="declared" else ("quiet","dispersed")):chosen.setdefault(category,"harmonic")
    cal=[]
    for noise in p["noise_m"]:
        for item in dataset(p,base,"calibration",noise):
            category=cls(item,threshold,noise,p.get("classification","inferred"));mae,maxerr,norm=metrics(item,estimator(item,chosen[category]))
            cal.append(dict(graph=item["graph"],noise=noise,scenario=item["scenario"],fraction=item["fraction"],inferred_class=category,mae=mae,max_error=maxerr,normalized=norm,n=len(item["mask"]),spread=spread(item),graph_scale=item["descriptors"][-1]))
    c=pd.DataFrame(cal);quantiles={};bounds={}
    for (cat,f),group in c.groupby(["inferred_class","fraction"]):
        key=f"{cat}|{float(f)}";fixed=[];adaptive=[]
        # Preserve pairing: take scenario-max across all corruption realizations in a class,
        # then conformal quantile per calibration graph.
        sc=group.groupby(["graph","scenario"]).agg(max_error=("max_error","max"),normalized=("normalized","max")).reset_index()
        for _,gg in sc.groupby("graph"):
            if len(gg)>=9:fixed.append(conformity_q(gg.max_error,p["alpha"]));adaptive.append(conformity_q(gg.normalized,p["alpha"]))
        if fixed:quantiles[key]={"fixed":max(fixed),"adaptive":max(adaptive),"calibration_graphs":len(fixed)}
        v=group[["n","spread","graph_scale"]].to_numpy();lo=v.min(0);hi=v.max(0);pad=.1*np.maximum(hi-lo,1e-8)
        bounds[key]=[(lo-pad).tolist(),(hi+pad).tolist()]
    out.mkdir(parents=True,exist_ok=True);frame.to_csv(out/"selection.csv",index=False);c.to_csv(out/"calibration.csv",index=False)
    f={"protocol_hash":canonical_hash(p),"data_hashes":{r:sha256_file(base/r/"manifest.json") for r in ("train","selection","calibration")},"threshold":threshold,"classification":p.get("classification","inferred"),"selected":chosen,"selection_scores":scores,"calibration":quantiles,"bounds":bounds,"scope":p["scope"]}
    write_json(out/"freeze.json",f);print("FROZEN",chosen,threshold,quantiles,flush=True)

def evaluate(p,base,out):
    f=read_json(out/"freeze.json")
    if canonical_hash(p)!=f["protocol_hash"] or any(sha256_file(base/r/"manifest.json")!=h for r,h in f["data_hashes"].items()):raise ValueError("Frozen protocol/data mismatch")
    records=[]
    for noise in p["noise_m"]:
        for item in dataset(p,base,"blind",noise):
            category=cls(item,f["threshold"],noise,p.get("classification","inferred"));family=f["selected"][category];key=f"{category}|{item['fraction']}"
            mae,err,norm=metrics(item,estimator(item,family));base_mae,_,_=metrics(item,item["harm"])
            q=f["calibration"].get(key);support=False
            if q and key in f["bounds"]:
                lo,hi=np.array(f["bounds"][key]);desc=np.array([len(item["mask"]),spread(item),item["descriptors"][-1]]);support=bool(((lo<=desc)&(desc<=hi)).all())
            records.append(dict(graph=item["graph"],n=len(item["mask"]),fraction=item["fraction"],scenario=item["scenario"],noise=noise,inferred_class=category,family=family,harmonic_mae=base_mae,selected_mae=mae,fixed_covered=(err<=q["fixed"]) if q else False,adaptive_covered=(norm<=q["adaptive"]) if q else False,fixed_width=2*q["fixed"] if q else np.nan,adaptive_width=float(2*q["adaptive"]*scale(item).mean()) if q else np.nan,in_support=support))
    frame=pd.DataFrame(records);frame.to_csv(out/"blind_scenario_metrics.csv",index=False)
    cols=dict(harmonic_mae=("harmonic_mae","mean"),selected_mae=("selected_mae","mean"),fixed_coverage=("fixed_covered","mean"),adaptive_coverage=("adaptive_covered","mean"),fixed_width=("fixed_width","mean"),adaptive_width=("adaptive_width","mean"),support_rate=("in_support","mean"))
    macro=frame.groupby(["noise","graph","fraction"]).agg(**cols).reset_index();macro.to_csv(out/"blind_summary.csv",index=False)
    global_=macro.groupby("noise").mean(numeric_only=True).reset_index().drop(columns="fraction")
    supported=frame[frame.in_support].groupby("noise").agg(supported_coverage=("adaptive_covered","mean"),supported_cells=("adaptive_covered","size")).reset_index()
    global_=global_.merge(supported,on="noise",how="left");global_.to_csv(out/"macro_summary.csv",index=False)
    print(global_.to_string(index=False),flush=True)
    write_json(out/"run_manifest.json",{"freeze_sha256":sha256_file(out/"freeze.json"),"blind_manifest_sha256":sha256_file(base/"blind"/"manifest.json"),"scenarios":len(p["graphs"]["blind"])*p["scenarios_per_graph"],"paired_cells":len(frame),"files":{n:sha256_file(out/n) for n in ("selection.csv","calibration.csv","blind_scenario_metrics.csv","blind_summary.csv","macro_summary.csv")},"selected":f["selected"],"scope":p["scope"]})

def qualified_estimate(item,p,frozen,declared_sigma):
    """Research-only policy for already validated artificial benchmark items.
    Unknown or diagnostically unsupported inputs withhold numeric output.
    Accepted estimates are UNVERIFIED, never operational recommendations.
    """
    if p.get("classification")!="declared" or frozen.get("classification")!="declared" or frozen.get("protocol_hash")!=canonical_hash(p):
        raise ValueError("Requires matching declared-noise research protocol")
    try:category=cls(item,frozen["threshold"],declared_sigma,"declared")
    except ValueError:return {"status":"WITHHELD_UNKNOWN_NOISE","estimate":None,"lower":None,"upper":None}
    key=f"{category}|{item['fraction']}";q=frozen["calibration"].get(key)
    if q is None or key not in frozen["bounds"]:
        return {"status":"WITHHELD_NO_CALIBRATION","estimate":None,"lower":None,"upper":None}
    lo,hi=np.asarray(frozen["bounds"][key]);d=np.asarray([len(item["mask"]),spread(item),item["descriptors"][-1]])
    if not np.isfinite(d).all() or not ((lo<=d)&(d<=hi)).all():
        return {"status":"WITHHELD_OUT_OF_SUPPORT","estimate":None,"lower":None,"upper":None}
    y=estimator(item,frozen["selected"][category]);r=q["adaptive"]*scale(item)
    hidden=~item["mask"];lower=y.copy();upper=y.copy();lower[:,hidden]-=r;upper[:,hidden]+=r
    if not (np.isfinite(lower).all() and np.isfinite(upper).all()):raise ValueError("Nonfinite estimate interval")
    return {"status":"ESTIMATE_UNVERIFIED","estimate":y,"lower":lower,"upper":upper}

def scale_benchmark(out):
    """Abstract graph numerical kernel only, not hydraulic network scaling."""
    rng=np.random.default_rng(22991);rows=[]
    for n in (32,64,128,256,512):
        a=np.zeros((n,n));edges=make_graph("mesh",n,560+n)
        for i,j in edges:a[i,j]=a[j,i]=1
        z=np.zeros(n);mask=np.zeros(n,bool);mask[rng.choice(n,n//4,replace=False)]=True
        obs=np.full((4,n),np.nan);obs[:,mask]=rng.normal(0,1,(4,mask.sum()))
        for family in ("harmonic","soft-2-0.03-0.1"):
            times=[]
            for repeat in range(8):
                start=time.perf_counter()
                pred=conditional(a,z,obs,mask)[0] if family=="harmonic" else soft(a,z,obs,mask,2,.03,.1)
                elapsed=(time.perf_counter()-start)*1000;assert np.isfinite(pred).all() and np.array_equal(pred[:,mask],obs[:,mask])
                if repeat:times.append(elapsed)
            rows.append(dict(nodes=n,edges=len(edges),family=family,median_ms=float(np.median(times)),p95_ms=float(np.percentile(times,95)),repetitions=len(times),dense_adjacency_bytes=a.nbytes))
    frame=pd.DataFrame(rows);frame.to_csv(out/"scale_benchmark.csv",index=False);print(frame.to_string(index=False))

def main():
    a=argparse.ArgumentParser();a.add_argument("action",choices=["develop","freeze","blind","evaluate","scale"]);a.add_argument("--protocol",type=Path,default=PFILE);a.add_argument("--base",type=Path,default=BASE);a.add_argument("--out",type=Path,default=OUT);v=a.parse_args();p=read_json(v.protocol)
    if v.action=="develop":generate(p,v.base,["train","selection","calibration"])
    elif v.action=="freeze":freeze(p,v.base,v.out)
    elif v.action=="blind":
        if not (v.out/"freeze.json").exists():raise ValueError("Freeze before blind generation")
        generate(p,v.base,["blind"])
    elif v.action=="evaluate":evaluate(p,v.base,v.out)
    else:scale_benchmark(v.out)
if __name__=="__main__":main()

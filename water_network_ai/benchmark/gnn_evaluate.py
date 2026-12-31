"""Leakage-controlled synthetic graph benchmark, select/calibrate then evaluate."""
from __future__ import annotations
import argparse
import hashlib
import time
from pathlib import Path
import numpy as np
import pandas as pd
from .gnn_model import GraphRegressor,graph_operator,harmonic_head
from .phase3 import conformity_q
from .manifests import read_json,write_json,canonical_hash,sha256_file
from .evaluate import metrics

NEURAL=("mlp","gcn","sage","sage_harmonic")

def scenario_split(graph,p):
    n=p["scenarios_per_graph"]
    order=sorted(range(n),key=lambda i:hashlib.sha256(f"{p['seed']}|{graph}|{i}".encode()).digest())
    if graph in p["graphs"]["source"]:return {"train":order[:60],"selection":order[60:70],"calibration":order[70:80],"test":order[80:]}
    if graph in p["graphs"]["selection_graph"]:return {"selection":order[:50],"calibration":order[50:]}
    if graph in p["graphs"]["unseen"]:return {"unseen":order}
    raise ValueError("Unknown graph")

def load_graph(base,name,p):
    m=read_json(base/"manifest.json");path=base/(name+".npz")
    if m["protocol_hash"]!=canonical_hash(p) or sha256_file(path)!=m["files"][name]["sha256"]:raise ValueError("Graph integrity failure")
    with np.load(path,allow_pickle=False) as f:
        a=f["adjacency"];z=f["elevation"];pressure=f["pressure"];mask=f["masks"]
    n=p["junctions"]
    if pressure.shape!=(p["scenarios_per_graph"],p["hourly_snapshots"],n) or mask.shape!=(len(p["sensor_fractions"]),len(pressure),n) or a.shape!=(n,n) or z.shape!=(n,):raise ValueError("Graph shape mismatch")
    if not np.isfinite(pressure).all() or not np.isfinite(z).all() or (pressure<0).any() or (pressure>100).any():raise ValueError("Invalid toy pressure")
    if not np.allclose(a,a.T) or np.any(np.diag(a)) or np.linalg.matrix_rank(np.diag((a>0).sum(1))-(a>0).astype(float))!=n-1:raise ValueError("Invalid topology")
    if mask.dtype!=bool or any(not (mask[i].sum(-1)==int(n*x)).all() for i,x in enumerate(p["sensor_fractions"])):raise ValueError("Unexpected mask")
    return a,z,pressure,mask

def snapshot_features(a,z,observed,mask):
    """Inputs contain only observed values. Hidden labels never enter features."""
    observed=np.asarray(observed,float);mask=np.asarray(mask,bool)
    if not mask.any() or mask.all() or not np.isfinite(observed[mask]).all():raise ValueError("Invalid sensor values")
    # Ignore all hidden entries, even if intentionally changed by a test.
    h=np.zeros_like(observed);h[mask]=observed[mask]+z[mask]
    mean=h[mask].mean();std=h[mask].std();base=mean-z
    residual=np.zeros_like(h);residual[mask]=(h[mask]-mean)/10
    x=np.stack([mask.astype(float),residual,(z-z.mean())/10,np.full(len(z),mean/50),np.full(len(z),std/10)],axis=-1)
    harm=harmonic_head(a,h,mask)-z
    hybrid=np.column_stack([x,(harm-base)/10])
    return x.astype(np.float32),hybrid.astype(np.float32),base.astype(np.float32),harm.astype(np.float32),float(observed[mask].mean())

def make_rows(base,graphs,partition,p,noise=0.):
    frames=[]
    for gi,name in enumerate(graphs):
        a,z,pressure,masks=load_graph(base,name,p)
        ids=scenario_split(name,p).get(partition,[])
        if not ids:raise ValueError("Graph not authorized for partition")
        rng=np.random.default_rng(p["seed"]+1001*gi)
        for fi,fraction in enumerate(p["sensor_fractions"]):
            for sc in ids:
                mask=masks[fi,sc]
                for t,y in enumerate(pressure[sc]):
                    obs=np.where(mask,y,np.nan).astype(float)
                    if noise:obs[mask]+=rng.normal(0,noise,mask.sum())
                    x,xh,basep,harm,mean=snapshot_features(a,z,obs,mask)
                    frames.append((name,sc,t,fraction,x,xh,basep,harm,np.full_like(y,mean),y,mask,a,np.where(mask,obs,0).astype(np.float32)))
    columns=list(zip(*frames))
    return {k:np.asarray(v) for k,v in zip(("graph","scenario","time","fraction","x","xh","base","harmonic","pressure_mean","y","mask","adj","observed"),columns)}

def combine(*parts):
    return {k:np.concatenate([p[k] for p in parts],axis=0) for k in parts[0]}
def group_ids(rows):
    return set(zip(rows["graph"],rows["scenario"]))
def disjoint(*parts):
    seen=set()
    for p in parts:
        now=group_ids(p)
        if not now or seen&now:raise ValueError("Group leakage")
        seen|=now

def arrays(rows,family):
    hybrid=family=="sage_harmonic"
    x=rows["xh"] if hybrid else rows["x"]
    base=rows["harmonic"] if hybrid else rows["base"]
    mode="sage" if hybrid else family
    b=graph_operator(rows["adj"],mode) if family in NEURAL else None
    return x,base,b,(rows["y"]-base)/10,~rows["mask"]

def fit_ridge(rows):
    x,_,_,y,h=arrays(rows,"ridge_residual");a=x[h];target=y[h]
    a=np.column_stack([a,np.ones(len(a),np.float32)]).astype(float)
    reg=np.eye(a.shape[1])*.1;reg[-1,-1]=0
    return np.linalg.solve(a.T@a+reg,a.T@target.astype(float))

def predict(rows,family,models):
    if family in ("pressure_mean","head_mean","harmonic_head"):
        pred=rows[{"pressure_mean":"pressure_mean","head_mean":"base","harmonic_head":"harmonic"}[family]]
    elif family=="ridge_residual":
        x,base,_,_,_=arrays(rows,family);pred=base+10*(x@models[family][:-1]+models[family][-1])
    elif family in NEURAL:
        x,base,b,_,_=arrays(rows,family)
        pred=base+10*np.mean([m.predict(x,b) for m in models[family]],axis=0)
    else:raise ValueError("Unknown family")
    if pred.shape!=rows["y"].shape or not np.isfinite(pred).all():raise ValueError("Invalid prediction")
    return np.where(rows["mask"],rows["observed"],pred)

def subgroup(rows,boolean):
    return {k:v[boolean] for k,v in rows.items()}

def score(rows,pred):
    h=~rows["mask"];return metrics(rows["y"][h],pred[h])

def scores_by_graph(rows,pred):
    out=[]
    for g in sorted(set(rows["graph"])):
        for f in sorted(set(rows["fraction"])):
            ix=(rows["graph"]==g)&(rows["fraction"]==f)
            out.append((g,float(f),score(subgroup(rows,ix),pred[ix])))
    return out

def scenario_errors(rows,pred):
    h=~rows["mask"];err=np.abs(pred-rows["y"])
    frame=pd.DataFrame({"graph":rows["graph"],"scenario":rows["scenario"],"fraction":rows["fraction"],"mae":np.sum(err*h,axis=-1)/h.sum(-1),"max_error":np.max(np.where(h,err,0),axis=-1)})
    return frame.groupby(["graph","scenario","fraction"],sort=True).agg(mae=("mae","mean"),max_error=("max_error","max")).reset_index()

def calibration(rows,pred,alpha):
    e=scenario_errors(rows,pred)
    return {f"{g}|{f:g}":conformity_q(v.max_error.to_numpy(),alpha) for (g,f),v in e.groupby(["graph","fraction"],sort=True)}

def select_models(base,out,p,mp):
    source=p["graphs"]["source"];select_graph=p["graphs"]["selection_graph"]
    train=make_rows(base,source,"train",p)
    sel=combine(make_rows(base,source,"selection",p),make_rows(base,select_graph,"selection",p))
    cal=combine(make_rows(base,source,"calibration",p),make_rows(base,select_graph,"calibration",p))
    disjoint(train,sel,cal)
    out.mkdir(parents=True,exist_ok=True);weights=out/"weights";weights.mkdir(exist_ok=True)
    models={"ridge_residual":fit_ridge(train)}
    np.savez_compressed(weights/"ridge.npz",coefficient=models["ridge_residual"])
    artifacts={"ridge.npz":sha256_file(weights/"ridge.npz")};fit=[];curve=[]
    for fam in NEURAL:
        x,_,b,y,h=arrays(train,fam);models[fam]=[]
        for seed in p["neural_seeds"]:
            t=time.perf_counter();m=GraphRegressor("sage" if fam=="sage_harmonic" else fam,x.shape[-1],p["hidden"],seed)
            history=m.fit(x,b,y,h,p["epochs"],p["batch_size"],p["learning_rate"],seed)
            path=weights/f"{fam}_{seed}.npz";m.save(path);artifacts[path.name]=sha256_file(path)
            models[fam].append(m)
            fit.append(dict(family=fam,seed=seed,parameters=m.count,fit_seconds=time.perf_counter()-t,final_loss=history[-1],epochs=len(history)))
            curve.extend(dict(family=fam,seed=seed,epoch=i+1,loss=value) for i,value in enumerate(history))
            print("TRAINED",fam,seed,m.count,round(history[-1],6),flush=True)
    records=[];selection={};radii={}
    for fam in p["families"]:
        pred=predict(sel,fam,models)
        by=scores_by_graph(sel,pred);selection[fam]=float(np.mean([v["mae"] for _,_,v in by]))
        records.extend(dict(family=fam,graph=g,fraction=f,**v) for g,f,v in by)
        radii[fam]=calibration(cal,predict(cal,fam,models),p["calibration_alpha"])
    selected=min(selection,key=lambda k:(selection[k],k))
    best_neural=min(NEURAL,key=lambda k:(selection[k],k))
    freeze={"protocol_hash":canonical_hash(p),"model_protocol_hash":canonical_hash(mp),"data_manifest_hash":sha256_file(base/"manifest.json"),
            "selected":selected,"best_neural":best_neural,"selection_mae":selection,"calibration_radii":radii,"artifacts":artifacts,"group_counts":{"train":len(group_ids(train)),"selection":len(group_ids(sel)),"calibration":len(group_ids(cal))}}
    write_json(out/"frozen_selection.json",freeze);pd.DataFrame(records).to_csv(out/"selection_scores.csv",index=False);pd.DataFrame(fit).to_csv(out/"fit_runs.csv",index=False);pd.DataFrame(curve).to_csv(out/"learning_curves.csv",index=False)
    print("FROZEN",selected,best_neural,selection,flush=True)
    return freeze

def restore(base,out,p,mp):
    f=read_json(out/"frozen_selection.json");weights=out/"weights"
    if f["protocol_hash"]!=canonical_hash(p) or f["model_protocol_hash"]!=canonical_hash(mp) or f["data_manifest_hash"]!=sha256_file(base/"manifest.json"):raise ValueError("Frozen protocol mismatch")
    for name,h in f["artifacts"].items():
        if sha256_file(weights/name)!=h:raise ValueError("Frozen weights hash mismatch")
    with np.load(weights/"ridge.npz",allow_pickle=False) as coef:models={"ridge_residual":coef["coefficient"]}
    for fam in NEURAL:
        models[fam]=[GraphRegressor("sage" if fam=="sage_harmonic" else fam,6 if fam=="sage_harmonic" else 5,p["hidden"],seed).load(weights/f"{fam}_{seed}.npz") for seed in p["neural_seeds"]]
    return f,models

def evaluate(base,out,p,mp):
    f,models=restore(base,out,p,mp)
    records=[];groups=[];seed_records=[]
    for partition,graphs in (("test",p["graphs"]["source"]),("unseen",p["graphs"]["unseen"])):
        for noise in (0.,.25):
            rows=make_rows(base,graphs,partition,p,noise)
            for fam in p["families"]:
                pred=predict(rows,fam,models);e=scenario_errors(rows,pred)
                if noise==0 and fam in NEURAL:
                    for seed,model in zip(p["neural_seeds"],models[fam]):
                        single=predict(rows,fam,{fam:[model]})
                        seed_records.extend(dict(partition=partition,family=fam,seed=seed,graph=g,fraction=frac,**v) for g,frac,v in scores_by_graph(rows,single))
                for graph,frac,v in scores_by_graph(rows,pred):
                    ix=(rows["graph"]==graph)&(rows["fraction"]==frac)
                    p2=subgroup(rows,ix);pp=pred[ix];h=~p2["mask"]
                    q=f["calibration_radii"][fam][f"{graph}|{frac:g}"] if partition=="test" else max(q for k,q in f["calibration_radii"][fam].items() if k.endswith(f"|{frac:g}"))
                    ge=e[(e.graph==graph)&(e.fraction==frac)]
                    coverage=float((ge.max_error<=q).mean())
                    rowcoverage=float((np.abs(p2["y"][h]-pp[h])<=q).mean())
                    records.append(dict(partition=partition,noise=noise,family=fam,graph=graph,fraction=frac,selected=fam==f["selected"],**v,scenario_coverage=coverage,node_coverage=rowcoverage,width=2*q,groups=len(ge),hidden_labels=int(h.sum())))
                    groups.append(ge.assign(partition=partition,noise=noise,family=fam,covered=ge.max_error<=q))
            print("EVALUATED",partition,noise,len(rows["graph"]),flush=True)
    results=pd.DataFrame(records);results.to_csv(out/"test_metrics.csv",index=False,float_format="%.9g")
    pd.DataFrame(seed_records).to_csv(out/"seed_metrics.csv",index=False,float_format="%.9g")
    pd.concat(groups,ignore_index=True).to_csv(out/"scenario_metrics.csv.gz",index=False,compression={"method":"gzip","mtime":0},float_format="%.9g")
    write_json(out/"run_manifest.json",{"frozen_sha256":sha256_file(out/"frozen_selection.json"),"metric_cells":len(results),"models":len(p["families"]),"neural_runs":len(NEURAL)*len(p["neural_seeds"]),"scope":p["scope"],"heldout_graphs":p["graphs"]["unseen"],"selection":f["selected"],"best_neural":f["best_neural"]})
    print(results[results.noise==0].groupby(["partition","family"]).mae.mean(),flush=True)

def main():
    a=argparse.ArgumentParser();a.add_argument("action",choices=["freeze","evaluate"]);a.add_argument("--base",type=Path,default=Path("benchmarks/gnn"));a.add_argument("--out",type=Path,default=Path("results/gnn"));a.add_argument("--protocol",type=Path,default=Path("protocol/gnn.json"));a.add_argument("--model-protocol",type=Path,default=Path("protocol/gnn_model.json"));v=a.parse_args()
    p=read_json(v.protocol);mp=read_json(v.model_protocol)
    if mp["parent"]!=p["id"]:raise ValueError("Model protocol parent mismatch")
    if v.action=="freeze":
        if (v.out/"frozen_selection.json").exists():a.error("Frozen model exists; use a new output directory for another run")
        select_models(v.base,v.out,p,mp)
    else:evaluate(v.base,v.out,p,mp)
if __name__=="__main__":main()

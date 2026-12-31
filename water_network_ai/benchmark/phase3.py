"""CPU aggregate research: residual models, robust transfer selection and group conformal.
No per-node inference, live telemetry, or operational control.
"""
from __future__ import annotations
import argparse
import hashlib
import math
import platform
import time
from pathlib import Path
from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from .evaluate import load_benchmark, metrics
from .manifests import canonical_hash, read_json, sha256_file, write_json
from .prepare import derive_network, forecast_features
from .splits import partition_rows

def keys(df):
    return set(df[["network","scenario_id"]].itertuples(index=False,name=None))

def disjoint(*frames):
    seen=set()
    for frame in frames:
        k=keys(frame)
        if not k or seen & k:
            raise ValueError("Empty or overlapping scenario groups")
        seen |= k

def validation_parts(frame,seed):
    """Independent choice/calibration groups, balanced within each network."""
    val=frame[frame.partition=="validation"]
    select=[]
    for network,g in val.groupby("network",sort=True):
        ids=sorted(g.scenario_id.unique(),key=lambda i:hashlib.sha256(f"{seed}|{network}|{i}".encode()).digest())
        if len(ids)<20: raise ValueError("Too few calibration scenarios")
        select.extend((network,i) for i in ids[:len(ids)//2])
    selected=set(select)
    mask=[(n,i) in selected for n,i in val[["network","scenario_id"]].itertuples(index=False,name=None)]
    selection,calibration=val.loc[mask],val.loc[~np.array(mask)]
    disjoint(selection,calibration)
    return selection,calibration

def features(frame,cfg,centered=False):
    x=frame[cfg["features"]].to_numpy(float).copy()
    ref=frame[cfg["reference"]].to_numpy(float)
    if not np.isfinite(x).all() or not np.isfinite(ref).all():raise ValueError("Nonfinite aggregate input")
    if centered:
        # Center level features while preserving dispersion, then remove reference.
        for j,col in enumerate(cfg["features"]):
            if col not in ("past_std6","sensor_std"):x[:,j]-=ref
        x=np.delete(x,cfg["features"].index(cfg["reference"]),axis=1)
    return x,ref

@dataclass(frozen=True)
class Candidate:
    family: str
    blend: float
    @property
    def name(self): return f"{self.family}@{self.blend:g}"

class Fitted:
    def __init__(self,family,models,cfg):
        self.family=family;self.models=models;self.cfg=cfg
    def predict(self,frame):
        centered=self.family.startswith("residual_")
        x,ref=features(frame,self.cfg,centered)
        if self.family=="reference":return ref
        pred=np.mean([model.predict(x) for model in self.models],axis=0)
        if centered:pred=ref+pred
        if pred.shape!=ref.shape or not np.isfinite(pred).all():raise ValueError("Invalid model predictions")
        return pred

def fit_family(frame,cfg,family,seeds):
    if frame.partition.ne("train").any():raise ValueError("Fit requires training-only data")
    x,ref=features(frame,cfg,family.startswith("residual_"))
    y=frame[cfg["target"]].to_numpy(float)
    if not np.isfinite(y).all():raise ValueError("Nonfinite training target")
    if family.startswith("residual_"):y=y-ref
    if family=="reference":models=[]
    elif family.endswith("ridge"):models=[make_pipeline(StandardScaler(),Ridge(alpha=10.0))]
    elif family.endswith("histgb"):models=[HistGradientBoostingRegressor(max_iter=120,learning_rate=.08,max_leaf_nodes=31,l2_regularization=1.,early_stopping=False,random_state=42)]
    elif family=="residual_mlp":
        models=[make_pipeline(StandardScaler(),MLPRegressor(hidden_layer_sizes=(32,16),activation="relu",solver="adam",alpha=.01,max_iter=140,batch_size=256,learning_rate_init=.002,early_stopping=False,n_iter_no_change=12,tol=.0003,random_state=s)) for s in seeds]
    else:raise ValueError("Unknown candidate family")
    for m in models:m.fit(x,y)
    return Fitted(family,models,cfg)

def candidates(p):
    return [Candidate("reference",0.)]+[Candidate(f,w) for f in p["families"] if f!="reference" for w in p["blend_weights"]]

def blend_prediction(candidate,pred,reference):
    p=reference+candidate.blend*(pred-reference)
    if not np.isfinite(p).all():raise ValueError("Invalid blended predictions")
    return p

def select_candidate(scores,transfer):
    if not scores:raise ValueError("No scores")
    def order(item):
        c,vals=item
        vals=np.asarray(vals,float)
        if not len(vals) or not np.isfinite(vals).all():raise ValueError("Invalid candidate scores")
        return (float(vals.max()) if transfer else float(vals.mean()),float(vals.mean()),c.blend,c.family)
    return min(scores.items(),key=order)[0]

def conformity_q(scores,alpha):
    scores=np.asarray(scores,float)
    if scores.ndim!=1 or not len(scores) or not np.isfinite(scores).all() or (scores<0).any() or not 0<alpha<1:
        raise ValueError("Invalid conformal scores/alpha")
    k=math.ceil((len(scores)+1)*(1-alpha))
    if k>len(scores):raise ValueError("Insufficient calibration groups for a finite interval")
    return float(np.partition(scores,k-1)[k-1])

def calibration_radii(frame,y,pred,alpha):
    if y.shape!=pred.shape or len(y)!=len(frame):raise ValueError("Calibration shape mismatch")
    if not np.isfinite(y).all() or not np.isfinite(pred).all():raise ValueError("Nonfinite calibration")
    temp=frame[["network","scenario_id"]].copy()
    temp["err"]=np.abs(y-pred)
    scores=temp.groupby(["network","scenario_id"],sort=True).err.max()
    return {str(n):conformity_q(g.to_numpy(),alpha) for n,g in scores.groupby(level=0)}

def coverage(frame,y,pred,rad,alpha):
    if len(frame)!=len(y) or np.shape(y)!=np.shape(pred) or np.shape(y)!=np.shape(rad):raise ValueError("Interval shape mismatch")
    if not all(np.isfinite(a).all() for a in [y,pred,rad]) or (rad<0).any():raise ValueError("Invalid interval")
    err=np.abs(y-pred); inside=err<=rad
    tmp=frame[["network","scenario_id"]].copy();tmp["inside"]=inside
    group=tmp.groupby(["network","scenario_id"],sort=True).inside.all()
    return dict(row_coverage=float(inside.mean()),scenario_coverage=float(group.mean()),
                mean_width=float(np.mean(2*rad)),interval_score=float(np.mean(2*rad+2/alpha*np.maximum(err-rad,0))),
                groups=len(group),rows=len(y))

def perturb(frame,cfg,kind,seed):
    x=frame.copy()
    if kind=="clean":return x
    if kind=="offset_0.5_m":delta=.5
    elif kind=="feature_noise_0.15_m":delta=np.random.default_rng(seed).normal(0,.15,len(x))
    else:raise ValueError("Unknown perturbation")
    for col in cfg["features"]:
        if col not in ("sensor_std","past_std6"):x[col]=x[col]+delta
    return x

def load_reserve(base,track,p2):
    m=read_json(base/"data_manifest.json")
    path=base/f"{track}_reserve.parquet"
    entry=m["files"][path.name]
    if sha256_file(path)!=entry["sha256"]:raise ValueError("Reserve integrity failure")
    f=pd.read_parquet(path)
    if len(f)!=entry["rows"] or set(f.partition)!={"reserve"}:raise ValueError("Invalid reserve")
    split=read_json(base/"split_manifest.json")
    if not partition_rows(f.drop(columns="partition"),split).partition.equals(f.partition):raise ValueError("Reserve split mismatch")
    cfg=p2["tracks"][track]
    if not np.isfinite(f[cfg["features"]+[cfg["target"]]].to_numpy(float)).all():raise ValueError("Nonfinite reserve")
    if track=="forecast" and not (f.target_time-f.max_feature_time==cfg["horizon_steps"]).all():raise ValueError("Reserve temporal leakage")
    return f

def prepare_external(raw,out,p2,sources):
    entries=read_json(sources)
    if len(entries)!=1 or entries[0]["network"] in p2["networks"]:raise ValueError("Invalid external source")
    e=entries[0]
    aggregate,qa=derive_network(raw,e,p2)
    out.mkdir(parents=True,exist_ok=True)
    files={}
    for name,f in (("state",aggregate),("forecast",forecast_features(aggregate))):
        f=f.assign(partition="external")
        f=f.astype({k:"float32" for k in f.select_dtypes(include=["float64"]).columns})
        path=out/f"{name}_external.parquet";f.to_parquet(path,index=False,compression="zstd")
        files[path.name]={"rows":len(f),"sha256":sha256_file(path),"bytes":path.stat().st_size}
    write_json(out/"external_manifest.json",{"source":e,"qa":qa,"files":files,"note":"Unseen public simulated network; aggregate features only"})
    
def load_external(ext,track,p2,p):
    m=read_json(ext/"external_manifest.json");path=ext/f"{track}_external.parquet"
    if m["source"]["network"]!=p["external_network"] or sha256_file(path)!=m["files"][path.name]["sha256"]:raise ValueError("External evidence integrity failure")
    f=pd.read_parquet(path)
    if set(f.network)!={p["external_network"]} or set(f.partition)!={"external"} or len(f)!=m["files"][path.name]["rows"]:raise ValueError("Invalid external partition")
    cfg=p2["tracks"][track]
    if not np.isfinite(f[cfg["features"]+[cfg["target"]]].to_numpy(float)).all():raise ValueError("Nonfinite external")
    if track=="forecast" and not (f.target_time-f.max_feature_time==cfg["horizon_steps"]).all():raise ValueError("External temporal leakage")
    return f

def run(base,external,out,p2path,p3path,confirm=False):
    p2=read_json(p2path);p=read_json(p3path)
    if p["phase2_protocol"]!=p2["protocol_id"] or p["external_network"] in p2["networks"]:raise ValueError("Protocol mismatch")
    out.mkdir(parents=True,exist_ok=True)
    selection_records=[];frozen=[];experiments=[];calibration_records=[];fit_records=[]
    networks=tuple(sorted(p2["networks"]))
    cs=candidates(p)
    for track,cfg in p2["tracks"].items():
        f=load_benchmark(base,track,p2)
        train=f[f.partition=="train"];sel,cal=validation_parts(f,p["seed"]);test=f[f.partition=="test"]
        disjoint(train,sel,cal,test)
        cache={}
        def fitted(source):
            source=tuple(sorted(source))
            if source not in cache:
                a=train[train.network.isin(source)]
                models={}
                for family in p["families"]:
                    t=time.perf_counter();models[family]=fit_family(a,cfg,family,p["mlp_seeds"])
                    fit_records.append(dict(track=track,training_networks="|".join(source),family=family,fit_seconds=time.perf_counter()-t,rows=len(a),ensemble_members=len(models[family].models)))
                cache[source]=models
            return cache[source]
        def score(source,assess,selection_type,fold):
            mm=fitted(source);all_scores={c:[] for c in cs}
            for network,g in assess.groupby("network",sort=True):
                y=g[cfg["target"]].to_numpy(float);ref=g[cfg["reference"]].to_numpy(float)
                preds={fam:m.predict(g) for fam,m in mm.items()}
                for c in cs:
                    mae=float(np.mean(abs(y-blend_prediction(c,preds[c.family],ref))))
                    ratio=mae/max(float(np.mean(abs(y-ref))),1e-12)
                    all_scores[c].append(ratio if selection_type=="transfer" else mae)
                    selection_records.append(dict(track=track,fold=fold,policy=selection_type,training_networks="|".join(source),validation_network=network,candidate=c.name,mae=mae,ratio=ratio))
            return all_scores
        def choose(source,transfer,fold):
            source=tuple(source)
            if not transfer:return select_candidate(score(source,sel[sel.network.isin(source)],"known",fold),False)
            combined={c:[] for c in cs}
            for n in source:
                inner=tuple(x for x in source if x!=n)
                result=score(inner,sel[sel.network==n],"transfer",fold)
                for c,val in result.items():combined[c]+=val
            return select_candidate(combined,True)
        for hold in (None,*networks,"external"):
            source=tuple(n for n in networks if n!=hold)
            transfer=hold is not None
            fold="known" if hold is None else ("external" if hold=="external" else "lono:"+hold)
            chosen=choose(source,transfer,fold);mm=fitted(source)
            refcandidate=Candidate("reference",0.)
            phase2candidate=Candidate("direct_histgb" if track=="state" else "direct_ridge",1.)
            # Always measure reference and Phase 2 in-domain family as matched controls.
            variants={"selected":chosen,"reference":refcandidate,"phase2_family":phase2candidate}
            b=cal[cal.network.isin(source)]
            y=b[cfg["target"]].to_numpy(float);r=b[cfg["reference"]].to_numpy(float)
            radii={}
            for label,c in variants.items():
                pred=blend_prediction(c,mm[c.family].predict(b),r)
                radii[label]=calibration_radii(b,y,pred,p["alpha"])
                for n,q in radii[label].items():calibration_records.append(dict(track=track,fold=fold,variant=label,network=n,radius=q,groups=b[b.network==n].scenario_id.nunique()))
            frozen.append(dict(track=track,fold=fold,source=list(source),candidate=chosen.name,variants={k:c.name for k,c in variants.items()},radii=radii))
            experiments.append((track,cfg,fold,variants,mm,radii,transfer,test if hold is None else test[test.network==hold]))
            print(f"FROZEN {track} {fold}: {chosen.name}",flush=True)
    # No reserve or external labels have been loaded yet.
    freeze={"protocol_hash":canonical_hash(p),"phase2_protocol_hash":canonical_hash(p2),"selection":frozen,"base_manifest_sha256":sha256_file(base/"data_manifest.json")}
    freeze_path=out/"frozen_selection.json"
    if freeze_path.exists() and read_json(freeze_path)!=freeze:raise ValueError("Frozen choice/calibration changed; use a new experiment ID")
    write_json(freeze_path,freeze)
    pd.DataFrame(selection_records).to_csv(out/"selection_scores.csv",index=False)
    pd.DataFrame(fit_records).to_csv(out/"fit_runs.csv",index=False)
    pd.DataFrame(calibration_records).to_csv(out/"calibration.csv",index=False)
    if not confirm:return freeze
    rows=[];group_records=[]
    for track,cfg,fold,variants,mm,radii,transfer,t in experiments:
        if fold=="external":frames=[("fresh_external",load_external(external,track,p2,p))]
        elif fold=="known":frames=[("previous_test",t),("fresh_reserve",load_reserve(base,track,p2))]
        else:frames=[("previous_test",t)]
        for part,frame in frames:
            for kind in p["perturbations"]:
                xf=perturb(frame,cfg,kind,p["seed"])
                for network,g in frame.groupby("network",sort=True):
                    g_x=xf.loc[g.index];y=g[cfg["target"]].to_numpy(float);ref=g_x[cfg["reference"]].to_numpy(float)
                    for label,c in variants.items():
                        pred=blend_prediction(c,mm[c.family].predict(g_x),ref)
                        q=max(radii[label].values()) if transfer else radii[label][network]
                        rad=np.full(len(y),q)
                        vals=metrics(y,pred)|coverage(g,y,pred,rad,p["alpha"])
                        rows.append(dict(track=track,fold=fold,partition=part,perturbation=kind,network=network,variant=label,candidate=c.name,**vals))
                        tmp=g[["network","scenario_id"]].copy();tmp["abs_error"]=abs(y-pred);tmp["inside"]=tmp.abs_error<=q
                        rec=tmp.groupby(["network","scenario_id"],sort=True).agg(mae=("abs_error","mean"),max_abs_error=("abs_error","max"),all_covered=("inside","all")).reset_index()
                        group_records.append(rec.assign(track=track,fold=fold,partition=part,perturbation=kind,variant=label,candidate=c.name))
            print(f"MEASURED {track} {fold} {part} {len(frame)} rows",flush=True)
    pd.DataFrame(rows).to_csv(out/"metrics.csv",index=False,float_format="%.9g")
    pd.concat(group_records,ignore_index=True).to_csv(out/"scenario_metrics.csv.gz",index=False,compression={"method":"gzip","mtime":0},float_format="%.9g")
    meta={"protocol_hash":canonical_hash(p),"frozen_selection_sha256":sha256_file(freeze_path),"external_manifest_sha256":sha256_file(external/"external_manifest.json"),"metric_rows":len(rows),"fit_family_runs":len(fit_records),"individual_estimator_fits":sum(r["ensemble_members"] for r in fit_records),"seed_ensemble":p["mlp_seeds"],"python":platform.python_version(),"numpy":np.__version__,"pandas":pd.__version__,"sklearn":__import__("sklearn").__version__,"scope":p["scope"],"reserve_used_only_as_confirmation":True}
    write_json(out/"run_manifest.json",meta)
    return meta

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["prepare-external","freeze","evaluate"])
    parser.add_argument("--base",type=Path,default=Path("benchmarks/phase2"))
    parser.add_argument("--external",type=Path,default=Path("benchmarks/phase3"))
    parser.add_argument("--raw",type=Path)
    parser.add_argument("--out",type=Path,default=Path("results/phase3"))
    parser.add_argument("--p2",type=Path,default=Path("protocol/phase2.json"))
    parser.add_argument("--p3",type=Path,default=Path("protocol/phase3.json"))
    parser.add_argument("--sources",type=Path,default=Path("protocol/phase3_sources.json"))
    a=parser.parse_args()
    if a.action=="prepare-external":
        if a.raw is None:parser.error("--raw required")
        prepare_external(a.raw,a.external,read_json(a.p2),a.sources)
    else:
        if a.action=="evaluate" and not (a.out/"frozen_selection.json").is_file():parser.error("Run freeze before evaluate")
        print(run(a.base,a.external,a.out,a.p2,a.p3,a.action=="evaluate"))
if __name__=="__main__":main()

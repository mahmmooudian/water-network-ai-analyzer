"""Independent artificial graph transfer study with frozen minimax selection."""
from __future__ import annotations
import argparse
import math
import tempfile
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from .manifests import read_json,write_json,canonical_hash,sha256_file
from .phase3 import conformity_q

ROOT=Path(__file__).resolve().parents[2]
PFILE=ROOT/"protocol/hardening.json"
BASE=ROOT/"benchmarks/hardening"
OUT=ROOT/"results/hardening"

def make_graph(kind,n,seed):
    """Abstract connected graphs only; identifiers are generated locally."""
    rng=np.random.default_rng(seed)
    edges={(i,i+1) for i in range(n-1)}
    if kind=="chords":
        edges.add((0,n-1))
        for i in range(0,n-4,3):edges.add((i,i+4))
    elif kind=="mesh":
        for _ in range(n):edges.add(tuple(sorted(rng.choice(n,2,replace=False).tolist())))
    elif kind=="cluster":
        for i in range(0,n-3,4):
            edges.update((i,j) for j in range(i+2,min(i+4,n)))
        for i in range(0,n-7,8):edges.add((i,i+7))
    elif kind=="branch":
        edges={(int((i-1)//2),i) for i in range(1,n)}
        for i in range(1,n-2,5):edges.add((i,i+2))
    elif kind=="banded":
        for i in range(0,n-2,2):edges.add((i,i+2))
        for i in range(1,n-5,5):edges.add((i,i+5))
    elif kind=="hub":
        edges={(0,i) for i in range(1,n)}
        for i in range(1,n-1,3):edges.add((i,i+1))
    else:raise ValueError("Unknown synthetic family")
    return sorted(edges)

def generate_graph(name,kind,n,seed,p):
    import wntr
    rng=np.random.default_rng(seed)
    edges=make_graph(kind,n,seed)
    z=rng.uniform(5,12,n)
    length=rng.uniform(70,190,len(edges));diameter=rng.uniform(.14,.22,len(edges))
    weight=(diameter/np.median(diameter))**2/(length/np.median(length))
    a=np.zeros((n,n),float)
    for (i,j),w in zip(edges,weight):a[i,j]=a[j,i]=w
    records=[]
    with tempfile.TemporaryDirectory(prefix="abstract-transfer-") as td:
        for _ in range(p["scenarios_per_graph"]):
            net=wntr.network.WaterNetworkModel()
            net.options.time.duration=(p["snapshots"]-1)*3600
            net.options.time.hydraulic_timestep=3600;net.options.time.report_timestep=3600
            net.add_reservoir("source",base_head=float(rng.uniform(55,75)))
            net.add_pattern("toy",rng.uniform(.8,1.25,p["snapshots"]).tolist())
            demands=rng.uniform(.00012,.00065,n)
            for i in range(n):net.add_junction(f"a{i}",base_demand=float(demands[i]),demand_pattern="toy",elevation=float(z[i]))
            net.add_pipe("feed","source","a0",length=100,diameter=.3,roughness=120)
            for k,(i,j) in enumerate(edges):
                net.add_pipe(f"e{k}",f"a{i}",f"a{j}",length=float(length[k]),diameter=float(diameter[k]),roughness=125)
            sim=wntr.sim.EpanetSimulator(net).run_sim(file_prefix=str(Path(td)/"toy"),convergence_error=True)
            yy=sim.node["pressure"][[f"a{i}" for i in range(n)]].to_numpy(float)
            if yy.shape!=(p["snapshots"],n) or not np.isfinite(yy).all() or not ((yy>=0)&(yy<=100)).all():raise ValueError("Nonfinite/out-of-range artificial replay")
            records.append(yy)
    pressure=np.asarray(records,dtype=np.float32)
    masks=np.zeros((len(p["sensor_fractions"]),len(pressure),n),bool)
    for fi,f in enumerate(p["sensor_fractions"]):
        for i in range(len(pressure)):masks[fi,i,rng.choice(n,max(1,int(n*f)),replace=False)]=True
    return a.astype(np.float32),z.astype(np.float32),pressure,masks

def generate(p,base,roles):
    base.mkdir(parents=True,exist_ok=True)
    for role in roles:
        folder=base/role;folder.mkdir(exist_ok=True)
        if (folder/"manifest.json").exists():raise ValueError("Do not regenerate frozen evidence; use a new directory")
        items={}
        for i,(name,kind,n) in enumerate(p["graphs"][role]):
            seed=p["seed"]+100000*list(p["graphs"]).index(role)+1021*i
            a,z,pressure,mask=generate_graph(name,kind,n,seed,p)
            fn=folder/(name+".npz");np.savez_compressed(fn,adjacency=a,elevation=z,pressure=pressure,masks=mask)
            items[name]={"kind":kind,"n":n,"scenarios":len(pressure),"steps":pressure.shape[1],"seed":seed,"sha256":sha256_file(fn),"min":float(pressure.min()),"max":float(pressure.max())}
            print(role,name,pressure.shape,flush=True)
        write_json(folder/"manifest.json",{"protocol_hash":canonical_hash(p),"role":role,"files":items,"scope":p["scope"]})

def load(p,base,role):
    folder=base/role;m=read_json(folder/"manifest.json")
    if m["protocol_hash"]!=canonical_hash(p) or m["role"]!=role or set(m["files"])!={v[0] for v in p["graphs"][role]}:raise ValueError("Manifest or role mismatch")
    for name,kind,n in p["graphs"][role]:
        path=folder/(name+".npz")
        if sha256_file(path)!=m["files"][name]["sha256"]:raise ValueError("Dataset hash mismatch")
        with np.load(path,allow_pickle=False) as f:a,z,y,mask=(f[k].copy() for k in ("adjacency","elevation","pressure","masks"))
        if a.shape!=(n,n) or z.shape!=(n,) or y.shape!=(p["scenarios_per_graph"],p["snapshots"],n) or mask.shape!=(len(p["sensor_fractions"]),len(y),n):raise ValueError("Dataset shape")
        if not all(np.isfinite(x).all() for x in [a,z,y]) or np.any(a<0) or not np.allclose(a,a.T) or np.any(np.diag(a)) or np.linalg.matrix_rank(laplacian(a))!=n-1:raise ValueError("Dataset validity")
        if mask.dtype!=bool or any(not (mask[i].sum(-1)==max(1,int(n*f))).all() for i,f in enumerate(p["sensor_fractions"])):raise ValueError("Mask mismatch")
        yield name,kind,a.astype(float),z.astype(float),y.astype(float),mask

def laplacian(a):
    return np.diag(a.sum(1))-a

def conditional(a,z,obs,mask,order=1,tau=0.):
    """Dirichlet graph estimator with regularized spectral precision.
    Hidden labels must never be read, even if supplied as finite numbers."""
    a=np.asarray(a,float);z=np.asarray(z,float);obs=np.asarray(obs,float);mask=np.asarray(mask,bool)
    if obs.ndim!=2 or obs.shape[1]!=len(z) or mask.shape!=z.shape or not mask.any() or mask.all() or not np.isfinite(obs[:,mask]).all():raise ValueError("Invalid observations")
    if a.shape!=(len(z),len(z)) or not np.isfinite(a).all() or np.any(a<0) or not np.allclose(a,a.T) or np.any(np.diag(a)):raise ValueError("Invalid graph")
    if order not in (1,2) or not np.isfinite(tau) or tau<0:raise ValueError("Invalid precision")
    L=laplacian(a);L=L/max(float(np.mean(a.sum(1))),1e-8);Q=L+tau*np.eye(len(z))
    if order==2:Q=Q@Q
    h=~mask
    head=obs[:,mask]+z[mask];mean=head.mean(1,keepdims=True)
    centered=head-mean
    q=Q[np.ix_(h,h)]
    pred_hidden=np.linalg.solve(q,-Q[np.ix_(h,mask)]@centered.T).T+mean-z[h]
    var=np.maximum(np.diag(np.linalg.solve(q,np.eye(h.sum()))),1e-10)
    pred=np.empty_like(obs);pred[:,mask]=obs[:,mask];pred[:,h]=pred_hidden
    if not np.isfinite(pred).all():raise ValueError("Nonfinite estimate")
    return pred,np.sqrt(var)

def features(a,z,obs,mask,harm,sd):
    h=~mask;head=obs[:,mask]+z[mask];mean=head.mean(1);std=head.std(1)
    deg=a.sum(1);normdeg=deg/max(deg.mean(),1e-6)
    neighbor=a[:,mask].sum(1)/np.maximum(deg,1e-6)
    m=harm[:,h]+z[h]-mean[:,None]
    ntime=len(obs);n=int(h.sum())
    return np.stack([m,np.broadcast_to(std[:,None],m.shape),np.broadcast_to(mean[:,None]/50,m.shape),
      np.broadcast_to((z[h]-z.mean())/10,m.shape),np.broadcast_to(normdeg[h],m.shape),
      np.broadcast_to(neighbor[h],m.shape),np.broadcast_to(sd,m.shape),
      np.full((ntime,n),mask.mean()),np.full((ntime,n),np.log(len(z)))],axis=-1)

def dataset(p,base,role,noise=0.):
    for name,kind,a,z,y,masks in load(p,base,role):
        rng=np.random.default_rng(p["seed"]+sum(map(ord,name))+int(noise*1000))
        for fi,f in enumerate(p["sensor_fractions"]):
            for sc,target in enumerate(y):
                mask=masks[fi,sc];obs=np.where(mask,target,np.nan)
                if noise:obs[:,mask]+=rng.normal(0,noise,obs[:,mask].shape)
                harm,sd=conditional(a,z,obs,mask)
                fx=features(a,z,obs,mask,harm,sd)
                scales=np.maximum(.10,np.std(obs[:,mask]+z[mask],axis=1,keepdims=True))*np.maximum(.25,sd[None,:])
                descriptors=[len(z),mask.mean(),float(np.mean(np.std(obs[:,mask]+z[mask],axis=1))),float(np.mean(sd))]
                yield dict(graph=name,kind=kind,fraction=f,scenario=sc,a=a,z=z,obs=obs,mask=mask,target=target,harm=harm,fx=fx,scales=scales,descriptors=descriptors)

def candidates(p):
    return ["harmonic"]+[f"spectral-{o}-{tau}" for o,tau in p["spectral_candidates"]]+[f"residual-{s}" for s in p["residual_shrinkage"]]

def predict(item,name,coef=None):
    if name=="harmonic":return item["harm"]
    if name.startswith("spectral-"):
        _,o,tau=name.split("-");return conditional(item["a"],item["z"],item["obs"],item["mask"],int(o),float(tau))[0]
    if name.startswith("residual-"):
        result=item["harm"].copy();result[:,~item["mask"]]+=float(name.split("-")[1])*(item["fx"]@np.asarray(coef[:-1])+coef[-1])
        if not np.isfinite(result).all():raise ValueError("Invalid residual result")
        return result
    raise ValueError("Unknown estimator")

def error(item,pred):
    e=np.abs(pred[:,~item["mask"]]-item["target"][:,~item["mask"]])
    return float(e.mean()),float(e.max()),float((e/item["scales"]).max())

def choose(table):
    m=table.groupby(["graph","family"]).mae.mean().unstack()
    ratios=m.div(m.harmonic.clip(lower=1e-9),axis=0)
    scores={name:{"worst_ratio":float(ratios[name].max()),"macro_ratio":float(ratios[name].mean())} for name in ratios}
    selected=min(scores,key=lambda k:(scores[k]["worst_ratio"],scores[k]["macro_ratio"],k))
    return selected,scores

def freeze(p,base,out):
    if out.exists() and (out/"freeze.json").exists():raise ValueError("Frozen result exists")
    if (base/"blind"/"manifest.json").exists():raise ValueError("Blind data must not exist before freeze")
    train=list(dataset(p,base,"train"));X=np.concatenate([x["fx"].reshape(-1,9) for x in train]);Y=np.concatenate([(x["target"]-x["harm"])[:,~x["mask"]].ravel() for x in train])
    # Closed-form CPU ridge; observed-only features, training groups only.
    model=Ridge(alpha=10.).fit(X,Y);coef=np.append(model.coef_,model.intercept_)
    selection=[]
    for item in dataset(p,base,"selection"):
        for fam in candidates(p):
            mae,_,_=error(item,predict(item,fam,coef));selection.append(dict(graph=item["graph"],fraction=item["fraction"],scenario=item["scenario"],family=fam,mae=mae))
    frame=pd.DataFrame(selection);selected,scores=choose(frame)
    cal=[];desc=[]
    for item in dataset(p,base,"calibration"):
        mae,maxerr,normalized=error(item,predict(item,selected,coef))
        cal.append(dict(graph=item["graph"],fraction=item["fraction"],scenario=item["scenario"],mae=mae,max_error=maxerr,normalized=normalized));desc.append(item["descriptors"])
    c=pd.DataFrame(cal);q={}
    for f,v in c.groupby("fraction"):
        q[str(float(f))]={"fixed":max(conformity_q(g.max_error.to_numpy(),p["alpha"]) for _,g in v.groupby("graph")),"adaptive":max(conformity_q(g.normalized.to_numpy(),p["alpha"]) for _,g in v.groupby("graph"))}
    d=np.array(desc);lo=d.min(0);hi=d.max(0);pad=.1*np.maximum(hi-lo,1e-6)
    out.mkdir(parents=True,exist_ok=True);frame.to_csv(out/"selection.csv",index=False);c.to_csv(out/"calibration.csv",index=False)
    frozen={"protocol_hash":canonical_hash(p),"data_hashes":{r:sha256_file(base/r/"manifest.json") for r in ("train","selection","calibration")},"selected":selected,"selection_scores":scores,"coef":coef.tolist(),"calibration":q,"descriptor_bounds":[(lo-pad).tolist(),(hi+pad).tolist()],"roles":{"train":len(p["graphs"]["train"]),"selection":len(p["graphs"]["selection"]),"calibration":len(p["graphs"]["calibration"])},"scope":p["scope"]}
    write_json(out/"freeze.json",frozen);print("FROZEN",selected,scores,q,flush=True)

def evaluate(p,base,out):
    f=read_json(out/"freeze.json")
    if canonical_hash(p)!=f["protocol_hash"] or any(sha256_file(base/r/"manifest.json")!=digest for r,digest in f["data_hashes"].items()):raise ValueError("Frozen protocol/data mismatch")
    records=[];coef=f["coef"];lower,upper=np.asarray(f["descriptor_bounds"])
    for noise in p["noise_m"]:
        for item in dataset(p,base,"blind",noise):
            h=~item["mask"];selected=predict(item,f["selected"],coef);h_mae,_,_=error(item,item["harm"]);mae,err,norm=error(item,selected)
            q=f["calibration"][str(float(item["fraction"]))];d=np.asarray(item["descriptors"]);support=bool(((d>=lower)&(d<=upper)).all())
            row=dict(graph=item["graph"],kind=item["kind"],n=len(h),fraction=item["fraction"],scenario=item["scenario"],noise=noise,harmonic_mae=h_mae,selected_mae=mae,fixed_covered=err<=q["fixed"],adaptive_covered=norm<=q["adaptive"],fixed_width=2*q["fixed"],adaptive_width=float(2*q["adaptive"]*item["scales"].mean()),in_support=support)
            records.append(row)
    frame=pd.DataFrame(records);frame.to_csv(out/"blind_scenario_metrics.csv",index=False)
    macro=frame.groupby(["noise","graph","fraction"]).agg(harmonic_mae=("harmonic_mae","mean"),selected_mae=("selected_mae","mean"),fixed_coverage=("fixed_covered","mean"),adaptive_coverage=("adaptive_covered","mean"),fixed_width=("fixed_width","mean"),adaptive_width=("adaptive_width","mean"),support_rate=("in_support","mean")).reset_index()
    macro.to_csv(out/"blind_summary.csv",index=False)
    global_=macro.groupby("noise").mean(numeric_only=True).reset_index().drop(columns="fraction")
    global_.to_csv(out/"macro_summary.csv",index=False)
    print(global_.to_string(index=False),flush=True)
    write_json(out/"run_manifest.json",{"freeze_sha256":sha256_file(out/"freeze.json"),"blind_manifest_sha256":sha256_file(base/"blind"/"manifest.json"),"scenarios":len(p["graphs"]["blind"])*p["scenarios_per_graph"],"paired_cells":len(frame),"files":{n:sha256_file(out/n) for n in ("selection.csv","calibration.csv","blind_scenario_metrics.csv","blind_summary.csv","macro_summary.csv")},"selected":f["selected"],"scope":p["scope"]})

def main():
    parser=argparse.ArgumentParser();parser.add_argument("action",choices=["generate-development","freeze","generate-blind","evaluate"]);parser.add_argument("--protocol",type=Path,default=PFILE);parser.add_argument("--base",type=Path,default=BASE);parser.add_argument("--out",type=Path,default=OUT);args=parser.parse_args();p=read_json(args.protocol)
    if args.action=="generate-development":generate(p,args.base,["train","selection","calibration"])
    elif args.action=="freeze":freeze(p,args.base,args.out)
    elif args.action=="generate-blind":
        if not (args.out/"freeze.json").exists():raise ValueError("Freeze before generating blind data")
        generate(p,args.base,["blind"])
    else:evaluate(p,args.base,args.out)
if __name__=="__main__":main()

"""Measured graph benchmark tables and plots, cluster-paired comparisons."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from water_network_ai.benchmark.manifests import read_json
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results/gnn_comparison";OUT.mkdir(exist_ok=True)
allm=[];allp=[];allseed=[];profiles=[("mild","gnn"),("weighted","gnn_weighted")]
for profile,folder in profiles:
    d=ROOT/"results"/folder;f=read_json(d/"frozen_selection.json")
    m=pd.read_csv(d/"test_metrics.csv");m["profile"]=profile;allm.append(m)
    seed=pd.read_csv(d/"seed_metrics.csv");seed["profile"]=profile;allseed.append(seed)
    g=pd.read_csv(d/"scenario_metrics.csv.gz");g=g[g.noise==0]
    # Each scenario's two masks are correlated, so average them inside cluster.
    c=g.groupby(["partition","graph","scenario","family"]).mae.mean().unstack("family").reset_index()
    for part,v in c.groupby("partition"):
        for cand,ref in [(f["best_neural"],"harmonic_head"),(f["selected"],"pressure_mean"),(f["selected"],"head_mean")]:
            delta=v[cand]-v[ref];rng=np.random.default_rng(20270105)
            boot=np.zeros(1500)
            for _,w in v.assign(delta=delta).groupby("graph"):
                x=w.delta.to_numpy();boot+=x[rng.integers(0,len(x),(1500,len(x)))].sum(1)
            lo,hi=np.quantile(boot/len(v),[.025,.975])
            allp.append(dict(profile=profile,partition=part,candidate=cand,reference=ref,groups=len(v),candidate_mae=v[cand].mean(),reference_mae=v[ref].mean(),delta=delta.mean(),lower=lo,upper=hi))
m=pd.concat(allm,ignore_index=True)
s=m.groupby(["profile","partition","noise","family"]).agg(mae=("mae","mean"),rmse=("rmse","mean"),coverage=("scenario_coverage","mean"),node_coverage=("node_coverage","mean"),width=("width","mean")).reset_index()
s.to_csv(OUT/"macro_metrics.csv",index=False,float_format="%.9g")
pd.DataFrame(allp).to_csv(OUT/"paired_bootstrap.csv",index=False,float_format="%.9g")
seeds=pd.concat(allseed,ignore_index=True).groupby(["profile","partition","family","seed"]).mae.mean().reset_index()
seeds.to_csv(OUT/"seed_macro_metrics.csv",index=False,float_format="%.9g")
plt.rcParams.update({"font.size":9,"font.family":"DejaVu Sans","axes.spines.top":False,"axes.spines.right":False})
families=["pressure_mean","head_mean","harmonic_head","ridge_residual","mlp","gcn","sage","sage_harmonic"]
labels=["Pressure\nmean","Head\nmean","Harmonic","Ridge","MLP","GCN","SAGE","SAGE+\nharmonic"]
fig,axs=plt.subplots(2,1,figsize=(10,7.1))
for ax,(profile,folder) in zip(axs,profiles):
    for i,(part,col) in enumerate([("test","#345D8A"),("unseen","#087E82")]):
        v=s[(s.profile==profile)&(s.partition==part)&(s.noise==0)].set_index("family").loc[families]
        ax.bar(np.arange(8)+(i-.5)*.36,v.mae,.34,label=part,color=col)
    ax.set_yscale("log");ax.set_ylabel("MAE (m, log scale)");ax.set_xticks(np.arange(8),labels);ax.set_title(profile.title()+" synthetic benchmark");ax.grid(axis="y",alpha=.2);ax.legend(frameon=False)
fig.tight_layout();fig.savefig(OUT/"model_comparison.png",dpi=180);plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(10,4))
for ax,(profile,folder) in zip(axs,profiles):
    f=read_json(ROOT/"results"/folder/"frozen_selection.json")
    candidates=["harmonic_head",f["best_neural"]]
    if f["best_neural"]=="harmonic_head":candidates=["harmonic_head","sage_harmonic"]
    v=s[(s.profile==profile)&(s.partition=="unseen")]
    for i,fam in enumerate(candidates):
        q=v[v.family==fam].set_index("noise").loc[[0.,.25]]
        ax.bar(np.arange(2)+(i-.5)*.35,q.mae,.32,label=fam.replace("_"," "),color=["#087E82","#345D8A"][i])
    ax.set_xticks([0,1],["Clean","Noise 0.25 m"]);ax.set_ylabel("MAE (m)");ax.set_title(profile.title()+", unseen graphs");ax.legend(frameon=False);ax.grid(axis="y",alpha=.2)
fig.tight_layout();fig.savefig(OUT/"noise_comparison.png",dpi=180);plt.close(fig)
# Representative artificial structures, no real coordinates or sites.
from water_network_ai.benchmark.gnn_data import graph_edges
fig,axs=plt.subplots(2,4,figsize=(10,5.2));names=["grid","ring_chords","ladder","triangles","random_mesh","two_loops","wheel_mesh","branch_mesh"]
xy=np.column_stack([np.cos(np.arange(16)*np.pi/8),np.sin(np.arange(16)*np.pi/8)])
for ax,name in zip(axs.flat,names):
    for i,j in graph_edges(name):ax.plot(xy[[i,j],0],xy[[i,j],1],color="#A9BCC4",lw=.9)
    ax.scatter(xy[:,0],xy[:,1],s=19,color="#087E82",zorder=3);ax.set_title(name.replace("_"," "));ax.axis("off");ax.set_aspect("equal")
fig.tight_layout();fig.savefig(OUT/"abstract_topologies.png",dpi=175);plt.close(fig)
print(s[s.noise==0].to_string(index=False))

"""Generate compact confirmation tables, paired scenario bootstrap, and plots."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
R=ROOT/"results/phase3"
METRICS=pd.read_csv(R/"metrics.csv")
GROUPS=pd.read_csv(R/"scenario_metrics.csv.gz")
GROUP_KEYS=["track","fold","partition","perturbation","network","scenario_id"]
compare=GROUPS[GROUPS.perturbation=="clean"].pivot(index=GROUP_KEYS,columns="variant",values="mae").reset_index()
assert not compare[["selected","reference","phase2_family"]].isna().any().any()
records=[]
for group,v in compare.groupby(["track","fold","partition"],sort=True):
    for control in ("reference","phase2_family"):
        rng=np.random.default_rng(20270104)
        samples=np.zeros(1000)
        for _,g in v.groupby("network",sort=True):
            d=(g.selected-g[control]).to_numpy()
            samples+=d[rng.integers(0,len(d),size=(1000,len(d)))].sum(axis=1)
        lo,hi=np.quantile(samples/len(v),[.025,.975])
        records.append(dict(track=group[0],fold=group[1],partition=group[2],control=control,
            scenarios=len(v),selected_mae=v.selected.mean(),control_mae=v[control].mean(),
            delta=v.selected.mean()-v[control].mean(),ci_low=lo,ci_high=hi))
pd.DataFrame(records).to_csv(R/"paired_confirmation.csv",index=False,float_format="%.9g")
clean=METRICS[METRICS.perturbation=="clean"]
summary=clean.groupby(["track","fold","partition","variant","candidate"],sort=True).agg(
    mae=("mae","mean"),scenario_coverage=("scenario_coverage","mean"),row_coverage=("row_coverage","mean"),
    mean_width=("mean_width","mean"),interval_score=("interval_score","mean"),groups=("groups","sum")).reset_index()
summary.to_csv(R/"clean_summary.csv",index=False,float_format="%.9g")
plt.rcParams.update({"font.size":10,"font.family":"DejaVu Sans","axes.spines.top":False,"axes.spines.right":False})
colors={"reference":"#97A7AF","phase2_family":"#345D8A","selected":"#087E82"}
names={"reference":"Simple reference","phase2_family":"Phase 2 family (refit)","selected":"Phase 3 policy"}
fig,axs=plt.subplots(1,2,figsize=(10,4.2))
for ax,track in zip(axs,["state","forecast"]):
    subset=summary[(summary.track==track)&(summary.fold=="known")]
    for i,variant in enumerate(colors):
        values=subset[subset.variant==variant].set_index("partition").loc[["previous_test","fresh_reserve"],"mae"]
        ax.bar(np.arange(2)+(i-1)*.24,values,.23,color=colors[variant],label=names[variant])
        for j,val in enumerate(values):ax.text(j+(i-1)*.24,val+.018,f"{val:.2f}",ha="center",fontsize=8)
    ax.set_xticks([0,1],["Earlier test","Fresh reserve"]);ax.set_ylabel("MAE (m)");ax.set_title(track.title());ax.grid(axis="y",alpha=.18)
fig.legend(*axs[0].get_legend_handles_labels(),loc="lower center",ncol=3,frameon=False);fig.tight_layout(rect=(0,.1,1,1));fig.savefig(R/"known_confirmation.png",dpi=175);plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(10,4.5))
for ax,track in zip(axs,["state","forecast"]):
    view=summary[(summary.track==track)&(summary.fold!="known")]
    folds=["lono:CTOWN_1GB_24H","lono:ky14_1GB_24H","lono:ky5_1GB_24H","external"]
    for i,variant in enumerate(colors):
        vals=view[view.variant==variant].set_index("fold").loc[folds,"mae"]
        ax.bar(np.arange(4)+(i-1)*.24,vals,.23,color=colors[variant],label=names[variant])
    ax.set_xticks(np.arange(4),["CTOWN","ky14","ky5","ky10\nFRESH"]);ax.set_yscale("log");ax.set_ylabel("MAE (m, log scale)");ax.set_title(track.title());ax.grid(axis="y",alpha=.18)
fig.legend(*axs[0].get_legend_handles_labels(),loc="lower center",ncol=3,frameon=False);fig.tight_layout(rect=(0,.1,1,1));fig.savefig(R/"transfer_confirmation.png",dpi=175);plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(10,4.3))
for ax,track in zip(axs,["state","forecast"]):
    subset=METRICS[(METRICS.track==track)&(METRICS.variant=="selected")&(METRICS.partition.isin(["fresh_reserve","fresh_external"]))]
    cases=["fresh_reserve","fresh_external"]
    for i,kind in enumerate(["clean","feature_noise_0.15_m","offset_0.5_m"]):
        vals=subset[subset.perturbation==kind].groupby("partition").scenario_coverage.mean().loc[cases]*100
        ax.bar(np.arange(2)+(i-1)*.24,vals,.23,color=["#087E82","#E1AB46","#BB6957"][i],label=["Clean","Noise 0.15 m","Offset +0.5 m"][i])
    ax.axhline(90,color="#233A4F",linestyle="--",linewidth=1);ax.set_ylim(0,105);ax.set_ylabel("All-times scenario coverage (%)")
    ax.set_xticks([0,1],["Fresh reserve","Fresh ky10"]);ax.set_title(track.title());ax.grid(axis="y",alpha=.18)
fig.legend(*axs[0].get_legend_handles_labels(),loc="lower center",ncol=3,frameon=False);fig.tight_layout(rect=(0,.1,1,1));fig.savefig(R/"conformal_coverage.png",dpi=175);plt.close(fig)
print(summary.to_string(index=False))

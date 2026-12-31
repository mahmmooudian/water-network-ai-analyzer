"""Render measured aggregate-pressure benchmark tables as publication-friendly figures."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
result=ROOT/"results/phase2"
r=pd.read_csv(result/"baseline_runs.csv")
p=pd.read_csv(result/"paired_comparisons.csv")
colors={"train_mean":"#8E9DA8","reference":"#527B91","ridge":"#2266A0","histgb":"#127E83","xgb":"#886EA8"}
plt.rcParams.update({"font.family":"DejaVu Sans","axes.spines.top":False,"axes.spines.right":False,"axes.labelcolor":"#253B45","xtick.color":"#253B45","ytick.color":"#253B45","font.size":10})
fig,axes=plt.subplots(1,2,figsize=(10.8,4.2),constrained_layout=True)
for ax,track,title in zip(axes,["state","forecast"],["State reconstruction (aggregate)","One-hour aggregate forecasting"]):
    q=r[(r.track==track)&(r.fold=="scenario_grouped")].groupby("model",sort=False).test_mae.mean()
    order=["reference","ridge","histgb","xgb"]
    vals=[q[i] for i in order]
    bars=ax.bar(["Reference","Ridge","HistGB","XGBoost"],vals,color=[colors[i] for i in order],width=.68)
    ax.bar_label(bars,fmt="%.3f",padding=3,fontsize=9)
    ax.set_title(title,fontweight="bold",fontsize=11)
    ax.set_ylabel("Test MAE (m of pressure head)")
    ax.set_ylim(0,max(vals)*1.23)
    ax.grid(axis="y",alpha=.18);ax.set_axisbelow(True)
    ax.tick_params(axis="x",rotation=22)
    ax.text(.02,.96,f"Training-mean baseline: {q['train_mean']:.2f} m (off scale)",transform=ax.transAxes,va="top",fontsize=8,color="#536777")
fig.suptitle("Scenario-held-out performance • public simulated DiTEC subset",fontweight="bold",fontsize=13)
fig.savefig(result/"scenario_grouped_mae.png",dpi=180,bbox_inches="tight",facecolor="white");plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(11.0,4.5),sharey=True,constrained_layout=True)
for ax,track,title in zip(axes,["state","forecast"],["State reconstruction","One-hour forecasting"]):
    q=p[p.track==track].copy()
    q["display"]=q.fold.map(lambda f:"Scenario split" if f=="scenario_grouped" else f.split(":")[1].split("_")[0])
    order=["Scenario split","CTOWN","ky14","ky5"]
    q=q.set_index("display").loc[order]
    ys=np.arange(len(q))
    d=q.delta_mae_candidate_minus_reference.to_numpy();lo=q.delta_ci_lo.to_numpy();hi=q.delta_ci_hi.to_numpy()
    ax.axvline(0,color="#52616B",lw=1)
    for i,v in enumerate(d):
        ax.errorbar(v,i,xerr=[[v-lo[i]],[hi[i]-v]],fmt="o",color="#B54743" if v>0 else "#087E82",capsize=4)
        ax.annotate(f"{v:+.3f}",(v,i),xytext=(4,7),textcoords="offset points",fontsize=8)
    ax.set_yticks(ys,order);ax.invert_yaxis();ax.grid(axis="x",alpha=.18)
    ax.set_title(title,fontweight="bold",fontsize=11)
    ax.set_xlabel("Selected candidate − reference MAE (m)")
fig.suptitle("Validation-selected models vs. simple references • paired scenario bootstrap",fontweight="bold",fontsize=12)
fig.savefig(result/"transfer_paired_delta.png",dpi=180,bbox_inches="tight",facecolor="white");plt.close(fig)

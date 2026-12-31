"""Scenario-disjoint folds; scenario IDs are never assumed to be chronological."""
from __future__ import annotations
import hashlib
from collections import Counter
import numpy as np
import pandas as pd
from .manifests import canonical_hash

PARTITIONS=("train","validation","test","reserve")

def group_key(network: str, scenario: int) -> str:
    return f"{network}:{int(scenario)}"

def _stable_rank(network,scenario,seed):
    return hashlib.sha256(f"{seed}|{network}|{scenario}".encode()).digest()

def build_split(groups: pd.DataFrame, fractions: dict, seed: int) -> dict:
    if set(fractions)!=set(PARTITIONS) or abs(sum(fractions.values())-1)>1e-12 or not all(0<x<1 for x in fractions.values()):
        raise ValueError("Split fractions must be positive, exhaustive and sum to one.")
    if groups.duplicated(["network","scenario_id"]).any():
        raise ValueError("Expected exactly one row per scenario in the group manifest.")
    mapping={}
    for network, part in groups.groupby("network",sort=True):
        ids=sorted((int(x) for x in part.scenario_id),key=lambda x:_stable_rank(network,x,seed))
        n=len(ids)
        boundaries=np.floor(np.cumsum([fractions[k] for k in PARTITIONS])*n+1e-8).astype(int)
        boundaries[-1]=n
        ends=[0,*boundaries]
        if min(np.diff(ends))<1: raise ValueError("Insufficient independent scenario groups.")
        mapping[network]={k:[int(i) for i in ids[ends[j]:ends[j+1]]] for j,k in enumerate(PARTITIONS)}
    out={"seed":seed,"fractions":fractions,"groups":mapping}
    out["hash"]=canonical_hash(out)
    audit_split(groups,out)
    return out

def audit_split(groups: pd.DataFrame, split: dict) -> None:
    expected={group_key(n,s) for n,s in groups[["network","scenario_id"]].itertuples(index=False,name=None)}
    counts=Counter(group_key(n,s) for n,parts in split["groups"].items() for ids in parts.values() for s in ids)
    if set(counts)!=expected or any(v!=1 for v in counts.values()):
        raise ValueError("Split excludes groups, duplicates groups or overlaps partitions.")
    if any(set(parts)!=set(PARTITIONS) for parts in split["groups"].values()):
        raise ValueError("Unexpected partition.")
    h={k:v for k,v in split.items() if k!="hash"}
    if split.get("hash")!=canonical_hash(h):
        raise ValueError("Split manifest hash mismatch.")

def partition_rows(frame: pd.DataFrame, split: dict) -> pd.DataFrame:
    mapping={group_key(n,s):k for n,parts in split["groups"].items() for k,ids in parts.items() for s in ids}
    out=frame.copy()
    out["partition"]=[mapping.get(group_key(n,s),"INVALID") for n,s in out[["network","scenario_id"]].itertuples(index=False,name=None)]
    if (out.partition=="INVALID").any():raise ValueError("Rows contain a scenario absent from the frozen split.")
    return out

def fold_rows(frame: pd.DataFrame, holdout_network: str | None=None):
    if holdout_network is None:
        train=frame[frame.partition=="train"];val=frame[frame.partition=="validation"];test=frame[frame.partition=="test"]
    else:
        train=frame[(frame.partition=="train")&(frame.network!=holdout_network)]
        val=frame[(frame.partition=="validation")&(frame.network!=holdout_network)]
        test=frame[(frame.partition=="test")&(frame.network==holdout_network)]
    keys=[set(group_key(n,s) for n,s in x[["network","scenario_id"]].itertuples(index=False,name=None)) for x in (train,val,test)]
    if not all(keys) or keys[0]&keys[1] or keys[0]&keys[2] or keys[1]&keys[2]:
        raise ValueError("Invalid scenario fold: empty or overlapping partitions.")
    if holdout_network is not None and (holdout_network in set(train.network) or holdout_network in set(val.network)):
        raise ValueError("Held-out network leaked into training or validation.")
    return train,val,test

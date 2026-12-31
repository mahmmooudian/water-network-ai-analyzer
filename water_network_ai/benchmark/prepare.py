"""Derive aggregate-only data from pinned public DiTEC pressure snapshots."""
from __future__ import annotations
from pathlib import Path
import json,hashlib,math
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from .manifests import canonical_hash,check_source,read_json,sha256_file,write_json
from .splits import build_split,partition_rows

def read_keys(df: pd.DataFrame, scenarios: int, steps: int) -> pd.DataFrame:
    keys=df[["scenario_id","time_id"]].copy()
    vals=keys.to_numpy(dtype=float)
    if not np.isfinite(vals).all() or not np.equal(vals,np.floor(vals)).all():
        raise ValueError("Invalid scenario or time identifiers.")
    keys=keys.astype("int32")
    if keys.duplicated().any(): raise ValueError("Duplicate scenario/time key.")
    if set(keys.scenario_id)!=set(range(scenarios)):
        raise ValueError("Incomplete or unexpected scenario identifiers.")
    if len(keys)!=scenarios*steps:
        raise ValueError("Unexpected snapshot count.")
    for _,g in keys.groupby("scenario_id",sort=False):
        if set(g.time_id)!=set(range(steps)):
            raise ValueError("Incomplete time grid within a scenario.")
    return keys

def sensor_mask(names:list[str], network: str, fraction: float, seed: int):
    if not 0<fraction<1 or len(names)<2 or len(set(names))!=len(names):
        raise ValueError("Invalid sensor mask request.")
    ranked=sorted(names,key=lambda x:hashlib.sha256(f"phase2|{seed}|{network}|{x}".encode()).digest())
    n=max(1,min(len(names)-1,math.ceil(fraction*len(names))))
    sensor=ranked[:n]; hidden=ranked[n:]
    if set(sensor)&set(hidden) or set(sensor+hidden)!=set(names):
        raise ValueError("Sensor and hidden-node overlap.")
    return sensor,hidden

def duplicate_audit(arr:np.ndarray, scenarios:np.ndarray) -> dict:
    # Within-scenario repeats are legitimate (time-correlated); a repeated
    # full pressure state across different scenario IDs is a leakage flag.
    seen={};within=0;cross=0;affected=set()
    for row,scenario in zip(arr,scenarios):
        digest=hashlib.sha256(np.asarray(row,dtype="<f8").tobytes()).digest()
        old=seen.get(digest)
        if old is not None:
            if old==int(scenario):within+=1
            else:cross+=1;affected.update((old,int(scenario)))
        else:seen[digest]=int(scenario)
    return {"within_scenario_exact_repeat_rows":within,"cross_scenario_exact_repeat_rows":cross,"affected_groups":len(affected)}

def derive_network(path:Path, entry:dict, protocol:dict):
    check_source(path,entry)
    pf=pq.ParquetFile(path)
    attributes=json.loads(pf.metadata.metadata[b"attrs"])
    junctions=[str(x) for x in attributes["onames"]["junction"]]
    if len(set(junctions))!=len(junctions) or not set(junctions).issubset(pf.schema_arrow.names):
        raise ValueError("Junction metadata does not match source pressure columns.")
    network=entry["network"]
    sensor,hidden=sensor_mask(junctions,network,protocol["sensor_fraction"],protocol["seed"])
    # Extract only pressure measurements for junctions; no topology or other
    # source metadata is copied into the derived data.
    raw=pf.read(columns=["scenario_id","time_id",*junctions]).to_pandas()
    keys=read_keys(raw,protocol["expected_scenarios_per_network"],protocol["expected_steps_per_scenario"])
    pressure=raw[junctions].to_numpy(dtype="float64")
    nan_count=int(np.isnan(pressure).sum());inf_count=int(np.isinf(pressure).sum())
    if nan_count or inf_count:
        raise ValueError(f"Non-finite pressure values: {network}. No silent imputation of targets.")
    audit=duplicate_audit(pressure,keys.scenario_id.to_numpy())
    if audit["cross_scenario_exact_repeat_rows"]:
        raise ValueError(f"Cross-scenario duplicate full pressure states: {network}. Audit required before training.")
    obs=raw[sensor].to_numpy(dtype="float64"); held=raw[hidden].to_numpy(dtype="float64")
    # Observed features and held-out targets use disjoint junction subsets.
    out=keys.assign(network=network,
        sensor_mean=obs.mean(axis=1),sensor_std=obs.std(axis=1),
        sensor_q10=np.quantile(obs,.1,axis=1),sensor_median=np.median(obs,axis=1),
        sensor_q90=np.quantile(obs,.9,axis=1),
        hidden_mean=held.mean(axis=1),all_mean=pressure.mean(axis=1))
    stats={"network":network,"source_rows":len(raw),"scenarios":keys.scenario_id.nunique(),"steps_per_scenario":protocol["expected_steps_per_scenario"],
           "junctions":len(junctions),"observed_junctions":len(sensor),"hidden_junctions":len(hidden),
           "sensor_hidden_intersection":0,"sensor_mask_hash":canonical_hash({"observed":sensor,"hidden":hidden}),
           "pressure_values_checked":int(pressure.size),"missing_values":nan_count,"infinite_values":inf_count,
           "duplicate_identifiers":0,**audit}
    return out,stats

def forecast_features(aggregate:pd.DataFrame,lookback=6) -> pd.DataFrame:
    """Only values strictly prior to the target time create input features."""
    if lookback!=6: raise ValueError("This version preregisters six prior observations.")
    pieces=[]
    for (network,scenario),g in aggregate.groupby(["network","scenario_id"],sort=True):
        g=g.sort_values("time_id")
        times=g.time_id.to_numpy(dtype=int);y=g.all_mean.to_numpy(dtype=float)
        if len(set(times))!=len(times) or not np.array_equal(np.diff(times),np.ones(len(times)-1,dtype=int)):
            raise ValueError("Scenario times must be consecutive and unique.")
        if not np.isfinite(y).all():raise ValueError("Nonfinite aggregate target.")
        for i in range(lookback,len(g)):
            past=y[i-lookback:i]
            pieces.append((network,int(scenario),int(times[i]),int(times[i-1]),float(y[i-1]),float(y[i-2]),
                          float(y[i-4]),float(y[i-6]),float(np.mean(past)),float(np.std(past)),float(y[i])))
    return pd.DataFrame(pieces,columns=["network","scenario_id","target_time","max_feature_time","lag_1","lag_2","lag_4","lag_6","past_mean6","past_std6","next_mean"])

def prepare(raw_dir:Path,out_dir:Path,protocol_path:Path,sources_path:Path) -> dict:
    protocol=read_json(protocol_path);entries=read_json(sources_path)
    if [e["network"] for e in entries]!=protocol["networks"]:
        raise ValueError("Sources differ from frozen protocol.")
    frames=[];qa=[]
    for entry in entries:
        frame,stats=derive_network(Path(raw_dir)/(entry["network"]+".parquet"),entry,protocol)
        frames.append(frame);qa.append(stats)
    aggregate=pd.concat(frames,ignore_index=True).sort_values(["network","scenario_id","time_id"]).reset_index(drop=True)
    groups=aggregate[["network","scenario_id"]].drop_duplicates()
    split=build_split(groups,protocol["split_fractions"],protocol["seed"])
    state=partition_rows(aggregate,split)
    # All labels for the reserve are segregated into dedicated files. The
    # evaluation loader refuses a reserve row on its standard entry point.
    forecast=partition_rows(forecast_features(aggregate,protocol["tracks"]["forecast"]["lookback"]),split)
    if not (forecast.max_feature_time<forecast.target_time).all(): raise ValueError("Temporal leakage.")
    out_dir=Path(out_dir);out_dir.mkdir(parents=True,exist_ok=True)
    files={}
    for name,frame in (("state",state),("forecast",forecast)):
        # Float32 storage bounds resource use; errors evaluated in float64.
        floats=frame.select_dtypes(include=["float64"]).columns
        frame.loc[:,floats]=frame.loc[:,floats].astype("float32")
        frame=frame.astype({k:"float32" for k in floats})
        for mode,part in (("benchmark",frame[frame.partition!="reserve"]),("reserve",frame[frame.partition=="reserve"])):
            path=out_dir/f"{name}_{mode}.parquet"
            part.to_parquet(path,index=False,compression="zstd")
            files[path.name]={"rows":len(part),"sha256":sha256_file(path),"bytes":path.stat().st_size}
    write_json(out_dir/"split_manifest.json",split)
    result={"protocol_id":protocol["protocol_id"],"protocol_hash":canonical_hash(protocol),"split_hash":split["hash"],
        "source_revision":protocol["dataset_revision"],"source_license":"CC BY 4.0","sources":entries,
        "qa":qa,"files":files,"observation_count":len(aggregate),"forecast_window_count":len(forecast),
        "note":"Public simulated aggregate junction pressure; no raw node labels, topology or actual operating data shipped."}
    write_json(out_dir/"data_manifest.json",result)
    return result

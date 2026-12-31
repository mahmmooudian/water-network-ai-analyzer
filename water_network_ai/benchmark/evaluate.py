"""CPU-first, prespecified baseline comparison with scenario-group bootstrap."""
from __future__ import annotations
import time,platform
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
from .manifests import canonical_hash,read_json,sha256_file,write_json
from .splits import audit_split,fold_rows,partition_rows
from ..validation import prediction_matrix

def load_benchmark(base:Path,track:str,protocol:dict) -> pd.DataFrame:
    if track not in protocol["tracks"]:raise ValueError("Unknown benchmark track.")
    path=Path(base)/f"{track}_benchmark.parquet"
    manifest=read_json(Path(base)/"data_manifest.json")
    if manifest["protocol_id"]!=protocol["protocol_id"] or manifest["protocol_hash"]!=canonical_hash(protocol):
        raise ValueError("Protocol differs from prepared data.")
    if manifest["files"][path.name]["sha256"]!=sha256_file(path):
        raise ValueError("Prepared data file hash mismatch.")
    df=pd.read_parquet(path)
    if len(df)!=manifest["files"][path.name]["rows"]:
        raise ValueError("Prepared data row-count mismatch.")
    if "reserve" in set(df.partition):
        raise ValueError("Reserved data must never enter Phase 2 evaluation.")
    cfg=protocol["tracks"][track]
    cols=cfg["features"]+[cfg["target"]]
    if set(cfg["features"])&{cfg["target"],"network","scenario_id","partition","time_id","target_time","max_feature_time"}:
        raise ValueError("Identifiers or target may not be model features.")
    if not np.isfinite(df[cols].to_numpy(dtype=float)).all():
        raise ValueError("Non-finite aggregate data.")
    if track=="forecast":
        if not (df.max_feature_time<df.target_time).all():
            raise ValueError("Temporal leakage in forecast features.")
        if not ((df.target_time-df.max_feature_time)==cfg["horizon_steps"]).all():
            raise ValueError("Forecast horizon mismatch.")
        key=["network","scenario_id","target_time"]
    else:key=["network","scenario_id","time_id"]
    if df.duplicated(key).any():raise ValueError("Duplicate benchmark identifier.")
    split=read_json(Path(base)/"split_manifest.json")
    expected=pd.DataFrame([(n,i) for n in protocol["networks"] for i in range(protocol["expected_scenarios_per_network"])],columns=["network","scenario_id"])
    audit_split(expected,split)
    if split["hash"]!=manifest["split_hash"]:
        raise ValueError("Split manifest does not match prepared data.")
    check=partition_rows(df.drop(columns="partition"),split)
    if not check.partition.equals(df.partition):raise ValueError("Rows do not match the frozen split.")
    return df

def model_specs(protocol:dict):
    yield "train_mean",None,None
    yield "reference",None,None
    yield "ridge",None,make_pipeline(StandardScaler(),Ridge(alpha=protocol["models"]["ridge"]["alpha"]))
    h=protocol["models"]["histgb"]
    yield "histgb",None,HistGradientBoostingRegressor(**h,early_stopping=False,random_state=42)
    from xgboost import XGBRegressor
    p=protocol["models"]["xgb"]
    for seed in p["seeds"]:
        params={k:v for k,v in p.items() if k!="seeds"}
        yield "xgb",seed,XGBRegressor(**params,random_state=seed,tree_method="hist",objective="reg:squarederror",verbosity=0)

def metrics(y,pred):
    y=np.asarray(y,dtype=float);p=np.asarray(pred,dtype=float)
    delta=p-y
    return dict(mae=float(mean_absolute_error(y,p)),rmse=float(mean_squared_error(y,p)**.5),
                r2=float(r2_score(y,p)),p95_abs=float(np.quantile(abs(delta),.95)),
                bias=float(delta.mean()))

def scenario_summary(frame,y,pred):
    tmp=frame[["network","scenario_id"]].copy()
    delta=np.asarray(pred,dtype=float)-np.asarray(y,dtype=float)
    tmp["abs_error"]=abs(delta);tmp["sq_error"]=delta**2;tmp["bias"]=delta
    return tmp.groupby(["network","scenario_id"],sort=True).agg(
        rows=("abs_error","size"),mae=("abs_error","mean"),mse=("sq_error","mean"),bias=("bias","mean")).reset_index()

def bootstrap_mae(summary:pd.DataFrame,seed:int,repetitions:int):
    # Stratified scenario-level cluster bootstrap: each resampled group
    # contributes its original number of rows. Conditional on networks.
    rng=np.random.default_rng(seed);samples=np.zeros(repetitions);weights=np.zeros(repetitions)
    for _,g in summary.groupby("network",sort=True):
        mae=g.mae.to_numpy();n=g.rows.to_numpy()
        draw=rng.integers(0,len(g),size=(repetitions,len(g)))
        samples+=(mae[draw]*n[draw]).sum(axis=1)
        weights+=n[draw].sum(axis=1)
    if (weights<=0).any():raise ValueError("No valid bootstrap groups.")
    lo,hi=np.quantile(samples/weights,[.025,.975])
    return float(lo),float(hi)

def compare(base:Path,protocol_path:Path,out:Path) -> dict:
    protocol=read_json(protocol_path);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    rows=[];scenario_rows=[];by_network=[]
    for track,cfg in protocol["tracks"].items():
        frame=load_benchmark(base,track,protocol)
        for fold in [None,*protocol["networks"]]:
            a,b,c=fold_rows(frame,fold)
            key="scenario_grouped" if fold is None else "leave_network_out:"+fold
            feats=cfg["features"];target=cfg["target"]
            x=[v[feats].to_numpy(dtype=float) for v in (a,b,c)]
            y=[v[target].to_numpy(dtype=float) for v in (a,b,c)]
            for name,seed,model in model_specs(protocol):
                t=time.perf_counter()
                if model is not None:model.fit(x[0],y[0])
                fit_s=time.perf_counter()-t
                results={};summaries={}
                for label,v,xx,yy in (("validation",b,x[1],y[1]),("test",c,x[2],y[2])):
                    t=time.perf_counter()
                    if name=="train_mean":pred=np.full(len(yy),y[0].mean())
                    elif name=="reference":pred=v[cfg["reference"]].to_numpy(dtype=float)
                    else:pred=model.predict(xx)
                    pred=prediction_matrix(pred,len(yy),"Benchmark prediction",1).ravel()
                    elapsed=time.perf_counter()-t
                    results[label]=metrics(yy,pred)
                    results[label]["predict_ms_per_1000"]=elapsed*1000*1000/len(yy)
                    summaries[label]=scenario_summary(v,yy,pred)
                    if label=="test":
                        for network,ix in v.reset_index(drop=True).groupby("network",sort=True).groups.items():
                            m=metrics(yy[np.asarray(ix)],pred[np.asarray(ix)])
                            by_network.append({"track":track,"fold":key,"model":name,"seed":seed,"network":network,"n":len(ix),**m})
                lower,upper=bootstrap_mae(summaries["test"],protocol["bootstrap"]["seed"],protocol["bootstrap"]["repetitions"])
                rec={
                    "track":track,"fold":key,"model":name,"seed":seed,
                    "train_rows":len(a),"validation_rows":len(b),"test_rows":len(c),
                    "train_groups":a.groupby(["network","scenario_id"]).ngroups,
                    "validation_groups":b.groupby(["network","scenario_id"]).ngroups,
                    "test_groups":c.groupby(["network","scenario_id"]).ngroups,
                    "fit_seconds":fit_s,"test_mae_ci_lo":lower,"test_mae_ci_hi":upper,
                    **{f"{k}_{metric}":value for k,v in results.items() for metric,value in v.items()}
                }
                rows.append(rec)
                for status,summ in summaries.items():
                    summ=summ.assign(track=track,fold=key,model=name,seed=-1 if seed is None else seed,partition=status)
                    scenario_rows.append(summ)
                print(f"{track:8} {key:36} {name:10} seed={str(seed):4} val MAE={rec['validation_mae']:.5f} test MAE={rec['test_mae']:.5f}",flush=True)
    results=pd.DataFrame(rows)
    results.to_csv(out/"baseline_runs.csv",index=False,float_format="%.9g")
    pd.DataFrame(by_network).to_csv(out/"network_metrics.csv",index=False,float_format="%.9g")
    pd.concat(scenario_rows,ignore_index=True).to_csv(out/"scenario_metrics.csv.gz",index=False,compression={"method":"gzip","mtime":0},float_format="%.9g")
    # Selection by mean validation MAE across the prespecified stochastic seeds,
    # not by the observed test results. Test metrics here are descriptive.
    selected=[]
    for (track,fold),group in results.groupby(["track","fold"],sort=True):
        # Compare model families, not individual seeds (no cherry-picking).
        family=group.groupby("model",sort=True).agg(validation_mae=("validation_mae","mean"),test_mae=("test_mae","mean"),test_rmse=("test_rmse","mean"),test_r2=("test_r2","mean"),fit_seconds=("fit_seconds","mean"))
        name=family.validation_mae.idxmin()
        selected.append({"track":track,"fold":fold,"selected_by_validation":name,**{k:float(v) for k,v in family.loc[name].items()}})
    write_json(out/"selected_by_validation.json",selected)
    # Exploratory matched comparison of validation-selected model families
    # against the preregistered reference. Not a familywise significance test.
    scenario=pd.concat(scenario_rows,ignore_index=True)
    paired=[]
    for item in selected:
        view=scenario[(scenario.track==item["track"])&(scenario.fold==item["fold"])&(scenario.partition=="test")]
        fam=view.groupby(["model","network","scenario_id"],sort=True).agg(rows=("rows","first"),mae=("mae","mean")).reset_index()
        reference=fam[fam.model=="reference"].drop(columns="model").rename(columns={"mae":"reference_mae"})
        candidate=fam[fam.model==item["selected_by_validation"]].drop(columns="model").rename(columns={"mae":"candidate_mae"})
        match=candidate.merge(reference,on=["network","scenario_id","rows"],validate="one_to_one")
        if len(match)!=len(candidate) or len(match)!=len(reference):
            raise ValueError("Unpaired scenario-level test evidence.")
        delta=match.assign(mae=match.candidate_mae-match.reference_mae)
        lo,hi=bootstrap_mae(delta,protocol["bootstrap"]["seed"],protocol["bootstrap"]["repetitions"])
        paired.append({"track":item["track"],"fold":item["fold"],"candidate":item["selected_by_validation"],
                       "scenario_groups":len(match),"candidate_mae":float(np.average(match.candidate_mae,weights=match.rows)),
                       "reference_mae":float(np.average(match.reference_mae,weights=match.rows)),
                       "delta_mae_candidate_minus_reference":float(np.average(delta.mae,weights=delta.rows)),
                       "delta_ci_lo":lo,"delta_ci_hi":hi,
                       "note":"descriptive paired scenario bootstrap, conditional on benchmark networks"})
    pd.DataFrame(paired).to_csv(out/"paired_comparisons.csv",index=False,float_format="%.9g")
    from importlib.metadata import version
    env={"python":platform.python_version(),"machine":platform.machine(),"numpy":version("numpy"),"pandas":version("pandas"),"scikit-learn":version("scikit-learn"),"xgboost":__import__("xgboost").__version__,"pyarrow":version("pyarrow")}
    meta={"protocol_hash":canonical_hash(protocol),"data_manifest_sha256":sha256_file(Path(base)/"data_manifest.json"),
          "runs":len(results),"benchmark_folds":len(selected),"environment":env,
          "reserve_evaluations":0,"selection":"mean validation MAE across model family seeds",
          "metrics_scope":"synthetic DiTEC aggregate pressure; descriptive, not field performance"}
    write_json(out/"run_manifest.json",meta)
    return meta

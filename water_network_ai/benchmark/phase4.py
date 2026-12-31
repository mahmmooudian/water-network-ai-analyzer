"""Independent closed-form vs two-solver verification on passive toy networks."""
from __future__ import annotations
import argparse
from dataclasses import dataclass,replace,asdict
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import warnings
import numpy as np
import pandas as pd
from ..numerical import Series,audit_series,simulator_converged,series_arrays,display_payload
from ..validation import InvalidEvidenceError
from .manifests import read_json,write_json,canonical_hash,sha256_file

N=1.852

@dataclass(frozen=True)
class Pipe:
    name:str
    start:str
    end:str
    length:float
    diameter:float
    roughness:float
    @property
    def resistance(self):
        # Textbook SI Hazen-Williams approximation, independently evaluated.
        return 10.67*self.length/(self.roughness**N*self.diameter**4.87)

@dataclass(frozen=True)
class Case:
    case_id:str
    family:str
    nodes:tuple[str,...]
    pipes:tuple[Pipe,...]
    elevations:tuple[float,...]
    source_head:float
    base_demands:tuple[float,...]
    multipliers:tuple[float,...]
    times:tuple[int,...]
    synthetic_only:bool=True
    @property
    def demands(self):return np.asarray(self.multipliers)[:,None]*np.asarray(self.base_demands)[None,:]
    @property
    def incidence(self):
        x=np.zeros((len(self.nodes),len(self.pipes)))
        for j,p in enumerate(self.pipes):x[self.nodes.index(p.start),j]=-1;x[self.nodes.index(p.end),j]=1
        return x
    def signed_headloss(self,q):return np.sign(q)*abs(q)**N*np.asarray([p.resistance for p in self.pipes])

def make_case(family,i,protocol):
    rng=np.random.default_rng(protocol["seed"]+protocol["case_families"].index(family)*1000+i)
    if family=="single":nodes=("s","a");edge=[("s","a")]
    elif family=="series":nodes=("s","a","b");edge=[("s","a"),("a","b")]
    elif family=="fork":nodes=("s","a","b","c");edge=[("s","a"),("a","b"),("a","c")]
    elif family=="parallel":nodes=("s","a");edge=[("s","a"),("s","a")]
    elif family=="diamond":nodes=("s","a","b","c");edge=[("s","a"),("a","c"),("s","b"),("b","c")]
    elif family=="reverse":nodes=("s","a","b");edge=[("a","s"),("b","a")]
    else:raise ValueError("Unknown artificial case")
    pipes=tuple(Pipe(f"e{j}",u,v,float(rng.uniform(60,200)),float(rng.uniform(.08,.15)),float(rng.uniform(105,135))) for j,(u,v) in enumerate(edge))
    demand=rng.uniform(.0005,.0018,len(nodes)-1)
    if family=="diamond":demand[:2]=0
    # Include a zero-demand snapshot in a known simple case, exercising sign/zero.
    multiplier=rng.uniform(.75,1.25,protocol["snapshots"])
    if family=="single" and i==0:multiplier[0]=0.
    return Case(f"{protocol.get('case_prefix','')}{family}-{i:02d}",family,nodes,pipes,(0.,*rng.uniform(5,15,len(nodes)-1)),float(rng.uniform(45,60)),tuple(demand),tuple(multiplier),tuple(j*protocol["step_seconds"] for j in range(protocol["snapshots"])))

def case_fingerprint(case):
    record=asdict(case);record.pop("case_id")
    return canonical_hash(record)

def reference(case):
    """Explicit topology-specific closed-form series and parallel flow solution."""
    d=case.demands;r=np.asarray([p.resistance for p in case.pipes])
    t=len(case.times);q=np.zeros((t,len(r)))
    if case.family=="single":q[:,0]=d[:,0]
    elif case.family in ("series","reverse"):
        q[:,0]=d.sum(1);q[:,1]=d[:,1]
        if case.family=="reverse":q=-q
    elif case.family=="fork":q[:,0]=d.sum(1);q[:,1:]=d[:,1:]
    elif case.family=="parallel":
        split=r**(-1/N);split/=split.sum();q=d[:,0,None]*split
    elif case.family=="diamond":
        split=np.asarray([r[0]+r[1],r[2]+r[3]])**(-1/N);split/=split.sum()
        q[:,0]=q[:,1]=d[:,2]*split[0];q[:,2]=q[:,3]=d[:,2]*split[1]
    else:raise ValueError("Unknown case")
    loss=case.signed_headloss(q)
    h=np.full((t,len(case.nodes)),np.nan);h[:,0]=case.source_head
    for _ in range(len(case.nodes)):
        for j,p in enumerate(case.pipes):
            a=case.nodes.index(p.start);b=case.nodes.index(p.end)
            if np.isfinite(h[:,a]).all() and not np.isfinite(h[:,b]).all():h[:,b]=h[:,a]-loss[:,j]
            elif np.isfinite(h[:,b]).all() and not np.isfinite(h[:,a]).all():h[:,a]=h[:,b]+loss[:,j]
    demand=np.column_stack([-d.sum(1),d]);p=h-np.asarray(case.elevations);p[:,0]=0.
    if not np.isfinite(h).all() or np.max(abs(q@case.incidence.T-demand))>1e-12 or np.max(abs(h@(-case.incidence)-loss))>1e-10:raise ValueError("Analytical reference inconsistent")
    frame=lambda a,columns:pd.DataFrame(a,index=case.times,columns=columns)
    return Series(case.case_id,"closed_form",frame(h,case.nodes),frame(p,case.nodes),frame(q,[p.name for p in case.pipes]),frame(demand,case.nodes))

def build_wn(case):
    import wntr
    wn=wntr.network.WaterNetworkModel()
    wn.options.hydraulic.headloss="H-W";wn.options.hydraulic.demand_model="DDA"
    wn.options.time.duration=case.times[-1];wn.options.time.hydraulic_timestep=case.times[1]-case.times[0]
    wn.options.time.pattern_timestep=wn.options.time.hydraulic_timestep;wn.options.time.report_timestep=wn.options.time.hydraulic_timestep
    wn.add_reservoir("s",base_head=case.source_head)
    wn.add_pattern("synthetic",list(case.multipliers))
    for node,z,d in zip(case.nodes[1:],case.elevations[1:],case.base_demands):
        wn.add_junction(node,elevation=float(z),base_demand=float(d),demand_pattern="synthetic")
    for p in case.pipes:wn.add_pipe(p.name,p.start,p.end,length=p.length,diameter=p.diameter,roughness=p.roughness)
    return wn

def simulate(case,engine,newton_tol=None):
    import wntr
    net=build_wn(case)
    t=time.perf_counter()
    with warnings.catch_warnings(record=True) as seen,TemporaryDirectory(prefix="toy-verify-") as tmp:
        warnings.simplefilter("always")
        if engine=="epanet_2.2":res=wntr.sim.EpanetSimulator(net).run_sim(file_prefix=str(Path(tmp)/"passive"),version=2.2,convergence_error=True)
        elif engine=="wntr_newton":res=wntr.sim.WNTRSimulator(net).run_sim(convergence_error=True,solver_options={"TOL":newton_tol} if newton_tol is not None else None)
        else:raise ValueError("Unknown simulator")
    elapsed=time.perf_counter()-t
    return Series(case.case_id,engine,res.node["head"].copy(),res.node["pressure"].copy(),res.link["flowrate"].copy(),res.node["demand"].copy(),converged=simulator_converged(res)),elapsed,len(seen)

def failure_variants(series,ref,case):
    def mutate(frame,row,col,change):
        f=frame.copy();f.iloc[row,col]=change(f.iloc[row,col]);return f
    def duplicate(frame):
        return pd.concat([frame.iloc[:1],frame.iloc[:1],frame.iloc[2:]])
    return [
        ("missing_candidate",None,ref),
        ("missing_reference",series,None),
        ("reference_same_engine",series,replace(ref,engine=series.engine)),
        ("case_provenance",replace(series,case_id="different"),ref),
        ("unsupported_engine",replace(series,engine="model"),ref),
        ("wrong_units",replace(series,units=dict(series.units,flow="L/s")),ref),
        ("convergence_failure",replace(series,converged=False),ref),
        ("empty_pressure",replace(series,pressure=series.pressure.iloc[0:0]),ref),
        ("missing_node",replace(series,head=series.head.iloc[:,:-1]),ref),
        ("duplicate_column",replace(series,head=pd.concat([series.head,series.head.iloc[:,:1]],axis=1)),ref),
        ("duplicate_time",replace(series,pressure=duplicate(series.pressure)),ref),
        ("incomplete_time",replace(series,flow=series.flow.iloc[:-1]),ref),
        ("shifted_time",replace(series,demand=series.demand.set_axis(series.demand.index+1)),ref),
        ("nan_pressure",replace(series,pressure=mutate(series.pressure,0,0,lambda _:np.nan)),ref),
        ("inf_flow",replace(series,flow=mutate(series.flow,0,0,lambda _:np.inf)),ref),
        ("nonnumeric_head",replace(series,head=mutate(series.head.astype(object),0,0,lambda _:"invalid")),ref),
        ("head_bias",replace(series,head=mutate(series.head,0,0,lambda x:x+1)),ref),
        ("pressure_bias",replace(series,pressure=mutate(series.pressure,0,0,lambda x:x+1)),ref),
        ("flow_bias",replace(series,flow=mutate(series.flow,0,0,lambda x:x+.0001)),ref),
        ("demand_bias",replace(series,demand=mutate(series.demand,0,0,lambda x:x+.0001)),ref),
        ("reference_corrupted",series,replace(ref,head=mutate(ref.head,0,0,lambda _:np.nan))),
        ("finite_reference_inconsistent",series,replace(ref,head=mutate(ref.head,0,0,lambda x:x+1))),
    ]

def run(protocol_path,out):
    p=read_json(protocol_path);out.mkdir(parents=True,exist_ok=True)
    rows=[];cross=[];fail=[];samples=[];manifest=[];accepted=0
    for family in p["case_families"]:
        for i in range(p["cases_per_family"]):
            case=make_case(family,i,p);ref=reference(case);r=series_arrays(ref,case)
            series={}
            for engine in p["engines"][:2]:
                try:candidate,elapsed,nwarn=simulate(case,engine,p.get("newton_tol"))
                except Exception as exc:
                    rows.append(dict(case=case.case_id,family=family,engine=engine,accepted=False,status="REJECTED_SIMULATOR_EXCEPTION",reasons=type(exc).__name__))
                    continue
                audit=audit_series(candidate,ref,case,p["tolerances"])
                rows.append(dict(case=case.case_id,family=family,engine=engine,seconds=elapsed,warnings=nwarn,accepted=audit.accepted,status=audit.status.value,reasons="|".join(audit.reasons),evidence_sha256=audit.evidence_sha256,reference_sha256=audit.reference_sha256,**audit.metrics))
                if audit.accepted:
                    accepted+=1;a=series_arrays(candidate,case);series[engine]=a
                    if i==0:
                        for k,t in enumerate(case.times):
                            samples.append(dict(case=case.case_id,engine=engine,time_s=t,mean_pressure=float(a["pressure"][k,1:].mean()),reference_mean_pressure=float(r["pressure"][k,1:].mean())))
                if i==0 and audit.accepted:
                    for name,bad,badref in failure_variants(candidate,ref,case):
                        v=audit_series(bad,badref,case,p["tolerances"])
                        withheld=not v.accepted and not display_payload(bad,v,case)["data_available"]
                        fail.append(dict(case=case.case_id,engine=engine,failure=name,status=v.status.value,reasons="|".join(v.reasons),rejected=not v.accepted,withheld=withheld))
                    changed=replace(candidate,pressure=candidate.pressure+0.001)
                    try:display_payload(changed,audit,case);blocked=False
                    except InvalidEvidenceError:blocked=True
                    fail.append(dict(case=case.case_id,engine=engine,failure="stale_audit_payload",status="REJECTED_STALE_AUDIT" if blocked else "UNEXPECTED_ACCEPT",reasons="AUDIT_CONTENT_CHANGED" if blocked else "",rejected=blocked,withheld=blocked))
            if len(series)==2:
                a,b=[series[e] for e in p["engines"][:2]]
                diff={k+("_m3s" if k in ("flow","demand") else "_m"):float(np.max(abs(a[k]-b[k]))) for k in a}
                cross.append(dict(case=case.case_id,family=family,**diff,cross_pass=all(v<=p["tolerances"][k] for k,v in diff.items())))
            manifest.append({"case":case.case_id,"family":family,"junctions":len(case.nodes)-1,"pipes":len(case.pipes),"snapshots":len(case.times),"case_fingerprint":case_fingerprint(case)})
            print(case.case_id,"engines accepted",len(series),flush=True)
    results=pd.DataFrame(rows);comparisons=pd.DataFrame(cross);faults=pd.DataFrame(fail)
    for name,df in (("solver_cases.csv",results),("cross_solver.csv",comparisons),("failure_matrix.csv",faults),("sample_timeseries.csv",pd.DataFrame(samples))):
        df.to_csv(out/name,index=False,float_format="%.12g")
    write_json(out/"case_manifest.json",manifest)
    import wntr,platform
    meta={"protocol_hash":canonical_hash(p),"case_count":len(manifest),"expected_engine_runs":len(manifest)*2,"accepted_engine_runs":accepted,"cross_solver_pass":int(comparisons.cross_pass.sum()) if not comparisons.empty else 0,"cross_solver_total":len(comparisons),"expected_fault_injections":len(p["case_families"])*2*23,"fault_injections":len(faults),"faults_rejected":int(faults.rejected.sum()) if not faults.empty else 0,"faults_withheld":int(faults.withheld.sum()) if not faults.empty else 0,"wntr_version":wntr.__version__,"python":platform.python_version(),"scope":p["scope"],"newton_tol":p.get("newton_tol",1e-6),"artifacts":{x.name:sha256_file(x) for x in out.glob("*.csv")}}
    write_json(out/"run_manifest.json",meta);print(meta,flush=True)
    return meta

def main():
    a=argparse.ArgumentParser();a.add_argument("--protocol",type=Path,default=Path("protocol/phase4.json"));a.add_argument("--out",type=Path,default=Path("results/phase4"));v=a.parse_args();m=run(v.protocol,v.out)
    if m["accepted_engine_runs"]!=m["expected_engine_runs"] or m["cross_solver_pass"]!=m["case_count"] or m["fault_injections"]!=m["expected_fault_injections"] or m["faults_rejected"]!=m["fault_injections"] or m["faults_withheld"]!=m["fault_injections"]:raise SystemExit(1)
if __name__=="__main__":main()

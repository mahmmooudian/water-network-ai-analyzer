"""Generate the bundled artificial monitoring demo with EPANET, offline."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import hashlib
import warnings
import numpy as np
import pandas as pd
import wntr
from water_network_ai.numerical import strict_frame,simulator_converged

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"water_network_ai/webapp/data"
OUT.mkdir(parents=True,exist_ok=True)

def write(name,value):
    p=OUT/name;p.write_text(json.dumps(value,allow_nan=False,separators=(",",":"),sort_keys=True)+"\n")
    return {"sha256":hashlib.sha256(p.read_bytes()).hexdigest(),"bytes":p.stat().st_size}

def build_net(profile):
    rng=np.random.default_rng(55213)
    wn=wntr.network.WaterNetworkModel()
    wn.options.time.duration=24*3600;wn.options.time.hydraulic_timestep=3600;wn.options.time.report_timestep=3600;wn.options.time.pattern_timestep=3600
    wn.options.hydraulic.demand_model="DDA"
    # Only an invented demonstration network, never a real utility layout.
    hours=np.arange(24)
    shape=.80+.30*np.exp(-((hours-8)/3.0)**2)+.26*np.exp(-((hours-18)/4.0)**2)
    if profile=="day-profile":pattern=shape
    elif profile=="evening-profile":pattern=.70+.60*np.exp(-((hours-18)/3.5)**2)+.20*np.exp(-((hours-7)/4.)**2)
    elif profile=="steady-profile":pattern=np.full(24,.88)
    else:raise ValueError("Unknown demo profile")
    wn.add_pattern("synthetic_daily",pattern.tolist())
    nodes=[];links=[]
    wn.add_reservoir("R-01",base_head=45,coordinates=(50,210))
    nodes.append({"id":"R-01","kind":"reservoir","name":"Source reservoir","x":50,"y":210,"elevation_m":None})
    # Coordinates in an invented, dimensionless screen space.
    coords=[(155,115),(300,100),(435,112),(575,95),(735,120),
            (172,220),(305,207),(445,220),(590,212),(738,235),
            (147,335),(288,335),(430,325),(590,338),(740,340),
            (170,450),(315,440),(445,455),(585,445),(740,455)]
    for i,(x,y) in enumerate(coords):
        name=f"J-{i+1:02d}";el=float(rng.uniform(7,14))
        wn.add_junction(name,base_demand=float(rng.uniform(.00055,.0015)),demand_pattern="synthetic_daily",elevation=el,coordinates=(x,y))
        nodes.append({"id":name,"kind":"junction","name":f"Junction {i+1:02d}","x":x,"y":y,"elevation_m":round(el,3)})
    wn.add_tank("T-01",elevation=46,init_level=5,min_level=0,max_level=12,diameter=22,coordinates=(820,55))
    nodes.append({"id":"T-01","kind":"tank","name":"Storage tank","x":820,"y":55,"elevation_m":46.})
    # Passive display of synthetic asset types, no remote or interactive controls.
    wn.add_curve("demo_curve","HEAD",[(0.,18.),(.025,12.),(.05,0.5)])
    wn.add_pump("PU-01","R-01","J-06",pump_type="HEAD",pump_parameter="demo_curve")
    links.append({"id":"PU-01","kind":"pump","name":"Demo pump","source":"R-01","target":"J-06"})
    def pipe(u,v):
        n=f"P-{len([x for x in links if x['kind']=='pipe'])+1:02d}"
        wn.add_pipe(n,u,v,length=float(rng.uniform(115,240)),diameter=float(rng.uniform(.12,.19)),roughness=125.)
        links.append({"id":n,"kind":"pipe","name":f"Pipe {n[2:]}","source":u,"target":v})
    for i in range(20):
        if i%5!=4:pipe(f"J-{i+1:02d}",f"J-{i+2:02d}")
        if i<15 and (i%5 in (0,2,4) or i==6):pipe(f"J-{i+1:02d}",f"J-{i+6:02d}")
    pipe("J-05","T-01")
    wn.add_valve("V-01","J-09","J-14",diameter=.15,valve_type="TCV",minor_loss=0.,initial_setting=2.)
    links.append({"id":"V-01","kind":"valve","name":"Demo valve","source":"J-09","target":"J-14"})
    return wn,nodes,links

def make(profile,title,description):
    wn,nodes,links=build_net(profile)
    expected=np.arange(25)*3600
    with TemporaryDirectory(prefix="water-monitor-toy-") as tmp,warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        res=wntr.sim.EpanetSimulator(wn).run_sim(file_prefix=str(Path(tmp)/"demo"),version=2.2,convergence_error=True)
    if not simulator_converged(res):raise ValueError("Demo simulator failed convergence")
    ns=[x["id"] for x in nodes];ls=[x["id"] for x in links]
    def result(table,key,names):
        return strict_frame(table[key],expected,names,key).round(8)
    pressure=result(res.node,"pressure",ns)
    head=result(res.node,"head",ns)
    demand=result(res.node,"demand",ns)*1000
    flow=result(res.link,"flowrate",ls)*1000
    status=result(res.link,"status",ls)
    if not np.isfinite(pressure).all():raise ValueError("Invalid demo")
    return {"id":profile,"title":title,"description":description,"times_h":list(range(25)),
        "nodes":nodes,"links":links,"pressure_m":pressure.tolist(),"head_m":head.tolist(),"demand_lps":demand.tolist(),"flow_lps":flow.tolist(),"link_status":status.astype(int).tolist(),
        "evidence_status":"UNVERIFIED_SIMULATION","scope":"Entirely artificial network · offline replay · no live telemetry or controls",
        "simulator":f"EPANET 2.2 via WNTR {wntr.__version__}","quality":{"converged":True,"complete":True,"warnings":len(seen),"snapshot_count":25,"finite_values":int(pressure.size+head.size+demand.size+flow.size+status.size)},
        "units":{"pressure":"m","head":"m","demand":"L/s","flow":"L/s","time":"h"}}

def model_examples():
    # Predetermined first scenario by numeric ID, not best-case selection.
    from water_network_ai.benchmark.gnn_evaluate import restore,make_rows,predict,subgroup
    from water_network_ai.benchmark.manifests import read_json
    from water_network_ai.numerical import audit_estimate
    examples=[]
    for profile,folder in (("mild","gnn"),("weighted","gnn_weighted")):
        pp=read_json(ROOT/"protocol"/(folder+".json"));mp=read_json(ROOT/"protocol"/(folder+"_model.json"))
        base=ROOT/"benchmarks"/folder;out=ROOT/"results"/folder;f,models=restore(base,out,pp,mp)
        family=f["best_neural"]
        for partition,graph in (("test",pp["graphs"]["source"][0]),("unseen",pp["graphs"]["unseen"][0])):
            rows=make_rows(base,[graph],partition,pp)
            scenario=int(rows["scenario"].min());view=subgroup(rows,(rows["scenario"]==scenario)&(rows["fraction"]==.25))
            pred=predict(view,family,models);truth=view["y"];mask=view["mask"][0]
            radius=f["calibration_radii"][family][f"{graph}|0.25"] if partition=="test" else max(v for k,v in f["calibration_radii"][family].items() if k.endswith("|0.25"))
            lo=pred-radius;hi=pred+radius
            audit=audit_estimate(pred,lo,hi,pred.shape,partition=="test" and f["selected"]==family)
            if audit.status.value!="ESTIMATE_UNVERIFIED":raise ValueError("Invalid frozen model example")
            examples.append({"profile":profile,"partition":partition,"graph":graph,"family":family,"scenario":scenario,"sensor_fraction":.25,
                "times_h":view["time"].tolist(),"observed":mask.tolist(),"truth_m":truth.tolist(),"estimate_m":pred.tolist(),"lower_m":lo.tolist(),"upper_m":hi.tolist(),"radius_m":radius,"evidence_status":audit.status.value,"reasons":list(audit.reasons)})
    return examples

def research():
    r=ROOT/"results"
    p3=pd.read_csv(r/"phase3/clean_summary.csv")
    g=pd.read_csv(r/"gnn_comparison/macro_metrics.csv")
    p4=[json.loads((r/k/"run_manifest.json").read_text()) for k in ("phase4_initial","phase4","phase4_fresh")]
    from water_network_ai.benchmark.hardening_evidence import summarize
    from water_network_ai.benchmark.rc3_evidence import summarize as confirmatory
    return {"confirmatory":confirmatory(ROOT),"hardening":summarize(ROOT),"examples":model_examples(),"aggregate":p3[(p3.partition.isin(["fresh_reserve","fresh_external"]))][["track","partition","variant","candidate","mae","scenario_coverage","mean_width"]].to_dict("records"),
            "graph":g[(g.noise==0)&(g.family.isin(["pressure_mean","head_mean","harmonic_head","mlp","gcn","sage","sage_harmonic"]))][["profile","partition","family","mae","coverage","width"]].to_dict("records"),
            "verification":{"initial":p4[0],"remediated":p4[1],"fresh":p4[2],"status":"VERIFIED_SYNTHETIC_NUMERICAL","scope":"Passive analytic toy cases only; separate from monitoring demo."},
            "notes":["Aggregate models: reserve evidence applies to simulated known networks; external coverage failed.","Weighted GraphSAGE-Harmonic reduces error in known-network synthetic scenarios, but loses to harmonic on unseen topologies.","The 22-node monitoring demo includes active asset types not covered by the passive Phase 4 verification. It is labeled unverified simulation.","No field validation, live connection or autonomous operational action."]}

def main():
    files={}
    for name,title,desc in (("day-profile","Daily reference","Synthetic morning and evening demand profile"),("evening-profile","Evening profile","Alternate synthetic time-varying demand profile"),("steady-profile","Steady profile","Constant synthetic comparison profile")):
        v=make(name,title,desc);files[name+".json"]=write(name+".json",v);print(name,len(v["nodes"]),len(v["links"]),v["quality"],float(np.min(v["pressure_m"])),float(np.max(v["pressure_m"])),flush=True)
    files["research.json"]=write("research.json",research())
    write("manifest.json",{"version":"phase5-v1","files":files,"scope":"synthetic only"})
if __name__=="__main__":main()

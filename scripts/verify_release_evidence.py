"""Reconcile stored synthetic evidence and checksum-bound artifacts; no model refit."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from water_network_ai.webapp.api import load_store  # noqa: E402

def read(path):return json.loads(path.read_text(encoding="utf-8"))
def rows(path):
    with path.open(newline="",encoding="utf-8") as file:return list(csv.DictReader(file))
def verify(profile):
    checks=[];absent=[]
    def hashed(path,expected,optional=False):
        if optional and profile=="public" and not path.exists():
            absent.append(str(path.relative_to(ROOT)));return
        if not path.is_file():raise ValueError(f"Missing artifact: {path}")
        actual=hashlib.sha256(path.read_bytes()).hexdigest()
        if actual!=expected:raise ValueError(f"Checksum mismatch: {path}")
        checks.append(str(path.relative_to(ROOT)))
    for folder,filename in [("phase2","data_manifest.json"),("phase3","external_manifest.json"),("phase3/followup","external_manifest.json")]:
        base=ROOT/"benchmarks"/folder
        for name,meta in read(base/filename)["files"].items():
            hashed(base/name,meta["sha256"],optional=True)
    for profile_id in ("gnn","gnn_weighted"):
        data=ROOT/"benchmarks"/profile_id;res=ROOT/"results"/profile_id
        for name,meta in read(data/"manifest.json")["files"].items():hashed(data/(name+".npz"),meta["sha256"])
        frozen=read(res/"frozen_selection.json")
        for name,digest in frozen["artifacts"].items():hashed(res/"weights"/name,digest)
        hashed(res/"frozen_selection.json",read(res/"run_manifest.json")["frozen_sha256"])
        hashed(data/"manifest.json",frozen["data_manifest_hash"])
    numeric={}
    for folder in ("phase4","phase4_fresh","phase4_initial","phase4_fresh_overlap"):
        base=ROOT/"results"/folder;meta=read(base/"run_manifest.json")
        for name,digest in meta["artifacts"].items():hashed(base/name,digest)
        numeric[folder]=meta
        assert sum(x["accepted"]=="True" for x in rows(base/"solver_cases.csv"))==meta["accepted_engine_runs"]
        assert sum(x["cross_pass"]=="True" for x in rows(base/"cross_solver.csv"))==meta["cross_solver_pass"]
        assert sum(x["withheld"]=="True" for x in rows(base/"failure_matrix.csv"))==meta["faults_withheld"]
    base=ROOT/"results"/"phase3";meta=read(base/"run_manifest.json")
    hashed(base/"frozen_selection.json",meta["frozen_selection_sha256"])
    hashed(ROOT/"benchmarks/phase3/external_manifest.json",meta["external_manifest_sha256"])
    hashed(ROOT/"benchmarks/phase2/data_manifest.json",read(ROOT/"results/phase2/run_manifest.json")["data_manifest_sha256"])
    data=ROOT/"water_network_ai/webapp/data"
    for name,info in read(data/"manifest.json")["files"].items():hashed(data/name,info["sha256"])
    store=load_store()
    aggregate={(r["track"],r["partition"],r["variant"],r["candidate"]):r for r in rows(ROOT/"results/phase3/clean_summary.csv")}
    graph={(r["profile"],r["partition"],r["family"]):r for r in rows(ROOT/"results/gnn_comparison/macro_metrics.csv") if float(r["noise"])==0}
    def same(a,b):return math.isclose(float(a),float(b),rel_tol=1e-9,abs_tol=1e-10)
    for item in store.research.aggregate:
        origin=aggregate[(item.track,item.partition,item.variant,item.candidate)]
        assert all(same(getattr(item,key),origin[key]) for key in ("mae","scenario_coverage","mean_width"))
    for item in store.research.graph:
        origin=graph[(item.profile,item.partition,item.family)]
        assert all(same(getattr(item,key),origin[key]) for key in ("mae","coverage","width"))
    hardening={}
    for trial in ("hardening","hardening_robust","hardening_declared"):
        base=ROOT/"benchmarks"/trial;res=ROOT/"results"/trial;run=read(res/"run_manifest.json");frozen=read(res/"freeze.json")
        hashed(res/"freeze.json",run["freeze_sha256"])
        hashed(base/"blind"/"manifest.json",run["blind_manifest_sha256"])
        for role,digest in frozen["data_hashes"].items():hashed(base/role/"manifest.json",digest)
        for role in ("train","selection","calibration","blind"):
            for name,info in read(base/role/"manifest.json")["files"].items():hashed(base/role/(name+".npz"),info["sha256"])
        for name,digest in {**run["files"],**run.get("exploratory_diagnostics",{})}.items():hashed(res/name,digest)
        for row in rows(res/"macro_summary.csv"):hardening[(trial,float(row["noise"]))]=row
    for item in store.research.hardening:
        origin=hardening[(item.trial,item.noise_m)]
        assert all(same(getattr(item,key),origin[key]) for key in ("harmonic_mae","selected_mae","fixed_coverage","adaptive_coverage","fixed_width","adaptive_width","support_rate"))
        if item.supported_coverage is not None:assert same(item.supported_coverage,origin["supported_coverage"])
    assert len(store.research.hardening)==len(hardening)==9
    base=ROOT/"benchmarks/rc3_confirmatory";res=ROOT/"results/rc3_confirmatory";run=read(res/"run_manifest.json");frozen=read(res/"freeze.json")
    hashed(res/"freeze.json",run["freeze_sha256"])
    hashed(base/"calibration"/"manifest.json",frozen["calibration_manifest_hash"])
    hashed(base/"blind"/"manifest.json",run["blind_manifest_sha256"])
    for role in ("calibration","blind"):
        for name,info in read(base/role/"manifest.json")["files"].items():hashed(base/role/(name+".npz"),info["sha256"])
    for name,digest in run["files"].items():hashed(res/name,digest)
    stats={float(r["noise"]):r for r in rows(res/"paired_graph_statistics.csv")};interval={float(r["noise"]):r for r in rows(res/"interval_statistics.csv")}
    for item in store.research.confirmatory:
        origin=stats[item.noise_m];cov=interval[item.noise_m]
        assert all(same(getattr(item,k),origin[k]) for k in ("graphs","wins","losses","ties","harmonic_mae","selected_mae","holm_p"))
        assert all(same(getattr(item,k),cov[k]) for k in ("adaptive_graph_coverage","adaptive_scenario_coverage","adaptive_width_m"))
    assert len(store.research.confirmatory)==3
    accepted=numeric["phase4"]["accepted_engine_runs"]+numeric["phase4_fresh"]["accepted_engine_runs"]
    faults=numeric["phase4"]["faults_withheld"]+numeric["phase4_fresh"]["faults_withheld"]
    assert accepted==192 and faults==552
    a=numeric["phase4"]["case_count"]+numeric["phase4_fresh"]["case_count"]
    assert a==96
    return {"status":"passed","profile":profile,"hashes_verified":len(checks),"optional_missing":absent,"aggregate_records_reconciled":len(store.research.aggregate),"graph_records_reconciled":len(store.research.graph),"hardening_records_reconciled":len(store.research.hardening),"confirmatory_records_reconciled":len(store.research.confirmatory),"passive_case_count":a,"solver_runs_accepted":accepted,"faults_withheld":faults,"scientific_scope":"Recorded synthetic evidence; integrity/reconciliation only, not new experiments."}

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--profile",choices=["public","full"],required=True);parser.add_argument("--output",type=Path)
    opts=parser.parse_args();result=verify(opts.profile);rendered=json.dumps(result,indent=2)
    if opts.output:opts.output.write_text(rendered+"\n")
    print(rendered)

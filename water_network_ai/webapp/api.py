"""Typed local API for bundled, read-only synthetic monitoring evidence."""
from __future__ import annotations
from pathlib import Path
from typing import Literal
from dataclasses import dataclass
import csv
import hashlib
import io
import json
import math
from fastapi import FastAPI,HTTPException
from fastapi.responses import FileResponse,Response
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware
from water_network_ai import __version__
from pydantic import BaseModel,ConfigDict,Field,model_validator

PACKAGE=Path(__file__).resolve().parent
SCENARIOS=("day-profile","evening-profile","steady-profile")
ScenarioId=Literal["day-profile","evening-profile","steady-profile"]

class Strict(BaseModel):
    model_config=ConfigDict(extra="forbid",allow_inf_nan=False,frozen=True)

class Node(Strict):
    id:str=Field(min_length=1)
    kind:Literal["junction","reservoir","tank"]
    name:str
    x:float
    y:float
    elevation_m:float|None

class Link(Strict):
    id:str=Field(min_length=1)
    kind:Literal["pipe","pump","valve"]
    name:str
    source:str
    target:str

class Quality(Strict):
    converged:bool
    complete:bool
    warnings:int=Field(ge=0)
    snapshot_count:int=Field(gt=0)
    finite_values:int=Field(gt=0)

class Scenario(Strict):
    id:ScenarioId
    title:str
    description:str
    times_h:list[int]
    nodes:list[Node]
    links:list[Link]
    pressure_m:list[list[float]]
    head_m:list[list[float]]
    demand_lps:list[list[float]]
    flow_lps:list[list[float]]
    link_status:list[list[int]]
    evidence_status:Literal["UNVERIFIED_SIMULATION"]
    simulator:str
    scope:str
    quality:Quality
    units:dict[str,str]

    @model_validator(mode="after")
    def check(self):
        n=len(self.nodes);l=len(self.links);t=len(self.times_h)
        if not n or not l or self.times_h!=list(range(t)) or self.quality.snapshot_count!=t or not self.quality.complete or not self.quality.converged:
            raise ValueError("Incomplete synthetic scenario or time grid")
        ids=[x.id for x in self.nodes]; link_ids=[x.id for x in self.links]
        if len(ids)!=len(set(ids)) or len(link_ids)!=len(set(link_ids)) or set(ids)&set(link_ids):
            raise ValueError("Duplicate asset identifiers")
        if any(x.source not in ids or x.target not in ids or x.source==x.target for x in self.links):
            raise ValueError("Invalid graph link")
        for name,width in (("pressure_m",n),("head_m",n),("demand_lps",n),("flow_lps",l),("link_status",l)):
            a=getattr(self,name)
            if len(a)!=t or any(len(row)!=width or any(not math.isfinite(v) for v in row) for row in a):
                raise ValueError("Missing or invalid signal "+name)
        if any(v not in (0,1,2) for row in self.link_status for v in row):raise ValueError("Unknown link status")
        if self.units!={"pressure":"m","head":"m","demand":"L/s","flow":"L/s","time":"h"}:
            raise ValueError("Unit mismatch")
        if self.quality.finite_values!=t*(3*n+2*l):raise ValueError("Signal count mismatch")
        return self

class CatalogItem(Strict):
    id:ScenarioId
    title:str
    description:str
    snapshots:int
    nodes:int
    links:int
    evidence_status:Literal["UNVERIFIED_SIMULATION"]

class Catalog(Strict):
    version:str
    scenarios:list[CatalogItem]
    scope:str

class GraphMetric(Strict):
    profile:str
    partition:str
    family:str
    mae:float
    coverage:float
    width:float

class AggregateMetric(Strict):
    track:str
    partition:str
    variant:str
    candidate:str
    mae:float
    scenario_coverage:float
    mean_width:float

class VerificationEvidence(Strict):
    initial:dict
    remediated:dict
    fresh:dict
    status:Literal["VERIFIED_SYNTHETIC_NUMERICAL"]
    scope:str

class ModelExample(Strict):
    profile:str
    partition:Literal["test","unseen"]
    graph:str
    family:str
    scenario:int
    sensor_fraction:float
    times_h:list[int]
    observed:list[bool]
    truth_m:list[list[float]]
    estimate_m:list[list[float]]
    lower_m:list[list[float]]
    upper_m:list[list[float]]
    radius_m:float=Field(ge=0.)
    evidence_status:Literal["ESTIMATE_UNVERIFIED"]
    reasons:list[str]
    @model_validator(mode="after")
    def validate_arrays(self):
        n=len(self.observed);t=len(self.times_h)
        if not n or not t or not any(self.observed) or all(self.observed) or self.times_h!=list(range(t)):
            raise ValueError("Invalid model example axes")
        for arr in (self.truth_m,self.estimate_m,self.lower_m,self.upper_m):
            if len(arr)!=t or any(len(x)!=n for x in arr):raise ValueError("Model example shape mismatch")
        for row,lo,hi in zip(self.estimate_m,self.lower_m,self.upper_m):
            if any(not lower<=point<=upper for lower,point,upper in zip(lo,row,hi)):
                raise ValueError("Invalid example interval")
        return self

class HardeningMetric(Strict):
    trial:Literal["hardening","hardening_robust","hardening_declared"]
    noise_m:Literal[0.,.25,.75]
    harmonic_mae:float=Field(ge=0.)
    selected_mae:float=Field(ge=0.)
    fixed_coverage:float=Field(ge=0.,le=1.)
    adaptive_coverage:float=Field(ge=0.,le=1.)
    fixed_width:float=Field(ge=0.)
    adaptive_width:float=Field(ge=0.)
    support_rate:float=Field(ge=0.,le=1.)
    supported_coverage:float|None=Field(default=None,ge=0.,le=1.)

class ConfirmatoryMetric(Strict):
    noise_m:Literal[0.,.25,.75]
    graphs:int=Field(gt=0)
    wins:int=Field(ge=0)
    losses:int=Field(ge=0)
    ties:int=Field(ge=0)
    harmonic_mae:float=Field(ge=0.)
    selected_mae:float=Field(ge=0.)
    holm_p:float=Field(ge=0.,le=1.)
    adaptive_graph_coverage:float=Field(ge=0.,le=1.)
    adaptive_scenario_coverage:float=Field(ge=0.,le=1.)
    adaptive_width_m:float=Field(ge=0.)
    @model_validator(mode="after")
    def counts(self):
        if self.wins+self.losses+self.ties!=self.graphs:raise ValueError("Paired group counts mismatch")
        return self

class Research(Strict):
    examples:list[ModelExample]
    aggregate:list[AggregateMetric]
    graph:list[GraphMetric]
    verification:VerificationEvidence
    notes:list[str]
    hardening:list[HardeningMetric]=Field(default_factory=list)
    confirmatory:list[ConfirmatoryMetric]=Field(default_factory=list)

@dataclass(frozen=True)
class Store:
    scenarios:dict[str,Scenario]
    research:Research
    catalog:Catalog

def load_store(directory:Path=PACKAGE/"data")->Store:
    root=Path(directory)
    manifest=json.loads((root/"manifest.json").read_text())
    expected={*[name+".json" for name in SCENARIOS],"research.json"}
    if set(manifest["files"])!=expected:raise ValueError("Bundled demo manifest mismatch")
    parsed={}
    for name in expected:
        b=(root/name).read_bytes()
        entry=manifest["files"][name]
        if len(b)!=entry["bytes"] or hashlib.sha256(b).hexdigest()!=entry["sha256"]:
            raise ValueError("Bundled demo integrity failure: "+name)
        parsed[name]=b
    scenarios={name:Scenario.model_validate_json(parsed[name+".json"]) for name in SCENARIOS}
    if any(k!=v.id for k,v in scenarios.items()):raise ValueError("Scenario identifier mismatch")
    first=scenarios[SCENARIOS[0]]
    if any(v.nodes!=first.nodes or v.links!=first.links or v.times_h!=first.times_h for v in scenarios.values()):
        raise ValueError("Scenario topology or replay grid differs")
    research=Research.model_validate_json(parsed["research.json"])
    catalog=Catalog(version=__version__,scope="Artificial network · local offline monitoring",scenarios=[
        CatalogItem(id=v.id,title=v.title,description=v.description,snapshots=len(v.times_h),nodes=len(v.nodes),links=len(v.links),evidence_status=v.evidence_status) for v in scenarios.values()])
    return Store(scenarios,research,catalog)

def csv_export(scenario:Scenario)->str:
    b=io.StringIO(newline="")
    writer=csv.writer(b)
    writer.writerow(["scenario_id","time_h","asset_id","asset_type","pressure_m","head_m","demand_lps","flow_lps","link_status","evidence_status"])
    for i,h in enumerate(scenario.times_h):
        for j,n in enumerate(scenario.nodes):
            writer.writerow([scenario.id,h,n.id,n.kind,scenario.pressure_m[i][j],scenario.head_m[i][j],scenario.demand_lps[i][j],"","",scenario.evidence_status])
        for j,l in enumerate(scenario.links):
            writer.writerow([scenario.id,h,l.id,l.kind,"","","",scenario.flow_lps[i][j],scenario.link_status[i][j],scenario.evidence_status])
    return b.getvalue()

def create_app(data_dir:Path=PACKAGE/"data")->FastAPI:
    store=load_store(data_dir)
    app=FastAPI(title="Water Network AI Analyzer: local read-only API",version=__version__,docs_url=None,redoc_url=None)
    app.add_middleware(TrustedHostMiddleware,allowed_hosts=["localhost","127.0.0.1"])
    @app.middleware("http")
    async def headers(request,call_next):
        response=await call_next(request)
        response.headers["X-Content-Type-Options"]="nosniff"
        response.headers["Referrer-Policy"]="no-referrer"
        response.headers["Content-Security-Policy"]="default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; object-src 'none'; base-uri 'self'; frame-ancestors 'none'"
        response.headers["Cache-Control"]="no-store"
        return response

    @app.get("/api/v1/health")
    def health():return {"status":"ok","mode":"offline_synthetic","read_only":True}

    @app.get("/api/v1/catalog",response_model=Catalog)
    def catalog():return store.catalog

    @app.get("/api/v1/scenarios/{scenario_id}",response_model=Scenario)
    def scenario(scenario_id:ScenarioId):
        return store.scenarios[scenario_id]

    @app.get("/api/v1/research",response_model=Research)
    def research():return store.research

    @app.get("/api/v1/export/{scenario_id}.csv")
    def export(scenario_id:ScenarioId):
        return Response(csv_export(store.scenarios[scenario_id]),media_type="text/csv",headers={"Content-Disposition":f'attachment; filename="{scenario_id}-synthetic.csv"'})

    @app.get("/api/v1/{unknown:path}",include_in_schema=False)
    def missing(unknown:str):raise HTTPException(404,"Unknown read-only API endpoint")

    @app.get("/",include_in_schema=False)
    def index():return FileResponse(PACKAGE/"static/index.html")
    app.mount("/static",StaticFiles(directory=PACKAGE/"static"),name="static")
    return app

app=create_app()

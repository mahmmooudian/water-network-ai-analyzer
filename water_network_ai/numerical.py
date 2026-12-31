"""Typed, fail-closed numerical evidence for an offline synthetic research UI."""
from __future__ import annotations
from dataclasses import dataclass,field,asdict
import hashlib
import json
from enum import Enum
from typing import Mapping
import numpy as np
import pandas as pd
from .validation import InvalidEvidenceError

UNITS={"head":"m","pressure":"m","flow":"m3/s","demand":"m3/s","time":"s"}

class Status(str,Enum):
    VERIFIED_SYNTHETIC="VERIFIED_SYNTHETIC_NUMERICAL"
    REJECTED="REJECTED_INVALID_EVIDENCE"
    UNVERIFIED="UNVERIFIED_NO_INDEPENDENT_REFERENCE"
    ESTIMATE="ESTIMATE_UNVERIFIED"

@dataclass(frozen=True)
class Audit:
    status:Status
    reasons:tuple[str,...]=()
    metrics:Mapping[str,float]=field(default_factory=dict)
    source:str="offline"
    scope:str="passive synthetic numerical validation only"
    evidence_sha256:str|None=None
    reference_sha256:str|None=None
    @property
    def accepted(self):return self.status==Status.VERIFIED_SYNTHETIC
    def to_dict(self):
        return {"status":self.status.value,"accepted":self.accepted,"reasons":list(self.reasons),"metrics":dict(self.metrics),"source":self.source,"scope":self.scope,"evidence_sha256":self.evidence_sha256,"reference_sha256":self.reference_sha256}
    def require_verified(self):
        if not self.accepted:raise InvalidEvidenceError("Independent numerical evidence is not verified: "+", ".join(self.reasons))
        return self

@dataclass(frozen=True)
class Series:
    case_id:str
    engine:str
    head:pd.DataFrame
    pressure:pd.DataFrame
    flow:pd.DataFrame
    demand:pd.DataFrame
    units:Mapping[str,str]=field(default_factory=lambda:dict(UNITS))
    converged:bool=True

def strict_frame(frame,times,columns,label):
    """Strict identity/time verification before numerical use."""
    if not isinstance(frame,pd.DataFrame) or frame.empty:raise InvalidEvidenceError(label+"_EMPTY")
    if frame.columns.has_duplicates or len(columns)!=len(set(columns)):raise InvalidEvidenceError(label+"_DUPLICATE_COLUMNS")
    if set(frame.columns)!=set(columns):raise InvalidEvidenceError(label+"_COLUMN_MISMATCH")
    if frame.index.has_duplicates:raise InvalidEvidenceError(label+"_DUPLICATE_TIME")
    try:
        actual=np.asarray(frame.index,dtype=float)
        expected=np.asarray(times,dtype=float)
    except (ValueError,TypeError,OverflowError) as exc:raise InvalidEvidenceError(label+"_INVALID_TIME") from exc
    if actual.shape!=expected.shape or not np.isfinite(actual).all() or not np.array_equal(actual,expected):
        raise InvalidEvidenceError(label+"_TIME_MISMATCH")
    try:arr=frame.loc[:,list(columns)].to_numpy(dtype=float)
    except (TypeError,ValueError,OverflowError) as exc:raise InvalidEvidenceError(label+"_NONNUMERIC") from exc
    if arr.shape!=(len(times),len(columns)) or not np.isfinite(arr).all():raise InvalidEvidenceError(label+"_NONFINITE")
    return arr

def simulator_converged(results):
    """WNTR 1.5 returns None on successful runs, error status 0 on failure."""
    if not hasattr(results,"error_code"):return False
    code=results.error_code
    if code is None:return True
    try:return int(getattr(code,"value",code))==1
    except (TypeError,ValueError,OverflowError):return False

def series_arrays(series,case):
    if series.case_id!=case.case_id:raise InvalidEvidenceError("CASE_ID_MISMATCH")
    if series.units!=UNITS:raise InvalidEvidenceError("UNITS_MISMATCH")
    if series.converged is not True:raise InvalidEvidenceError("SOLVER_NONCONVERGENCE")
    nodes=case.nodes;links=[pipe.name for pipe in case.pipes]
    return {name:strict_frame(getattr(series,name),case.times,links if name=="flow" else nodes,name.upper()) for name in ("head","pressure","flow","demand")}

def digest_series(series,case,arrays):
    header={"case":asdict(case),"engine":series.engine,"units":dict(series.units),"converged":series.converged}
    h=hashlib.sha256(json.dumps(header,sort_keys=True,allow_nan=False).encode())
    for k in sorted(arrays):
        h.update(k.encode());h.update(np.asarray(arrays[k],dtype="<f8").tobytes())
    return h.hexdigest()

def max_abs(x):return float(np.max(np.abs(x)))

def audit_series(candidate,reference,case,tolerances):
    """Accept only controlled synthetic cases with an explicit independent reference."""
    if candidate is None:return Audit(Status.REJECTED,("MISSING_CANDIDATE",))
    if not getattr(case,"synthetic_only",False):return Audit(Status.UNVERIFIED,("OUTSIDE_SYNTHETIC_PROTOCOL",),source=getattr(candidate,"engine","unknown"))
    if reference is None:return Audit(Status.UNVERIFIED,("MISSING_INDEPENDENT_REFERENCE",),source=candidate.engine)
    if candidate.engine==reference.engine or reference.engine!="closed_form":return Audit(Status.UNVERIFIED,("REFERENCE_NOT_INDEPENDENT",),source=candidate.engine)
    if candidate.engine not in ("epanet_2.2","wntr_newton"):return Audit(Status.UNVERIFIED,("UNSUPPORTED_CANDIDATE_SOURCE",),source=candidate.engine)
    tol_keys={"head_m","pressure_m","flow_m3s","demand_m3s","mass_m3s","energy_m","head_pressure_m"}
    if set(tolerances)!=tol_keys or any(not isinstance(v,(float,int,np.floating,np.integer)) or not np.isfinite(v) or v<=0 for v in tolerances.values()):
        return Audit(Status.REJECTED,("INVALID_TOLERANCE_CONTRACT",),source=candidate.engine)
    try:
        a=series_arrays(candidate,case);r=series_arrays(reference,case)
    except InvalidEvidenceError as exc:
        return Audit(Status.REJECTED,(str(exc),),source=candidate.engine)
    # Incidence convention: inflow positive, outflow negative. Reservoir
    # demand is negative supply; all data in this controlled test are SI.
    B=case.incidence
    # Reject a finite but internally inconsistent analytic reference.
    if max_abs(r["flow"]@B.T-r["demand"])>1e-10 or max_abs(r["head"]@(-B)-case.signed_headloss(r["flow"]))>1e-8 or max_abs(r["head"][:,1:]-r["pressure"][:,1:]-np.asarray(case.elevations)[1:])>1e-9 or max_abs(r["demand"][:,1:]-case.demands)>1e-10 or max_abs(r["head"][:,0]-case.source_head)>1e-9:
        return Audit(Status.REJECTED,("INCONSISTENT_ANALYTICAL_REFERENCE",),source=candidate.engine)
    mass=a["flow"]@B.T-a["demand"]
    head_error=a["head"]-a["pressure"]-np.asarray(case.elevations)
    # Pressure at fixed-grade reference nodes uses zero pressure convention.
    head_error=head_error[:,1:]
    energy=a["head"]@(-B)-case.signed_headloss(a["flow"])
    observed={
        "head_m":max_abs(a["head"]-r["head"]),
        "pressure_m":max_abs(a["pressure"]-r["pressure"]),
        "flow_m3s":max_abs(a["flow"]-r["flow"]),
        "demand_m3s":max_abs(a["demand"]-r["demand"]),
        "mass_m3s":max_abs(mass),
        "energy_m":max_abs(energy),
        "head_pressure_m":max_abs(head_error),
    }
    reasons=tuple("TOLERANCE_"+k.upper() for k,v in observed.items() if v>tolerances[k] or not np.isfinite(v))
    # Independent demand schedule and boundaries, not solely inter-solver agreement.
    if max_abs(a["head"][:,0]-case.source_head)>tolerances["head_m"]:reasons+=("FIXED_BOUNDARY_MISMATCH",)
    if max_abs(a["demand"][:,1:]-case.demands)>tolerances["demand_m3s"]:reasons+=("DEMAND_SCHEDULE_MISMATCH",)
    if (a["pressure"][:,1:]<0).any() or (a["pressure"][:,1:]>100).any():reasons+=("OUTSIDE_TOY_PRESSURE_RANGE",)
    return Audit(Status.REJECTED if reasons else Status.VERIFIED_SYNTHETIC,reasons,observed,candidate.engine,evidence_sha256=digest_series(candidate,case,a),reference_sha256=digest_series(reference,case,r))

def display_payload(series,audit,case):
    """Do not expose rejected simulation values as trusted monitoring data."""
    payload=audit.to_dict()
    if not audit.accepted:return payload|{"data_available":False,"series":None}
    if not getattr(case,"synthetic_only",False) or series.engine!=audit.source:
        raise InvalidEvidenceError("Audit provenance mismatch")
    arr=series_arrays(series,case)
    if digest_series(series,case,arr)!=audit.evidence_sha256 or not audit.reference_sha256:
        raise InvalidEvidenceError("AUDIT_CONTENT_CHANGED")
    return payload|{"data_available":True,"series":{"time_s":list(case.times),"nodes":list(case.nodes),"pressure_m":arr["pressure"].tolist()}}

def estimate_badge(domain_validated=False):
    # Never labels ML results hydraulically verified.
    return Audit(Status.ESTIMATE,("MODEL_ESTIMATE_NOT_NUMERICAL_CERTIFICATE",) if domain_validated else ("DOMAIN_NOT_VALIDATED","MODEL_ESTIMATE_NOT_NUMERICAL_CERTIFICATE"),source="model")


def audit_estimate(point,lower,upper,expected_shape,domain_validated=False):
    """Read-only model preview checks; never returns a hydraulic certificate."""
    try:
        arrays=[np.asarray(x,dtype=float) for x in (point,lower,upper)]
    except (ValueError,TypeError,OverflowError):
        return Audit(Status.REJECTED,("NONNUMERIC_MODEL_ESTIMATE",),source="model")
    if not expected_shape or any(a.shape!=tuple(expected_shape) or not a.size or not np.isfinite(a).all() for a in arrays):
        return Audit(Status.REJECTED,("INVALID_MODEL_ESTIMATE_SHAPE_OR_VALUE",),source="model")
    p,lo,hi=arrays
    if (lo>p).any() or (p>hi).any():
        return Audit(Status.REJECTED,("INVALID_MODEL_INTERVAL_ORDER",),source="model")
    return estimate_badge(domain_validated is True)

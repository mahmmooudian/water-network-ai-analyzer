"""Generate abstract synthetic EPANET snapshots; no actual infrastructure data."""
from __future__ import annotations
import argparse
import tempfile
from pathlib import Path
import numpy as np
from .manifests import read_json,write_json,canonical_hash,sha256_file

def graph_edges(kind,n=16):
    if n!=16:raise ValueError("This benchmark uses abstract 16-junction graphs")
    edges=set()
    def add(i,j):
        if i!=j:edges.add(tuple(sorted((i,j))))
    if kind=="grid":
        for i in range(n):
            if i%4!=3:add(i,i+1)
            if i<12:add(i,i+4)
    elif kind=="ring_chords":
        for i in range(n):add(i,(i+1)%n)
        for i in range(0,n,4):add(i,(i+5)%n)
    elif kind=="ladder":
        for i in range(7):add(i,i+1);add(i+8,i+9)
        for i in range(8):add(i,i+8)
    elif kind=="triangles":
        for i in range(n-1):add(i,i+1)
        for i in range(0,n-2,2):add(i,i+2)
        add(2,9);add(5,13)
    elif kind=="random_mesh":
        rng=np.random.default_rng(603)
        for i in range(1,n):add(i,int(rng.integers(i)))
        while len(edges)<23:add(*rng.choice(n,2,replace=False))
    elif kind=="wheel_mesh":
        for i in range(1,n):add(i,1+(i%15));add(0,i)
        for i in range(1,n-2,5):add(i,i+2)
    elif kind=="branch_mesh":
        for i in range(1,n):add((i-1)//2,i)
        for i,j in ((7,8),(9,10),(11,12),(13,14),(4,13),(8,15)):add(i,j)
    elif kind=="two_loops":
        for i in range(8):add(i,(i+1)%8);add(i+8,8+(i+1)%8)
        for e in ((2,10),(6,14),(3,6),(11,14)):add(*e)
    else:raise ValueError("Unknown abstract graph")
    return sorted(edges)

def topology(kind,seed,n=16,profile="mild"):
    edges=graph_edges(kind,n);rng=np.random.default_rng(seed)
    a=np.zeros((n,n),float)
    for u,v in edges:a[u,v]=a[v,u]=1
    if np.any(a.sum(1)==0) or np.linalg.matrix_rank(np.diag(a.sum(1))-a)!=n-1:
        raise ValueError("Disconnected graph")
    elevation=rng.uniform(6,14,n)
    length=rng.uniform(100,300,len(edges))
    diameter=rng.uniform(.13,.22,len(edges))
    if profile=="variable_weighted":
        length=rng.uniform(150,400,len(edges));diameter=rng.uniform(.08,.135,len(edges))
        w=(diameter/np.median(diameter))**2/(length/np.median(length))
        for (i,j),weight in zip(edges,w):a[i,j]=a[j,i]=weight
    elif profile!="mild":raise ValueError("Unknown synthetic profile")
    return edges,a,elevation,length,diameter

def simulate(kind,seed,scenarios,steps,profile="mild"):
    import wntr
    edges,a,elev,length,diam=topology(kind,seed,profile=profile)
    rng=np.random.default_rng(seed+1)
    pressure=[];validity=[]
    # Synthetic abstract graph; no real-world network location or identifiers.
    with tempfile.TemporaryDirectory(prefix="gnn-toy-") as tmp:
        for scenario in range(scenarios):
            wn=wntr.network.WaterNetworkModel()
            wn.options.time.duration=(steps-1)*3600
            wn.options.time.hydraulic_timestep=3600
            wn.options.time.pattern_timestep=3600
            wn.options.time.report_timestep=3600
            wn.add_reservoir("abstract_source",base_head=float(rng.uniform(55,75) if profile=="variable_weighted" else rng.uniform(48,68)))
            wn.add_pattern("hourly",rng.uniform(.75,1.3,steps).tolist())
            demand=rng.uniform(.0004,.0015,len(elev)) if profile=="variable_weighted" else rng.uniform(.00025,.0014,len(elev))
            for i,z in enumerate(elev):
                wn.add_junction(f"j{i}",base_demand=float(demand[i]),demand_pattern="hourly",elevation=float(z))
            wn.add_pipe("source_link","abstract_source","j0",length=120.,diameter=.25,roughness=120.)
            for k,(u,v) in enumerate(edges):
                wn.add_pipe(f"p{k}",f"j{u}",f"j{v}",length=float(length[k]),diameter=float(diam[k]),roughness=125.)
            result=wntr.sim.EpanetSimulator(wn).run_sim(file_prefix=str(Path(tmp)/"synthetic"))
            p=result.node["pressure"][[f"j{i}" for i in range(len(elev))]].to_numpy(float)
            if p.shape!=(steps,len(elev)) or not np.isfinite(p).all():
                raise ValueError(f"Invalid simulation {kind}, scenario {scenario}")
            if np.any(p<0) or np.any(p>100):
                raise ValueError("Unexpected pressure outside prespecified toy-simulation range")
            pressure.append(p)
            validity.append(float(p.min()))
    return np.asarray(pressure,np.float32),a.astype("float32"),elev.astype("float32"),float(min(validity))

def masks(n,scenarios,fractions,seed):
    rng=np.random.default_rng(seed)
    x=np.zeros((len(fractions),scenarios,n),bool)
    for k,f in enumerate(fractions):
        for i in range(scenarios):x[k,i,rng.choice(n,int(n*f),replace=False)]=True
    return x

def generate(protocol_path,out):
    p=read_json(protocol_path);out.mkdir(parents=True,exist_ok=True)
    files={}
    for k,name in enumerate(sum(p["graphs"].values(),[])):
        seed=p["seed"]+1701*k
        pressure,a,elev,minp=simulate(name,seed,p["scenarios_per_graph"],p["hourly_snapshots"],p.get("simulation_profile","mild"))
        mask=masks(len(elev),len(pressure),p["sensor_fractions"],seed+2)
        # Store all immutable artificial benchmark data; no live input.
        path=out/f"{name}.npz";np.savez_compressed(path,pressure=pressure,adjacency=a,elevation=elev,masks=mask)
        files[name]={"sha256":sha256_file(path),"scenarios":len(pressure),"snapshots":int(np.prod(pressure.shape[:2])),"junctions":len(elev),"edges":int(np.count_nonzero(a)/2),"min_pressure":minp,"max_pressure":float(pressure.max()),"seed":seed}
        print(f"{name}: {pressure.shape}, range [{minp:.3f}, {pressure.max():.3f}]",flush=True)
    import wntr
    write_json(out/"manifest.json",{"protocol_hash":canonical_hash(p),"files":files,"simulator":"EPANET through WNTR "+wntr.__version__,"scope":p["scope"]})
def main():
    a=argparse.ArgumentParser();a.add_argument("--protocol",type=Path,default=Path("protocol/gnn.json"));a.add_argument("--out",type=Path,default=Path("benchmarks/gnn"));v=a.parse_args();generate(v.protocol,v.out)
if __name__=="__main__":main()

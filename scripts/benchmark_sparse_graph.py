"""Controlled abstract algebra scaling (not an EPANET or live monitoring benchmark)."""
import sys,time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from water_network_ai.benchmark.hardening import make_graph
from water_network_ai.benchmark.hardening_robust import soft
from water_network_ai.benchmark.sparse_graph import sparse_soft
def main():
    rng=np.random.default_rng(8313);records=[]
    for n in (32,128,512,1024,2048,4096):
        edges=make_graph("chords",n,119+n)
        ii=np.asarray([i for u,v in edges for i in (u,v)]);jj=np.asarray([j for u,v in edges for j in (v,u)])
        a=sparse.csr_matrix((np.ones(len(ii)),(ii,jj)),shape=(n,n))
        mask=np.zeros(n,bool);mask[rng.choice(n,n//4,replace=False)]=True
        z=np.zeros(n);obs=np.full((4,n),np.nan);obs[:,mask]=rng.normal(0,1,(4,mask.sum()))
        times=[];expected=None
        if n<=512:expected=soft(a.toarray(),z,obs,mask,2,.03,.1)
        for repeat in range(8):
            t=time.perf_counter();y=sparse_soft(a,z,obs,mask,2,.03,.1);e=(time.perf_counter()-t)*1000
            assert np.isfinite(y).all() and np.array_equal(y[:,mask],obs[:,mask])
            if repeat:times.append(e)
        discrepancy=float(np.max(np.abs(y-expected))) if expected is not None else None
        if discrepancy is not None:assert discrepancy<1e-9
        records.append(dict(nodes=n,edges=len(edges),median_ms=float(np.median(times)),p95_ms=float(np.percentile(times,95)),repetitions=len(times),adjacency_bytes=a.data.nbytes+a.indices.nbytes+a.indptr.nbytes,dense_adjacency_bytes=n*n*8,max_dense_difference=discrepancy))
    frame=pd.DataFrame(records);frame.to_csv(ROOT/"results/hardening_declared/sparse_scaling.csv",index=False);print(frame.to_string(index=False))
if __name__=="__main__":main()

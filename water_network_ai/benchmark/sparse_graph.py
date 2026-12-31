"""CPU sparse algebra for abstract graph-signal experiments, never field control."""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

def sparse_soft(adjacency,z,obs,mask,order,tau,mu):
    """Equivalent to the dense soft estimator without materializing dense Q."""
    a=sparse.csr_matrix(adjacency,dtype=float);a.sum_duplicates();z=np.asarray(z,float);obs=np.asarray(obs,float);mask=np.asarray(mask,bool)
    n=len(z)
    if a.shape!=(n,n) or obs.ndim!=2 or obs.shape[1]!=n or mask.shape!=(n,) or not mask.any() or mask.all() or not np.isfinite(z).all() or not np.isfinite(obs[:,mask]).all():raise ValueError("Invalid sparse inputs")
    if not np.isfinite(a.data).all() or np.any(a.data<0) or np.any(a.diagonal()) or (a-a.T).nnz or order not in (1,2) or not np.isfinite([tau,mu]).all() or tau<=0 or mu<=0:raise ValueError("Invalid graph/precision")
    degree=np.asarray(a.sum(axis=1)).ravel()
    q=(sparse.diags(degree)-a)/max(float(degree.mean()),1e-8)+tau*sparse.eye(n,format="csr")
    if order==2:q=q@q
    q=q+mu*sparse.diags(mask.astype(float))
    head=obs[:,mask]+z[mask];center=np.median(head,axis=1,keepdims=True)
    rhs=np.zeros_like(obs);rhs[:,mask]=mu*(head-center)
    result=splu(q.tocsc()).solve(rhs.T).T+center-z
    result[:,mask]=obs[:,mask]
    if not np.isfinite(result).all():raise ValueError("Nonfinite sparse result")
    return result

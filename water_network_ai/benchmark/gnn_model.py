"""Small CPU message-passing networks, trained using explicit NumPy backpropagation."""
from __future__ import annotations
import numpy as np

def graph_operator(adj,mode):
    a=np.asarray(adj,dtype=np.float32)
    if a.ndim not in (2,3) or a.shape[-1]!=a.shape[-2] or not np.isfinite(a).all() or (a<0).any() or not np.allclose(a,np.swapaxes(a,-1,-2)):
        raise ValueError("Invalid undirected adjacency")
    n=a.shape[-1]
    if mode=="mlp":return np.broadcast_to(np.eye(n,dtype=np.float32),a.shape).copy()
    if mode=="gcn":
        a=a+np.eye(n,dtype=np.float32)
        d=1/np.sqrt(a.sum(axis=-1));return a*d[...,None]*d[...,None,:]
    if mode=="sage":
        d=a.sum(axis=-1,keepdims=True)
        if (d<=0).any():raise ValueError("Isolated node")
        return a/d
    raise ValueError("Unknown operator")

def harmonic_head(a,head,mask):
    """Graph-Laplacian interpolation with observed head as Dirichlet boundary."""
    a=np.asarray(a,float);head=np.asarray(head,float);mask=np.asarray(mask,bool)
    if a.shape!=(len(head),len(head)) or mask.shape!=head.shape or not mask.any() or mask.all() or not np.isfinite(head[mask]).all():
        raise ValueError("Invalid harmonic interpolation inputs")
    l=np.diag(a.sum(1))-a
    h=np.zeros_like(head);h[mask]=head[mask]
    u=~mask
    h[u]=np.linalg.solve(l[np.ix_(u,u)],-l[np.ix_(u,mask)]@head[mask])
    if not np.isfinite(h).all():raise ValueError("Invalid interpolated heads")
    return h

class GraphRegressor:
    """Two message-passing layers with shared weights and residual output."""
    def __init__(self,mode,input_dim,hidden=(32,16),seed=42):
        if mode not in ("mlp","gcn","sage"):raise ValueError("Unknown mode")
        self.mode=mode;self.hidden=tuple(hidden)
        rng=np.random.default_rng(seed);d=input_dim;self.params=[]
        for h in self.hidden:
            fan=d*(2 if mode=="sage" else 1)
            self.params.extend([(rng.standard_normal((fan,h))*np.sqrt(2/fan)).astype(np.float32),np.zeros(h,np.float32)])
            d=h
        self.params.extend([(rng.standard_normal((d,1))*.035).astype(np.float32),np.zeros(1,np.float32)])
    @property
    def count(self):return sum(p.size for p in self.params)
    def aggregate(self,x,b):
        return np.concatenate((x,b@x),-1) if self.mode=="sage" else b@x
    def backward_aggregate(self,d,b):
        bt=np.swapaxes(b,-1,-2)
        if self.mode=="sage":
            selfd,neighbor=np.split(d,2,axis=-1);return selfd+bt@neighbor
        return bt@d
    def forward(self,x,b):
        cache=[]
        for i in range(len(self.hidden)):
            inp=self.aggregate(x,b)
            z=inp@self.params[2*i]+self.params[2*i+1]
            cache.append((inp,z));x=np.maximum(z,0)
        p=(x@self.params[-2]+self.params[-1])[...,0]
        return p,x,cache
    def predict(self,x,b):
        p=self.forward(x,b)[0]
        if not np.isfinite(p).all():raise ValueError("Nonfinite network output")
        return p
    def loss_grad(self,x,b,y,hidden_mask,l2=0.):
        p,h,cache=self.forward(x,b)
        if y.shape!=p.shape or hidden_mask.shape!=p.shape or not hidden_mask.any():raise ValueError("Invalid training label/mask")
        err=np.where(hidden_mask,p-y,0)
        count=int(hidden_mask.sum())
        loss=float(np.sum(err**2)/count+l2*sum(np.sum(z*z) for z in self.params[::2]))
        d=(2/count*err)[...,None]
        g=[None]*len(self.params)
        def wg(inp,dy):return inp.reshape(-1,inp.shape[-1]).T@dy.reshape(-1,dy.shape[-1])
        g[-2]=wg(h,d)+2*l2*self.params[-2];g[-1]=d.sum((0,1))
        d=d@self.params[-2].T
        for i in reversed(range(len(self.hidden))):
            inp,z=cache[i];d=d*(z>0)
            g[2*i]=wg(inp,d)+2*l2*self.params[2*i];g[2*i+1]=d.sum((0,1))
            d=self.backward_aggregate(d@self.params[2*i].T,b)
        return loss,g
    def fit(self,x,b,y,mask,epochs,batch,lr,seed):
        rng=np.random.default_rng(seed);m=[np.zeros_like(v) for v in self.params];v=[np.zeros_like(v) for v in self.params];t=0
        history=[]
        for epoch in range(epochs):
            order=rng.permutation(len(x));loss=[]
            for start in range(0,len(x),batch):
                ids=order[start:start+batch];value,g=self.loss_grad(x[ids],b[ids],y[ids],mask[ids],.0001)
                if not np.isfinite(value) or not all(np.isfinite(q).all() for q in g):raise ValueError("Nonfinite training")
                t+=1;loss.append(value)
                for j in range(len(self.params)):
                    m[j]=.9*m[j]+.1*g[j];v[j]=.999*v[j]+.001*g[j]**2
                    self.params[j]-=lr*(m[j]/(1-.9**t))/(np.sqrt(v[j]/(1-.999**t))+1e-8)
            history.append(float(np.mean(loss)))
        return history
    def save(self,path):
        np.savez_compressed(path,**{f"p{i}":p for i,p in enumerate(self.params)})
    def load(self,path):
        with np.load(path,allow_pickle=False) as data:
            if set(data.files)!={f"p{i}" for i in range(len(self.params))}:raise ValueError("Parameter manifest mismatch")
            vals=[data[f"p{i}"] for i in range(len(self.params))]
        if any(a.shape!=b.shape or not np.isfinite(a).all() for a,b in zip(vals,self.params)):raise ValueError("Invalid weights")
        self.params=[a.astype(np.float32) for a in vals];return self

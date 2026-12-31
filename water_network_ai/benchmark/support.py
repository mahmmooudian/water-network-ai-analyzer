"""Training-only empirical aggregate-feature support diagnostic (not a guarantee)."""
import numpy as np

class SupportEnvelope:
    def __init__(self,lower,upper):
        self.lower=np.asarray(lower,float);self.upper=np.asarray(upper,float)
        if self.lower.ndim!=1 or self.upper.shape!=self.lower.shape or not np.isfinite(self.lower).all() or not np.isfinite(self.upper).all() or (self.lower>self.upper).any():
            raise ValueError("Invalid support bounds")
    @classmethod
    def fit(cls,frame,columns,pad=.1):
        if set(frame.partition)!={"train"} or not 0<=pad<=1:raise ValueError("Fit support bounds on training-only rows")
        x=frame[columns].to_numpy(float)
        if not len(x) or not np.isfinite(x).all():raise ValueError("Invalid support fit data")
        lo=x.min(axis=0);hi=x.max(axis=0);margin=pad*(hi-lo)
        return cls(lo-margin,hi+margin)
    def accepts(self,x):
        x=np.asarray(x,float)
        if x.ndim!=2 or x.shape[1]!=len(self.lower):raise ValueError("Support input dimension mismatch")
        return np.isfinite(x).all(axis=1)&(x>=self.lower).all(axis=1)&(x<=self.upper).all(axis=1)

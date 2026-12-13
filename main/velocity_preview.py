"""Known absolute-time vx profile, exact quintic ramp integration. vy=0.
A profile is immutable; replacing it mid-step does not alter committed landing.
"""
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class VelocityPreview:
    initial: float=0.
    # tuples (start time, duration, target vx), non-overlapping
    ramps: tuple=()
    def __post_init__(self):
        if not np.isfinite(self.initial): raise ValueError('Invalid initial vx')
        ramps=tuple(tuple(float(x) for x in r) for r in self.ramps)
        prev=0.
        for t,d,v in ramps:
            if not np.isfinite([t,d,v]).all() or t<prev-1e-12 or d<0: raise ValueError('Invalid/overlapping velocity ramps')
            prev=t+d
        object.__setattr__(self,'ramps',ramps)
    @classmethod
    def from_target(cls,target,ramp=.8): return cls(0.,((0.,ramp,target),))
    def velocity(self,t):
        t=np.asarray(t,dtype=float)
        if not np.isfinite(t).all(): raise ValueError('Invalid query time')
        out=np.full_like(t,self.initial); old=self.initial
        for start,dur,new in self.ramps:
            s=np.clip((t-start)/dur,0,1) if dur else (t>=start).astype(float)
            out+=(new-old)*s**3*(10+s*(-15+6*s)); old=new
        return out
    def primitive(self,t):
        t=np.asarray(t,dtype=float); out=self.initial*t; old=self.initial
        for start,dur,new in self.ramps:
            x=t-start
            if dur:
                s=np.clip(x/dur,0,1); r=dur*s**4*(2.5+s*(-3+s))+np.maximum(x-dur,0.)
            else: r=np.maximum(x,0.)
            out=out+(new-old)*r; old=new
        return out
    def integrate(self,a,b): return self.primitive(b)-self.primitive(a)
    def xy(self,t):
        vx=self.velocity(t); return np.stack((vx,np.zeros_like(vx)),axis=-1)

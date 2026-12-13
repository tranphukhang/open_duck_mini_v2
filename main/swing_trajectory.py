"""Piecewise cubic Bezier swing: zero endpoint velocities, SI units.
XY uses one cubic; Z uses two cubic segments with zero velocity at apex.
Acceleration is not generally continuous at takeoff/touchdown.
"""
from dataclasses import dataclass
import numpy as np

def smooth(s):
    return 3*s*s-2*s*s*s

@dataclass(frozen=True)
class SwingTrajectory:
    start: np.ndarray
    end: np.ndarray
    duration: float = .16
    height: float = .008

    def __post_init__(self):
        a=np.asarray(self.start,dtype=float).copy(); b=np.asarray(self.end,dtype=float).copy()
        if a.shape!=(3,) or b.shape!=(3,) or not np.isfinite(np.r_[a,b,self.duration,self.height]).all() or self.duration<=0 or self.height<0:
            raise ValueError('Invalid swing trajectory')
        object.__setattr__(self,'start',a); object.__setattr__(self,'end',b)

    def sample(self,t):
        """Position, velocity, acceleration in input frame; t in seconds."""
        if not np.isfinite(t): raise ValueError('Non-finite time')
        T=self.duration; u=float(np.clip(t/T,0.,1.))
        d=self.end-self.start
        p=self.start+smooth(u)*d; v=6*u*(1-u)/T*d; a=(6-12*u)/T**2*d
        peak=max(self.start[2],self.end[2])+self.height
        z0,z1,r=(self.start[2],peak,2*u) if u<=.5 else (peak,self.end[2],2*u-1)
        dz=z1-z0
        p[2]=z0+smooth(r)*dz; v[2]=12*r*(1-r)*dz/T; a[2]=4*(6-12*r)*dz/T**2
        if t<0 or t>T: v[:]=0.; a[:]=0.
        return p,v,a

"""Nominal footholds only (no CP). Freeze target for current step.
All points are in stationary W, L/R order. Landing z=floor_z.
"""
from dataclasses import dataclass
import numpy as np
from .swing_trajectory import SwingTrajectory

@dataclass(frozen=True)
class StepPlan:
    step: int
    stance: int
    feet_start: np.ndarray
    landing: np.ndarray
    @property
    def swing(self): return 1-self.stance
    def next_feet(self):
        f=self.feet_start.copy(); f[self.swing]=self.landing; return f

class FootstepPlanner:
    def __init__(self,cfg,floor_z=0.): self.cfg=cfg; self.floor_z=float(floor_z)
    def plan(self,step,feet,profile):
        f=np.asarray(feet,dtype=float).copy()
        if f.shape!=(2,3) or not np.isfinite(f).all(): raise ValueError('Invalid initial feet')
        stance=step%2; swing=1-stance; T=self.cfg.step_ticks*self.cfg.dt
        land=f[stance].copy(); land[0]+=float(profile.integrate(step*T,(step+1)*T))
        land[1]+=self.cfg.step_width*(1 if swing==0 else -1); land[2]=self.floor_z
        return StepPlan(step,stance,f,land)
    def future(self,current,last_step,profile):
        if last_step<current.step: raise ValueError('Past preview')
        plans=[current]
        for j in range(current.step+1,last_step+1): plans.append(self.plan(j,plans[-1].next_feet(),profile))
        return plans
    def sample(self,plan,phase):
        if plan.step!=phase.step: raise ValueError('Plan/phase mismatch')
        p=plan.feet_start.copy(); v=np.zeros((2,3)); a=np.zeros((2,3))
        if not phase.dsp:
            tr=SwingTrajectory(p[plan.swing],plan.landing,self.cfg.ssp,self.cfg.swing_height)
            p[plan.swing],v[plan.swing],a[plan.swing]=tr.sample(phase.swing_elapsed)
        return p,v,a

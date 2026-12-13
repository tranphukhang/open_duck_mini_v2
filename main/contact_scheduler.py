"""Fixed nominal integer-tick schedule, L=0/R=1. First stance left.
DSP starts each step; no physical contact feedback in Stage 4.
"""
from dataclasses import dataclass
import numpy as np
from .config import PlanningConfig

@dataclass(frozen=True)
class ContactPhase:
    tick: int
    step: int
    local_tick: int
    stance: int
    swing: int
    dsp: bool
    contact: np.ndarray
    swing_elapsed: float

class ContactScheduler:
    def __init__(self,cfg:PlanningConfig): self.cfg=cfg
    def at(self,tick):
        if not isinstance(tick,(int,np.integer)) or tick<0: raise ValueError('Expected nonnegative integer tick')
        j,k=divmod(int(tick),self.cfg.step_ticks); stance=j%2; dsp=k<self.cfg.dsp_ticks
        c=np.ones(2,dtype=bool); c[1-stance]=dsp
        return ContactPhase(int(tick),j,k,stance,1-stance,dsp,c,max(0,k-self.cfg.dsp_ticks)*self.cfg.dt)
    def preview(self,tick,offsets):
        return [self.at(tick+int(k)) for k in offsets]

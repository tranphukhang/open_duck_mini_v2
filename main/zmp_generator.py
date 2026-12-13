"""Cubic DSP blending of effective line-contact centers. Flat ground, yaw=0.
First DSP follows original planner (already at first stance ZMP).
The nominal line offset is applied once, not to the physical foot site.
"""
import numpy as np
from .robot_geometry import LINE_LATERAL_OFFSET

class ZMPGenerator:
    def __init__(self,cfg): self.cfg=cfg
    def at(self,plan,phase):
        centers=plan.feet_start[:,:2].copy(); centers[:,1]+=LINE_LATERAL_OFFSET
        target=centers[phase.stance]
        if not phase.dsp or phase.step==0: return target.copy()
        s=phase.local_tick/self.cfg.dsp_ticks; sigma=s*s*(3-2*s)
        return (1-sigma)*centers[phase.swing]+sigma*target
    def generate(self,plans,phases):
        first=plans[0].step
        return np.stack([self.at(plans[p.step-first],p) for p in phases])

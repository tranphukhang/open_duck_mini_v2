"""Stage 4 nominal planning configuration (SI units)."""
from dataclasses import dataclass
import math
from .robot_geometry import HOME_STEP_WIDTH

@dataclass(frozen=True)
class PlanningConfig:
    dt: float = .02
    dsp: float = .04
    ssp: float = .16
    step_width: float = HOME_STEP_WIDTH
    swing_height: float = .008
    com_height: float = .18035  # above floor, not base height
    gravity: float = 9.81
    lipm_dt: float = .02
    lipm_horizon: float = .8
    srbd_dt: float = .02
    srbd_steps: int = 10
    q_zmp: float = 1.
    q_vel: float = .08  # V7 bal05
    r_jerk: float = 1.5e-7  # V7 bal05
    max_vx: float = .06
    ramp_duration: float = .8

    def __post_init__(self):
        vals=(self.dt,self.dsp,self.ssp,self.step_width,self.com_height,self.gravity,
              self.lipm_dt,self.lipm_horizon,self.srbd_dt,self.r_jerk,self.max_vx,self.ramp_duration)
        if not all(math.isfinite(x) and x>0 for x in vals): raise ValueError('Positive finite configuration required')
        if not all(math.isfinite(x) and x>=0 for x in (self.swing_height,self.q_zmp,self.q_vel)): raise ValueError('Invalid weights/height')
        if not isinstance(self.srbd_steps,int) or self.srbd_steps<1: raise ValueError('Invalid SRBD steps')
        for x in (self.dsp,self.ssp,self.srbd_dt): self.ticks(x)
        _=self.lipm_substeps; _=self.horizon_ticks
        if self.preview_ticks*self.dt>self.lipm_horizon+1e-9: raise ValueError('SRBD preview exceeds LIPM horizon')
        if self.horizon_ticks<self.lipm_substeps: raise ValueError('LIPM horizon shorter than control period')

    def ticks(self,seconds):
        n=round(seconds/self.dt)
        if n<1 or abs(n*self.dt-seconds)>1e-9: raise ValueError(f'{seconds} must be a positive multiple of dt={self.dt}')
        return n
    @property
    def dsp_ticks(self): return self.ticks(self.dsp)
    @property
    def ssp_ticks(self): return self.ticks(self.ssp)
    @property
    def step_ticks(self): return self.dsp_ticks+self.ssp_ticks
    @property
    def gait_period(self): return 2*self.step_ticks*self.dt
    @property
    def lipm_substeps(self):
        n=round(self.dt/self.lipm_dt)
        if n<1 or abs(n*self.lipm_dt-self.dt)>1e-9: raise ValueError('Control dt must be a multiple of LIPM dt')
        return n
    @property
    def horizon_ticks(self):
        n=round(self.lipm_horizon/self.lipm_dt)
        if n<1 or abs(n*self.lipm_dt-self.lipm_horizon)>1e-9: raise ValueError('Invalid LIPM prediction horizon')
        return n
    @property
    def preview_ticks(self): return self.ticks(self.srbd_dt)*self.srbd_steps

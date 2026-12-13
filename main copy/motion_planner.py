"""Nominal open-loop motion planner. Exactly one committed tick per advance().
All preview arrays include t_k; SRBD intervals use contact at start, CoM at end.
No measured feedback after reset, no CP/WBIK/BAM or dynamics.
"""
from dataclasses import dataclass
import numpy as np
from .config import PlanningConfig
from .contact_scheduler import ContactScheduler
from .footstep_planner import FootstepPlanner
from .zmp_generator import ZMPGenerator
from .lipm_mpc import LIPMMPC

@dataclass(frozen=True)
class MotionPreview:
    time: np.ndarray
    com_pos: np.ndarray
    com_vel: np.ndarray
    com_acc: np.ndarray
    zmp_ref: np.ndarray
    zmp: np.ndarray
    velocity_ref: np.ndarray
    contact: np.ndarray
    feet_pos: np.ndarray
    contact_pos: np.ndarray # projection to floor, W; ignore if inactive
    feet_vel: np.ndarray
    feet_acc: np.ndarray
    landing: np.ndarray
    stance: np.ndarray
    step: np.ndarray
    srbd_indices: np.ndarray
    jerk: np.ndarray # one per interval, not node
    def srbd_reference(self):
        """10 interval starts and ends for baseline SRBD; full grid also exposed.
        Contact changes inside a coarse interval are flagged for future splitting.
        """
        a=self.srbd_indices[:-1]; b=self.srbd_indices[1:]
        mixed=np.array([np.any(self.contact[i:j]!=self.contact[i]) for i,j in zip(a,b)])
        # Foot positions at interval start; inactive feet must carry zero wrench.
        return dict(time_start=self.time[a],time_end=self.time[b],contact=self.contact[a],
                    feet_pos=self.feet_pos[a],contact_pos=self.contact_pos[a],com_pos=self.com_pos[b],com_vel=self.com_vel[b],
                    com_acc=self.com_acc[b],mixed_contact=mixed)

class MotionPlanner:
    def __init__(self,cfg=PlanningConfig(),*,floor_z=0.):
        self.cfg=cfg; self.floor_z=float(floor_z)
        self.scheduler=ContactScheduler(cfg); self.footsteps=FootstepPlanner(cfg,floor_z)
        self.zmp_generator=ZMPGenerator(cfg); self.lipm=LIPMMPC(cfg); self.tick=None
    def reset(self,com_pos,feet_pos,profile,*,com_vel=None):
        p=np.asarray(com_pos,dtype=float); v=np.zeros(3) if com_vel is None else np.asarray(com_vel,dtype=float)
        if p.shape!=(3,) or v.shape!=(3,) or not np.isfinite(np.r_[p,v]).all(): raise ValueError('Invalid initial CoM')
        self._check_profile(profile); self.state=np.column_stack((p[:2],v[:2],np.zeros(2)))
        self.tick=0; self.current=self.footsteps.plan(0,feet_pos,profile)
    def _check_profile(self,profile):
        if max(abs(profile.initial),*(abs(r[2]) for r in profile.ramps),0.)>self.cfg.max_vx+1e-12: raise ValueError('vx exceeds configured limit')
    def preview(self,profile):
        if self.tick is None: raise RuntimeError('Reset planner first')
        self._check_profile(profile); c=self.cfg; M=c.preview_ticks; N=c.horizon_ticks
        ticks=np.arange(self.tick,self.tick+M+N,dtype=int)
        phases=self.scheduler.preview(self.tick,ticks-self.tick)
        plans=self.footsteps.future(self.current,phases[-1].step,profile)
        z=self.zmp_generator.generate(plans,phases); vr=profile.xy(ticks*c.dt)
        xs,us=self.lipm.rollout(self.state,z[1:],vr[1:],M)
        p=np.column_stack((xs[:,:,0],np.full(M+1,self.floor_z+c.com_height)))
        v=np.column_stack((xs[:,:,1],np.zeros(M+1))); a=np.column_stack((xs[:,:,2],np.zeros(M+1)))
        phases=phases[:M+1]; samples=[self.footsteps.sample(plans[s.step-self.current.step],s) for s in phases]
        feet,fv,fa=(np.stack([s[i] for s in samples]) for i in range(3))
        fp=feet.copy(); fp[:,:,2]=self.floor_z
        return MotionPreview(ticks[:M+1]*c.dt,p,v,a,z[:M+1],xs@self.lipm.C,vr[:M+1],
            np.stack([s.contact for s in phases]),feet,fp,fv,fa,
            np.stack([plans[s.step-self.current.step].landing for s in phases]),
            np.array([s.stance for s in phases]),np.array([s.step for s in phases]),
            np.arange(c.srbd_steps+1)*c.ticks(c.srbd_dt),us)
    def advance(self,profile):
        """Return preview at t_k, then commit exactly one step to t_(k+1)."""
        out=self.preview(profile)
        self.state=np.column_stack((out.com_pos[1,:2],out.com_vel[1,:2],out.com_acc[1,:2]))
        self.tick+=1; j=self.scheduler.at(self.tick).step
        if j!=self.current.step: self.current=self.footsteps.plan(j,self.current.next_feet(),profile)
        return out

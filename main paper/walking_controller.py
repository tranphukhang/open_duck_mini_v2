"""Stage 8: open-loop LIPM, measured-state SRBD, stance inverse BAM, swing IK.
No contact gating, CP, WBIK, ideal motor torque, or model modifications.
Contact belongs to [t_k,t_k+dt); swing IK target at selected sample.
"""
from dataclasses import dataclass
import numpy as np
from .config import PlanningConfig
from .motion_planner import MotionPlanner
from .velocity_preview import VelocityPreview
from .srbd_mpc import SRBDConfig, reference_from_preview
from .standing_controller import StandingController, StandingCommand


@dataclass(frozen=True)
class WalkingOutput:
    q_cmd: np.ndarray
    preview: object
    reference: object
    srbd: object
    feedforward: object
    inverse: object
    command: StandingCommand
    projection_B: np.ndarray
    wrist_distance: np.ndarray
    swing_sample: int


def swing_commands(ik, state, preview, base_minus_com, q_stance, *, ik_base='nominal', lookahead=1):
    """The first mask is authoritative. Never use the next mask to select joints.
    At the last SSP tick the end sample is the committed touchdown target.
    Nominal base and feet sampled at the same node (no feedback in IK).
    """
    if lookahead not in (0,1) or ik_base not in ('nominal','measured'):
        raise ValueError('Invalid swing settings')
    active=preview.contact[0]
    p,R=(preview.com_pos[lookahead]+base_minus_com,np.eye(3)) if ik_base=='nominal' else (state.base_pos,state.base_rot)
    q=np.array(q_stance,dtype=float,copy=True)
    projection=np.zeros((2,3)); D=np.zeros(2)
    for i in np.flatnonzero(~active):
        sol=ik.solve_world(int(i),preview.feet_pos[lookahead,i],p,R,pitch=0.)
        q[5*i:5*i+5]=sol.q
        projection[i]=sol.projection_error_B; D[i]=sol.distance
    return q,projection,D


class WalkingController(StandingController):
    def __init__(self,model,data,actuator,*,planning=PlanningConfig(),srbd=SRBDConfig(),vx=.02,back_emf=.8,velocity_gain=2.,ik_base='nominal',lookahead=1):
        if lookahead not in (0,1): raise ValueError('lookahead must be 0 or 1')
        super().__init__(model,data,actuator,cfg=srbd,back_emf=back_emf,velocity_gain=velocity_gain,ik_base=ik_base,dt=planning.srbd_dt,N=planning.srbd_steps)
        if abs(float(data.time))>1e-9: raise ValueError('Walking reset must start at t=0')
        self.planning=planning; self.lookahead=lookahead
        self.profile=VelocityPreview.from_target(vx,planning.ramp_duration)
        self.planner=MotionPlanner(planning,floor_z=float(data.geom_xpos[self.est.floor_id,2]))
        self.planner.reset(self.com_home,self.feet_home,self.profile)

    def compute_walking(self,state):
        p=self.planner.advance(self.profile)
        ref=reference_from_preview(state,p,split=self.mpc.cfg.split_transitions)
        out=self.mpc.solve(state,ref)
        # Work uses LIPM CoM velocity for the empirical velocity feedforward.
        ff=self.torque.compute(self.data,state,out.wrench_F,out.active,vx_ref=float(p.com_vel[0,0]))
        inv=self.inv.solve(ff.tau_des,state.joint_pos,state.joint_vel)
        q,proj,D=swing_commands(self.ik,state,p,self.base_minus_com,inv.q_cmd,ik_base=self.ik_base,lookahead=self.lookahead)
        if not np.array_equal(out.active,p.contact[0]): raise RuntimeError('Contact mask mismatch')
        if not np.isfinite(q).all() or np.any(q<self.kin.qmin-1e-8) or np.any(q>self.kin.qmax+1e-8):
            raise RuntimeError('Invalid walking joint command')
        # Swing gravity compensation (A/B validated, gain = 1).
        # Stance compute has already populated gravity_data at measured q, dq=0.
        swing_mask=np.repeat(~out.active,5)
        gravity=self.torque.gravity_data.qfrc_bias[self.kin.dof_ids].copy()
        raw=q[swing_mask]+gravity[swing_mask]/self.inv.kp[swing_mask]
        if not np.isfinite(raw).all():
            raise FloatingPointError('Invalid swing gravity offset')
        q[swing_mask]=np.clip(raw,self.kin.qmin[swing_mask],self.kin.qmax[swing_mask])
        cmd=StandingCommand(p.com_pos[self.lookahead].copy(),out.active.copy(),p.feet_pos[self.lookahead].copy())
        return WalkingOutput(q,p,ref,out,ff,inv,cmd,proj,D,self.lookahead)

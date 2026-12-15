"""Stage 8: open-loop LIPM, measured-state SRBD, stance inverse BAM, swing IK.
No contact gating, CP, WBIK, ideal motor torque, or model modifications.
Contact belongs to [t_k,t_k+dt); swing IK target at selected sample.
"""
from dataclasses import dataclass, replace
import numpy as np
from .config import PlanningConfig
from .motion_planner import MotionPlanner
from .velocity_preview import VelocityPreview
from .srbd_mpc import SRBDConfig, reference_from_preview, standing_reference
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

    def configure_startup(self, stand_time):
        """Stand with both feet down; keep absolute command and local walking clocks."""
        stand_time = float(stand_time)
        ticks = round(stand_time / self.planning.dt)
        if not np.isfinite(stand_time) or stand_time < 0 or abs(ticks*self.planning.dt-stand_time)>1e-9:
            raise ValueError('stand-time must be a nonnegative multiple of control dt')
        if abs(float(self.data.time)) > 1e-9:
            raise ValueError('Configure startup before stepping physics')
        self._stand_time = ticks*self.planning.dt
        self._walking_profile = self.profile
        self._startup_transition_done = False
        self.profile = VelocityPreview(initial=self._walking_profile.initial,
            ramps=tuple((t+self._stand_time,d,v) for t,d,v in self._walking_profile.ramps))

    def _compute_startup_standing(self, state):
        """Reuse validated standing controller; no swing and no walking clock advance."""
        from .motion_planner import MotionPreview
        M = self.planning.preview_ticks
        m = M+1
        p0 = self.com_home.copy()
        p0[2] = self.planner.floor_z + self.planning.com_height
        feet0 = self.feet_home.copy()
        cmd = StandingCommand(p0, np.ones(2,dtype=bool), feet0)
        q,out,ff,inv,proj = self.compute(state,cmd)
        ref = standing_reference(state,p0,dt=self.dt,N=self.N,contact=cmd.contact)
        feet = np.tile(feet0,(m,1,1))
        fp = feet.copy(); fp[:,:,2] = self.planner.floor_z
        # Static ZMP target for the hold, NOT a solved LIPM prediction.
        # contact_pos retains MotionPreview's existing E-projection convention.
        z = np.tile(p0[:2],(m,1))
        p = MotionPreview(
            time=state.time+np.arange(m)*self.planning.dt,
            com_pos=np.tile(p0,(m,1)), com_vel=np.zeros((m,3)), com_acc=np.zeros((m,3)),
            zmp_ref=z.copy(), zmp=z.copy(), velocity_ref=np.zeros((m,2)),
            contact=np.ones((m,2),dtype=bool), feet_pos=feet, contact_pos=fp,
            feet_vel=np.zeros_like(feet), feet_acc=np.zeros_like(feet),
            landing=np.tile(feet0[1],(m,1)), stance=np.full(m,-1,dtype=int),
            step=np.full(m,-1,dtype=int),
            srbd_indices=np.arange(self.planning.srbd_steps+1)*self.planning.ticks(self.planning.srbd_dt),
            jerk=np.zeros((M,2)), jerk_substeps=np.zeros((M,self.planning.lipm_substeps,2)))
        return WalkingOutput(q,p,ref,out,ff,inv,cmd,proj,np.zeros(2),self.lookahead)

    def compute_walking(self,state):
        hold = getattr(self,'_stand_time',0.)
        if hold > 0 and state.time < hold-1e-8:
            return self._compute_startup_standing(state)
        if hold > 0:
            if not self._startup_transition_done:
                # Re-anchor at settled state, without resetting MuJoCo or actuator.
                self.planner.reset(state.com_pos,state.feet_pos,self._walking_profile,com_vel=state.com_vel)
                self._startup_transition_done = True
            p=self.planner.advance(self._walking_profile)
            # Local planner clock -> absolute simulation clock for SRBD and CSV.
            p=replace(p,time=p.time+hold)
        else:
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

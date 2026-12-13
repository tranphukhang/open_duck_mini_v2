"""Stage 7: standing, weight transfer and isolated SSP diagnostics.
All references in W. No CP/WBIK, no ideal torque injection.
Work baseline: commanded mask, static target over prediction horizon,
nominal upright base for swing IK. Measured base is an optional ablation.
"""
from dataclasses import dataclass
import numpy as np
from .srbd_mpc import SRBDMPC, SRBDConfig, standing_reference


@dataclass(frozen=True)
class StandingCommand:
    com_target: np.ndarray
    contact: np.ndarray
    swing_target: np.ndarray


def command_at(t, com_home, feet_home, case, side=0, height=.008, lift_duration=.16):
    """Work CSV timing: hold 0.5 s, cubic shift for 1 s, lift at 1.5 s.
    Lift uses a cubic rise then hold (not a complete walking swing).
    Side is the intended support foot; case stand/shift/ssp.
    """
    if case not in ('stand','shift','ssp') or side not in (0,1):
        raise ValueError('Invalid scenario')
    if not np.isfinite([t,height,lift_duration]).all() or height<0 or lift_duration<=0:
        raise ValueError('Invalid timing')
    p=np.array(com_home,dtype=float,copy=True); feet=np.array(feet_home,dtype=float,copy=True)
    u=float(np.clip((t-.5)/1.,0,1)); s=u*u*(3-2*u)
    d={'stand':0.,'shift':.045,'ssp':.065}[case]
    p[1]+=(1 if side==0 else -1)*d*s
    contact=np.ones(2,dtype=bool)
    if case=='ssp' and t>=1.5-1e-9:
        swing=1-side; contact[swing]=False
        a=float(np.clip((t-1.5)/lift_duration,0,1)); feet[swing,2]+=height*a*a*(3-2*a)
    return StandingCommand(p,contact,feet)


class StandingController:
    def __init__(self,model,data,actuator,*,cfg=SRBDConfig(),back_emf=.8,velocity_gain=2.,ik_base='nominal',dt=.02,N=10):
        from .dynamics_feedforward import StanceTorqueController
        from .inverse_bam import InverseBAM
        from .analytical_ik import AnalyticalSwingIK
        from .robot_kinematics import RobotKinematics
        from .state_estimate import GroundTruthStateEstimator
        if ik_base not in ('nominal','measured'): raise ValueError('Invalid IK base')
        self.model=model; self.data=data; self.kin=RobotKinematics(model)
        self.est=GroundTruthStateEstimator(model,kin=self.kin)
        self.mpc=SRBDMPC(self.kin.total_mass,cfg)
        self.inv=InverseBAM.from_actuator(actuator,back_emf_ratio=back_emf)
        self.torque=StanceTorqueController(model,self.kin,b_e=self.inv.b_e,velocity_gain=velocity_gain)
        self.ik=AnalyticalSwingIK(self.kin); self.ik_base=ik_base; self.dt=dt; self.N=N
        s=self.est.update(data); self.com_home=s.com_pos.copy(); self.feet_home=s.feet_pos.copy()
        self.base_home=s.base_pos.copy(); self.base_minus_com=self.base_home-self.com_home

    def compute(self,state,command):
        ref=standing_reference(state,command.com_target,dt=self.dt,N=self.N,contact=command.contact)
        result=self.mpc.solve(state,ref)
        ff=self.torque.compute(self.data,state,result.wrench_F,result.active,vx_ref=0.)
        inv=self.inv.solve(ff.tau_des,state.joint_pos,state.joint_vel)
        q=inv.q_cmd.copy(); projection=np.zeros((2,3))
        for i in np.flatnonzero(~command.contact):
            p,R=(command.com_target+self.base_minus_com,np.eye(3)) if self.ik_base=='nominal' else (state.base_pos,state.base_rot)
            sol=self.ik.solve_world(int(i),command.swing_target[i],p,R,pitch=0.)
            q[5*i:5*i+5]=sol.q; projection[i]=sol.projection_error_B
        if not np.isfinite(q).all() or np.any(q<self.kin.qmin-1e-8) or np.any(q>self.kin.qmax+1e-8):
            raise RuntimeError('Invalid joint command; stopping diagnostic')
        return q,result,ff,inv,projection

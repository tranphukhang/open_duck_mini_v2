"""Stance joint torque: TH3 gravity-only baseline + optional inertia/passive terms.
Joint bias is gravity only; Coriolis/centrifugal feedforward is disabled.
The floating-base residual retains full physical bias for diagnostics.
No measured acceleration is used as feedforward. No physics stepping here.
"""
from dataclasses import dataclass
import numpy as np
import mujoco as mj
from .virtual_work import map_contact_wrenches

@dataclass(frozen=True)
class FeedforwardResult:
    tau_des: np.ndarray
    bias: np.ndarray  # applied joint gravity only (legacy field name)
    inertia: np.ndarray
    passive_comp: np.ndarray
    contact_comp: np.ndarray
    velocity_comp: np.ndarray
    base_residual_mj: np.ndarray
    active_joints: np.ndarray


def velocity_compensation(vx_ref, b_e, *, gain=2., length=.1478):
    """Work empirical law: s=+1 L, -1 R; signs in actual joint convention."""
    if not np.isfinite([vx_ref,b_e,gain,length]).all() or length<=0 or b_e<=0:
        raise ValueError('Invalid velocity compensation parameter')
    return gain*b_e*vx_ref/length*np.array([0.,0.,1.,0.,-1.,0.,0.,-1.,0.,1.])


class StanceTorqueController:
    def __init__(self,model,kin,*,b_e,velocity_gain=2.,velocity_length=.1478):
        if kin.model is not model: raise ValueError('Model mismatch')
        self.model,self.kin=model,kin
        self.b_e=float(b_e); self.velocity_gain=float(velocity_gain); self.velocity_length=float(velocity_length)
        # Reuse one scratch data object; never alter the live robot state.
        self.gravity_data=mj.MjData(model)

    def gravity_bias(self,data):
        """Generalized gravity G(q), including floating-base coordinates.

        Same position and zero generalized velocity, as in TH3 ablation.
        Neither the physical gravity nor the live data is modified.
        """
        scratch=self.gravity_data
        scratch.qpos[:]=data.qpos
        scratch.mocap_pos[:]=data.mocap_pos
        scratch.mocap_quat[:]=data.mocap_quat
        scratch.qvel[:]=0.
        mj.mj_fwdPosition(self.model,scratch)
        mj.mj_fwdVelocity(self.model,scratch)
        return scratch.qfrc_bias.copy()

    def compute(self,data,state,wrench_F,active,*,vx_ref=0.,acc_ref_world=None,
                compensate_passive=False,passive_extra_mj=None):
        """Caller must provide coherent data/state after mj_forward.
        acc_ref_world=(16,) [a_B^W, alpha_B^W, ddq] or None (baseline).
        passive_extra_mj is OPTIONAL known passive force NOT already included
        in data.qfrc_passive (e.g. identified BAM friction if verified).
        It is subtracted, not added; do not use stale data.qfrc_applied.
        tau_des zeros inactive joints; swing commands selected separately.
        """
        active=np.asarray(active,dtype=bool)
        if active.shape!=(2,): raise ValueError('Expected L/R mask')
        k=self.kin
        if not np.allclose(data.qpos[k.qpos_ids],state.joint_pos,atol=1e-10,rtol=0) or not np.allclose(data.qvel[k.dof_ids],state.joint_vel,atol=1e-10,rtol=0) or not np.allclose(data.xpos[k.base_id],state.base_pos,atol=1e-10,rtol=0) or not np.allclose(data.xmat[k.base_id].reshape(3,3),state.base_rot,atol=1e-10,rtol=0):
            raise ValueError('State/data mismatch')
        mapping=map_contact_wrenches(state,wrench_F,active)
        T=k.velocity_map(state.base_rot)
        # For freejoint angular acceleration: d(R^T omega)/dt = R^T alpha
        # since omega cross omega = 0. Linear acceleration is already world.
        inert=np.zeros(self.model.nv)
        if acc_ref_world is not None:
            acc=np.asarray(acc_ref_world,dtype=float)
            if acc.shape!=(16,) or not np.isfinite(acc).all(): raise ValueError('Invalid acceleration reference')
            mj.mj_mulM(self.model,data,inert,T@acc)
        # TH3: only G(q) enters commanded joint torque.
        # Full h(q,dq) is used solely for the physical base residual.
        physical_bias=data.qfrc_bias.copy()
        gravity=self.gravity_bias(data)
        passive=data.qfrc_passive.copy() if compensate_passive else np.zeros(self.model.nv)
        if passive_extra_mj is not None:
            extra=np.asarray(passive_extra_mj,dtype=float)
            if extra.shape!=(16,) or not np.isfinite(extra).all(): raise ValueError('Invalid extra passive force')
            passive+=extra
        # Power dual: generalized wrench in MJ native qvel convention = T^{-T} g_W.
        g_mj=np.linalg.solve(T.T,mapping.generalized_contact)
        idx=k.dof_ids
        mask=np.repeat(active,5)
        v=velocity_compensation(vx_ref,self.b_e,gain=self.velocity_gain,length=self.velocity_length)
        parts=[gravity[idx],inert[idx],-passive[idx],-g_mj[idx],v]
        parts=[np.where(mask,x,0.) for x in parts]
        tau=sum(parts)
        residual=(inert+physical_bias-passive-g_mj)[:6]
        if not np.isfinite(np.r_[tau,residual]).all(): raise FloatingPointError('Nonfinite stance torque')
        return FeedforwardResult(tau,*parts,residual,mask)

"""MuJoCo ground truth adapter (not a hardware state estimator).
Read only after a coherent physics evaluation at the desired qpos/qvel.
Never call mj_step/mj_forward here; caller chooses refresh timing.
"""
from dataclasses import dataclass
import numpy as np
import mujoco as mj
from .robot_geometry import FOOT_GEOM_NAMES, contact_frame, wrench_F_to_E_world
from .robot_kinematics import RobotKinematics


def euler_xyz(R):
    """[roll,pitch,yaw], R=Rz(yaw)Ry(pitch)Rx(roll)."""
    cp = np.hypot(R[0,0],R[1,0])
    if cp < 1e-8:
        raise ValueError('Euler pitch singularity')
    return np.array([np.arctan2(R[2,1],R[2,2]),
                     np.arctan2(-R[2,0],cp),np.arctan2(R[1,0],R[0,0])])


@dataclass
class RobotState:
    time: float
    base_pos: np.ndarray
    base_rot: np.ndarray
    base_rpy: np.ndarray
    base_vel: np.ndarray
    base_omega: np.ndarray
    joint_pos: np.ndarray
    joint_vel: np.ndarray
    com_pos: np.ndarray
    com_vel: np.ndarray
    feet_pos: np.ndarray
    feet_rot: np.ndarray
    feet_vel: np.ndarray
    feet_omega: np.ndarray
    J_foot: np.ndarray          # (2,6,16), W generalized velocity convention
    J_leg: np.ndarray           # (2,6,5)
    J_com: np.ndarray
    contact_pos: np.ndarray     # F origins, W
    contact_rot: np.ndarray     # R_WF
    contact: np.ndarray         # measured load > threshold; not planned contact
    contact_count: np.ndarray   # solver-active floor contacts, not load count
    wrench_F: np.ndarray        # (2,6), [force,moment] at F, axes F
    wrench_E_world: np.ndarray  # (2,6), at E, axes W
    cop_F: np.ndarray           # (2,2), NaN when no reliable load
    inertia_world: np.ndarray   # current composite, diagnostic
    inertia_srbd_world: np.ndarray # home locked inertia rotated by current base
    angular_momentum_world: np.ndarray


class GroundTruthStateEstimator:
    def __init__(self, model, *, contact_threshold=1.0, cop_threshold=0.05, kin=None):
        self.model = model
        self.kin = RobotKinematics(model) if kin is None else kin
        if self.kin.model is not model:
            raise ValueError('Kinematics must use same model')
        self.floor_id = model.geom('floor').id
        self.foot_ids = tuple(model.geom(n).id for n in FOOT_GEOM_NAMES)
        self.contact_threshold = float(contact_threshold)
        self.cop_threshold = float(cop_threshold)
        if not (np.isfinite([self.contact_threshold,self.cop_threshold]).all() and
                self.contact_threshold > 0 and self.cop_threshold > 0):
            raise ValueError('Thresholds must be positive')
        if model.geom_type[self.floor_id] != mj.mjtGeom.mjGEOM_PLANE:
            raise ValueError('Expected flat ground')
        home = mj.MjData(model)
        mj.mj_resetDataKeyframe(model,home,model.key('home').id)
        mj.mj_forward(model,home)
        k = self.kin
        R = home.xmat[k.base_id].reshape(3,3)
        ks = k.forward_kinematics(home.xpos[k.base_id],R,home.qpos[k.qpos_ids])
        self.inertia_home_body = R.T @ k.composite_inertia_world(ks) @ R

    def read_contact(self, data, feet_pos, contact_pos, contact_rot):
        """Sum floor-on-foot wrenches from last coherent contact solve."""
        w_W = np.zeros((2,6))  # at F, W axes
        count = np.zeros(2,dtype=int)
        tmp = np.zeros(6)
        for cid in range(data.ncon):
            c = data.contact[cid]
            a,b = int(c.geom1),int(c.geom2)
            if a == self.floor_id and b in self.foot_ids:
                i,sign = self.foot_ids.index(b),1.
            elif b == self.floor_id and a in self.foot_ids:
                i,sign = self.foot_ids.index(a),-1.
            else:
                continue
            if c.efc_address < 0:
                continue
            tmp.fill(0.)
            mj.mj_contactForce(self.model,data,cid,tmp)
            R = c.frame.reshape(3,3).T
            f,m = sign*(R@tmp[:3]),sign*(R@tmp[3:])
            w_W[i,:3] += f
            w_W[i,3:] += m + np.cross(c.pos-contact_pos[i],f)
            count[i] += 1
        w_F = np.zeros_like(w_W)
        w_E = np.zeros_like(w_W)
        for i,R in enumerate(contact_rot):
            w_F[i,:3] = R.T@w_W[i,:3]
            w_F[i,3:] = R.T@w_W[i,3:]
            w_E[i] = wrench_F_to_E_world(w_F[i],contact_pos[i],R,feet_pos[i])
        if not np.isfinite(w_F).all():
            raise FloatingPointError('Non-finite contact wrench')
        fz = w_F[:,2]
        cop = np.full((2,2),np.nan)
        loaded = fz > self.cop_threshold
        cop[loaded] = np.column_stack((-w_F[loaded,4],w_F[loaded,3]))/fz[loaded,None]
        return w_F,w_E,fz > self.contact_threshold,count,cop

    def update(self,data):
        k = self.kin
        q = data.qpos[k.qpos_ids].copy()
        dq = data.qvel[k.dof_ids].copy()
        p = data.xpos[k.base_id].copy()
        R = data.xmat[k.base_id].reshape(3,3).copy()
        if not all(np.isfinite(a).all() for a in (data.qpos,data.qvel,p,R)):
            raise FloatingPointError('Non-finite robot state')
        ks = k.forward_kinematics(p,R,q)
        v = data.qvel[:3].copy()
        omega = R @ data.qvel[3:6]
        nu = np.r_[v,omega,dq]
        J = np.stack([k.foot_jacobian(ks,i) for i in range(2)])
        JL = np.stack([k.leg_jacobian(ks,i) for i in range(2)])
        Jc = k.com_jacobian(ks)
        foot_twist = J @ nu
        feet = data.site_xpos[k.site_ids].copy()
        foot_rot = data.site_xmat[k.site_ids].reshape(2,3,3).copy()
        if not np.allclose(data.geom_xmat[self.floor_id].reshape(3,3)[:,2],[0,0,1],atol=1e-8):
            raise ValueError('Expected horizontal floor')
        z = data.geom_xpos[self.floor_id,2]
        frames = [contact_frame(feet[i],foot_rot[i],z,foot=i) for i in range(2)]
        fp,fr = np.stack([x[0] for x in frames]),np.stack([x[1] for x in frames])
        wF,wE,contact,count,cop = self.read_contact(data,feet,fp,fr)
        mj.mj_subtreeVel(self.model,data)
        return RobotState(float(data.time),p,R,euler_xyz(R),v,omega,q,dq,
                          data.subtree_com[k.base_id].copy(),
                          data.subtree_linvel[k.base_id].copy(),feet,foot_rot,
                          foot_twist[:,:3].copy(),foot_twist[:,3:].copy(),J,JL,Jc,
                          fp,fr,contact,count,wF,wE,cop,k.composite_inertia_world(ks),
                          R@self.inertia_home_body@R.T,data.subtree_angmom[k.base_id].copy())

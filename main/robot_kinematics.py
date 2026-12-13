"""Single-robot V7 kinematics, adapted from the existing recursive FK.
All vectors in W; generalized velocity [v_B^W, omega_B^W, dq_L, dq_R].
This differs from MuJoCo freejoint qvel (angular part in B).
SI units, float64. No physics calls in FK/Jacobian methods.
"""
from dataclasses import dataclass
import numpy as np
import mujoco as mj
from .robot_geometry import FOOT_SITE_NAMES

JOINT_NAMES = tuple(f'{s}_{j}' for s in ('L', 'R') for j in
                    ('hip_yaw', 'hip_roll', 'hip_pitch', 'knee', 'ankle'))


def skew(v):
    x, y, z = v
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


def quat_matrix(q):
    R = np.empty(9)
    mj.mju_quat2Mat(R, np.asarray(q, dtype=float))
    return R.reshape(3, 3)


@dataclass
class KinState:
    body_pos: np.ndarray
    body_rot: np.ndarray
    com_body: np.ndarray
    com: np.ndarray
    site_pos: np.ndarray
    site_rot: np.ndarray
    axis: np.ndarray
    anchor: np.ndarray


class RobotKinematics:
    def __init__(self, model):
        self.model = model
        self.base_id = model.body('base_link').id
        self.free_id = model.joint('floating_base').id
        self.joint_ids = np.array([model.joint(n).id for n in JOINT_NAMES])
        self.qpos_ids = model.jnt_qposadr[self.joint_ids].copy()
        self.dof_ids = model.jnt_dofadr[self.joint_ids].copy()
        self.base_qadr = int(model.jnt_qposadr[self.free_id])
        self.base_dadr = int(model.jnt_dofadr[self.free_id])
        if (model.nq != 17 or model.nv != 16 or
            model.jnt_type[self.free_id] != mj.mjtJoint.mjJNT_FREE or
            self.base_qadr != 0 or self.base_dadr != 0 or
            not np.array_equal(self.qpos_ids, np.arange(7,17)) or
            not np.array_equal(self.dof_ids, np.arange(6,16))):
            raise ValueError('Expected V7 floating base + ten ordered hinge joints')
        bodies = [self.base_id]
        for b in range(self.base_id + 1, model.nbody):
            if int(model.body_parentid[b]) in bodies:
                bodies.append(b)
        if len(bodies) != 11:
            raise ValueError('Expected eleven robot bodies')
        self.bodies = np.array(bodies)
        idx = {b:i for i,b in enumerate(bodies)}
        self.parent = [-1] + [idx[int(model.body_parentid[b])] for b in bodies[1:]]
        joint_map = {int(j):i for i,j in enumerate(self.joint_ids)}
        self.joint_of_body = [-1]
        self.desc = np.zeros((10,11))
        for i,b in enumerate(bodies[1:],1):
            jid = int(model.body_jntadr[b])
            if (model.body_jntnum[b] != 1 or jid not in joint_map or
                model.jnt_type[jid] != mj.mjtJoint.mjJNT_HINGE or
                np.linalg.norm(model.jnt_pos[jid]) > 1e-10):
                raise ValueError('Expected hinge at each link origin')
            self.joint_of_body.append(joint_map[jid])
            k = i
            while k > 0:
                self.desc[self.joint_of_body[k], i] = 1.
                k = self.parent[k]
        self.body_pos0 = model.body_pos[self.bodies].copy()
        self.body_rot0 = np.stack([quat_matrix(q) for q in model.body_quat[self.bodies]])
        self.mass = model.body_mass[self.bodies].copy()
        self.total_mass = float(self.mass.sum())
        self.ipos = model.body_ipos[self.bodies].copy()
        self.inertia_diag = model.body_inertia[self.bodies].copy()
        self.inertial_rot = np.stack([quat_matrix(q) for q in model.body_iquat[self.bodies]])
        self.joint_axis = model.jnt_axis[self.joint_ids].copy()
        self.qmin = model.jnt_range[self.joint_ids,0].copy()
        self.qmax = model.jnt_range[self.joint_ids,1].copy()
        self.site_ids = np.array([model.site(n).id for n in FOOT_SITE_NAMES])
        self.site_body = np.array([idx[int(model.site_bodyid[s])] for s in self.site_ids])
        self.site_desc = self.desc[:,self.site_body].T.copy()
        self.site_pos0 = model.site_pos[self.site_ids].copy()
        self.site_rot0 = np.stack([quat_matrix(q) for q in model.site_quat[self.site_ids]])

    def forward_kinematics(self, base_pos, base_rot, q):
        p, R, q = (np.asarray(a,dtype=float) for a in (base_pos,base_rot,q))
        if p.shape != (3,) or R.shape != (3,3) or q.shape != (10,):
            raise ValueError('Expected (3,), (3,3), (10,)')
        if not all(np.isfinite(a).all() for a in (p,R,q)):
            raise ValueError('Non-finite configuration')
        bp, br = np.empty((11,3)), np.empty((11,3,3))
        axis, anchor = np.empty((10,3)), np.empty((10,3))
        bp[0], br[0] = p,R
        for i in range(1,11):
            parent,j = self.parent[i],self.joint_of_body[i]
            bp[i] = bp[parent] + br[parent] @ self.body_pos0[i]
            fixed = br[parent] @ self.body_rot0[i]
            K = skew(self.joint_axis[j])
            br[i] = fixed @ (np.eye(3)+np.sin(q[j])*K+(1-np.cos(q[j]))*(K@K))
            axis[j],anchor[j] = fixed @ self.joint_axis[j],bp[i]
        cb = bp + np.einsum('bij,bj->bi',br,self.ipos)
        com = self.mass @ cb / self.total_mass
        sr = br[self.site_body] @ self.site_rot0
        sp = bp[self.site_body] + np.einsum('bij,bj->bi',br[self.site_body],self.site_pos0)
        return KinState(bp,br,cb,com,sp,sr,axis,anchor)

    def point_jacobian(self, ks, point, desc):
        J = np.zeros((3,16))
        J[:,:3] = np.eye(3)
        J[:,3:6] = -skew(point-ks.body_pos[0])
        J[:,6:] = (np.cross(ks.axis,point-ks.anchor)*desc[:,None]).T
        return J

    def foot_jacobian(self, ks, foot):
        """6x16, linear then angular; axes W, reference at E."""
        if foot not in (0,1):
            raise ValueError('foot must be 0 or 1')
        desc = self.site_desc[foot]
        J = np.zeros((6,16))
        J[:3] = self.point_jacobian(ks,ks.site_pos[foot],desc)
        J[3:,3:6] = np.eye(3)
        J[3:,6:] = (ks.axis*desc[:,None]).T
        return J

    def leg_jacobian(self, ks, foot):
        """6x5 joint block for virtual work at E."""
        return self.foot_jacobian(ks,foot)[:,6+5*foot:11+5*foot]

    def com_jacobian(self, ks):
        return sum(m*self.point_jacobian(ks,p,self.desc[:,i])
                   for i,(m,p) in enumerate(zip(self.mass,ks.com_body))) / self.total_mass

    def composite_inertia_world(self, ks):
        """Whole-body locked inertia about current CoM; excludes armature."""
        I = np.zeros((3,3))
        for i in range(11):
            R = ks.body_rot[i] @ self.inertial_rot[i]
            r = ks.com_body[i]-ks.com
            I += R @ np.diag(self.inertia_diag[i]) @ R.T
            I += self.mass[i]*((r@r)*np.eye(3)-np.outer(r,r))
        return (I+I.T)*0.5

    def velocity_map(self, R_WB):
        """qvel_mj = T @ [v_B^W, omega_B^W, dq]."""
        T = np.eye(16)
        T[3:6,3:6] = R_WB.T
        return T

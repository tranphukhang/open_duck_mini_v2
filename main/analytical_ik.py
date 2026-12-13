"""V7 analytical swing IK, fixed yaw/roll, L6_new/R6_new; SI, float64.
Pitch psi = s*(q_hip_pitch+q_knee+q_ankle), s=+1 left/-1 right.
This is the normalized sagittal rotation relative to the zero-sum pose,
not necessarily world Euler pitch. All targets use the new foot site.
"""
from dataclasses import dataclass
import numpy as np
from .robot_kinematics import RobotKinematics

@dataclass(frozen=True)
class IKResult:
    q: np.ndarray                 # five joint commands, actual MJCF signs
    projected_target_B: np.ndarray
    projection_error_B: np.ndarray # projected minus requested
    distance: float               # two-link wrist distance

class AnalyticalSwingIK:
    def __init__(self, kin: RobotKinematics):
        self.kin = kin
        self.geometry = []
        for i,s in enumerate((1.,-1.)):
            j=5*i
            q=np.zeros(10); q[j+1]=-s*np.deg2rad(10.)
            k=kin.forward_kinematics(np.zeros(3),np.eye(3),q)
            H=k.anchor[j+2]; K=k.anchor[j+3]; A=k.anchor[j+4]
            l1=np.linalg.norm(K-H); l2=np.linalg.norm(A-K)
            e1=(K-H)/l1; n=k.axis[j+2].copy(); n/=np.linalg.norm(n)
            e2=np.cross(n,e1)
            if not (abs(n@e1)<1e-9 and np.allclose((A-K)/l2,e1,atol=1e-9)
                    and np.allclose(k.axis[j+2:j+5],n,atol=1e-9)):
                raise ValueError('V7 planar joint geometry changed')
            self.geometry.append((H.copy(),e1,e2,n,l1,l2,k.site_pos[i]-A))

    def solve_base(self, foot, target_B, pitch=0., *, project_y=True):
        """Solve exact x/z in B, project y onto feasible plane if requested.
        Raises ValueError for unreachable targets/limits; never silently clips.
        """
        if foot not in (0,1): raise ValueError('foot must be 0 or 1')
        target=np.asarray(target_B,dtype=float)
        if target.shape!=(3,) or not np.isfinite(target).all() or not np.isfinite(pitch):
            raise ValueError('Invalid IK target')
        H,e1,e2,n,l1,l2,d=self.geometry[foot]; s=1. if foot==0 else -1.
        total=s*float(pitch)
        # Rodrigues rotation of the new ankle-to-E offset.
        dr=d*np.cos(total)+np.cross(n,d)*np.sin(total)+n*(n@d)*(1-np.cos(total))
        p=target.copy(); off=n@(p-H-dr)
        if project_y:
            if abs(n[1])<1e-8: raise ValueError('Cannot preserve base x/z by projecting y')
            p[1]-=off/n[1]
        elif abs(off)>1e-8:
            raise ValueError(f'Target outside swing plane by {off:.6g} m')
        r=p-H-dr; x=e1@r; y=e2@r; D=float(np.hypot(x,y))
        c=(D*D-l1*l1-l2*l2)/(2*l1*l2)
        if c < -1-1e-10 or c > 1+1e-10: raise ValueError(f'Unreachable wrist distance {D:.6g} m')
        q2=-s*np.arccos(np.clip(c,-1,1))
        q1=np.arctan2(y,x)-np.arctan2(l2*np.sin(q2),l1+l2*np.cos(q2))
        q1=(q1+np.pi)%(2*np.pi)-np.pi
        q3=total-q1-q2
        q=np.array([0.,-s*np.deg2rad(10.),q1,q2,q3])
        sl=slice(5*foot,5*foot+5)
        if np.any(q<self.kin.qmin[sl]-1e-8) or np.any(q>self.kin.qmax[sl]+1e-8):
            raise ValueError(f'IK joint limit: {np.rad2deg(q)} deg')
        return IKResult(q,p,p-target,D)

    def solve_world(self, foot, target_W, base_pos, base_rot, pitch=0., *, project_y=True):
        """Returns joint solution and projection diagnostics in B."""
        R=np.asarray(base_rot,dtype=float); p=np.asarray(base_pos,dtype=float)
        return self.solve_base(foot,R.T@(np.asarray(target_W,dtype=float)-p),pitch,project_y=project_y)

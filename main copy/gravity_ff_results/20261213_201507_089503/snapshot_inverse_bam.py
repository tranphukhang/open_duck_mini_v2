"""Local algebraic inverse of BAM M5 (Work p.7). NOT an exact dynamic inverse.
Parameter values are read from the existing actuator interface, not duplicated.
"""
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class InverseBAMResult:
    q_cmd: np.ndarray
    tau_requested: np.ndarray
    tau_local_pred: np.ndarray
    tau_min: np.ndarray  # intersection of electrical & XML limits (may be empty)
    tau_max: np.ndarray
    feasible: np.ndarray
    pwm_saturated: np.ndarray
    angle_saturated: np.ndarray
    pwm: np.ndarray


class InverseBAM:
    def __init__(self,kp,kt,resistance,vin,max_pwm,torque_limit,qmin,qmax,*,back_emf_ratio=.8):
        self.kp=np.asarray(kp,dtype=float).copy(); self.qmin=np.asarray(qmin,dtype=float).copy(); self.qmax=np.asarray(qmax,dtype=float).copy()
        self.kt=float(kt); self.resistance=float(resistance); self.vin=float(vin); self.max_pwm=float(max_pwm); self.torque_limit=float(torque_limit)
        self.back_emf_ratio=float(back_emf_ratio)
        if any(a.shape!=(10,) or not np.isfinite(a).all() for a in (self.kp,self.qmin,self.qmax)) or np.any(self.kp<=0) or np.any(self.qmin>=self.qmax): raise ValueError('Invalid joint parameters')
        if not np.isfinite([self.kt,self.resistance,self.vin,self.max_pwm,self.torque_limit,self.back_emf_ratio]).all() or min(self.kt,self.resistance,self.vin,self.max_pwm,self.torque_limit)<=0 or not 0<=self.back_emf_ratio<=1 or self.max_pwm>1: raise ValueError('Invalid motor parameters')
        self.b_e=self.kt**2/self.resistance
        self.electrical_limit=self.kt*self.vin*self.max_pwm/self.resistance
    @classmethod
    def from_actuator(cls,actuator,*,back_emf_ratio=.8):
        b=actuator.bam_models['main']; a=b.actuator; m=actuator.model; ids=actuator.joint_ids
        return cls(actuator.equivalent_kp_by_joint,float(b.kt.value),float(b.R.value),float(a.vin),float(a.max_pwm),actuator.torque_limit,m.jnt_range[ids,0],m.jnt_range[ids,1],back_emf_ratio=back_emf_ratio)
    def torque_bounds(self,dq):
        dq=np.asarray(dq,dtype=float)
        if dq.shape!=(10,) or not np.isfinite(dq).all(): raise ValueError('Invalid joint velocity')
        return np.maximum(-self.torque_limit,-self.electrical_limit-self.b_e*dq),np.minimum(self.torque_limit,self.electrical_limit-self.b_e*dq)
    def solve(self,tau,q,dq,*,back_emf_ratio=None):
        tau,q,dq=(np.asarray(x,dtype=float) for x in (tau,q,dq))
        if any(x.shape!=(10,) or not np.isfinite(x).all() for x in (tau,q,dq)): raise ValueError('Expected three finite 10D vectors')
        ratio=self.back_emf_ratio if back_emf_ratio is None else float(back_emf_ratio)
        if not np.isfinite(ratio) or not 0<=ratio<=1: raise ValueError('Invalid back EMF ratio')
        lo,hi=self.torque_bounds(dq)
        effort=tau+ratio*self.b_e*dq
        bounded=np.clip(effort,-self.electrical_limit,self.electrical_limit)
        raw=q+bounded/self.kp
        cmd=np.clip(raw,self.qmin,self.qmax)
        # Prediction assumes internal smoothed target already equals cmd.
        applied=np.clip(self.kp*(cmd-q),-self.electrical_limit,self.electrical_limit)
        motor=np.clip(applied-self.b_e*dq,-self.torque_limit,self.torque_limit)
        pwm=applied/self.electrical_limit*self.max_pwm
        return InverseBAMResult(cmd,tau.copy(),motor,lo,hi,(lo<=hi)&(tau>=lo-1e-10)&(tau<=hi+1e-10),np.abs(effort)>self.electrical_limit+1e-10,np.abs(raw-cmd)>1e-10,pwm)

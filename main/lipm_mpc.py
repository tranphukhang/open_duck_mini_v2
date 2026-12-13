"""Unconstrained jerk MPC, same ZMP/velocity/jerk objective as old planner.
State (2,3) is [p,v,a] per horizontal axis. Preview does not mutate state.
"""
import numpy as np

class LIPMMPC:
    def __init__(self,cfg):
        self.cfg=cfg; dt=cfg.dt; N=cfg.horizon_ticks
        self.A=np.array([[1,dt,dt*dt/2],[0,1,dt],[0,0,1.]])
        self.B=np.array([dt**3/6,dt**2/2,dt]); self.C=np.array([1.,0.,-cfg.com_height/cfg.gravity])
        P=np.stack([np.linalg.matrix_power(self.A,k) for k in range(N+1)])
        self.Phi=P[1:]; self.Gamma=np.zeros((N,3,N))
        for i in range(N): self.Gamma[i,:,:i+1]=(P[i::-1]@self.B).T
        self.Zx=np.einsum('i,kij->kj',self.C,self.Phi); self.Zu=np.einsum('i,kij->kj',self.C,self.Gamma)
        self.Vx=self.Phi[:,1,:]; self.Vu=self.Gamma[:,1,:]
        self.H=cfg.q_zmp*self.Zu.T@self.Zu+cfg.q_vel*self.Vu.T@self.Vu+cfg.r_jerk*np.eye(N)
        # Only first row needed in a receding-horizon solve. Symmetric H.
        e=np.zeros(N); e[0]=1.; row=np.linalg.solve(self.H,e)
        self.Kz=cfg.q_zmp*(row@self.Zu.T); self.Kv=cfg.q_vel*(row@self.Vu.T)
        self.Kx=self.Kz@self.Zx+self.Kv@self.Vx
    def step(self,state,zref,vref):
        N=self.cfg.horizon_ticks; x=np.asarray(state,dtype=float)
        if x.shape!=(2,3) or np.shape(zref)!=(N,2) or np.shape(vref)!=(N,2): raise ValueError('Invalid MPC dimensions')
        u=self.Kz@zref+self.Kv@vref-x@self.Kx
        xn=x@self.A.T+u[:,None]*self.B
        if not np.isfinite(xn).all(): raise FloatingPointError('Nonfinite LIPM output')
        return xn,u
    def rollout(self,state,zref,vref,steps):
        """Re-solve first-jerk law at each future tick using shifted refs.
        zref/vref start at t_k+dt; need N+steps-1 rows. No state mutation.
        """
        N=self.cfg.horizon_ticks
        if steps<1 or len(zref)<N+steps-1 or len(vref)<N+steps-1: raise ValueError('Preview too short')
        x=np.asarray(state,dtype=float).copy(); xs=[x.copy()]; us=[]
        for k in range(steps):
            x,u=self.step(x,zref[k:k+N],vref[k:k+N]); xs.append(x); us.append(u)
        return np.stack(xs),np.stack(us)

"""Unconstrained jerk MPC, same ZMP/velocity/jerk objective as old planner.
State (2,3) is [p,v,a] per horizontal axis. Preview does not mutate state.
"""
import numpy as np

class LIPMMPC:
    def __init__(self,cfg):
        self.cfg=cfg; dt=cfg.lipm_dt; N=cfg.horizon_ticks
        self.A=np.array([[1,dt,dt*dt/2],[0,1,dt],[0,0,1.]])
        self.B=np.array([dt**3/6,dt**2/2,dt]); self.C=np.array([1.,0.,-cfg.com_height/cfg.gravity])
        P=np.stack([np.linalg.matrix_power(self.A,k) for k in range(N+1)])
        self.Phi=P[1:]; self.Gamma=np.zeros((N,3,N))
        for i in range(N): self.Gamma[i,:,:i+1]=(P[i::-1]@self.B).T
        self.Zx=np.einsum('i,kij->kj',self.C,self.Phi); self.Zu=np.einsum('i,kij->kj',self.C,self.Gamma)
        self.Vx=self.Phi[:,1,:]; self.Vu=self.Gamma[:,1,:]
        self.H=cfg.q_zmp*self.Zu.T@self.Zu+cfg.q_vel*self.Vu.T@self.Vu+cfg.r_jerk*np.eye(N)
        # Precompute first r rows, all from ONE optimization at the control tick.
        r=cfg.lipm_substeps; rows=np.linalg.solve(self.H,np.eye(N)[:,:r]).T
        self.Kz_block=cfg.q_zmp*(rows@self.Zu.T); self.Kv_block=cfg.q_vel*(rows@self.Vu.T)
        self.Kx_block=self.Kz_block@self.Zx+self.Kv_block@self.Vx
        self.Kz=self.Kz_block[0]; self.Kv=self.Kv_block[0]; self.Kx=self.Kx_block[0]
    def step(self,state,zref,vref):
        N=self.cfg.horizon_ticks; x=np.asarray(state,dtype=float)
        if x.shape!=(2,3) or np.shape(zref)!=(N,2) or np.shape(vref)!=(N,2): raise ValueError('Invalid MPC dimensions')
        u=self.Kz@zref+self.Kv@vref-x@self.Kx
        xn=x@self.A.T+u[:,None]*self.B
        if not np.isfinite(xn).all(): raise FloatingPointError('Nonfinite LIPM output')
        return xn,u
    def control_step(self,state,zref,vref):
        """One solve at 50 Hz, propagate the first r planned 10 ms inputs.
        Both inputs are computed from the same initial state, not re-solved
        using a new state at the intermediate prediction node.
        """
        N=self.cfg.horizon_ticks; x=np.asarray(state,dtype=float).copy()
        if x.shape!=(2,3) or np.shape(zref)!=(N,2) or np.shape(vref)!=(N,2): raise ValueError('Invalid MPC dimensions')
        us=self.Kz_block@zref+self.Kv_block@vref-self.Kx_block@x.T
        for u in us:
            x=x@self.A.T+u[:,None]*self.B
        if not np.isfinite(x).all(): raise FloatingPointError('Nonfinite LIPM output')
        return x,us

    def rollout(self,state,zref,vref,steps):
        """Control-grid receding preview, fine-grid references start at t+lipm_dt.
        Returns control-grid states and all substep jerks (steps,r,2).
        """
        N=self.cfg.horizon_ticks; r=self.cfg.lipm_substeps
        need=N+(steps-1)*r
        if steps<1 or len(zref)<need or len(vref)<need: raise ValueError('Preview too short')
        x=np.asarray(state,dtype=float).copy(); xs=[x.copy()]; us=[]
        for k in range(steps):
            i=k*r; x,u=self.control_step(x,zref[i:i+N],vref[i:i+N]); xs.append(x); us.append(u)
        return np.stack(xs),np.stack(us)

"""SRBD LTV, all states in W, x=[p,rpy,v,omega,1]. SI units.
Adapted from mpc_srbd/SRBD; force decisions are in local contact axes.
Locked inertia and Euler rate map frozen over horizon; no gyro term.
"""
import numpy as np


def skew(v):
    x,y,z=v
    return np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])


def euler_rate_map(rpy):
    _,p,y=np.asarray(rpy,dtype=float)
    c=np.cos(p); s=np.sin(p); cy=np.cos(y); sy=np.sin(y)
    if abs(c)<1e-6: raise ValueError('SRBD Euler singularity')
    return np.array([[cy/c,sy/c,0.],[-sy,cy,0.],[cy*s/c,sy*s/c,1.]])


def state_vector(state):
    x=np.r_[state.com_pos,state.base_rpy,state.com_vel,state.base_omega,1.]
    if x.shape!=(13,) or not np.isfinite(x).all(): raise ValueError('Invalid SRBD state')
    return x


def continuous_model(mass,I_W,rpy,com,points_W,rot_WF,gravity=9.81):
    """points_W (2,2,3); rot_WF (2,3,3). u=[Lheel,Ltoe,Rheel,Rtoe], each xyz in F."""
    I=np.asarray(I_W,dtype=float); com=np.asarray(com,dtype=float)
    p=np.asarray(points_W,dtype=float); R=np.asarray(rot_WF,dtype=float)
    if I.shape!=(3,3) or com.shape!=(3,) or p.shape!=(2,2,3) or R.shape!=(2,3,3): raise ValueError('Invalid SRBD geometry')
    if not np.isfinite(np.r_[I.ravel(),com,p.ravel(),R.ravel(),rpy,mass,gravity]).all() or mass<=0 or gravity<=0 or not np.allclose(I,I.T,atol=1e-10) or np.linalg.eigvalsh(I).min()<=0: raise ValueError('Invalid SRBD parameters')
    A=np.zeros((13,13)); B=np.zeros((13,12))
    A[:3,6:9]=np.eye(3); A[3:6,9:12]=euler_rate_map(rpy); A[6:9,12]=[0,0,-gravity]
    for i in range(2):
        for j in range(2):
            sl=slice(6*i+3*j,6*i+3*j+3)
            B[6:9,sl]=R[i]/mass
            B[9:12,sl]=np.linalg.solve(I,skew(p[i,j]-com)@R[i])
    return A,B


def discretize(A,B,dt,method='euler'):
    if not np.isfinite(dt) or dt<=0: raise ValueError('Invalid prediction dt')
    if method=='euler': return np.eye(13)+dt*A,dt*B
    if method=='zoh':
        # A^3=0 for this frozen linear SRBD model; exact ZOH.
        A2=A@A
        if not np.allclose(A2@A,0.,atol=1e-12): raise ValueError('Unexpected SRBD structure')
        return np.eye(13)+dt*A+.5*dt**2*A2,dt*B+.5*dt**2*(A@B)+dt**3/6*(A2@B)
    raise ValueError('method must be euler or zoh')


def condense(Ad,Bd):
    """X=[x1,...,xN]=Phi*x0+Gamma*U for variable-step LTV."""
    N=len(Ad); nu=Bd.shape[-1]; P=np.empty((N,13,13)); G=np.zeros((N,13,nu*N))
    F=np.eye(13); H=np.zeros((13,nu*N))
    for k in range(N):
        F=Ad[k]@F; H=Ad[k]@H; H[:,nu*k:nu*(k+1)]=Bd[k]
        P[k]=F; G[k]=H
    return P.reshape(N*13,13),G.reshape(N*13,nu*N)

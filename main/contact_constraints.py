"""Two-point contact patch from Stage 1; local F forces, L/R heel/toe.
Unilateral, normal cap, L1 friction pyramid. No independent free moment.
"""
import numpy as np
from scipy import sparse
from .robot_geometry import line_points_local


def contact_points_world(origins,rotations):
    return np.stack([line_points_local(i)@rotations[i].T+origins[i] for i in range(2)])


def point_forces_to_wrench(forces):
    """(2,2,3) -> (2,6), wrench at F in F axes, ground on robot."""
    f=np.asarray(forces,dtype=float)
    if f.shape!=(2,2,3): raise ValueError('Expected (2,2,3)')
    return np.stack([np.r_[f[i].sum(axis=0),np.cross(line_points_local(i),f[i]).sum(axis=0)] for i in range(2)])


def constraint_matrix(contact,mu=.6,point_cap=15.,foot_cap=30.):
    """Fixed 22 rows per node. Inactive forces exactly zero by fz=0 and friction."""
    contact=np.asarray(contact,dtype=bool)
    if contact.ndim!=2 or contact.shape[1]!=2 or not np.isfinite([mu,point_cap,foot_cap]).all() or min(mu,point_cap,foot_cap)<=0: raise ValueError('Invalid contact constraints')
    C=np.zeros((22,12)); lo=np.full(22,-np.inf); hi=np.zeros(22)
    r=0
    for j in range(4):
        col=3*j; C[r,col+2]=1.; lo[r]=0.; r+=1
        for sx,sy in ((1,1),(1,-1),(-1,1),(-1,-1)):
            C[r,col:col+3]=[sx,sy,-mu]; r+=1
    for i in range(2): C[r,6*i+2]=C[r,6*i+5]=1.; r+=1
    u=np.tile(hi,(len(contact),1)); l=np.tile(lo,len(contact))
    for j in range(4): u[:,5*j]=point_cap*contact[:,j//2]
    u[:,20:22]=foot_cap*contact
    return sparse.kron(sparse.eye(len(contact),format='csc'),sparse.csc_matrix(C),format='csc'),l,u.ravel()


def violation(C,l,u,x):
    v=C@x
    return float(max(0.,np.max(l-v),np.max(v-u)))


def force_reference(contact,mass,gravity):
    f=np.zeros((len(contact),2,2,3))
    for k,active in enumerate(contact):
        if np.any(active): f[k,active,:,2]=mass*gravity/(2*active.sum())
    return f


def clean_roundoff(forces,contact,mu,point_cap,foot_cap):
    """Remove only accepted solver roundoff; preserves physical constraints exactly."""
    f=np.array(forces,dtype=float,copy=True)
    for k in range(len(f)):
        for i in range(2):
            if not contact[k,i]: f[k,i]=0.; continue
            f[k,i,:,2]=np.clip(f[k,i,:,2],0,point_cap)
            z=f[k,i,:,2].sum()
            if z>foot_cap: f[k,i]*=foot_cap/z
            for j in range(2):
                t=np.abs(f[k,i,j,:2]).sum(); cap=mu*f[k,i,j,2]
                if t>cap: f[k,i,j,:2]*=cap/t
    return f

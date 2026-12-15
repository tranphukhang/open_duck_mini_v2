"""Exact projection of two heel/toe L1 friction pyramids onto five wrench coordinates.
F is the midpoint of the nominal line; u=[Fx,Fy,Fz,My/a,Mz/a] in N.
Physical wrench is [Fx,Fy,Fz,0,My,Mz]. The fifth and fourth coordinates
are scaled for numerical conditioning, not new physical variables.
"""
import numpy as np
from .robot_geometry import LINE_HALF_LENGTH as a


def local_wrench5(i, c):
    fx, fy, fz, my, mz = np.eye(5)
    T = np.zeros((6,5)); T[:3,:3] = np.eye(3)
    T[4,3] = a; T[5,4] = a
    rows, lo, hi = [], [], []
    def add(row, lower=-np.inf, upper=0.):
        rows.append(row); lo.append(lower); hi.append(upper)
    hz, tz = (fz+my)/2, (fz-my)/2
    hy, ty = (fy-mz)/2, (fy+mz)/2
    add(hz, 0., c.point_cap); add(tz, 0., c.point_cap)
    add(fz, 0., c.foot_cap)
    # Each endpoint has nonnegative remaining longitudinal friction capacity.
    for sign in (-1,1):
        add(sign*hy-c.mu*hz); add(sign*ty-c.mu*tz)
    # |Fx| + |hy| + |ty| <= mu*Fz, equivalently the eight inequalities below.
    for sx in (-1,1):
        for sh in (-1,1):
            for st in (-1,1):
                add(sx*fx+sh*hy+st*ty-c.mu*fz)
    # New wrench regularizer: 0.5*||u-u_ref||^2, not the old point-force cost.
    return T, .5*np.eye(5), np.array(rows), np.array(lo), np.array(hi)


def point_wrench(f):
    w = np.zeros(f.shape[:-2]+(6,))
    w[..., :3] = f.sum(axis=-2)
    w[..., 4] = a*(f[...,0,2]-f[...,1,2])
    w[..., 5] = a*(f[...,1,1]-f[...,0,1])
    return w


def encode_wrench5(f):
    w = point_wrench(f)
    return np.concatenate((w[..., :3],w[...,4:]/a),axis=-1)


def decompose_wrench5(u, mu):
    """Construct one feasible endpoint split; NOT an additional optimization input.
    Endpoint y,z are unique. Choose longitudinal split nearest equal splitting.
    Small solver residuals are handled by the existing clean_roundoff routine.
    """
    x,y,z,my,mz = np.moveaxis(u,-1,0)
    hy,ty = (y-mz)/2,(y+mz)/2
    hz,tz = (z+my)/2,(z-my)/2
    ch = np.maximum(0.,mu*hz-np.abs(hy))
    ct = np.maximum(0.,mu*tz-np.abs(ty))
    lower = np.maximum(-ch,x-ct); upper = np.minimum(ch,x+ct)
    hx = np.clip(x/2,lower,upper)
    return np.stack((np.stack((hx,hy,hz),axis=-1),
                     np.stack((x-hx,ty,tz),axis=-1)),axis=-2)

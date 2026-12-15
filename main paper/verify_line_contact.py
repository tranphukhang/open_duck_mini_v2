"""Check wrench feasibility, reconstruction, origin shift and 10-input condensing.
No MuJoCo or OSQP needed. Run python -m "main paper.verify_line_contact".
"""
from types import SimpleNamespace
import numpy as np
from .line_contact import local_wrench5, encode_wrench5, decompose_wrench5, point_wrench
from .robot_geometry import LINE_HALF_LENGTH, LINE_LATERAL_OFFSET, line_points_local
from .srbd_model import condense


def main():
    rng=np.random.default_rng(2026)
    c=SimpleNamespace(mu=.8,point_cap=15.,foot_cap=30.)
    T,_,C,l,h=local_wrench5(0,c)
    f=rng.normal(size=(10000,2,3)); f[...,2]=rng.uniform(0,c.point_cap,(len(f),2))
    f[...,:2]*=rng.uniform(0,1,(len(f),2,1))*c.mu*f[...,2,None]/np.maximum(np.abs(f[...,:2]).sum(-1,keepdims=True),1e-12)
    u=encode_wrench5(f); v=u@C.T
    assert np.all(v>=l-1e-10) and np.all(v<=h+1e-10)
    g=decompose_wrench5(u,c.mu)
    assert np.allclose(encode_wrench5(g),u,atol=1e-10)
    assert np.all(np.abs(g[...,:2]).sum(-1)<=c.mu*g[...,2]+1e-10)
    assert np.allclose(u@T.T,point_wrench(f),atol=1e-10)
    for i,b in enumerate(LINE_LATERAL_OFFSET):
        r=line_points_local(i); shift=np.array([0,b,0])
        old=np.cross(r+shift,f).sum(axis=1)
        new=point_wrench(f)[...,3:]
        assert np.allclose(old,new+np.cross(shift,f.sum(axis=1)),atol=1e-10)
        assert np.all(new[:,0]==0.)
    # Independent feasibility test: compare projected inequalities to endpoint LP.
    from scipy.optimize import linprog
    Aeq=np.zeros((5,6)); Aeq[:3,:3]=np.eye(3); Aeq[:3,3:]=np.eye(3)
    Aeq[3,2]=1; Aeq[3,5]=-1; Aeq[4,1]=-1; Aeq[4,4]=1
    rows=[]
    for j in (0,3):
        for sx in (-1,1):
            for sy in (-1,1):
                row=np.zeros(6); row[j:j+3]=[sx,sy,-c.mu]; rows.append(row)
    for u0 in np.vstack((u[:100],rng.uniform([-18,-18,0,-30,-18],[18,18,30,30,18],(300,5)))):
        ok=np.all(C@u0>=l-1e-9) and np.all(C@u0<=h+1e-9)
        lp=linprog(np.zeros(6),A_ub=rows,b_ub=np.zeros(8),A_eq=Aeq,b_eq=u0,bounds=[(None,None),(None,None),(0,15)]*2,method='highs')
        assert lp.success==ok,(u0,lp.message)
    Ad=rng.normal(size=(3,13,13)); Bd=rng.normal(size=(3,13,10)); x=rng.normal(size=13); U=rng.normal(size=(3,10))
    P,G=condense(Ad,Bd); states=[]; xx=x.copy()
    for A,B,ui in zip(Ad,Bd,U):
        xx=A@xx+B@ui; states.append(xx)
    assert np.allclose(P@x+G@U.ravel(),np.array(states).ravel())
    print('[PASS] 10000 feasible endpoint samples; 400 LP comparisons; wrench shift; 10-input condensing.')

if __name__=='__main__': main()

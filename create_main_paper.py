#!/usr/bin/env python3
"""Create 'main paper' from the V7 bal05 exact6_active 'main copy'.
Run from repository root. Never modify source or overwrite destination.
Requires only Python stdlib for generation; generated controller uses existing dependencies.
"""
from pathlib import Path
import argparse
import shutil
import tempfile

LINE_CONTACT = '''"""Exact projection of two heel/toe L1 friction pyramids onto five wrench coordinates.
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
'''

VERIFY = '''"""Check wrench feasibility, reconstruction, origin shift and 10-input condensing.
No MuJoCo or OSQP needed. Run python -m "main paper.verify_line_contact".
"""
from types import SimpleNamespace
import numpy as np
from .line_contact import local_wrench5, encode_wrench5, decompose_wrench5, point_wrench
from .robot_geometry import LINE_HALF_LENGTH, LINE_LATERAL_OFFSET, line_points_local
from .srbd_model import condense


def main():
    rng=np.random.default_rng(2026)
    c=SimpleNamespace(mu=.6,point_cap=15.,foot_cap=30.)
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
'''

README = '''# main paper — V7 / line-contact wrench MPC

Generated from local `main copy`; XML and shared actuator interface remain in the repository.
This is a candidate baseline, not a validated walking result.

- Motion planner, nominal ZMP, LIPM, body angular velocity, BAM, IK, gravity and velocity compensation retained.
- Contact F is now the midpoint of the same nominal line, shifted by signed b from the old projected E.
- Future contact positions are shifted in SRBD reference construction only, preserving the original LIPM planner.
- QP has five coordinates per active foot: Fx,Fy,Fz,My/a,Mz/a. Mx is zero at F.
- Exact projected L1 friction constraints retain 15 N per endpoint and 30 N per foot by default.
- Regularization is changed to a diagonal wrench cost with 0.5 factor and original r_force. No claim of identical closed-loop performance.
- Reconstructed endpoint forces are for validation/roundoff cleanup only; not extra QP variables.
- The six-slot wrench interface remains for existing virtual work/logging. Mx slot is identically zero for commanded wrench.
- Ground truth measured wrench remains full six-dimensional, not forced to zero.
- Added end-of-control-interval angular velocity and LIPM ZMP logging. Nominal ZMP planner is unchanged.

From repo root:

```powershell
python -m "main paper.verify_line_contact"
python -m "main paper.test_standing_controller" --case stand --duration 4 --gui
python -m "main paper.run" --vx 0.02 --duration 6 --gui --out "main paper/results/vx20"
python -m "main paper.run" --vx 0.06 --duration 6 --gui --out "main paper/results/vx60"
python -m "main paper.run" --variable --duration 18 --gui --out "main paper/results/variable"
```
Remove --gui for headless runs. Do not reuse previous baseline data as evidence for this formulation.
'''


def edit(path, transforms):
    s=path.read_text(encoding='utf-8')
    for old,new in transforms:
        count=s.count(old)
        if count!=1: raise RuntimeError(f'{path.name}: expected exactly one match, got {count}: {old[:100]!r}')
        s=s.replace(old,new,1)
    path.write_text(s,encoding='utf-8')


def generate(src, dst):
    if dst.exists(): raise FileExistsError(f'Refusing to overwrite {dst}')
    if not src.is_dir(): raise FileNotFoundError(src)
    with tempfile.TemporaryDirectory(prefix='paper_build_',dir=dst.parent) as tmp:
        p=Path(tmp)/'main paper'; p.mkdir()
        for f in src.glob('*.py'): shutil.copy2(f,p/f.name)
        edit(p/'robot_geometry.py',[
            ('E is rigidly attached to the ankle; F is its projection onto a horizontal\nsupport plane.', 'E is rigidly attached to the ankle; F is the nominal line midpoint on the floor.'),
            ('def contact_frame(p_E, R_WE, floor_z=0.0):','def contact_frame(p_E, R_WE, floor_z=0.0, *, foot):'),
            ('return p_F, np.column_stack((x, y, z))','p_F += LINE_LATERAL_OFFSET[foot] * y\n    return p_F, np.column_stack((x, y, z))'),
            ('a, b = LINE_HALF_LENGTH, LINE_LATERAL_OFFSET[foot]\n    return np.array([[-a, b, 0.], [a, b, 0.]])','a = LINE_HALF_LENGTH\n    return np.array([[-a, 0., 0.], [a, 0., 0.]])'),
        ])
        edit(p/'state_estimate.py',[('contact_frame(feet[i],foot_rot[i],z)','contact_frame(feet[i],foot_rot[i],z,foot=i)')])
        edit(p/'test_standing_controller.py',[('contact_frame(p[i],R[i],z0)','contact_frame(p[i],R[i],z0,foot=i)'),('stage7_bal05_exact6_results','results_standing')])
        edit(p/'srbd_model.py',[
            ('N=len(Ad); P=np.empty((N,13,13)); G=np.zeros((N,13,12*N))','N=len(Ad); nu=Bd.shape[-1]; P=np.empty((N,13,13)); G=np.zeros((N,13,nu*N))'),
            ('H=np.zeros((13,12*N))','H=np.zeros((13,nu*N))'),
            ('H[:,12*k:12*(k+1)]=Bd[k]','H[:,nu*k:nu*(k+1)]=Bd[k]'),
            ('G.reshape(N*13,12*N)','G.reshape(N*13,nu*N)'),
        ])
        f=p/'srbd_mpc.py'; s=f.read_text(encoding='utf-8')
        start=s.index('def _local_exact6('); end=s.index('class SRBDMPC:',start)
        s=s[:start]+s[end:]; f.write_text(s,encoding='utf-8')
        edit(f,[
            ('Condensed exact6_active line-contact SRBD QP','Condensed wrench5 line-contact SRBD QP'),
            ('from . import robot_geometry as geo','from . import robot_geometry as geo\nfrom .line_contact import local_wrench5, decompose_wrench5, point_wrench, encode_wrench5'),
            ('origin=np.asarray(preview.contact_pos).copy(); rot=np.tile(np.eye(3),(len(t),2,1,1))','origin=np.asarray(preview.contact_pos).copy(); rot=np.tile(np.eye(3),(len(t),2,1,1))\n    # Planner positions are projected E. Future nominal yaw is zero.\n    origin[:,:,1] += geo.LINE_LATERAL_OFFSET[None,:]'),
            ('V7 bal05 + exact6_active','V7 bal05 + wrench5_active'),
            ('formulation = "exact6_active"','formulation = "wrench5_active"'),
            ('self.n = 6','self.n = 5'),
            ('_local_exact6(i, cfg)','local_wrench5(i, cfg)'),
            ('ref = _encode_exact6(','ref = encode_wrench5('),
            ('f = _decompose_exact6(y)','f = decompose_wrench5(y, c.mu)'),
            ('w = _point_wrench(f)','w = point_wrench(f)'),
            ('uu = _encode_exact6(f)','uu = encode_wrench5(f)'),
        ])
        edit(p/'test_walking_controller.py',[
            ('    dt=float(m.opt.timestep); n=round(cfg.dt/dt); K=round(args.duration/cfg.dt)', '    if args.variable:\n        c.profile=VelocityPreview(initial=0.,ramps=((0.,.8,.02),(6.,.8,.06),(12.,.8,.04)))\n        c.planner.reset(c.com_home,c.feet_home,c.profile)\n    dt=float(m.opt.timestep); n=round(cfg.dt/dt); K=round(args.duration/cfg.dt)'),
            ("row.update(flatten('rpy_deg',np.rad2deg(end.base_rpy),['roll','pitch','yaw']));", "row.update(flatten('rpy_deg',np.rad2deg(end.base_rpy),['roll','pitch','yaw'])); row.update(flatten('omega',end.base_omega,['x','y','z'])); row.update(flatten('zmp_ref',(1-a)*p.zmp_ref[0]+a*p.zmp_ref[1],['x','y'])); row.update(flatten('zmp',(1-a)*p.zmp[0]+a*p.zmp[1],['x','y']));"),
            ("summary['srbd_formulation']=c.mpc.formulation", "summary['srbd_formulation']=c.mpc.formulation\n    summary['command_profile']='variable_20_60_40' if args.variable else 'constant_target'"),
            ("'stage8_bal05_exact6_results'", "'results_walking'"),
            ('args=p.parse_args()', "p.add_argument('--variable',action='store_true',help='0.02 -> 0.06 -> 0.04 m/s at 0,6,12 s'); args=p.parse_args()"),
        ])
        # Scan for callers missed by the new mandatory foot argument. No edits to source.
        import ast
        for f in p.glob('*.py'):
            tree=ast.parse(f.read_text(encoding='utf-8'),filename=str(f))
            for node in ast.walk(tree):
                if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=='contact_frame' and not any(k.arg=='foot' for k in node.keywords):
                    raise RuntimeError(f'Unhandled contact_frame call: {f.name}:{node.lineno}')
        (p/'line_contact.py').write_text(LINE_CONTACT,encoding='utf-8')
        (p/'verify_line_contact.py').write_text(VERIFY,encoding='utf-8')
        (p/'README.md').write_text(README,encoding='utf-8')
        for f in p.glob('*.py'): compile(f.read_text(encoding='utf-8'),str(f),'exec')
        p.rename(dst)
    print(f'Created {dst} ({len(list(dst.glob("*.py")))} Python files). Original source unchanged.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',type=Path,default=Path.cwd())
    a=parser.parse_args(); root=a.repo.resolve()
    generate(root/'main copy',root/'main paper')
    print('Next: python -m "main paper.verify_line_contact"')

if __name__=='__main__': main()

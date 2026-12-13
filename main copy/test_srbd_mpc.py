"""Stage 6: independent SRBD/QP tests. No mj_step, no BAM commands.
--synthetic uses Stage 2 home numbers; --reference-solver uses slow SciPy
SLSQP for offline verification only, NOT the deployed solver.
"""
import argparse
from dataclasses import replace
from types import SimpleNamespace
from time import perf_counter
import numpy as np
from scipy.linalg import expm
from .config import PlanningConfig
from .motion_planner import MotionPlanner
from .velocity_preview import VelocityPreview
from .robot_geometry import SCENE_PATH,LINE_LATERAL_OFFSET,LINE_HALF_LENGTH, line_points_local
from .srbd_model import continuous_model,discretize,state_vector
from .contact_constraints import contact_points_world,point_forces_to_wrench,violation
from .srbd_mpc import SRBDConfig,SRBDMPC,standing_reference,reference_from_preview


def require(ok,msg):
    if not ok: raise RuntimeError(msg)


def home(synthetic):
    if not synthetic:
        import mujoco as mj
        from .state_estimate import GroundTruthStateEstimator
        m=mj.MjModel.from_xml_path(str(SCENE_PATH)); d=mj.MjData(m)
        mj.mj_resetDataKeyframe(m,d,m.key('home').id); mj.mj_forward(m,d)
        return GroundTruthStateEstimator(m).update(d),float(m.body_mass.sum())
    p=np.array([-.0123688009,.0000197802616,.180345765]); feet=np.array([[-.003895,.0651887,.000023],[-.003895,-.0651887,.0000001]])
    F=feet.copy(); F[:,2]=0.
    I=np.array([[.0134722206,-6.47283554e-7,-.000171039716],[-6.47283554e-7,.0102341013,-3.56278271e-6],[-.000171039716,-3.56278271e-6,.00483255290]])
    return SimpleNamespace(time=0.,com_pos=p,com_vel=np.zeros(3),base_rpy=np.zeros(3),base_omega=np.zeros(3),feet_pos=feet,contact_pos=F,contact_rot=np.tile(np.eye(3),(2,1,1)),inertia_srbd_world=I),1.5


def clone(s,**kw):
    return SimpleNamespace(**(vars(s)|kw))


def reference_solve(mpc,s,r):
    # Independent slow solution of same convex QP. Remove inactive variables
    # to avoid redundant zero-force constraints in SLSQP.
    from scipy.optimize import minimize, LinearConstraint
    t=perf_counter(); q=mpc.build_qp(s,r); mask=np.repeat(r.contact,6,axis=1).ravel()
    x=np.zeros(len(q.q)); ids=np.flatnonzero(mask)
    if len(ids):
        C=q.C[:,ids].toarray(); keep=np.any(C!=0,axis=1); P=q.P[np.ix_(ids,ids)]; g=q.q[ids]
        sol=minimize(lambda y:.5*y@P@y+g@y,q.fref.ravel()[ids],jac=lambda y:P@y+g,
                     constraints=[LinearConstraint(C[keep],q.l[keep],q.u[keep])],method='SLSQP',options={'ftol':1e-10,'maxiter':1000})
        require(sol.success,f'SciPy reference solver failed: {sol.message}'); x[ids]=sol.x; iterations=sol.nit
    else: iterations=0
    return mpc.result_from_solution(s,r,q,x,status='SciPy reference',iterations=iterations,elapsed_ms=(perf_counter()-t)*1000)


def verify(mpc,s,r,result):
    c=mpc.cfg; f=result.point_forces; w=result.wrenches_F; qp=mpc.build_qp(s,r)
    require(violation(qp.C,qp.l,qp.u,f.ravel())<1e-10,'Cleaned force violates constraints')
    require(np.all(f[~r.contact]==0),'Inactive foot force nonzero')
    require(np.all(w[~r.contact]==0),'Inactive foot wrench nonzero')
    require(np.max(np.abs(w[:,:,3]-w[:,:,2]*LINE_LATERAL_OFFSET))<1e-10,'Roll moment not linked to normal force')
    require(np.all(np.abs(w[:,:,4])<=LINE_HALF_LENGTH*w[:,:,2]+1e-10),'Longitudinal CoP outside line')
    require(np.max(np.abs(w[:,:,5]-(LINE_HALF_LENGTH*(f[:,:,1,1]-f[:,:,0,1])-LINE_LATERAL_OFFSET*w[:,:,0])))<1e-10,'Yaw moment identity')
    x=state_vector(s); err=0.
    for k,dt in enumerate(np.diff(r.time)):
        R=r.rotations[k]; F=np.einsum('fij,fj->fi',R,w[k,:,:3]); M=np.einsum('fij,fj->fi',R,w[k,:,3:]);
        moment=(np.cross(r.origins[k]-r.com_linearization[k],F)+M).sum(axis=0)
        accel=F.sum(axis=0)/mpc.mass+[0.,0.,-c.gravity]; alpha=np.linalg.solve(s.inertia_srbd_world,moment)
        # Compare independently summed wrench to point-force dynamics.
        xn=qp.Ad[k]@x+qp.Bd[k]@f[k].ravel()
        err=max(err,np.max(np.abs(xn[6:9]-x[6:9]-dt*accel)),np.max(np.abs(xn[9:12]-x[9:12]-dt*alpha)),np.max(np.abs(xn-result.states[k+1])))
        x=xn
    require(err<1e-9,'Condensed prediction / wrench dynamics mismatch')
    require(np.linalg.eigvalsh(qp.P).min()>0,'QP Hessian not positive definite')
    return err


def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--synthetic',action='store_true'); ap.add_argument('--reference-solver',action='store_true'); ap.add_argument('--split',action='store_true'); ap.add_argument('--zoh',action='store_true'); ap.add_argument('--samples',type=int,default=20); args=ap.parse_args(); require(args.samples>0,'samples must be positive')
    s,mass=home(args.synthetic); cfg=SRBDConfig(split_transitions=args.split,discretization='zoh' if args.zoh else 'euler'); mpc=SRBDMPC(mass,cfg)
    solve=(lambda s,r:reference_solve(mpc,s,r)) if args.reference_solver else mpc.solve
    print(f'Stage 6 | SRBD/QP | {"synthetic" if args.synthetic else "V7 MuJoCo"} | {cfg.discretization} | split={args.split} | {"SciPy reference" if args.reference_solver else "OSQP"}')
    pts=contact_points_world(s.contact_pos,s.contact_rot); A,B=continuous_model(mass,s.inertia_srbd_world,s.base_rpy,s.com_pos,pts,s.contact_rot)
    Ad,Bd=discretize(A,B,.04,'zoh'); M=np.zeros((25,25)); M[:13,:13]=A; M[:13,13:]=B; D=expm(.04*M)
    e=max(np.max(np.abs(Ad-D[:13,:13])),np.max(np.abs(Bd-D[:13,13:]))); require(e<1e-12,'ZOH mismatch'); print(f'  exact ZOH vs expm: {e:.3e}')
    err=0.
    for name,mask in [('DSP',(True,True)),('left SSP',(True,False)),('right SSP',(False,True)),('flight',(False,False))]:
        r=standing_reference(s,s.com_pos,dt=PlanningConfig().srbd_dt,N=PlanningConfig().srbd_steps,contact=mask); o=solve(s,r); err=max(err,verify(mpc,s,r,o));
        print(f'  {name:9s} Fz L/R {o.wrench_F[:,2].round(5)} N | violation {o.constraint_violation:.3e} | status {o.status}')
        if hasattr(s,'J_foot'):
            from .virtual_work import map_contact_wrenches
            mapped=map_contact_wrenches(s,o.wrench_F,o.active)
            direct=np.zeros(16)
            for i in range(2):
                for j in range(2):
                    fW=s.contact_rot[i]@o.point_forces[0,i,j]
                    arm=pts[i,j]-s.feet_pos[i]
                    direct+=s.J_foot[i,:3].T@fW+s.J_foot[i,3:].T@np.cross(arm,fW)
            require(np.max(np.abs(mapped.generalized_contact-direct))<1e-9,'Stage 5 first-wrench interface mismatch')
        if name=='DSP': require(abs(o.wrench_F[:,2].sum()-mass*cfg.gravity)<.25,'Standing total normal force error')
    # Closed-loop feedback sign in a feasible DSP equilibrium, not a standing simulation.
    target=s.com_pos.copy(); r=standing_reference(s,target,dt=PlanningConfig().srbd_dt); low=clone(s,com_pos=target-[0,0,.01]); high=clone(s,com_pos=target+[0,0,.01]);
    wl=solve(low,standing_reference(low,target,dt=PlanningConfig().srbd_dt)).wrench_F[:,2].sum(); wh=solve(high,standing_reference(high,target,dt=PlanningConfig().srbd_dt)).wrench_F[:,2].sum()
    require(wl>wh,'Vertical feedback sign incorrect'); print(f'  vertical feedback: low/high CoM -> {wl:.4f}/{wh:.4f} N')
    for hz in (50,):
        for ssp in (.16,.24):
            pc=PlanningConfig(dt=1/hz,ssp=ssp); profile=VelocityPreview.from_target(.02,pc.ramp_duration); planner=MotionPlanner(pc); planner.reset(s.com_pos,s.feet_pos,profile)
            times=[]; violations=[]; mix=0; nodes=[]
            for k in range(args.samples):
                p=planner.advance(profile)
                # Synthetic measured snapshot distinct from plan, with consistent time/frames.
                pos=p.com_pos[0]+[.002,-.003,.001]; feet=p.contact_pos[0].copy(); feet[:,0]+=.001
                measured=clone(s,time=float(p.time[0]),com_pos=pos,com_vel=p.com_vel[0]+[.002,0,0],contact_pos=feet)
                r=reference_from_preview(measured,p,split=args.split); require(np.allclose(r.origins[0],feet),'First measured F anchor mismatch')
                require(np.array_equal(r.contact[0],p.contact[0]),'First contact mask mismatch')
                if args.split: require(not r.mixed_contact.any(),'Split failed')
                o=solve(measured,r); err=max(err,verify(mpc,measured,r,o)); times.append(o.elapsed_ms); violations.append(o.constraint_violation); mix+=r.mixed_contact.sum(); nodes.append(len(r.contact))
            print(f'  {hz} Hz | SSP {ssp*1000:.0f} ms | {args.samples} QPs | nodes {min(nodes)}-{max(nodes)} | mixed {mix} | max violation {max(violations):.3e} | build+solve median/P95 {np.median(times):.3f}/{np.percentile(times,95):.3f} ms')
    print(f'  independent wrench/dynamics/condensed prediction max error: {err:.3e}')
    print('[PASS] Stage 6 SRBD model/QP checks. No actual standing, contact tracking or walking validated.')

if __name__=='__main__': main()

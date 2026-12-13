"""Stage 5 checks: algebra, V7 wrench/dynamics, optional actual BAM diagnostics.
python -m main.test_stance_actuation [--bam] [--hz 50|100]
--synthetic tests only NumPy inverse and wrench algebra; not a V7 validation.
"""
import argparse
from types import SimpleNamespace
import numpy as np
from .inverse_bam import InverseBAM
from .virtual_work import map_contact_wrenches, world_wrench_at_F_to_local


def require(ok,msg):
    if not ok: raise RuntimeError(msg)


def err(name,a,b,tol):
    e=float(np.max(np.abs(np.asarray(a)-np.asarray(b))))
    require(np.isfinite(e) and e<=tol,f'{name}: {e:.3e} > {tol:.3e}')
    print(f'  {name}: {e:.3e}')


def inverse_tests(inv):
    rng=np.random.default_rng(51); q=(inv.qmin+inv.qmax)/2; zero=np.zeros(10)
    tau=rng.uniform(-.5,.5,10); dq=rng.uniform(-1,1,10)
    s=inv.solve(tau,q,zero); err('zero-speed inverse',s.tau_local_pred,tau,1e-12)
    s=inv.solve(tau,q,dq,back_emf_ratio=1.); err('full back-EMF unsaturated',s.tau_local_pred,tau,1e-12)
    s=inv.solve(tau,q,dq,back_emf_ratio=.8); err('80% back-EMF residual',s.tau_local_pred,tau-.2*inv.b_e*dq,1e-12)
    s=inv.solve(np.full(10,10.),q,zero); require(s.pwm_saturated.all() and not s.feasible.any(),'PWM saturation failed')
    require(np.max(np.abs(s.tau_local_pred))<=inv.torque_limit+1e-10,'XML torque bound failed')
    s=inv.solve(np.ones(10),inv.qmax,zero); require(s.angle_saturated.all(),'Joint clip failed'); err('joint-limit command',s.q_cmd,inv.qmax,1e-12)
    lo,hi=inv.torque_bounds(np.full(10,4.)); print(f'  b_e={inv.b_e:.6f} Nm/(rad/s); Kp main/ankle={inv.kp[0]:.6f}/{inv.kp[4]:.6f} Nm/rad')
    print(f'  torque bounds at +4 rad/s [{lo[0]:.6f}, {hi[0]:.6f}] Nm')
    require(0.9<hi[0]<1.05,'Unexpected motor-speed limit')


def synthetic():
    # Numeric parameters for offline tests ONLY. Actual tests read BAM model.
    inv=InverseBAM(np.tile([21.044]*4+[10.522],2),1.2717402321162192,2.74580169718352,7.4,.97,3.324549,np.full(10,-1.),np.full(10,1.))
    inverse_tests(inv)
    rng=np.random.default_rng(3); theta=.38; R=np.array([[np.cos(theta),-np.sin(theta),0],[np.sin(theta),np.cos(theta),0],[0,0,1.]])
    F=rng.normal(size=(2,3)); E=F+rng.normal(size=(2,3))*.03; J=rng.normal(size=(2,6,16)); w=rng.normal(size=(2,6)); nu=rng.normal(size=16)
    state=SimpleNamespace(contact_pos=F,contact_rot=np.stack([R,R.T]),feet_pos=E,J_foot=J)
    x=map_contact_wrenches(state,w); twists=J@nu
    err('virtual-work power',x.generalized_contact@nu,np.sum(x.wrench_E_world*twists),1e-12)
    err('compensation sign',x.joint_compensation,-x.generalized_contact[6:],1e-12)
    ww=np.concatenate((np.einsum('fij,fj->fi',state.contact_rot,w[:,:3]),np.einsum('fij,fj->fi',state.contact_rot,w[:,3:])),axis=1)
    err('world-to-F roundtrip',world_wrench_at_F_to_local(state,ww),w,1e-12)
    try: map_contact_wrenches(state,w,[True,False])
    except ValueError: pass
    else: raise RuntimeError('Inactive wrench accepted')
    print('[PASS] NumPy algebra only (not MuJoCo/BAM).')


def v7_tests():
    import mujoco as mj
    from .robot_geometry import SCENE_PATH, line_points_local
    from .robot_kinematics import RobotKinematics
    from .state_estimate import GroundTruthStateEstimator
    from .dynamics_feedforward import StanceTorqueController, velocity_compensation
    m=mj.MjModel.from_xml_path(str(SCENE_PATH)); d=mj.MjData(m); k=RobotKinematics(m); est=GroundTruthStateEstimator(m,kin=k)
    mj.mj_resetDataKeyframe(m,d,m.key('home').id); mj.mj_forward(m,d); s=est.update(d)
    mass=k.total_mass; g=-m.opt.gravity[2]; b_e=1.2717402321162192**2/2.74580169718352
    # Prescribed symmetric point loads; no assumption of actual equilibrium.
    w=np.zeros((2,6)); direct=np.zeros(m.nv)
    for i in range(2):
        for r in line_points_local(i):
            f=np.array([0.,0.,mass*g/4]); w[i,:3]+=f; w[i,3:]+=np.cross(r,f)
            p=s.contact_pos[i]+s.contact_rot[i]@r
            jp=np.zeros((3,m.nv)); jr=np.zeros_like(jp)
            mj.mj_jac(m,d,jp,jr,p,int(m.site_bodyid[k.site_ids[i]]))
            direct+=jp.T@(s.contact_rot[i]@f)
    x=map_contact_wrenches(s,w,[True,True]); T=k.velocity_map(s.base_rot)
    err('point forces vs wrench mapping (all rows)',x.generalized_contact,T.T@direct,1e-10)
    c=StanceTorqueController(m,k,b_e=b_e); out=c.compute(d,s,w,[True,True],vx_ref=.02)
    # TH3 gravity-only baseline. Independent gravity via CoM Jacobians.
    def gravity_from_com_jacobians():
        gravity=np.zeros(m.nv)
        for body in range(1,m.nbody):
            jac=np.zeros((3,m.nv))
            mj.mj_jacBodyCom(m,d,jac,None,body)
            gravity-=m.body_mass[body]*(jac.T@m.opt.gravity)
        return gravity
    G=gravity_from_com_jacobians()
    err('home gravity',out.bias,G[k.dof_ids],1e-10)
    err('TH3 G-J^Tw+tau_v',out.tau_des,G[k.dof_ids]-direct[k.dof_ids]+velocity_compensation(.02,b_e),1e-10)
    print('  home prescribed Fz L/R [N]:',w[:,2]); print('  home stance torque [Nm]:',np.round(out.tau_des,6)); print('  base residual native [N,Nm]:',np.round(out.base_residual_mj,6))
    w1=w.copy(); w1[1]=0; out1=c.compute(d,s,w1,[True,False]); err('inactive joint torque',out1.tau_des[5:],np.zeros(5),1e-12)
    # Inverse dynamics at a raised configuration with no contacts or joint limits.
    rng=np.random.default_rng(52); qhome=d.qpos.copy(); d.qpos[:]=qhome; d.qpos[2]+=.3
    qrot=np.zeros(4); mj.mju_axisAngle2Quat(qrot,np.array([.6,0.,.8]),.21); d.qpos[3:7]=qrot
    d.qvel[:]=rng.uniform(-.25,.25,m.nv); mj.mj_forward(m,d); require(d.ncon==0,'Expected airborne inverse dynamics test')
    s=est.update(d); acc=rng.uniform(-2,2,m.nv); T=k.velocity_map(s.base_rot)
    out=c.compute(d,s,np.zeros((2,6)),[True,True],acc_ref_world=acc,compensate_passive=True)
    scratch=mj.MjData(m); scratch.qpos[:]=d.qpos; scratch.qvel[:]=d.qvel; scratch.qacc[:]=T@acc; mj.mj_inverse(m,scratch)
    G=gravity_from_com_jacobians()
    C=d.qfrc_bias-G
    err('moving gravity only',out.bias,G[k.dof_ids],1e-10)
    require(np.max(np.abs(C[k.dof_ids]))>1e-8,'Expected nonzero Coriolis in moving test')
    # Full physical residual on the base; only joint C is omitted by TH3.
    expected=scratch.qfrc_inverse.copy()
    expected[k.dof_ids]-=C[k.dof_ids]
    err('TH3 inverse dynamics without joint Coriolis',np.r_[out.base_residual_mj,out.tau_des],expected,1e-8)
    # Default walking/standing path has no inertia or passive compensation.
    plain=c.compute(d,s,np.zeros((2,6)),[True,True],vx_ref=.02)
    err('moving TH3 baseline',plain.tau_des,G[k.dof_ids]+velocity_compensation(.02,b_e),1e-10)
    err('baseline inertia disabled',plain.inertia,np.zeros(10),1e-12)
    err('baseline passive disabled',plain.passive_comp,np.zeros(10),1e-12)
    # Vary velocity at fixed q: G must not change; live q and dq must survive.
    d.qvel[:]=rng.uniform(-.5,.5,m.nv); mj.mj_forward(m,d); s=est.update(d)
    q_before=d.qpos.copy(); dq_before=d.qvel.copy(); h_before=d.qfrc_bias.copy()
    w0=np.zeros((2,6)); masked=c.compute(d,s,w0,[False,True],vx_ref=.02)
    err('gravity independent of velocity',masked.bias[5:],G[k.dof_ids][5:],1e-10)
    err('swing gravity masked',masked.bias[:5],np.zeros(5),1e-12)
    err('swing torque masked',masked.tau_des[:5],np.zeros(5),1e-12)
    err('live qpos unchanged',d.qpos,q_before,0.)
    err('live qvel unchanged',d.qvel,dq_before,0.)
    err('live qfrc_bias unchanged',d.qfrc_bias,h_before,0.)
    print('[PASS] V7 virtual work/feedforward checks (no mj_step).')


def bam_tests(hz):
    import mujoco as mj
    from .test_swing_controller import fixed_base_model
    from .robot_kinematics import JOINT_NAMES
    from capture_point.model_based.actuator_interface import ActuatorInterface
    m=fixed_base_model(); d=mj.MjData(m); a=ActuatorInterface(m,d,JOINT_NAMES); inv=InverseBAM.from_actuator(a)
    inverse_tests(inv)
    dt=float(m.opt.timestep); ticks=round(1/(hz*dt)); require(abs(ticks*dt-1/hz)<1e-10,'Invalid control rate')
    def reset():
        mj.mj_resetDataKeyframe(m,d,m.key('home').id); a.reset(); mj.mj_forward(m,d)
    reset(); q=d.qpos[a.qpos_ids].copy(); zero=np.zeros(10)
    # Prescribed frozen state: let FIFO and firmware target settle, no motion.
    errors=[]
    for level in (-.8,-.4,.4,.8):
        reset(); q=d.qpos[a.qpos_ids].copy(); tau=np.full(10,level); result=inv.solve(tau,q,zero)
        require(result.feasible.all() and not result.angle_saturated.any(),'Frozen test requested infeasible torque')
        a.set_position_target(result.q_cmd)
        # Freeze mechanical state, NOT the clock: BAM computes its internal
        # target slew rate from data.time - last_ts. mj_forward alone does not
        # advance time. Advance once per firmware update without integrating q.
        start_time=float(d.time)
        frozen_qpos=d.qpos.copy(); frozen_qvel=d.qvel.copy()
        n_steps=round(.3/dt)
        for j in range(n_steps):
            d.time=start_time+(j+1)*dt
            mj.mj_forward(m,d); a.update()
        # Evaluate the final applied motor command without advancing BAM again.
        mj.mj_forward(m,d)
        actual=d.qfrc_actuator[a.dof_ids].copy(); errors.extend(actual-tau)
        ctrl=d.ctrl[a.act_ids].copy()
        require(np.array_equal(d.qpos,frozen_qpos) and np.array_equal(d.qvel,frozen_qvel),
                'Frozen mechanical state changed')
        require(abs(float(d.time)-start_time-n_steps*dt)<1e-10,'BAM clock did not advance')
        delayed_error=float(np.max(np.abs(a.q_target_delayed-result.q_cmd)))
        require(delayed_error<1e-10,'FIFO did not settle to requested target')
        print(f'  frozen tau {level:+.2f} Nm: actual range [{actual.min():+.6f}, {actual.max():+.6f}] Nm | max error {np.max(np.abs(actual-tau)):.6f} Nm')
        print(f'    elapsed {float(d.time)-start_time:.3f} s | FIFO error {delayed_error:.3e} rad | ctrl/actual error {np.max(np.abs(ctrl-actual)):.3e} Nm')
    rmse=float(np.sqrt(np.mean(np.square(errors)))); print(f'  frozen-state torque RMSE {rmse:.6f} Nm')
    # Do not silently pass a wrong sign or scale. Allow minor firmware quantization.
    require(rmse<.06,'Frozen-state torque RMSE above 0.06 Nm; inspect BAM before proceeding')
    print('[PASS] Actual BAM frozen-state torque checks.')
    # Dynamic torque tracking: fixed elevated base, all position targets via BAM.
    # Small sinusoidal torque excitation + stabilizing feedback; not walking.
    for ratio in (0.,.8,1.):
        reset(); q0=d.qpos[a.qpos_ids].copy(); trace=[]; effort=[]; flags=[]; pos=[]
        for j in range(round(1.5/dt)):
            mj.mj_forward(m,d); q=d.qpos[a.qpos_ids].copy(); dq=d.qvel[a.dof_ids].copy()
            if j%ticks==0:
                tau=d.qfrc_bias[a.dof_ids]+5.*(q0-q)-.25*dq
                tau[[2,7]]+=.20*np.sin(2*np.pi*1.5*j*dt)*np.array([1.,-1.])
                result=inv.solve(tau,q,dq,back_emf_ratio=ratio); a.set_position_target(result.q_cmd)
            a.update(); mj.mj_step(m,d)
            actual=d.qfrc_actuator[a.dof_ids].copy()
            require(np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all(),'Nonfinite BAM dynamics')
            trace.append(actual); effort.append(tau.copy()); flags.append(np.r_[result.pwm_saturated,result.angle_saturated,~result.feasible]); pos.append(np.max(np.abs(d.qpos[a.qpos_ids]-q0)))
        tr=np.asarray(trace); ref=np.asarray(effort); fl=np.asarray(flags); skip=round(.3/dt); delay=a.delay_steps
        raw=np.sqrt(np.mean((tr[skip:]-ref[skip:])**2)); aligned=np.sqrt(np.mean((tr[skip+delay:]-ref[skip:-delay])**2)) if delay else raw
        print(f'  {hz} Hz | EMF {ratio:.1f} | torque RMSE {raw:.4f} Nm | delay-aligned {aligned:.4f} Nm | PWM cmd saturation {100*fl[skip:,:10].mean():.2f}% | angle clip {100*fl[skip:,10:20].mean():.2f}% | infeasible {100*fl[skip:,20:].mean():.2f}% | joint excursion {np.rad2deg(max(pos)):.2f} deg')
    print('[DONE] BAM dynamics diagnostics; no standing, force tracking or walking validated.')


def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--synthetic',action='store_true'); ap.add_argument('--bam',action='store_true'); ap.add_argument('--hz',type=int,choices=[50,100],default=50); args=ap.parse_args()
    print('Stage 5 | Virtual Work, Feedforward, Inverse BAM'); synthetic()
    if args.synthetic:
        if args.bam: ap.error('--synthetic and --bam cannot be combined')
        return
    v7_tests()
    if args.bam: bam_tests(args.hz)
    else: print('BAM not tested; run again with --bam.')

if __name__=='__main__': main()

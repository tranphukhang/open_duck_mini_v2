"""Stage 2 regression: python -m main.test_robot_kinematics [--samples 100].
No mj_step, no controller. Random poses/velocities are numerical tests only.
"""
import argparse
import numpy as np
import mujoco as mj
from .robot_geometry import SCENE_PATH, wrench_F_to_E_world
from .robot_kinematics import RobotKinematics
from .state_estimate import GroundTruthStateEstimator


def require(ok,msg):
    if not ok:
        raise RuntimeError(msg)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--samples',type=int,default=100)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error('--samples must be positive')
    model = mj.MjModel.from_xml_path(str(SCENE_PATH))
    data = mj.MjData(model)
    mj.mj_resetDataKeyframe(model,data,model.key('home').id)
    mj.mj_forward(model,data)
    home = data.qpos.copy()
    kin = RobotKinematics(model)
    est = GroundTruthStateEstimator(model,kin=kin)
    sh = est.update(data)
    print('\nStage 2 | V7 kinematics and ground truth (no mj_step)')
    print(f'Mass: {kin.total_mass:.6f} kg; CoM home [mm]: {sh.com_pos*1000}')
    print('Home SRBD inertia in B [kg m^2]:\n',est.inertia_home_body)
    print('Home leg Jacobian ranks:',*[np.linalg.matrix_rank(j,tol=1e-8) for j in sh.J_leg])
    require(all(np.linalg.matrix_rank(j,tol=1e-8)==5 for j in sh.J_leg),'Home leg Jacobian rank')
    require(np.linalg.eigvalsh(est.inertia_home_body).min()>0,'Inertia not positive definite')
    rng = np.random.default_rng(42)
    metrics = {}
    def check(name,actual,expected,tol):
        err = float(np.max(np.abs(np.asarray(actual)-np.asarray(expected))))
        metrics[name] = max(metrics.get(name,0.),err)
        require(np.isfinite(err) and err <= tol,f'{name}: error {err:.3e} > {tol:.3e}')
    for sample in range(args.samples+1):
        data.qpos[:] = home
        data.qvel[:] = 0.
        if sample:
            data.qpos[:3] += rng.uniform(-.05,.05,3)
            data.qpos[2] += .4 # keep numerical configurations out of contact
            rv = rng.uniform(-.35,.35,3)
            quat = np.empty(4)
            mj.mju_axisAngle2Quat(quat,rv/np.linalg.norm(rv),np.linalg.norm(rv))
            data.qpos[3:7] = quat
            data.qpos[kin.qpos_ids] = rng.uniform(kin.qmin+.01,kin.qmax-.01)
            data.qvel[:] = rng.uniform(-1.,1.,model.nv)
        mj.mj_forward(model,data)
        s = est.update(data)
        ks = kin.forward_kinematics(s.base_pos,s.base_rot,s.joint_pos)
        check('body position [m]',ks.body_pos,data.xpos[kin.bodies],1e-9)
        check('body rotation',ks.body_rot,data.xmat[kin.bodies].reshape(11,3,3),1e-9)
        check('foot FK position [m]',ks.site_pos,s.feet_pos,1e-9)
        check('foot FK rotation',ks.site_rot,s.feet_rot,1e-9)
        check('CoM position [m]',ks.com,s.com_pos,1e-9)
        T = kin.velocity_map(s.base_rot)
        nu = np.r_[s.base_vel,s.base_omega,s.joint_vel]
        check('freejoint velocity transform',T@nu,data.qvel,1e-10)
        Jp,Jr = np.zeros((3,model.nv)),np.zeros((3,model.nv))
        mj.mj_jacBody(model,data,Jp,Jr,kin.base_id)
        check('base linear velocity [m/s]',s.base_vel,Jp@data.qvel,1e-9)
        check('base angular velocity [rad/s]',s.base_omega,Jr@data.qvel,1e-9)
        for i,sid in enumerate(kin.site_ids):
            mj.mj_jacSite(model,data,Jp,Jr,int(sid))
            ref = np.vstack((Jp,Jr))
            check('foot Jacobian',s.J_foot[i],ref@T,1e-9)
            check('foot linear velocity [m/s]',s.feet_vel[i],Jp@data.qvel,1e-9)
            check('foot angular velocity [rad/s]',s.feet_omega[i],Jr@data.qvel,1e-9)
            check('other leg Jacobian',s.J_foot[i,:,6+5*(1-i):11+5*(1-i)],0.,1e-12)
            check('leg Jacobian',s.J_leg[i],s.J_foot[i,:,6+5*i:11+5*i],1e-12)
            w = rng.normal(size=6)
            check('virtual work identity',w@(s.J_foot[i]@nu),(s.J_foot[i].T@w)@nu,1e-10)
        mj.mj_jacSubtreeCom(model,data,Jp,kin.base_id)
        check('CoM Jacobian',s.J_com,Jp@T,1e-9)
        check('CoM velocity [m/s]',s.com_vel,s.J_com@nu,1e-9)
        crb = data.crb[kin.base_id]
        I = np.array([[crb[0],crb[3],crb[4]],[crb[3],crb[1],crb[5]],[crb[4],crb[5],crb[2]]])
        check('composite inertia [kg m^2]',s.inertia_world,I,1e-9)
        check('constant SRBD inertia in B',s.base_rot.T@s.inertia_srbd_world@s.base_rot,est.inertia_home_body,1e-10)
        require(np.linalg.eigvalsh(s.inertia_world).min()>0,'Current inertia not positive definite')
        # Independent central finite difference using MuJoCo quaternion integration.
        if sample <= min(args.samples,10):
            eps=1e-6
            ds=[]
            for sign in (-1,1):
                d=mj.MjData(model)
                d.qpos[:]=data.qpos
                mj.mj_integratePos(model,d.qpos,data.qvel,sign*eps)
                mj.mj_forward(model,d)
                ds.append(d)
            check('foot finite difference [m/s]',s.feet_vel,
                  (ds[1].site_xpos[kin.site_ids]-ds[0].site_xpos[kin.site_ids])/(2*eps),1e-7)
            check('CoM finite difference [m/s]',s.com_vel,
                  (ds[1].subtree_com[kin.base_id]-ds[0].subtree_com[kin.base_id])/(2*eps),1e-7)
        if sample:
            require(not s.contact.any() and not s.contact_count.any(),'Elevated random pose unexpectedly in contact')
            check('unloaded wrench',s.wrench_F,0.,1e-12)
            require(np.isnan(s.cop_F).all(),'Unloaded CoP must be NaN')
    # Controlled static contact snapshot: lower a copy of home by 1 mm.
    # This is a solver sign/reference test, NOT a standing balance test.
    data.qpos[:]=home
    data.qpos[2]-=.001
    data.qvel[:]=0.
    mj.mj_forward(model,data)
    s=est.update(data)
    print('\nContact snapshot (home lowered 1 mm; no time integration)')
    print('Active solver contacts L/R:',s.contact_count)
    print('Normal force L/R [N]:',s.wrench_F[:,2])
    print('CoP in F [mm]:\n',1000*s.cop_F)
    require(s.contact_count.sum()>0,'Expected floor contacts')
    require(s.wrench_F[:,2].sum()>0 and np.all(s.wrench_F[:,2]>=-1e-8),'Ground reaction sign incorrect')
    # Compare generalized contact force with MuJoCo constraint force. In this
    # snapshot no joint limit or friction-loss constraint is expected in V7.
    Q=np.zeros(model.nv)
    for i in range(2):
        w=wrench_F_to_E_world(s.wrench_F[i],s.contact_pos[i],s.contact_rot[i],s.feet_pos[i])
        check('wrench origin/axes transform',w,s.wrench_E_world[i],1e-12)
        Q += s.J_foot[i].T @ w
        if s.wrench_F[i,2]>est.cop_threshold:
            check('CoP identity',s.cop_F[i]*s.wrench_F[i,2],[-s.wrench_F[i,4],s.wrench_F[i,3]],1e-10)
    # Only compare base rows; joint friction/limit contributions cannot act there.
    Qmj=np.linalg.solve(kin.velocity_map(s.base_rot).T,Q)
    check('contact generalized force, base rows',Qmj[:6],data.qfrc_constraint[:6],1e-6)
    print(f'\nHome + {args.samples} random configurations: maximum absolute errors')
    for name,err in metrics.items():
        print(f'  {name:39s} {err:.3e}')
    print('\n[PASS] Stage 2 kinematics/state checks. No BAM or walking tested.')


if __name__=='__main__':
    main()

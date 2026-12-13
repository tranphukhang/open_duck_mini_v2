"""Stage 3 tests. Run python -m main.test_swing_controller [--bam].
BAM is optional; fixed-base model exists only in a temporary directory.
No balance or walking validation here.
"""
import argparse
import tempfile
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import mujoco as mj
from .robot_geometry import SCENE_PATH, FOOT_SITE_NAMES
from .robot_kinematics import RobotKinematics, JOINT_NAMES
from .analytical_ik import AnalyticalSwingIK
from .swing_trajectory import SwingTrajectory


def require(ok,msg):
    if not ok: raise RuntimeError(msg)


def home(model):
    d=mj.MjData(model); mj.mj_resetDataKeyframe(model,d,model.key('home').id); mj.mj_forward(model,d); return d


def test_ik(model,k,ik,d,samples):
    rng=np.random.default_rng(20261213); maxima=np.zeros(2); accepted=np.zeros(2,dtype=int)
    for i,s in enumerate((1.,-1.)):
        sl=slice(5*i,5*i+5)
        for it in range(samples):
            q=d.qpos[k.qpos_ids].copy()
            q[sl]=[0.,-s*np.deg2rad(10.),rng.uniform(k.qmin[5*i+2],k.qmax[5*i+2]),-s*rng.uniform(.01,np.pi/2-.01),rng.uniform(k.qmin[5*i+4],k.qmax[5*i+4])]
            p=d.qpos[:3].copy(); R=np.eye(3)
            ks=k.forward_kinematics(p,R,q)
            psi=s*q[5*i+2:5*i+5].sum()
            sol=ik.solve_world(i,ks.site_pos[i],p,R,psi,project_y=False)
            q[sl]=sol.q; d.qpos[k.qpos_ids]=q; mj.mj_forward(model,d)
            err=np.linalg.norm(d.site_xpos[k.site_ids[i]]-ks.site_pos[i]); maxima[i]=max(maxima[i],err)
            require(err<1e-8,'FK-IK-FK position mismatch')
            require(np.max(np.abs(d.site_xmat[k.site_ids[i]].reshape(3,3)-ks.site_rot[i]))<1e-8,'IK orientation mismatch')
            accepted[i]+=1
    print('Exact FK-IK-FK configurations L/R:',accepted,'max error [m]:',maxima)


def references(k,ik,d,i,T,H,dx,dt):
    p=d.qpos[:3].copy(); R=d.xmat[k.base_id].reshape(3,3).copy(); q0=d.qpos[k.qpos_ids].copy()
    start=d.site_xpos[k.site_ids[i]].copy(); end=start+np.array([dx,0.,0.]); tr=SwingTrajectory(start,end,T,H)
    n=int(round(T/dt)); require(abs(n*dt-T)<1e-9,'SSP must be multiple of sample dt')
    t=np.linspace(0,T,n+1); qs=[]; refs=[]; actual=[]; dist=[]
    for x in t:
        ref=tr.sample(x)[0]; sol=ik.solve_world(i,ref,p,R)
        q=q0.copy(); q[5*i:5*i+5]=sol.q
        fk=k.forward_kinematics(p,R,q).site_pos[i]
        require(np.linalg.norm(fk-(p+R@sol.projected_target_B))<1e-8,'Projected target mismatch')
        qs.append(q); refs.append(ref); actual.append(fk); dist.append(sol.distance)
    require(np.allclose(tr.sample(0)[1],0) and np.allclose(tr.sample(T)[1],0),'Nonzero endpoint velocity')
    require(abs(tr.sample(T/2)[0][2]-start[2]-H)<1e-12,'Apex height mismatch')
    return t,np.array(qs),np.array(refs),np.array(actual),max(dist)


def fixed_base_model():
    # Keep every link and actuator; remove only freejoint in scratch MJCF.
    scene=ET.parse(SCENE_PATH); root=scene.getroot(); inc=root.find('include')
    robot=ET.parse(SCENE_PATH.parent/inc.attrib['file']); body=robot.getroot().find("./worldbody/body[@name='base_link']")
    q=np.fromstring(root.find('./keyframe/key').attrib['qpos'],sep=' ')
    require(np.allclose(q[3:7],[1,0,0,0]),'Expected identity home orientation')
    body.remove(body.find('freejoint')); p=q[:3].copy(); p[2]+=.08
    body.set('pos',' '.join(map(str,p))); root.find('./keyframe/key').set('qpos',' '.join(map(str,q[7:])))
    # Absolute mesh directory (MuJoCo resolves original compiled meshes).
    compiler=robot.getroot().find('compiler'); compiler.set('meshdir',str((SCENE_PATH.parent/compiler.get('meshdir','')).resolve()))
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp); inc.set('file','robot.xml'); robot.write(path/'robot.xml',encoding='utf-8'); scene.write(path/'scene.xml',encoding='utf-8')
        m=mj.MjModel.from_xml_path(str(path/'scene.xml'))
    return m


def bam_case(k,ik,d,i,T,H,dx,hz):
    from capture_point.model_based.actuator_interface import ActuatorInterface
    m=fixed_base_model(); a=mj.MjData(m); bam=ActuatorInterface(m,a,JOINT_NAMES)
    mj.mj_resetDataKeyframe(m,a,m.key('home').id); bam.reset(); mj.mj_forward(m,a)
    dt=m.opt.timestep; period=int(round(1/(hz*dt))); require(abs(period*dt-1/hz)<1e-10,'Invalid control rate')
    t,q,_,fk,_=references(k,ik,d,i,T,H,dx,dt); dq=np.gradient(q,dt,axis=0,edge_order=2); ddq=np.gradient(dq,dt,axis=0,edge_order=2)
    scratch=mj.MjData(m); required=[]; sl=slice(i*5,i*5+5)
    for qj,vj,aj in zip(q,dq,ddq):
        scratch.qpos[:]=qj; scratch.qvel[:]=vj; scratch.qacc[:]=aj; mj.mj_inverse(m,scratch)
        required.append(scratch.qfrc_inverse.copy()[sl])
    required=np.asarray(required); motor=bam.bam_models['main']; kt=float(motor.kt.value); R=float(motor.R.value); vmax=float(motor.actuator.vin)*float(motor.actuator.max_pwm)
    exceed=(np.abs(required)>bam.torque_limit+1e-9)|(np.abs(required*R/kt+kt*dq[:,sl])>vmax+1e-9)
    sid=m.site(FOOT_SITE_NAMES[i]).id; z0=a.site_xpos[sid,2]; z=[0.]; torques=[]
    for j in range(len(t)-1):
        if j%period==0: bam.set_position_target(q[j])
        # refresh before BAM reads feedback, then physics; no ideal torques.
        mj.mj_forward(m,a); bam.update(); mj.mj_step(m,a)
        torques.append(a.qfrc_actuator[sl].copy()); mj.mj_kinematics(m,a); z.append(a.site_xpos[sid,2]-z0)
        require(np.isfinite(a.qpos).all() and np.isfinite(a.qvel).all(),'Non-finite BAM simulation')
    z=np.asarray(z); peak=int(np.argmax(z)); print(f'{"LR"[i]} | {hz:3d} Hz | {T*1000:3.0f} ms | {H*1000:2.0f} mm | dq {np.max(np.abs(dq[:,sl])):.2f} rad/s | tau req {np.max(np.abs(required)):.2f} Nm | exceed {100*np.mean(np.any(exceed,axis=1)):.1f}% | peak {z[peak]*1000:.2f} mm | lag {(t[peak]-T/2)*1000:.1f} ms | end {z[-1]*1000:.2f} mm | actual tau peak {np.max(np.abs(torques)):.2f} Nm')


def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--samples',type=int,default=2000); ap.add_argument('--bam',action='store_true'); ap.add_argument('--hz',type=int,choices=[50,100],default=100); args=ap.parse_args(); require(args.samples>0,'samples must be positive')
    m=mj.MjModel.from_xml_path(str(SCENE_PATH)); k=RobotKinematics(m); ik=AnalyticalSwingIK(k); d=home(m)
    print('Stage 3 | V7 analytical IK and piecewise cubic Bezier')
    test_ik(m,k,ik,d,args.samples); d=home(m)
    for i in range(2):
        H,e1,e2,n,l1,l2,off=ik.geometry[i]; print(f'{"LR"[i]} lengths [mm]: {l1*1000:.4f}, {l2*1000:.4f}; normal {n}; new ankle-to-E [mm] {off*1000}')
        for T in (.16,.24):
            for h in (.005,.008,.010):
                t,q,r,f,D=references(k,ik,d,i,T,h,.008,.0005)
                print(f'{"LR"[i]} | SSP {T*1000:.0f} ms | H {h*1000:.0f} mm | x/z error [mm] {np.max(np.abs((f-r)[:,[0,2]]))*1000:.3e} | max y projection [mm] {np.max(np.abs((f-r)[:,1]))*1000:.3f} | D max [mm] {D*1000:.3f}')
        p=d.site_xpos[k.site_ids[i]].copy()+[0,.003,0]
        try: ik.solve_world(i,p,d.qpos[:3],np.eye(3),project_y=False)
        except ValueError: pass
        else: raise RuntimeError('Off-plane target accepted in exact mode')
        try: ik.solve_world(i,p+[1,0,0],d.qpos[:3],np.eye(3))
        except ValueError: pass
        else: raise RuntimeError('Unreachable target accepted')
    print('[PASS] Stage 3 geometry/IK/trajectory checks.')
    if args.bam:
        print('\nFixed-base BAM tracking; diagnostic only, not a dynamic acceptance gate:')
        for i in range(2):
            for T in (.16,.24):
                for h in (.005,.008,.010): bam_case(k,ik,d,i,T,h,.008,args.hz)
        print('[DONE] BAM swing diagnostics. No balance or walking tested.')
    else: print('BAM not tested. Run again with --bam.')

if __name__=='__main__': main()

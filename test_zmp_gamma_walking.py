"""V7 closed-loop ZMP Y gamma study, no source edits.
Run from repository root: python test_zmp_gamma_walking.py --gui
LIPM = 10 ms, outer robot/SRBD = 20 ms, DSP/SSP = 40/160 ms.
Beta is fixed at 1; gamma is the ZMP transfer fraction at t_DSP+10 ms.
Four gamma cases, two speeds. G0 reproduces the previous 10 ms beta=1 case.
"""
import os
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_key]='1'
import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
import traceback
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
import re
import numpy as np

REV='a7203653c6e2cb70366140fedd8f66ef76370293'

DT=.02

PHYS_DT=.0005

TOL=1e-7

EXPECTED_BLOBS = {'capture_point/actuator_cfg.py': '02afaad5d57a888ecac2da1a4e8203ea0d568276', 'capture_point/model_based/actuator_interface.py': 'd3ff0883277ba92557b04efa5fadd8da141f7451', 'main copy/__init__.py': '9258363881e6502374b6acf6c623e2eee5a518e8', 'main copy/analytical_ik.py': 'bb4c9acf821eec886a661def09d858ea3796a219', 'main copy/config.py': 'b29a49c485bdb589a421308e5c4ebda536759496', 'main copy/contact_constraints.py': '56a0324672d8c5b57518fcdecb0411e693b1c12a', 'main copy/contact_scheduler.py': '008ebf0cf1190e76cbd0c2c7f1073b802a146e44', 'main copy/dynamics_feedforward.py': 'db94f06bf1441f279db5d64585f6c79cc9396718', 'main copy/footstep_planner.py': '67d9bbbec8098b2cc2c288a78abcc3005c39e733', 'main copy/inverse_bam.py': '3a35dcda3c3639317534ddb4545c84dd5dc3629e', 'main copy/lipm_mpc.py': '27a18cdabbf24cbd4dd628f0802f324e81d277cc', 'main copy/motion_planner.py': 'ace943356efb9ab4a588da8efb37abe472ff6330', 'main copy/robot_geometry.py': 'bd9523ae03e4f1373168a0e4cc8de1387719c756', 'main copy/robot_kinematics.py': '6ab5151da620948acc868391ee0386e2b4d6b0ab', 'main copy/run.py': '307756ba5c92bfd2b5545ffd339106663e3b729a', 'main copy/srbd_model.py': 'f411d064a7a2fa11b048c7e1e2b8715ee3cb4886', 'main copy/srbd_mpc.py': '5c3207f6e3b9b3a3decbfe5350c0b8f88d0a57d5', 'main copy/standing_controller.py': '8adea9a370d481cc385cb7dde14de06a9f6e8b8b', 'main copy/standing_viewer.py': '79ddade1a0f9533beef550bf2cf40f1b5a544279', 'main copy/state_estimate.py': 'baffdbaea2d0ed2bef5fb701b1eb713720757481', 'main copy/swing_trajectory.py': 'f8054dd2d73944900909cdac4a4ac7b3df70ffea', 'main copy/test_standing_controller.py': '806ceaeb973aa0b3f5510d80751f3fad206222c8', 'main copy/test_walking_controller.py': 'bf87c2eff1ba178866e581acf951cc62108822e5', 'main copy/velocity_preview.py': 'a587cb90c1a58e1090dfefb06e1f2f8cd5d1daf6', 'main copy/virtual_work.py': 'c24c2d520f42ec418b90c659119a895afc63409e', 'main copy/walking_controller.py': '0dcc9cf01ec16cd0643d30ca7ab95dfe4a350600', 'main copy/zmp_generator.py': 'a816d93b8647468fc5ae81dcfe49d7c01ae34bf1', 'xmls/open_duck_mini_v7.xml': 'fa593e9f9a24c6e6b5d05a100c257b31d51bff6c', 'xmls/scene_flat_terrian_v7.xml': 'efc0483ca845af47d0da1e23005dbff227bfda55'}

EXPECTED_PLANNING = {'dt': 0.02, 'dsp': 0.04, 'ssp': 0.16, 'step_width': 0.130377, 'swing_height': 0.008, 'com_height': 0.18035, 'gravity': 9.81, 'lipm_dt': 0.02, 'lipm_horizon': 0.8, 'srbd_dt': 0.02, 'srbd_steps': 10, 'q_zmp': 1.0, 'q_vel': 0.08, 'r_jerk': 1.5e-07, 'max_vx': 0.06, 'ramp_duration': 0.8}

EXPECTED_SRBD = {'q': [500.0, 15.0, 350.0, 8.0, 5.0, 3.0, 4.0, 1.0, 2.0, 0.012, 0.015, 0.015, 0.0], 'r_force': 0.00015, 'mu': 0.6, 'point_cap': 15.0, 'foot_cap': 30.0, 'gravity': 9.81, 'discretization': 'euler', 'split_transitions': False, 'eps_abs': 1e-06, 'eps_rel': 1e-06, 'constraint_tol': 0.0001, 'max_iter': 10000}

def require(ok,msg):
    if not ok: raise ValueError(msg)

def versions():
    out={}
    for n in ("mujoco","numpy","scipy","better-actuator-models","osqp"):
        try: out[n]=version(n)
        except Exception: out[n]="not found"
    return out

def git_blob(raw):
    return hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest()

def sha(path):
    return hashlib.sha256(path.read_bytes().replace(b'\r\n',b'\n')).hexdigest()

def check_source(root):
    hashes={}; errors=[]
    for rel, expected in EXPECTED_BLOBS.items():
        p=root/rel
        if not p.is_file(): errors.append('missing '+rel); continue
        raw=p.read_bytes(); lf=raw.replace(b'\r\n',b'\n')
        if expected not in {git_blob(raw),git_blob(lf),git_blob(lf.replace(b'\n',b'\r\n'))}:
            errors.append('changed '+rel)
        hashes[rel]=hashlib.sha256(lf).hexdigest()
    require(not errors,'Source mismatch against validated baseline:\n  '+'\n  '.join(errors))
    return hashes



import importlib
JOINTS = ('hip_yaw','hip_roll','hip_pitch','knee','ankle')
SIDES = ('L','R')


def write_csv(path, rows):
    if not rows: return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=keys); w.writeheader(); w.writerows(rows)


def read_csv(path, keys):
    with path.open(newline='',encoding='utf-8-sig') as f:
        r=csv.DictReader(f)
        require(set(keys)<=set(r.fieldnames or []), f'{path.name}: missing {set(keys)-set(r.fieldnames or [])}')
        a=np.array([[float(x[k]) for k in keys] for x in r],dtype=float)
    require(a.ndim==2 and len(a)>0, f'Empty log: {path}')
    return {k:a[:,i] for i,k in enumerate(keys)}


def single(folder, suffix):
    files=list(folder.glob('*'+suffix)); require(len(files)==1,f'Expected one {suffix} in {folder}')
    return files[0]


def resultant_zmp(feet, w, floor_z):
    """World resultant at O=(0,0,floor_z); valid only if total Fz > 0.05 N."""
    f=np.asarray(w)[:,:3]; m=np.asarray(w)[:,3:]
    moment=(m+np.cross(np.asarray(feet)-[0.,0.,floor_z],f)).sum(axis=0)
    fz=float(f[:,2].sum())
    return (-moment[1]/fz,moment[0]/fz) if fz>.05 else (float('nan'),float('nan'))


def native_args(folder, speed, duration, gui):
    a=['--vx',str(speed),'--duration',str(duration),'--hz','50','--dsp-ms','40','--ssp-ms','160',
       '--height-mm','8','--emf','0.8','--velocity-gain','2','--qy','15','--qvy','1',
       '--discretization','euler','--ik-base','nominal','--swing-lookahead','1','--out',str(folder)]
    if gui:a+=['--gui']
    return a


CASES = [('G0_gamma_03125', .3125), ('G1_gamma_050', .50),
         ('G2_gamma_075', .75), ('G3_gamma_100', 1.00)]
from types import MethodType, SimpleNamespace


def blend(s, gamma):
    """Node values [0,gamma,1,1,1]; linear interpolation for diagnostics.
    Only sampled nodes enter the LIPM. The outer generator uses [0,1,1].
    """
    require(0 <= gamma <= 1 and 0 <= s <= 1, 'Invalid blend')
    if s <= .25: return 4*s*gamma
    if s <= .5: return gamma+4*(s-.25)*(1-gamma)
    return 1.


def patch_zmp(generator, gamma, offsets):
    require(generator.cfg.dsp_ticks in (2,4), 'Expected 20 or 10 ms DSP grid')
    original=generator.at
    def at(self,plan,phase):
        z=original(plan,phase)
        if phase.dsp and phase.step!=0:
            centers=plan.feet_start[:,1]+offsets
            w=blend(phase.local_tick/self.cfg.dsp_ticks,gamma)
            z=np.array(z,copy=True);z[1]=(1-w)*centers[phase.swing]+w*centers[phase.stance]
        return z
    generator.at=MethodType(at,generator)


def reference_cross_ms(gamma, lipm_ms):
    n=40//lipm_ms
    w=np.array([blend(k/n,gamma) for k in range(n+1)])
    i=int(np.flatnonzero(w>=.5)[0]);return lipm_ms*(i-1+(.5-w[i-1])/(w[i]-w[i-1]))


def verify_generator(Generator,cfg,offsets):
    from dataclasses import replace
    for dt in (.02,.01):
        fine=replace(cfg,dt=dt,lipm_dt=dt)
        for _,gamma in CASES:
            base,test=Generator(fine),Generator(fine);patch_zmp(test,gamma,offsets)
            weights=[blend(k/fine.dsp_ticks,gamma) for k in range(fine.dsp_ticks+1)]
            expected_nodes=[0.,1.,1.] if dt==.02 else [0.,gamma,1.,1.,1.]
            require(np.array_equal(weights,expected_nodes),'Node mismatch')
            require(np.all(np.diff(weights)>=0),'Nonmonotone blend')
            # G0 equals previous beta=1 piecewise cubic at every sampled node.
            if gamma==.3125:
                old=[min(2*(3*(k/fine.dsp_ticks)**2-2*(k/fine.dsp_ticks)**3),1.) for k in range(fine.dsp_ticks+1)]
                require(np.array_equal(weights,old),'G0 previous-study parity failed')
            for step in range(5):
                stance=step%2;plan=SimpleNamespace(feet_start=np.array([[.07,.065,0.],[.03,-.065,0.]]));centers=plan.feet_start[:,1]+offsets
                for k in range(fine.step_ticks):
                    phase=SimpleNamespace(step=step,local_tick=k,dsp=k<fine.dsp_ticks,stance=stance,swing=1-stance)
                    x,y=base.at(plan,phase),test.at(plan,phase);expected=x.copy()
                    if step and phase.dsp:
                        w=expected_nodes[k];expected[1]=(1-w)*centers[1-stance]+w*centers[stance]
                    require(np.array_equal(x[:1],y[:1]) and np.allclose(y,expected,atol=1e-14,rtol=0),'ZMP isolation failed')
                    require(min(centers)-1e-12<=y[1]<=max(centers)+1e-12,'ZMP outside lateral support')
                    if step==0 or not phase.dsp:require(np.array_equal(x,y),'Startup/SSP changed')
    print('[PASS] Gamma nodes, G0 parity, X invariance, startup, SSP, support and monotonicity')

ROOT=Path(__file__).resolve().parent
REF_COMMIT='8dab2b8b8c2dd6de6307d821b59e3a7faefbb60a'

def child(folder,case,v,duration,gui,lipm_ms):
    """One fresh native simulation, isolated process. No changes on disk."""
    native=importlib.import_module('main copy.test_walking_controller')
    original=native.WalkingController; snapshot=native.physics_snapshot
    name,gamma=case; previews=[]; measured=[]; fine_rows=[]
    config_original=native.PlanningConfig
    from dataclasses import replace
    native.PlanningConfig=lambda *a,**kw: replace(config_original(*a,**kw),lipm_dt=lipm_ms/1000)
    class LoggedController(original):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            offsets=importlib.import_module('main copy.robot_geometry').LINE_LATERAL_OFFSET
            require(abs(self.planner.cfg.lipm_dt-lipm_ms/1000)<1e-12,'Wrong LIPM resolution')
            for gen in (self.planner.zmp_generator,self.planner.fine_zmp):
                patch_zmp(gen,gamma,offsets)
            # Capture the actual fine ZMP reference used by native preview.
            gen=self.planner.fine_zmp; generate=gen.generate
            def capture(plans,phases):
                z=generate(plans,phases);self._fine_z=z[:self.planner.cfg.lipm_substeps+1].copy();return z
            gen.generate=capture
        def compute_walking(self,state):
            o=super().compute_walking(state); p=o.preview
            R=state.contact_rot; w=o.srbd.wrench_F
            ww=np.concatenate(((R@w[:,:3,None])[...,0],(R@w[:,3:,None])[...,0]),axis=1)
            floor=float(self.data.geom_xpos[self.est.floor_id,2]); zx,zy=resultant_zmp(state.contact_pos,ww,floor)
            row=dict(t_start_s=float(p.time[0]),t_end_s=float(p.time[1]),zmp_cmd_x=zx,zmp_cmd_y=zy)
            for j,tag in [(0,'k'),(1,'k1')]:
                for i,ax in enumerate('xy'):
                    for key,arr in [('zmp_ref',p.zmp_ref),('zmp_lipm',p.zmp),('com_ref',p.com_pos),('vel_ref',p.com_vel),('acc_ref',p.com_acc)]:
                        row[f'{key}_{ax}_{tag}']=float(arr[j,i])
            row['jerk_y']=float(p.jerk[0,1]);previews.append(row)
            # Reconstruct the actually committed fine-grid states using the exact
            # first r jerk inputs of ONE native LIPM optimization, not re-solves.
            lip=self.planner.lipm; r=lip.cfg.lipm_substeps; h=lip.cfg.lipm_dt
            x=np.column_stack((p.com_pos[0,:2],p.com_vel[0,:2],p.com_acc[0,:2]))
            require(np.allclose(self._fine_z[[0,-1]],p.zmp_ref[:2],atol=1e-12),'Fine/coarse reference mismatch')
            if int(p.step[0])>0 and round(float(p.time[0])/DT)%10==0:
                require(r==2 and np.isclose(self._fine_z[1,1],(1-gamma)*self._fine_z[0,1]+gamma*self._fine_z[2,1],atol=1e-12,rtol=0),'Actual fine gamma mismatch')
            for j in range(r):
                u=p.jerk_substeps[0,j];xn=x@lip.A.T+u[:,None]*lip.B
                fr=dict(t_start_s=float(p.time[0]+j*h),t_end_s=float(p.time[0]+(j+1)*h),jerk_y=float(u[1]))
                for i,ax in enumerate('xy'):
                    for tag,xx,z in [('k',x,self._fine_z[j]),('k1',xn,self._fine_z[j+1])]:
                        for key,val in [('zmp_ref',z[i]),('zmp_lipm',xx[i]@lip.C),('com_ref',xx[i,0]),('vel_ref',xx[i,1]),('acc_ref',xx[i,2])]:fr[f'{key}_{ax}_{tag}']=float(val)
                fine_rows.append(fr);x=xn
            require(np.allclose(x[:,0],p.com_pos[1,:2],atol=1e-12) and np.allclose(x[:,1],p.com_vel[1,:2],atol=1e-12) and np.allclose(x[:,2],p.com_acc[1,:2],atol=1e-12),'Fine state reconstruction mismatch')
            return o
    def logged_snapshot(model,data,est):
        out=snapshot(model,data,est); feet,wF,wE,*_=out
        z=float(data.geom_xpos[est.floor_id,2]); x,y=resultant_zmp(feet,wE,z)
        measured.append(dict(t_end_s=float(data.time),zmp_meas_x=x,zmp_meas_y=y))
        return out
    folder.mkdir(parents=True,exist_ok=True);native.WalkingController=LoggedController;native.physics_snapshot=logged_snapshot
    argv=sys.argv[:]
    try:
        sys.argv=[native.__file__]+native_args(folder,v,duration,gui);native.main()
    finally:
        native.WalkingController=original;native.physics_snapshot=snapshot;native.PlanningConfig=config_original;sys.argv=argv
        write_csv(folder/'preview_extra.csv',previews);write_csv(folder/'physics_extra.csv',measured);write_csv(folder/'lipm_fine.csv',fine_rows)

def rms(x):
    a=np.asarray(x,float);a=a[np.isfinite(a)];return float(np.sqrt(np.mean(a*a))) if a.size else float('nan')
def peak(x):
    a=np.asarray(x,float);a=a[np.isfinite(a)];return float(np.max(np.abs(a))) if a.size else float('nan')
def pct(x): return 100*float(np.mean(x)) if len(x) else float('nan')
def ptp(x): return float(np.ptp(x)) if len(x) else float('nan')
def median(x): return float(np.median(x)) if len(x) else float('nan')

def analyze(folder,case,v,duration,start,lipm_ms):
    name,gamma=case
    s=json.loads(single(folder,'_summary.json').read_text(encoding='utf-8'))
    expected={'hz':50,'vx_mps':v,'dsp_ms':40,'ssp_ms':160,'height_mm':8,'emf':.8,'velocity_gain':2,'qy':15,'qvy':1,'swing_lookahead':1,'lipm_dt_s':lipm_ms/1000,'lipm_steps':800//lipm_ms,'srbd_dt_s':.02,'srbd_steps':10}
    require(all(abs(float(s[k])-x)<1e-9 for k,x in expected.items()),'Native configuration mismatch')
    require(s['srbd_formulation']=='exact6_active' and s['srbd_q']==EXPECTED_SRBD['q'] and s['srbd_r_force']==EXPECTED_SRBD['r_force'] and not s['split'] and s['discretization']=='euler' and s['ik_base']=='nominal','Native SRBD mismatch')
    done=s['stop']=='completed' and abs(s['time_s']-duration)<1e-7
    row=dict(case=name,lipm_ms=lipm_ms,vx_mmps=round(v*1000),beta=1.,gamma=gamma,q_zmp_y=1.,q_vy=.08,q_avg_vy=0.,r_jerk_y=1.5e-7,completed=done,stop=s['stop'],time_s=s['time_s'],walking_diagnostic_pass=s.get('walking_diagnostic_pass',False),eval_start_s=start,eval_end_s=min(duration,s['time_s']))
    row['zmp_ref_cross_50_ms']=reference_cross_ms(gamma,lipm_ms)
    row.update({k:s.get(k) for k in ['request_m','dx_m','dy_m','max_tilt_deg','rmse_vx_mps','rmse_cycle_mean_vx_mps','qp_max_violation','controller_p95_ms','controller_overruns']})
    if not s['control_samples'] or not s['physics_samples']:
        row['full_eval_window']=False
        return row,[],None
    ck=['t_start_s','t_end_s','plan_L','plan_R','stance','step','tilt_deg','vx_command_mps','stance_pwm_cmd_sat_fraction','stance_angle_clip_fraction','stance_infeasible_fraction','qp_violation']+[f'{p}_{a}' for p in ['com','com_ref','vel','vel_ref'] for a in 'xyz']+[f'rpy_deg_{a}' for a in ['roll','pitch','yaw']]+[f'{p}_{a}{b}' for p in ['feet','feet_ref'] for a in 'LR' for b in 'xyz']
    pk=['t_start_s','t_end_s','tick','step','plan_L','plan_R','count_L','count_R','load_L','load_R','tilt_deg','com_x','com_y','com_z','w_meas_at_cmdF_L_fz','w_meas_at_cmdF_R_fz']
    ek=['t_start_s','t_end_s','zmp_cmd_x','zmp_cmd_y','jerk_y']+[f'{p}_{a}_{tag}' for p in ['zmp_ref','zmp_lipm','com_ref','vel_ref','acc_ref'] for a in 'xy' for tag in ['k','k1']]
    c=read_csv(single(folder,'_control.csv'),ck);p=read_csv(single(folder,'_physics.csv'),pk);e=read_csv(folder/'preview_extra.csv',ek);m=read_csv(folder/'physics_extra.csv',['t_end_s','zmp_meas_x','zmp_meas_y'])
    n=len(c['t_end_s']);np_=len(p['t_end_s']);require(n==s['control_samples'] and np_==s['physics_samples'],'Native sample count mismatch')
    require(len(e['t_start_s'])>=n and len(m['t_end_s'])>=np_,'Missing instrumentation rows')
    e={k:x[:n] for k,x in e.items()};m={k:x[:np_] for k,x in m.items()}
    require(np.allclose(e['t_start_s'],c['t_start_s'],atol=1e-8,rtol=0) and np.allclose(m['t_end_s'],p['t_end_s'],atol=1e-8,rtol=0),'Instrumentation timestamps differ')
    t=p['t_end_s'];tick=p['tick'].astype(int);require(np.all((tick>=0)&(tick<n)),'Invalid tick mapping')
    a=np.clip((t-e['t_start_s'][tick])/DT,0,1); g=(p['t_start_s']>=start-1e-8)&(p['t_start_s']<duration-1e-8);gc=(c['t_start_s']>=start-1e-8)&(c['t_start_s']<duration-1e-8)
    plan=np.column_stack([p['plan_L'],p['plan_R']]).astype(bool);contact=np.column_stack([p['count_L'],p['count_R']])>0;load=np.column_stack([p['load_L'],p['load_R']])>0
    positive=np.column_stack([p['w_meas_at_cmdF_L_fz'],p['w_meas_at_cmdF_R_fz']])>0;dsp=plan.all(1);ssp=plan.sum(1)==1
    for ax in 'xy':
        for key in ['zmp_ref','zmp_lipm','com_ref','vel_ref','acc_ref']:
            p[key+'_'+ax]=(1-a)*e[f'{key}_{ax}_k'][tick]+a*e[f'{key}_{ax}_k1'][tick]
        p['zmp_cmd_'+ax]=e['zmp_cmd_'+ax][tick];p['zmp_meas_'+ax]=m['zmp_meas_'+ax]
    # Fine-grid references; native control/SRBD continue to use 20 ms nodes.
    h=lipm_ms/1000; r=20//lipm_ms
    f=read_csv(folder/'lipm_fine.csv',[k for k in ek if not k.startswith('zmp_cmd')])
    require(len(f['t_start_s'])>=n*r,'Missing fine-grid rows')
    f={k:x[:n*r] for k,x in f.items()}
    require(np.allclose(f['t_start_s'],np.arange(n*r)*h,atol=1e-8,rtol=0),'Fine-grid clock mismatch')
    # Physics intervals use start time to select held jerk (boundary-safe).
    fi=np.floor((p['t_start_s']+1e-8)/h).astype(int)
    require(np.all((fi>=0)&(fi<n*r)),'Invalid fine tick mapping')
    fa=np.clip((t-f['t_start_s'][fi])/h,0,1)
    for ax in 'xy':
        for key in ['zmp_ref','zmp_lipm','com_ref','vel_ref','acc_ref']:
            p[key+'_'+ax]=(1-fa)*f[f'{key}_{ax}_k'][fi]+fa*f[f'{key}_{ax}_k1'][fi]
    p['jerk_y']=f['jerk_y'][fi]
    row['jerk_y_control_mean_peak_mps3']=peak(e['jerk_y'][tick][g])
    row.update(eval_physics_samples=int(g.sum()),eval_control_samples=int(gc.sum()),full_eval_window=bool(done and g.sum()==round((duration-start)/PHYS_DT)))
    for label,flag in [('contact',contact),('positive',positive),('load',load)]:
        match=(flag==plan).all(1);row[f'{label}_dsp_match_pct']=pct(match[g&dsp]);row[f'{label}_ssp_match_pct']=pct(match[g&ssp]);row[f'{label}_match_pct']=pct(match[g]);row[f'{label}_neither_pct']=pct(~flag[g].any(1))
    for ax in 'xyz':row[f'com_{ax}_rmse_mm']=1000*rms((c['com_'+ax]-c['com_ref_'+ax])[gc])
    row.update(roll_rmse_deg=rms(c['rpy_deg_roll'][gc]),roll_peak_deg=peak(c['rpy_deg_roll'][gc]),pitch_rmse_deg=rms(c['rpy_deg_pitch'][gc]),pitch_peak_deg=peak(c['rpy_deg_pitch'][gc]),yaw_peak_deg=peak(c['rpy_deg_yaw'][gc]),vy_actual_peak_mmps=1000*peak(c['vel_y'][gc]),vy_ref_peak_mmps=1000*peak(c['vel_ref_y'][gc]),com_y_actual_pp_mm=1000*ptp(p['com_y'][g]),com_y_ref_pp_mm=1000*ptp(p['com_ref_y'][g]),ay_ref_peak_mps2=peak(p['acc_ref_y'][g]),jerk_y_peak_mps3=peak(p['jerk_y'][g]),vx_rmse_eval_mmps=1000*rms((c['vel_x']-c['vx_command_mps'])[gc]))
    # Actual and reference cycle mean: displacement over exactly 400 ms, complete intervals only.
    starts=c['t_end_s']; M=20;valid=(starts[:-M]>=start-1e-8)&(starts[M:]<=duration+1e-8)&(np.abs(starts[M:]-starts[:-M]-.4)<1e-7)
    for key in ['com_y','com_ref_y']:
        row[key+'_cycle_avg_vy_rmse_mmps']=1000*rms(((c[key][M:]-c[key][:-M])/.4)[valid])
    for key in ['stance_pwm_cmd_sat_fraction','stance_angle_clip_fraction','stance_infeasible_fraction']:
        row[key+'_pct']=pct(c[key][gc])
    # End-of-tick swing tracking against held +1 reference. Excludes stance feet.
    swing=[];swingz=[]
    for side in 'LR':
        sg=gc&~c['plan_'+side].astype(bool);err=np.column_stack([c['feet_'+side+a]-c['feet_ref_'+side+a] for a in 'xyz'])[sg];swing.extend(np.linalg.norm(err,axis=1));swingz.extend(err[:,2])
    row['swing_xyz_rmse_mm']=1000*rms(swing);row['swing_z_rmse_mm']=1000*rms(swingz)
    for ax in 'xy':
        for label,l,r in [('lipm_ref','lipm','ref'),('srbd_ref','cmd','ref'),('actual_ref','meas','ref'),('actual_srbd','meas','cmd')]:
            err=p[f'zmp_{l}_{ax}']-p[f'zmp_{r}_{ax}'];row[f'zmp_{ax}_{label}_rmse_mm']=1000*rms(err[g])
            if ax=='y':
                for phase,mask in [('dsp',dsp),('ssp',ssp)]:row[f'zmp_y_{label}_{phase}_rmse_mm']=1000*rms(err[g&mask])
    # All cases retain the same feet, schedule and X plan. Reconstruct the
    # unmodified Y reference at the interior DSP node, from adjacent endpoint nodes.
    fixed=e['zmp_ref_y_k'].copy()
    for j in range(11,n,10):
        fixed[j]=.5*(fixed[j-1]+e['zmp_ref_y_k1'][j])
    fixed_next=e['zmp_ref_y_k1'].copy()
    fixed_next[:-1]=fixed[1:]
    if n % 10 == 1 and n>10:
        # Partial run ending at first DSP interval: no next stance endpoint in e.
        # Recover from gamma only if possible; avoid falsely claiming common metric.
        fixed_next[-1]=np.nan
    p['zmp_baseline_y']=(1-a)*fixed[tick]+a*fixed_next[tick]
    row['zmp_y_actual_baseline_rmse_mm']=1000*rms((p['zmp_meas_y']-p['zmp_baseline_y'])[g])
    for phase,mask in [('dsp',dsp),('ssp',ssp)]:
        row[f'zmp_y_actual_baseline_{phase}_rmse_mm']=1000*rms((p['zmp_meas_y']-p['zmp_baseline_y'])[g&mask])
    events=[]
    def edge(flag,rising,center):
        ii=np.flatnonzero((~flag[:-1]&flag[1:]) if rising else (flag[:-1]&~flag[1:]))+1
        ii=ii[np.abs(t[ii]-center)<=.08+1e-8]
        return float((t[ii[np.argmin(abs(t[ii]-center))]]-center)*1000) if len(ii) else float('nan')
    for j in np.unique(p['step'][g&dsp]).astype(int):
        gg=g&dsp&(p['step']==j);t0=j*.2
        if gg.sum()!=80:continue
        new=j%2;old=1-new
        event=dict(case=name,lipm_ms=lipm_ms,beta=1.,gamma=gamma,vx_mmps=round(v*1000),step=j,dsp_start_s=t0,both_contact_ms=float(np.sum(contact[gg].all(1))*.5),both_load_ms=float(np.sum(load[gg].all(1))*.5),touchdown_contact_delay_ms=edge(contact[:,new],True,t0),liftoff_contact_delay_ms=edge(contact[:,old],False,t0+.04))
        # Measured crossing times: first upward 10/50/90% crossing in a fixed
        # [-50,+70] ms search window, normalized old->new even for R stance.
        k=j*10
        if k+2<n:
            old_y,new_y=fixed[k],fixed[k+2]
            require(abs(new_y-old_y)>1e-6,'Degenerate lateral support')
            mid=(p['zmp_meas_y']-old_y)/(new_y-old_y)
            ids=np.flatnonzero((t>=t0-.05-1e-8)&(t<=t0+.07+1e-8))
            for level in (.1,.5,.9):
                cross=ids[1:][(mid[ids[:-1]]<level)&(mid[ids[1:]]>=level)]
                key=f'zmp_cross_{int(level*100)}'
                event[key+'_count']=len(cross)
                event[key+'_ms']=float((t[cross[0]]-t0)*1000) if len(cross)==1 else float('nan')
            # Reference midpoint on the sampled/interpolated trajectory.
            event['zmp_ref_cross_50_ms']=reference_cross_ms(gamma,lipm_ms)
            event['zmp_cross_50_error_ms']=event['zmp_cross_50_ms']-event['zmp_ref_cross_50_ms']
            event['zmp_transition_10_90_ms']=event['zmp_cross_90_ms']-event['zmp_cross_10_ms']
        events.append(event)
    for key in ['both_contact_ms','both_load_ms','touchdown_contact_delay_ms','liftoff_contact_delay_ms']:
        vals=[x[key] for x in events if np.isfinite(x[key])];row[key+'_median']=median(vals);row[key+'_observed']=len(vals)
    for key in ['zmp_cross_50_ms','zmp_cross_50_error_ms','zmp_transition_10_90_ms']:
        vals=[x.get(key,float('nan')) for x in events];vals=[v for v in vals if np.isfinite(v)]
        row[key+'_median']=median(vals);row[key+'_observed']=len(vals)
    return row,events,(c,p)

def plot_case(folder,c,p):
    import matplotlib.pyplot as plt
    t=p['t_end_s'];tc=c['t_end_s'];fig,axs=plt.subplots(5,1,figsize=(12,12),sharex=True,layout='constrained')
    for key,lab in [('ref','Nominal'),('lipm','LIPM'),('cmd','SRBD wrench'),('meas','Actual wrench')]:
        f=axs[0].step if key=='cmd' else axs[0].plot;kw={'where':'pre'} if key=='cmd' else {};f(t,1000*p[f'zmp_{key}_y'],label=lab,**kw)
    axs[0].set_ylabel('ZMP Y (mm)');axs[0].legend(ncol=4,fontsize=8)
    axs[1].plot(t,1000*p['com_y'],label='Actual');axs[1].plot(t,1000*p['com_ref_y'],'--',label='Ref');axs[1].set_ylabel('CoM Y (mm)');axs[1].legend()
    axs[2].plot(tc,1000*c['vel_y'],label='Actual');axs[2].plot(tc,1000*c['vel_ref_y'],'--',label='Ref');axs[2].set_ylabel('Vy (mm/s)');axs[2].legend()
    axs[3].plot(tc,c['rpy_deg_roll'],label='Roll');axs[3].plot(tc,c['rpy_deg_pitch'],label='Pitch');axs[3].set_ylabel('Angle (deg)');axs[3].legend()
    for i,side in enumerate('LR'):
        axs[4].step(t,p['plan_'+side]+2*i,where='pre',ls='--',label=side+' plan');axs[4].step(t,(p['count_'+side]>0)+2*i,where='pre',label=side+' contact')
    axs[4].set_ylabel('Contact L/R');axs[4].legend(ncol=4);axs[4].set_xlabel('Time (s)')
    for ax in axs:
        ax.grid(alpha=.25)
        for start in np.arange(0,t[-1],.2):ax.axvspan(start,min(start+.04,t[-1]),color='0.8',alpha=.25,lw=0)
    fig.savefig(folder/'walking_lateral_full.png',dpi=150)
    if t[-1]>=.8:
        end=min(4.4,math.floor((t[-1]+1e-8)/.4)*.4)
        for ax in axs:ax.set_xlim(end-.4,end)
        fig.savefig(folder/'walking_lateral_cycle.png',dpi=160)
    plt.close(fig)
    # Focus on the two signals of interest. All points retain native physics resolution.
    fig,ax=plt.subplots(figsize=(10,4),layout='constrained')
    ax.plot(t,1000*p['zmp_baseline_y'],':',label='Common 20 ms cubic baseline')
    ax.plot(t,1000*p['zmp_ref_y'],'--',label='Nominal (this gamma)')
    ax.plot(t,1000*p['zmp_meas_y'],label='Actual')
    for start in np.arange(0,t[-1],.2):ax.axvspan(start,min(start+.04,t[-1]),color='0.8',alpha=.25,lw=0)
    ax.set(xlabel='Time (s)',ylabel='ZMP Y (mm)');ax.grid(alpha=.25);ax.legend()
    fig.savefig(folder/'zmp_nominal_actual_full.png',dpi=150)
    if t[-1]>=.8:
        center=min(4.,math.floor((t[-1]-.08+1e-8)/.4)*.4)
        ax.set_xlim(center-.05,center+.07);fig.savefig(folder/'zmp_nominal_actual_dsp.png',dpi=170)
        ax.set_xlim(center,min(center+.4,t[-1]));fig.savefig(folder/'zmp_nominal_actual_cycle.png',dpi=170)
    plt.close(fig)

def plot_comparison(out,rows):
    import matplotlib.pyplot as plt
    keys=[('time_s','Completed time (s)'),('max_tilt_deg','Max tilt (deg)'),('roll_rmse_deg','Roll RMSE (deg)'),('com_y_rmse_mm','CoM Y RMSE (mm)'),('rmse_cycle_mean_vx_mps','Cycle Vx RMSE (m/s)'),('contact_dsp_match_pct','DSP contact match (%)'),('contact_ssp_match_pct','SSP contact match (%)'),('swing_xyz_rmse_mm','Swing XYZ RMSE (mm)'),('zmp_y_actual_ref_rmse_mm','Actual vs own ZMP Y (mm)'),('zmp_y_actual_baseline_rmse_mm','Actual vs common 20 ms baseline (mm)'),('zmp_cross_50_ms_median','Actual midpoint (ms)'),('jerk_y_peak_mps3','Fine-grid peak jerk Y (m/s³)')]
    grids=sorted({r['lipm_ms'] for r in rows},reverse=True)
    for v in sorted({r['vx_mmps'] for r in rows}):
        fig,axs=plt.subplots(4,3,figsize=(15,12),layout='constrained');w=.8/len(grids)
        for ax,(key,title) in zip(axs.ravel(),keys):
            for i,ms in enumerate(grids):
                rr={r['case']:r for r in rows if r['vx_mmps']==v and r['lipm_ms']==ms};x=np.arange(len(CASES))+(i-(len(grids)-1)/2)*w
                vals=[rr.get(name,{}).get(key,float('nan')) for name,_ in CASES];vals=[float('nan') if y is None else y for y in vals]
                if key!='time_s':vals=[y if rr.get(name,{}).get('full_eval_window',False) else float('nan') for y,(name,_) in zip(vals,CASES)]
                ax.bar(x,vals,width=w,label=f'LIPM {ms} ms')
            ax.set_title(title);ax.set_xticks(np.arange(len(CASES)),[f'{gamma:g}' for _,gamma in CASES]);ax.set_xlabel('gamma');ax.grid(axis='y',alpha=.2)
        axs[0,0].legend();fig.suptitle(f'Closed-loop ZMP gamma comparison | {v} mm/s');fig.savefig(out/f'comparison_{v}mmps.png',dpi=160);plt.close(fig)


def plot_blends(out, selected):
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,4),layout='constrained')
    t=np.arange(5)*10
    for i in selected:
        name,gamma=CASES[i-1];ax.plot(t,[100*blend(k/4,gamma) for k in range(5)],'o-',label=f'{name} (50% at {reference_cross_ms(gamma,10):.2f} ms)')
    ax.set(xlabel='DSP time (ms)',ylabel='Nominal transfer (%)',xticks=t,ylim=(-3,103));ax.grid(alpha=.25);ax.legend(fontsize=8)
    fig.savefig(out/'gamma_reference_nodes.png',dpi=160);plt.close(fig)

def paired_rows(rows):
    """Compare each gamma with G0 at the same speed. Failed/partial runs excluded."""
    lookup={(r['case'],r['vx_mmps']):r for r in rows}
    keys=['com_y_rmse_mm','roll_rmse_deg','contact_dsp_match_pct','contact_ssp_match_pct','rmse_cycle_mean_vx_mps','zmp_y_actual_ref_rmse_mm','zmp_y_actual_baseline_rmse_mm','zmp_cross_50_ms_median','jerk_y_peak_mps3','jerk_y_control_mean_peak_mps3','controller_p95_ms','controller_overruns']
    result=[]
    for (case,v),b in lookup.items():
        if case==CASES[0][0] or (CASES[0][0],v) not in lookup:continue
        a=lookup[(CASES[0][0],v)];valid=bool(a.get('full_eval_window') and b.get('full_eval_window'))
        d=dict(case=case,gamma=b['gamma'],vx_mmps=v,paired_full_window=valid)
        for k in keys:
            av=a.get(k);bv=b.get(k);d[k+'_G0']=av;d[k+'_case']=bv;d[k+'_delta_case_minus_G0']=bv-av if valid and av is not None and bv is not None else None
        result.append(d)
    return result

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--lipm-ms',type=int,nargs='+',choices=[10],default=[10]);ap.add_argument('--gui',action='store_true');ap.add_argument('--check',action='store_true');ap.add_argument('--duration',type=float,default=6.);ap.add_argument('--eval-start',type=float,default=1.2);ap.add_argument('--speeds',type=float,nargs='+',default=[.02,.06]);ap.add_argument('--cases',type=int,nargs='+',choices=range(1,5),default=list(range(1,5)));ap.add_argument('--out',type=Path);ap.add_argument('--no-plots',action='store_true');ap.add_argument('--child',action='store_true',help=argparse.SUPPRESS)
    args=ap.parse_args();require(0<=args.eval_start<args.duration and abs(round(args.duration/DT)*DT-args.duration)<1e-9 and abs(round(args.eval_start/DT)*DT-args.eval_start)<1e-9,'Invalid duration/evaluation window');require(all(0<v<=.06 and abs(v*1000-round(v*1000))<1e-8 for v in args.speeds),'Speeds must be positive whole mm/s up to 60');require(len(set(args.speeds))==len(args.speeds) and len(set(args.cases))==len(args.cases),'Duplicate cases/speeds')
    if args.child:
        require(len(args.cases)==len(args.speeds)==len(args.lipm_ms)==1 and args.out is not None,'Invalid child call');child(args.out,CASES[args.cases[0]-1],args.speeds[0],args.duration,args.gui,args.lipm_ms[0]);return
    require(len(set(args.lipm_ms))==len(args.lipm_ms),'Duplicate LIPM grids')
    hashes=check_source(ROOT);cfg=importlib.import_module('main copy.config').PlanningConfig()
    from dataclasses import asdict
    require(asdict(cfg)==EXPECTED_PLANNING,'Planning config mismatch')
    geom=importlib.import_module('main copy.robot_geometry')
    Generator=importlib.import_module('main copy.zmp_generator').ZMPGenerator
    verify_generator(Generator,cfg,geom.LINE_LATERAL_OFFSET)
    print('[PASS] Source guard and native planning configuration')
    if args.check:return
    out=(args.out or ROOT/'main copy'/'zmp_gamma_walking_results'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')).resolve();out.mkdir(parents=True,exist_ok=False)
    head=subprocess.run(['git','rev-parse','HEAD'],cwd=ROOT,capture_output=True,text=True).stdout.strip()
    manifest=dict(reference_commit=REF_COMMIT,git_head=head,source_sha256=hashes,script_sha256=sha(Path(__file__)),versions=versions(),cases=[CASES[i-1] for i in args.cases],speeds_mps=args.speeds,duration_s=args.duration,eval_start_s=args.eval_start,gui=args.gui,planning_baseline=EXPECTED_PLANNING,lipm_ms=args.lipm_ms,srbd=EXPECTED_SRBD,beta=1.,blend_nodes={str(ms):{str(gamma):[blend(k/(40//ms),gamma) for k in range(40//ms+1)] for _,gamma in CASES} for ms in args.lipm_ms},method='Native MuJoCo/BAM/SRBD; same weights and outer clock; fine-grid ZMP X uses native cubic; Y uses [0,gamma,1,1,1] at 10 ms, beta fixed at 1; exact fine jerk logged; common reference is 20 ms cubic interpolated; logging adds timing overhead')
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8');rows=[];events=[]
    import matplotlib
    matplotlib.use('Agg')
    for ms in args.lipm_ms:
        for v in args.speeds:
            for i in args.cases:
                case=CASES[i-1];folder=out/f'LIPM{ms}ms_{case[0]}_{round(v*1000)}mmps';folder.mkdir()
                print(f'\n[RUN] {folder.name}',flush=True)
                cmd=[sys.executable,str(Path(__file__).resolve()),'--child','--lipm-ms',str(ms),'--cases',str(i),'--speeds',str(v),'--duration',str(args.duration),'--eval-start',str(args.eval_start),'--out',str(folder)]
                if args.gui:cmd.append('--gui')
                with (folder/'run.log').open('w',encoding='utf-8') as log:
                    proc=subprocess.Popen(cmd,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',env={**os.environ,'PYTHONIOENCODING':'utf-8'})
                    for line in proc.stdout:log.write(line);log.flush();print(line,end='',flush=True)
                    rc=proc.wait()
                try:
                    row,ev,dat=analyze(folder,case,v,args.duration,args.eval_start,ms);row['returncode']=rc;row['analysis_status']='ok';events.extend(ev)
                    if rc:row['completed']=False;row['full_eval_window']=False
                    if dat is not None and not args.no_plots:
                        try:plot_case(folder,*dat)
                        except Exception: (folder/'plot_error.txt').write_text(traceback.format_exc(),encoding='utf-8')
                except Exception as exc:
                    (folder/'analysis_error.txt').write_text(traceback.format_exc(),encoding='utf-8');row=dict(case=case[0],lipm_ms=ms,vx_mmps=round(v*1000),beta=1.,gamma=case[1],q_vy=.08,q_avg_vy=0.,completed=False,full_eval_window=False,returncode=rc,analysis_status='error',stop=str(exc))
                rows.append(row);write_csv(out/'comparison.csv',rows);write_csv(out/'dsp_per_step.csv',events);write_csv(out/'paired_gamma.csv',paired_rows(rows))
                print('[RESULT]',row['case'],row['vx_mmps'],'completed=',row['completed'],'stop=',row['stop'],flush=True)
    require(check_source(ROOT)==hashes,'Source changed during test')
    if not args.no_plots:
        plot_comparison(out,rows)
        plot_blends(out,args.cases)
    print('Results:',out)

if __name__=='__main__':main()

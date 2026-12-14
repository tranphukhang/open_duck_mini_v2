"""V7 DSP load-transfer diagnostic; native bal05 + exact6_active, no source edits.
Run: python test_dsp_load_transfer.py --gui
The child records LIPM/ZMP preview and world resultant ZMP via read-only hooks.
Native controller timing includes small diagnostic overhead; not a benchmark.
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

def check_summary(j,v,duration):
    expected=dict(hz=50,vx_mps=v,dsp_ms=40,ssp_ms=160,height_mm=8,emf=.8,
        velocity_gain=2,qy=15,qvy=1,swing_lookahead=1,lipm_dt_s=.02,
        lipm_steps=40,lipm_horizon_s=.8,srbd_dt_s=.02,srbd_steps=10,srbd_horizon_s=.2)
    require(all(math.isclose(float(j[k]),x,rel_tol=0,abs_tol=1e-9) for k,x in expected.items()),"Unexpected native parameters")
    require(j['discretization']=='euler' and not j['split'] and j['ik_base']=='nominal',"Unexpected controller options")
    require(j['mpc_weight_profile']=='bal05' and j['lipm_weights']==dict(q_zmp=1.,q_vel=.08,r_jerk=1.5e-7)
        and j['srbd_q']==EXPECTED_SRBD['q'] and j['srbd_r_force']==.00015,"Effective weights differ from bal05")
    require(j['srbd_formulation']=='exact6_active','SRBD formulation mismatch')
    require(j['stop']=='completed' and abs(j['time_s']-duration)<TOL,"Incomplete run: "+j['stop'])
    require(j['control_samples']==round(duration/DT) and j['physics_samples']==round(duration/PHYS_DT),"Incomplete samples")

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
    require(not errors,'Source mismatch against a720365:\n  '+'\n  '.join(errors))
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


def child(root, folder, speed, duration, gui):
    """Read-only instrumentation, native simulation and native CSV output unchanged."""
    sys.path.insert(0,str(root))
    native=importlib.import_module('main copy.test_walking_controller')
    original=native.WalkingController; snapshot=native.physics_snapshot
    previews=[]; measured=[]
    class LoggedController(original):
        def compute_walking(self,state):
            o=super().compute_walking(state); p=o.preview
            # Command wrench at measured F origins and axes, transform to world.
            R=state.contact_rot; w=o.srbd.wrench_F
            ww=np.concatenate(((R@w[:,:3,None])[...,0],(R@w[:,3:,None])[...,0]),axis=1)
            z=float(self.data.geom_xpos[self.est.floor_id,2])
            zx,zy=resultant_zmp(state.contact_pos,ww,z)
            row=dict(t_start_s=float(p.time[0]),t_end_s=float(p.time[1]),step=int(p.step[0]),
                     stance=int(p.stance[0]),zmp_cmd_x=zx,zmp_cmd_y=zy,
                     srbd_ay_pred=float((o.srbd.states[1,7]-o.srbd.states[0,7])/(p.time[1]-p.time[0])))
            for j,tag in [(0,'k'),(1,'k1')]:
                for axis,k in [('x',0),('y',1)]:
                    row[f'zmp_ref_{axis}_{tag}']=float(p.zmp_ref[j,k]); row[f'zmp_lipm_{axis}_{tag}']=float(p.zmp[j,k])
                for axis,k in [('x',0),('y',1),('z',2)]:
                    row[f'com_ref_{axis}_{tag}']=float(p.com_pos[j,k]);row[f'com_acc_ref_{axis}_{tag}']=float(p.com_acc[j,k])
            previews.append(row)
            return o
    def logged_snapshot(model,data,est):
        out=snapshot(model,data,est)
        feet,wF,wE,loaded,count,cop=out
        z=float(data.geom_xpos[est.floor_id,2]); x,y=resultant_zmp(feet,wE,z)
        measured.append(dict(t_end_s=float(data.time),zmp_meas_x=x,zmp_meas_y=y))
        return out
    native.WalkingController=LoggedController;native.physics_snapshot=logged_snapshot
    old_argv=sys.argv[:]
    try:
        sys.argv=[native.__file__]+native_args(folder,speed,duration,gui);native.main()
    finally:
        native.WalkingController=original;native.physics_snapshot=snapshot;sys.argv=old_argv
        write_csv(folder/'preview_extra.csv',previews);write_csv(folder/'physics_extra.csv',measured)


def rms(x):return float(np.sqrt(np.mean(np.asarray(x)**2))) if len(x) else float('nan')
def mean(x):return float(np.mean(x)) if len(x) else float('nan')
def first_cross(t, flag, rising, center):
    # Report closest edge to expected time within caller's search window.
    ids=np.flatnonzero((~flag[:-1]&flag[1:]) if rising else (flag[:-1]&~flag[1:]))+1
    if not len(ids):return float('nan')
    return float((t[ids[np.argmin(abs(t[ids]-center))]]-center)*1000)


def analyze(folder, speed, duration, start, end, plots=True):
    j=json.loads(single(folder,'_summary.json').read_text(encoding='utf-8-sig'));check_summary(j,speed,duration)
    # Force Fz is vertical because commanded contact frames have world-aligned z.
    pk=['t_start_s','t_end_s','tick','step','plan_L','plan_R','load_L','load_R','count_L','count_R','com_y','tilt_deg']
    pk += [f'{p}_{s}_fz' for p in ('w_cmd_F','w_meas_at_cmdF') for s in SIDES]
    pk += [f'feet_{s}z' for s in SIDES]
    pk += [f'{p}_{s}_{q}' for p in ('tau_cmd','tau_actual','q','q_cmd','q_delayed') for s in SIDES for q in JOINTS]
    ck=['t_start_s','t_end_s','step','stance','plan_L','plan_R','com_ref_y','com_y','stance_pwm_cmd_sat_fraction','stance_angle_clip_fraction','stance_infeasible_fraction']+[f'feet_ref_{s}z' for s in SIDES]
    ek=['t_start_s','t_end_s','step','stance','zmp_cmd_y','srbd_ay_pred']+[f'{p}_y_{k}' for p in ('zmp_ref','zmp_lipm','com_ref','com_acc_ref') for k in ('k','k1')]
    p=read_csv(single(folder,'_physics.csv'),pk);c=read_csv(single(folder,'_control.csv'),ck)
    e=read_csv(folder/'preview_extra.csv',ek);m=read_csv(folder/'physics_extra.csv',['t_end_s','zmp_meas_y'])
    t=p['t_end_s'];ts=p['t_start_s'];n=len(t);dt=PHYS_DT
    require(n==round(duration/dt) and len(c['t_start_s'])==round(duration/DT),'Native sample counts mismatch')
    require(np.allclose(t-ts,dt,atol=1e-8,rtol=0) and np.allclose(ts[1:],t[:-1],atol=1e-8,rtol=0),'Physics clock mismatch')
    require(len(e['t_start_s'])==len(c['t_start_s']) and len(m['t_end_s'])==n,'Instrumentation sample counts mismatch')
    require(np.allclose(e['t_start_s'],c['t_start_s'],atol=1e-8,rtol=0) and np.allclose(e['t_end_s'],c['t_end_s'],atol=1e-8,rtol=0) and np.allclose(m['t_end_s'],t,atol=1e-8,rtol=0),'Instrumentation clock mismatch')
    require(np.array_equal(e['step'],c['step']) and np.array_equal(e['stance'],c['stance']),'Preview schedule mismatch')
    tick=p['tick'].astype(int);require(np.array_equal(p['tick'],tick) and tick.min()==0 and tick.max()<len(c['step']),'Invalid tick')
    require(np.all(ts>=c['t_start_s'][tick]-1e-8) and np.all(t<=c['t_end_s'][tick]+1e-8),'Tick interval mismatch')
    plan=np.column_stack([p['plan_'+s] for s in SIDES]).astype(bool)
    require(np.array_equal(plan,np.column_stack([c['plan_'+s][tick] for s in SIDES]).astype(bool)),'Contact mask mismatch')
    F=np.column_stack([p[f'w_meas_at_cmdF_{s}_fz'] for s in SIDES]);U=np.column_stack([p[f'w_cmd_F_{s}_fz'] for s in SIDES]);C=np.column_stack([p[f'count_{s}'] for s in SIDES])>0
    require(np.isfinite(F).all() and np.isfinite(U).all(),'Nonfinite force')
    require(np.array_equal(F>1,np.column_stack([p[f'load_{s}'] for s in SIDES]).astype(bool)),'Load threshold mismatch')
    a=np.clip((t-c['t_start_s'][tick])/DT,0,1)
    # Linear interpolation is for displaying the sampled reference, not re-integrating LIPM.
    def interp(prefix):return (1-a)*e[prefix+'_y_k'][tick]+a*e[prefix+'_y_k1'][tick]
    for k in ('zmp_ref','zmp_lipm','com_ref','com_acc_ref'):p[k+'_y']=interp(k)
    p['zmp_cmd_y']=e['zmp_cmd_y'][tick];p['zmp_meas_y']=m['zmp_meas_y'];p['srbd_ay_pred']=e['srbd_ay_pred'][tick]
    for s in SIDES:p[f'feet_ref_{s}z']=c[f'feet_ref_{s}z'][tick]
    p['stance']=c['stance'][tick]
    # Check interpolation at end of every control interval against native reference log.
    last=np.flatnonzero(np.r_[tick[1:]!=tick[:-1],True]);require(np.allclose(p['com_ref_y'][last],c['com_ref_y'][tick[last]],atol=1e-9,rtol=0),'CoM reference alignment mismatch')
    dsp=plan.all(1);evalmask=(ts>=start-1e-8)&(ts<end-1e-8)
    steps=np.unique(p['step'][dsp&evalmask]).astype(int); rows=[]; aligned=[]
    for step in steps:
        g=dsp&evalmask&(p['step']==step); ids=np.flatnonzero(g)
        if len(ids)!=round(.04/dt):continue # complete DSPs only
        t0=float(ts[ids[0]]);new=int(p['stance'][ids[0]]);old=1-new
        require(new in (0,1),'Invalid stance index')
        window=(ts>=t0-.08-1e-8)&(ts<t0+.14-1e-8)
        # Edge times: closest new-foot rising edge to planned touchdown, old-foot falling edge to planned liftoff.
        search_td=(t>=t0-.06-1e-8)&(t<=t0+.06+1e-8)
        search_lo=(t>=t0-.04-1e-8)&(t<=t0+.10+1e-8)
        # Use nearest edge within fixed windows; NaN if none (not silently classified).
        r=dict(vx_mmps=round(speed*1000),step=int(step),dsp_start_s=t0,new_stance=SIDES[new],old_stance=SIDES[old],dsp_ms=len(ids)*dt*1000,
               contact_both_ms=float(C[g].all(1).sum()*dt*1000),force_positive_both_ms=float((F[g]>0).all(1).sum()*dt*1000),load_both_ms=float((F[g]>1).all(1).sum()*dt*1000),
               cmd_both_gt1_ms=float((U[g]>1).all(1).sum()*dt*1000),
               cmd_on_no_contact_foot_ms=float(((U[g]>1)&~C[g]).sum()*dt*1000),cmd_on_unloaded_foot_ms=float(((U[g]>1)&(F[g]<=1)).sum()*dt*1000),
               fz_rmse_N=rms((U[g]-F[g]).ravel()),com_y_rmse_mm=1000*rms((p['com_y']-p['com_ref_y'])[g]),
               weak_meas_fz_mean_N=mean(F[g].min(1)),weak_meas_fz_max_N=float(F[g].min(1).max()),
               weak_cmd_fz_mean_N=mean(U[g].min(1)),weak_cmd_fz_min_N=float(U[g].min(1).min()),
               total_fz_cmd_mean_N=mean(U[g].sum(1)),total_fz_meas_mean_N=mean(F[g].sum(1)),
               stance_pwm_sat_mean=mean(c['stance_pwm_cmd_sat_fraction'][tick[g]]),stance_angle_clip_mean=mean(c['stance_angle_clip_fraction'][tick[g]]),stance_infeasible_mean=mean(c['stance_infeasible_fraction'][tick[g]]),
               zmp_cmd_meas_rmse_mm=1000*rms((p['zmp_cmd_y']-p['zmp_meas_y'])[g&np.isfinite(p['zmp_cmd_y'])&np.isfinite(p['zmp_meas_y'])]))
        for name,flag in [('contact',C),('positive',F>0),('load',F>1)]:
            r[f'touchdown_{name}_delay_ms']=first_cross(t[search_td],flag[search_td,new],True,t0)
            r[f'liftoff_{name}_delay_ms']=first_cross(t[search_lo],flag[search_lo,old],False,t0+.04)
        for name,side in [('new',new),('old',old)]:
            for half,sub in [('first',ids[:len(ids)//2]),('second',ids[len(ids)//2:])]:
                r[f'{name}_{half}_cmd_fz_N']=mean(U[sub,side]);r[f'{name}_{half}_meas_fz_N']=mean(F[sub,side])
            errors=np.column_stack([p[f'tau_actual_{SIDES[side]}_{q}']-p[f'tau_cmd_{SIDES[side]}_{q}'] for q in JOINTS]);r[f'{name}_stance_torque_rmse_Nm']=rms(errors[g].ravel())
            for target in ('q_cmd','q_delayed'):
                qerr=np.column_stack([p[f'q_{SIDES[side]}_{q}']-p[f'{target}_{SIDES[side]}_{q}'] for q in JOINTS]);r[f'{name}_{target}_rmse_deg']=float(np.rad2deg(rms(qerr[g].ravel())))
        rows.append(r)
        # Export high-rate transition data, consistently relabel old/new stance.
        for i in np.flatnonzero(window):
            rec=dict(vx_mmps=round(speed*1000),step=int(step),new_stance=SIDES[new],time_rel_ms=(t[i]-t0)*1000,plan_dsp=int(dsp[i]),
                     com_y_mm=1000*p['com_y'][i],com_ref_y_mm=1000*p['com_ref_y'][i],zmp_ref_y_mm=1000*p['zmp_ref_y'][i],zmp_lipm_y_mm=1000*p['zmp_lipm_y'][i],zmp_cmd_y_mm=1000*p['zmp_cmd_y'][i],zmp_meas_y_mm=1000*p['zmp_meas_y'][i],tilt_deg=p['tilt_deg'][i])
            for name,side in [('new',new),('old',old)]:
                s=SIDES[side];rec.update({f'{name}_plan':int(plan[i,side]),f'{name}_contact':int(C[i,side]),f'{name}_load':int(F[i,side]>1),f'{name}_fz_cmd_N':U[i,side],f'{name}_fz_meas_N':F[i,side],f'{name}_foot_z_mm':1000*p[f'feet_{s}z'][i],f'{name}_foot_ref_z_mm':1000*p[f'feet_ref_{s}z'][i]})
            aligned.append(rec)
    require(rows,'No complete DSP in evaluation interval')
    write_csv(folder/'transition_windows.csv',aligned)
    write_csv(folder/'dsp_steps.csv',rows)
    if plots:
        plot_transitions(folder,p,plan,C,F,U,rows)
    summary=dict(vx_mmps=round(speed*1000),dsp_steps=len(rows),total_dsp_ms=sum(r['dsp_ms'] for r in rows),walking_diagnostic_pass=j['walking_diagnostic_pass'],dx_mm=1000*j['dx_m'],cycle_rmse_mmps=1000*j['rmse_cycle_mean_vx_mps'],tilt_max_deg=j['max_tilt_deg'])
    for k in ('contact_both_ms','force_positive_both_ms','load_both_ms','cmd_both_gt1_ms','cmd_on_no_contact_foot_ms','cmd_on_unloaded_foot_ms','fz_rmse_N','com_y_rmse_mm','weak_meas_fz_mean_N','weak_cmd_fz_mean_N','new_first_cmd_fz_N','new_first_meas_fz_N','new_second_cmd_fz_N','new_second_meas_fz_N','old_first_cmd_fz_N','old_first_meas_fz_N','old_second_cmd_fz_N','old_second_meas_fz_N','new_stance_torque_rmse_Nm','old_stance_torque_rmse_Nm','total_fz_cmd_mean_N','total_fz_meas_mean_N','stance_pwm_sat_mean','stance_angle_clip_mean','stance_infeasible_mean','new_q_cmd_rmse_deg','old_q_cmd_rmse_deg','new_q_delayed_rmse_deg','old_q_delayed_rmse_deg'):
        summary[k+'_mean']=mean([r[k] for r in rows])
    for k in ('touchdown_contact_delay_ms','liftoff_contact_delay_ms','touchdown_load_delay_ms','liftoff_load_delay_ms'):
        vals=[r[k] for r in rows if np.isfinite(r[k])];summary[k+'_median']=float(np.median(vals)) if vals else float('nan');summary[k+'_observed']=len(vals)
    return summary,rows


def plot_transitions(folder,p,plan,C,F,U,rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    t=p['t_end_s'];ts=p['t_start_s']
    # One representative near the middle of the evaluated range for each direction.
    center=(rows[0]['dsp_start_s']+rows[-1]['dsp_start_s'])/2
    for new in SIDES:
        candidates=[r for r in rows if r['new_stance']==new]
        if not candidates:continue
        r=min(candidates,key=lambda r:abs(r['dsp_start_s']-center));t0=r['dsp_start_s']
        g=(ts>=t0-.08-1e-8)&(ts<t0+.14-1e-8);x=(t[g]-t0)*1000;old=r['old_stance']
        fig,ax=plt.subplots(7,1,figsize=(12,15),sharex=True,constrained_layout=True)
        for name,side,color in [('old',old,'tab:blue'),('new',new,'tab:orange')]:
            i=SIDES.index(side)
            off=0 if name=='old' else 2
            ax[0].step(x,plan[g,i].astype(int)+off,where='pre',ls='--',color=color,label=f'{side} planned')
            ax[0].step(x,C[g,i].astype(int)+off,where='pre',color=color,label=f'{side} contact count')
            ax[0].step(x,(F[g,i]>1).astype(int)+off,where='pre',ls=':',color=color,label=f'{side} load >1 N')
            ax[1].step(x,U[g,i],where='pre',ls='--',color=color,label=f'{side} command')
            ax[1].plot(x,F[g,i],color=color,label=f'{side} measured')
            ax[2].plot(x,1000*p[f'feet_{side}z'][g],color=color,label=f'{side} actual site')
            ax[2].step(x,1000*p[f'feet_ref_{side}z'][g],where='pre',ls='--',color=color,label=f'{side} nominal target')
        ax[0].set_yticks([0,1,2,3],['old OFF','old ON','new OFF','new ON']);ax[0].set_ylabel('Contact')
        ax[1].set_ylabel('Fz (N)');ax[2].set_ylabel('Foot site Z (mm)')
        ax[3].plot(x,1000*p['zmp_ref_y'][g],label='ZMP reference',ls='--');ax[3].plot(x,1000*p['zmp_lipm_y'][g],label='LIPM ZMP')
        ax[3].step(x,1000*p['zmp_cmd_y'][g],where='pre',label='SRBD wrench ZMP');ax[3].plot(x,1000*p['zmp_meas_y'][g],label='Measured wrench ZMP');ax[3].set_ylabel('World ZMP Y (mm)')
        ax[4].plot(x,1000*p['com_ref_y'][g],label='Reference',ls='--');ax[4].plot(x,1000*p['com_y'][g],label='Measured');ax[4].set_ylabel('CoM Y (mm)')
        ax[5].plot(x,p['com_acc_ref_y'][g],label='LIPM ref',ls='--');ax[5].step(x,p['srbd_ay_pred'][g],where='pre',label='SRBD one-step prediction');ax[5].set_ylabel('CoM ay (m/s²)')
        ax[6].plot(x,p['tilt_deg'][g],label='Base tilt');ax[6].set_ylabel('Tilt (deg)');ax[6].set_xlabel('Time from nominal DSP start (ms)')
        for a in ax:
            a.axvspan(0,40,color='0.85',alpha=.45,zorder=-10);a.axvline(0,color='0.5',lw=.7);a.axvline(40,color='0.5',lw=.7);a.grid(alpha=.2);a.legend(loc='upper right',ncol=2,fontsize=8)
        fig.suptitle(f'{r["vx_mmps"]} mm/s | step {r["step"]} | {old} → {new} | gray = nominal DSP')
        fig.savefig(folder/f'dsp_step_{r["step"]}_{new}_overview.png',dpi=150);plt.close(fig)
        fig,ax=plt.subplots(5,2,figsize=(13,13),sharex=True,constrained_layout=True)
        for col,side in enumerate((old,new)):
            i=SIDES.index(side);mask=plan[g,i]
            for q,a in zip(JOINTS,ax[:,col]):
                # Feedforward tau_cmd is only a valid target for planned stance joints.
                a.plot(x,np.where(mask,p[f'tau_actual_{side}_{q}'][g],np.nan),label='Actual stance torque')
                a.step(x,np.where(mask,p[f'tau_cmd_{side}_{q}'][g],np.nan),where='pre',ls='--',label='Command stance torque')
                a.axvspan(0,40,color='0.85',alpha=.45,zorder=-10);a.grid(alpha=.2);a.set_ylabel(f'{side} {q} (Nm)')
            ax[0,col].legend(fontsize=8);ax[-1,col].set_xlabel('Time from DSP start (ms)')
        fig.suptitle(f'{r["vx_mmps"]} mm/s | step {r["step"]} | torque comparison on planned stance only')
        fig.savefig(folder/f'dsp_step_{r["step"]}_{new}_torques.png',dpi=150);plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parent)
    parser.add_argument('--gui',action='store_true');parser.add_argument('--check',action='store_true')
    parser.add_argument('--duration',type=float,choices=(6.,16.),default=6.)
    parser.add_argument('--out',type=Path);parser.add_argument('--reanalyze',type=Path)
    parser.add_argument('--no-plot',action='store_true');parser.add_argument('--timeout',type=float,default=300.)
    parser.add_argument('--child',action='store_true',help=argparse.SUPPRESS);parser.add_argument('--speed',type=float,help=argparse.SUPPRESS)
    a=parser.parse_args();root=a.root.resolve()
    if a.child:
        require(a.out is not None and a.speed in (.02,.06),'Invalid internal child arguments')
        child(root,a.out.resolve(),a.speed,a.duration,a.gui);return 0
    if a.reanalyze:
        require(not a.check and a.out is None,'--reanalyze cannot be combined with --check/--out')
        out=a.reanalyze.resolve();info=json.loads((out/'manifest.json').read_text(encoding='utf-8'));require(info['reference_commit']==REV,'Unexpected reference commit');duration=float(info['duration_s'])
    else:
        hashes=check_source(root);print('CHECK PASS: source matches bal05 + exact6_active a720365 (LF/CRLF accepted).',flush=True)
        if a.check:return 0
        duration=a.duration;out=(a.out or root/'main copy'/'dsp_load_transfer_results'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')).resolve();out.mkdir(parents=True,exist_ok=False)
        git=subprocess.run(['git','rev-parse','HEAD'],cwd=root,capture_output=True,text=True).stdout.strip()
        info=dict(reference_commit=REV,git_head=git,source_sha256=hashes,script_sha256=sha(Path(__file__)),versions=versions(),planning=EXPECTED_PLANNING,srbd=EXPECTED_SRBD,duration_s=duration,gui=a.gui,eval_start_s=1.,eval_end_s=duration,method='Native controller, read-only runtime logging; no source edits; timing includes instrumentation overhead')
        (out/'manifest.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
    results=[];steps=[];failed=False
    for v in (.02,.06):
        folder=out/f'baseline_{v*1000:g}mmps';rec=dict(vx_mmps=round(v*1000),status='error')
        print(f'Baseline | vx={v:g} m/s | {duration:g} s',flush=True)
        try:
            if not a.reanalyze:
                require(check_source(root)==hashes,'Source changed before run');folder.mkdir()
                cmd=[sys.executable,str(Path(__file__).resolve()),'--child','--root',str(root),'--out',str(folder),'--speed',str(v),'--duration',str(duration)]
                if a.gui:cmd+=['--gui']
                with (folder/'run.log').open('w',encoding='utf-8') as log:
                    proc=subprocess.run(cmd,cwd=root,stdout=log,stderr=subprocess.STDOUT,timeout=a.timeout)
                require(proc.returncode==0,f'Child exited {proc.returncode}; inspect run.log');require(check_source(root)==hashes,'Source changed during run')
            summary,rr=analyze(folder,v,duration,1.,duration,not a.no_plot);rec.update(summary);rec['status']='ok';steps.extend(rr)
            print(f"  DSP mean (ms): count={summary['contact_both_ms_mean']:.2f}, load={summary['load_both_ms_mean']:.2f}, commanded both >1N={summary['cmd_both_gt1_ms_mean']:.2f}; Fz RMSE={summary['fz_rmse_N_mean']:.3f} N",flush=True)
            failed |= not summary['walking_diagnostic_pass']
        except Exception as exc:
            rec['error']=str(exc);failed=True;print('  FAILED:',exc,flush=True)
            if folder.is_dir():(folder/'analysis_error.log').write_text(traceback.format_exc(),encoding='utf-8')
        results.append(rec);write_csv(out/'comparison.csv',results);write_csv(out/'dsp_per_step.csv',steps)
    print('Results:',out,flush=True);return int(failed)

if __name__=='__main__':raise SystemExit(main())

"""V7 bal05 + exact6_active: A/B/C stance velocity compensation.
Run from repo root: python test_velocity_feedforward.py --gui
No source edits. TH1 LIPM k; TH2 actual/SRBD k; TH3 SRBD k+1.
"""
import os
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_key]='1'
import sys
sys.dont_write_bytecode=True
import argparse,csv,hashlib,importlib,inspect,textwrap,json,math,subprocess,traceback
from pathlib import Path
from datetime import datetime
from collections import Counter
from dataclasses import asdict
from importlib.metadata import version
import statistics as st
import numpy as np

REV='a7203653c6e2cb70366140fedd8f66ef76370293'
MODES=('lipm_k','actual_k','srbd_k1')
EXPRS={'lipm_k':'p.com_vel[0,0]','actual_k':'state.com_vel[0]','srbd_k1':'out.states[1,6]'}
DT=.02
STEP=.2
DSP=.04
SSP=.16
PHYS_DT=.0005
TOL=1e-7

EXPECTED_BLOBS = {'capture_point/actuator_cfg.py': '02afaad5d57a888ecac2da1a4e8203ea0d568276', 'capture_point/model_based/actuator_interface.py': 'd3ff0883277ba92557b04efa5fadd8da141f7451', 'main copy/__init__.py': '9258363881e6502374b6acf6c623e2eee5a518e8', 'main copy/analytical_ik.py': 'bb4c9acf821eec886a661def09d858ea3796a219', 'main copy/config.py': 'b29a49c485bdb589a421308e5c4ebda536759496', 'main copy/contact_constraints.py': '56a0324672d8c5b57518fcdecb0411e693b1c12a', 'main copy/contact_scheduler.py': '008ebf0cf1190e76cbd0c2c7f1073b802a146e44', 'main copy/dynamics_feedforward.py': 'db94f06bf1441f279db5d64585f6c79cc9396718', 'main copy/footstep_planner.py': '67d9bbbec8098b2cc2c288a78abcc3005c39e733', 'main copy/inverse_bam.py': '3a35dcda3c3639317534ddb4545c84dd5dc3629e', 'main copy/lipm_mpc.py': '27a18cdabbf24cbd4dd628f0802f324e81d277cc', 'main copy/motion_planner.py': 'ace943356efb9ab4a588da8efb37abe472ff6330', 'main copy/robot_geometry.py': 'bd9523ae03e4f1373168a0e4cc8de1387719c756', 'main copy/robot_kinematics.py': '6ab5151da620948acc868391ee0386e2b4d6b0ab', 'main copy/run.py': '307756ba5c92bfd2b5545ffd339106663e3b729a', 'main copy/srbd_model.py': 'f411d064a7a2fa11b048c7e1e2b8715ee3cb4886', 'main copy/srbd_mpc.py': '5c3207f6e3b9b3a3decbfe5350c0b8f88d0a57d5', 'main copy/standing_controller.py': '8adea9a370d481cc385cb7dde14de06a9f6e8b8b', 'main copy/standing_viewer.py': '79ddade1a0f9533beef550bf2cf40f1b5a544279', 'main copy/state_estimate.py': 'baffdbaea2d0ed2bef5fb701b1eb713720757481', 'main copy/swing_trajectory.py': 'f8054dd2d73944900909cdac4a4ac7b3df70ffea', 'main copy/test_standing_controller.py': '806ceaeb973aa0b3f5510d80751f3fad206222c8', 'main copy/test_walking_controller.py': 'bf87c2eff1ba178866e581acf951cc62108822e5', 'main copy/velocity_preview.py': 'a587cb90c1a58e1090dfefb06e1f2f8cd5d1daf6', 'main copy/virtual_work.py': 'c24c2d520f42ec418b90c659119a895afc63409e', 'main copy/walking_controller.py': '0dcc9cf01ec16cd0643d30ca7ab95dfe4a350600', 'main copy/zmp_generator.py': 'a816d93b8647468fc5ae81dcfe49d7c01ae34bf1', 'xmls/open_duck_mini_v7.xml': 'fa593e9f9a24c6e6b5d05a100c257b31d51bff6c', 'xmls/scene_flat_terrian_v7.xml': 'efc0483ca845af47d0da1e23005dbff227bfda55'}
EXPECTED_PLANNING = {'dt': 0.02, 'dsp': 0.04, 'ssp': 0.16, 'step_width': 0.130377, 'swing_height': 0.008, 'com_height': 0.18035, 'gravity': 9.81, 'lipm_dt': 0.02, 'lipm_horizon': 0.8, 'srbd_dt': 0.02, 'srbd_steps': 10, 'q_zmp': 1.0, 'q_vel': 0.08, 'r_jerk': 1.5e-07, 'max_vx': 0.06, 'ramp_duration': 0.8}
EXPECTED_SRBD = {'q': [500.0, 15.0, 350.0, 8.0, 5.0, 3.0, 4.0, 1.0, 2.0, 0.012, 0.015, 0.015, 0.0], 'r_force': 0.00015, 'mu': 0.6, 'point_cap': 15.0, 'foot_cap': 30.0, 'gravity': 9.81, 'discretization': 'euler', 'split_transitions': False, 'eps_abs': 1e-06, 'eps_rel': 1e-06, 'constraint_tol': 0.0001, 'max_iter': 10000}

def require(ok,msg):
    if not ok: raise ValueError(msg)

def dump_csv(path, rows):
    if not rows: return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=keys); w.writeheader(); w.writerows(rows)

def rms(xs): return math.sqrt(st.mean(x*x for x in xs)) if xs else None

def median(xs): return st.median(xs) if xs else None

def frac(n,d): return n/d if d else None

def control_metrics(path, ahead, duration):
    with path.open(newline='',encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
    require(len(rows)==round(duration/DT),'Incomplete control CSV')
    errors={axis:[] for axis in 'xyz'}; held_z=[]; end_z=[]; end_err=[]; last_cmd_gap=[]
    for i,r in enumerate(rows):
        t=float(r['t_start_s']); te=float(r['t_end_s'])
        require(abs(t-i*DT)<TOL and abs(te-t-DT)<TOL,'Control time mismatch')
        if t<1-TOL: continue
        flags=[int(r['plan_'+s]) for s in 'LR']
        if sum(flags)!=1: continue
        side='LR'[flags.index(0)]
        j=int(r['step']); end_step=abs(te-(j+1)*STEP)<TOL
        # Native log pairs measured t_(k+1) with held command at t_(k+ahead).
        # Align BOTH A/B cases to nominal reference t_(k+1), not to different times.
        if end_step:
            ref={a:float(r['landing_'+a]) for a in 'xyz'}
        elif ahead==1:
            ref={a:float(r['feet_ref_'+side+a]) for a in 'xyz'}
        else:
            require(i+1<len(rows),'Missing next nominal reference')
            nxt=rows[i+1]
            require(int(nxt['step'])==j and int(nxt['plan_'+side])==0,'Next reference phase mismatch')
            ref={a:float(nxt['feet_ref_'+side+a]) for a in 'xyz'}
        actual={a:float(r['feet_'+side+a]) for a in 'xyz'}
        for a in 'xyz': errors[a].append((actual[a]-ref[a])*1000)
        held_z.append((actual['z']-float(r['feet_ref_'+side+'z']))*1000)
        if end_step:
            end_z.append(actual['z']*1000); end_err.append((actual['z']-ref['z'])*1000)
            last_cmd_gap.append(math.sqrt(sum((float(r['feet_ref_'+side+a])-ref[a])**2 for a in 'xyz'))*1000)
    require(len(end_err)==round((duration-1)/STEP) and len(held_z)==round((duration-1)/STEP)*8,'Incomplete SSP reference data')
    return dict(swing_samples=len(held_z),swing_steps=len(end_err),
                swing_x_rmse_mm=rms(errors['x']),swing_y_rmse_mm=rms(errors['y']),swing_z_rmse_mm=rms(errors['z']),
                swing_xyz_rmse_mm=math.sqrt(sum(rms(errors[a])**2 for a in 'xyz')),
                held_target_z_rmse_mm=rms(held_z),end_ssp_z_mean_mm=st.mean(end_z),
                end_ssp_z_abs_error_mean_mm=st.mean(abs(x) for x in end_err),
                end_ssp_z_signed_error_mean_mm=st.mean(end_err),last_swing_cmd_landing_gap_mean_mm=st.mean(last_cmd_gap))

def first_run(seq, flag, start=0, count=4):
    run=0
    for i in range(start,len(seq)):
        run=run+1 if seq[i][1]==flag else 0
        if run==count: return i-count+1
    return None

def physics_metrics(path,duration,step_out):
    n=nd=ns=md=ms=both=outside=flight=0; fd=fs=0.; groups={}; prev=None
    with path.open(newline='',encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            t=float(r['t_start_s']); te=float(r['t_end_s']); j=int(r['step'])
            require(abs(te-t-PHYS_DT)<TOL and (prev is None or abs(t-prev)<TOL),'Physics clock mismatch')
            prev=te
            if t<1-TOL or t>=duration-TOL: continue
            p=tuple(int(r['plan_'+s]) for s in 'LR'); a=tuple(int(r['load_'+s]) for s in 'LR')
            fz=tuple(float(r['w_meas_at_cmdF_'+s+'_fz']) for s in 'LR')
            cmd=tuple(float(r['w_cmd_F_'+s+'_fz']) for s in 'LR')
            require(all(math.isfinite(x) for x in fz+cmd) and a==tuple(int(x>1) for x in fz),'Load threshold mismatch')
            e=sum((x-y)**2 for x,y in zip(fz,cmd)); n+=1; both+=int(all(a)); flight+=int(not any(a))
            g=groups.setdefault(j,[])
            g.append((te,p,a))
            if all(p): nd+=1; md+=int(p==a); fd+=e
            elif sum(p)==1: ns+=1; ms+=int(p==a); fs+=e; outside+=int(all(a))
            else: raise ValueError('Unexpected planned flight')
    require(n==round((duration-1)/PHYS_DT) and nd and ns,'Incomplete physics evaluation')
    require(all(len(g)==round(STEP/PHYS_DT) for g in groups.values()),'Incomplete step samples')
    overlaps=[]; delays=[]; events=[]
    for j,g in sorted(groups.items()):
        overlaps.append(sum(all(p) and all(a) for _,p,a in g)*PHYS_DT*1000)
        # Need a full following DSP for a common uncensored observation window.
        if j+1 not in groups: continue
        swing_masks={p for _,p,_ in g if sum(p)==1}
        require(len(swing_masks)==1,'SSP side changed within step')
        side=next(iter(swing_masks)).index(0)
        target=(j+1)*STEP; lift_ref=j*STEP+DSP
        seq=[(t,a[side]) for t,p,a in g]+[(t,a[side]) for t,p,a in groups[j+1] if all(p)]
        # Events use sample END time (load read after mj_step), 4 consecutive samples.
        # Search after beginning of step; already unloaded is left-censored.
        off=first_run(seq,0); on=first_run(seq,1,off+4) if off is not None else None
        row=dict(step=j,swing='LR'[side],planned_touchdown_s=target,
                 dsp_overlap_ms=overlaps[-1],liftoff_status='not_observed' if off is None else ('already_unloaded' if off==0 else 'observed'),
                 liftoff_delay_ms=(seq[off][0]-lift_ref)*1000 if off is not None and off>0 else None,
                 touchdown_status='no_liftoff' if off is None else ('not_by_next_dsp_end' if on is None else 'observed'),
                 touchdown_delay_ms=(seq[on][0]-target)*1000 if on is not None else None)
        if on is not None: delays.append(row['touchdown_delay_ms'])
        events.append(row)
    dump_csv(step_out,events)
    return dict(eval_physics_samples=n,dsp_match_1to6s=md/nd,ssp_match_1to6s=ms/ns,flight_fraction=flight/n,
                both_fraction=both/n,both_outside_dsp_fraction=outside/ns,median_dsp_overlap_ms=median(overlaps),
                rmse_fz_dsp_N=math.sqrt(fd/(2*nd)),rmse_fz_ssp_N=math.sqrt(fs/(2*ns)),
                event_steps=len(events),touchdown_observed_steps=len(delays),
                touchdown_no_liftoff_steps=sum(r['touchdown_status']=='no_liftoff' for r in events),
                touchdown_missing_by_dsp_end_steps=sum(r['touchdown_status']=='not_by_next_dsp_end' for r in events),
                touchdown_delay_median_ms=median(delays),touchdown_abs_delay_median_ms=median([abs(x) for x in delays]),
                touchdown_late_steps=sum(x>PHYS_DT*1000+1e-6 for x in delays),
                touchdown_early_steps=sum(x<-PHYS_DT*1000-1e-6 for x in delays))

def versions():
    out={}
    for n in ("mujoco","numpy","scipy","better-actuator-models","osqp"):
        try: out[n]=version(n)
        except Exception: out[n]="not found"
    return out

def qp_metrics(path,duration):
    with path.open(newline='',encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
    require(len(rows)==round(duration/DT),'Missing QP samples')
    status=Counter(r['qp_status'].strip().lower() for r in rows)
    require(set(status)<= {'solved','solved inaccurate'},'Unexpected solver status: '+str(status))
    violation=np.array([float(r['qp_violation']) for r in rows]); iterations=np.array([int(r['qp_iterations']) for r in rows])
    ctl=np.array([float(r['controller_ms']) for r in rows]); qp=np.array([float(r['qp_ms']) for r in rows]); slv=np.array([float(r['solver_ms']) for r in rows]);
    require(np.isfinite(np.r_[violation,ctl,qp,slv]).all() and np.min(violation)>=0 and np.max(violation)<=1e-4,'Invalid QP metrics')
    require(np.min(iterations)>0 and np.max(iterations)<=10000 and all(int(r['qp_nodes'])==10 for r in rows),'Unexpected horizon/iterations')
    require(np.min(np.r_[ctl,qp,slv])>=0,'Invalid timing')
    tail=[r for r in rows if float(r['t_start_s'])>=1-TOL]
    actual=np.array([float(r['vel_x']) for r in tail]); ref=np.array([float(r['vel_ref_x']) for r in tail]); ff=np.array([float(r['vx_ff_mps']) for r in tail]);
    require(np.isfinite(np.r_[actual,ref,ff]).all(),'Invalid CoM velocity')
    out=dict(qp_solved=status['solved'],qp_solved_inaccurate=status['solved inaccurate'],
        qp_max_violation=float(violation.max()),qp_iterations_p50=float(np.median(iterations)),
        qp_iterations_p95=float(np.percentile(iterations,95)),qp_iterations_max=int(iterations.max()),
        controller_over_10ms=int(np.sum(ctl>10)),controller_over_20ms=int(np.sum(ctl>20)),
        vx_actual_mean_mps=float(np.mean(actual)),vx_actual_min_mps=float(np.min(actual)),
        vx_actual_max_mps=float(np.max(actual)),vx_actual_negative_fraction=float(np.mean(actual<0)),
        vx_lipm_k1_rmse_mps=float(np.sqrt(np.mean((ref-actual)**2))),
        vx_ff_mean_mps=float(np.mean(ff)),max_abs_yaw_deg=max(abs(float(r['rpy_deg_yaw'])) for r in rows))
    for name,a in [('controller',ctl),('qp',qp),('solver',slv)]:
        for p in (50,95,99): out[f'{name}_p{p}_ms']=float(np.percentile(a,p))
        out[f'{name}_max_ms']=float(a.max())
    return out

def replace_once(source, old, new):
    require(source.count(old)==1, f'Expected exactly one source anchor: {old}')
    return source.replace(old,new,1)

def patch_function(fn, old, new):
    src=replace_once(textwrap.dedent(inspect.getsource(fn)),old,new)
    namespace={}
    exec(compile(src,inspect.getsourcefile(fn) or '<A/B>', 'exec'),fn.__globals__,namespace)
    return namespace[fn.__name__]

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

VELOCITY_ANCHOR='vx_ref=float(p.com_vel[0,0])'
LOG_ANCHOR="'vx_ff_mps':float(p.com_vel[0,0])"
JOINTS=tuple(f'{s}_{j}' for s in 'LR' for j in ('hip_yaw','hip_roll','hip_pitch','knee','ankle'))
SIGNS=(0,0,1,0,-1,0,0,-1,0,1)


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


def install_patches(wc,native,mode):
    original=wc.WalkingController.compute_walking
    expr=EXPRS[mode]
    if mode!='lipm_k':
        wc.WalkingController.compute_walking=patch_function(original,VELOCITY_ANCHOR,'vx_ref=float('+expr+')')
    # Native `s` is the state at interval start; `end`/vel_x is after physics.
    actual_expr=expr.replace('state.com_vel','s.com_vel')
    log=(f"'vx_ff_mps':float({actual_expr}),"
         "'vx_actual_k_mps':float(s.com_vel[0]),"
         "'vx_lipm_k_mps':float(p.com_vel[0,0]),"
         "'vx_lipm_k1_mps':float(p.com_vel[1,0]),"
         "'vx_srbd_k_mps':float(out.states[0,6]),"
         "'vx_srbd_k1_mps':float(out.states[1,6]),"
         f"'velocity_ff_source':{mode!r},"
         "'velocity_ff_scale':float(c.torque.velocity_gain*c.torque.b_e/c.torque.velocity_length)")
    native.run=patch_function(native.run,LOG_ANCHOR,log)


def worker(root,mode,v,duration,folder,gui,plot):
    check_source(root)
    sys.path.insert(0,str(root))
    wc=importlib.import_module('main copy.walking_controller')
    native=importlib.import_module('main copy.test_walking_controller')
    sr=importlib.import_module('main copy.srbd_mpc')
    pl=importlib.import_module('main copy.config').PlanningConfig()
    require(asdict(pl)==EXPECTED_PLANNING,'Unexpected planning parameters')
    cfg=asdict(sr.SRBDConfig()); cfg['q']=list(cfg['q'])
    require(cfg==EXPECTED_SRBD and sr.SRBDMPC.formulation=='exact6_active','Unexpected SRBD configuration')
    install_patches(wc,native,mode)
    sys.argv=[sys.argv[0],'--hz','50','--vx',str(v),'--duration',str(duration),
        '--dsp-ms','40','--ssp-ms','160','--height-mm','8','--emf','.8',
        '--velocity-gain','2','--qy','15','--qvy','1','--discretization','euler',
        '--ik-base','nominal','--swing-lookahead','1','--out',str(folder)]
    if gui: sys.argv+=['--gui','--view-speed','.5','--view-hold','1.5']
    if plot: sys.argv+=['--plot']
    native.main()


def velocity_metrics(path,mode,duration,out,plot=True):
    with path.open(newline='',encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
    require(len(rows)==round(duration/DT),'Incomplete control CSV')
    tail=[]; torque=[]; torque_errors=[]; prev=None
    selected={'lipm_k':'vx_lipm_k_mps','actual_k':'vx_actual_k_mps','srbd_k1':'vx_srbd_k1_mps'}[mode]
    keys=('vx_actual_k_mps','vel_x','vx_lipm_k_mps','vx_lipm_k1_mps','vx_srbd_k_mps','vx_srbd_k1_mps','vx_ff_mps','vx_command_mps','velocity_ff_scale')
    for i,r in enumerate(rows):
        t=float(r['t_start_s']); te=float(r['t_end_s']); v={k:float(r[k]) for k in keys}
        require(abs(t-i*DT)<TOL and abs(te-t-DT)<TOL,'Control clock mismatch')
        require(all(map(math.isfinite,v.values())),'Nonfinite velocity data')
        require(r['velocity_ff_source']==mode and math.isclose(v['vx_ff_mps'],v[selected],rel_tol=0,abs_tol=1e-12),'Wrong FF source')
        require(math.isclose(v['vx_actual_k_mps'],v['vx_srbd_k_mps'],rel_tol=0,abs_tol=1e-10),'SRBD initial state mismatch')
        if prev is not None:
            require(math.isclose(v['vx_actual_k_mps'],prev,rel_tol=0,abs_tol=1e-9),'Actual k / prior k+1 mismatch')
        prev=v['vel_x']; flags=[int(r['plan_'+s]) for s in 'LR']
        require(all(x in (0,1) for x in flags) and any(flags),'Invalid contact mask')
        require(v['velocity_ff_scale']>0,'Invalid FF scale')
        for j,name in enumerate(JOINTS):
            actual=float(r['tau_v_'+name]); expect=v['velocity_ff_scale']*v['vx_ff_mps']*SIGNS[j]*flags[j//5]
            require(math.isclose(actual,expect,rel_tol=1e-9,abs_tol=1e-10),'Velocity torque mismatch '+name)
            torque_errors.append(abs(actual-expect))
            if t>=1-TOL and flags[j//5]: torque.append(actual)
        if t>=1-TOL:
            tail.append(dict(t_start_s=t,t_end_s=te,**v))
    require(len(tail)==round((duration-1)/DT),'Incomplete velocity window')
    a={k:np.array([r[k] for r in tail]) for k in keys}
    y=a['vel_x']; result={}
    for label,key in [('actual_k','vx_actual_k_mps'),('actual_k1','vel_x'),('lipm_k','vx_lipm_k_mps'),('lipm_k1','vx_lipm_k1_mps'),('srbd_k1','vx_srbd_k1_mps'),('ff','vx_ff_mps')]:
        x=a[key]
        for m,val in [('mean',np.mean(x)),('rms',np.sqrt(np.mean(x*x))),('min',np.min(x)),('max',np.max(x)),('std',np.std(x))]: result[f'vx_{label}_{m}_mps']=float(val)
        result[f'vx_{label}_negative_fraction']=float(np.mean(x<0))
    # Aligned next-node comparisons, including persistence predictor actual(k).
    for label,key in [('lipm_k1','vx_lipm_k1_mps'),('srbd_k1','vx_srbd_k1_mps'),('hold_k','vx_actual_k_mps'),('ff','vx_ff_mps')]:
        x=a[key]; e=x-y
        result[f'{label}_vs_actual_k1_rmse_mps']=float(np.sqrt(np.mean(e*e)))
        result[f'{label}_vs_actual_k1_mae_mps']=float(np.mean(np.abs(e)))
        result[f'{label}_vs_actual_k1_bias_mps']=float(np.mean(e))
        result[f'{label}_vs_actual_k1_corr']=float(np.corrcoef(x,y)[0,1]) if np.std(x)>1e-12 and np.std(y)>1e-12 else None
    result.update(stance_velocity_ff_rms_Nm=rms(torque),stance_velocity_ff_peak_Nm=max(map(abs,torque)),
        velocity_ff_max_verification_error_Nm=max(torque_errors))
    dump_csv(out/'velocity_aligned.csv',tail)
    if plot:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        t=np.array([r['t_end_s'] for r in tail])
        fig,ax=plt.subplots(2,1,figsize=(11,7),sharex=True)
        for key,label in [('vel_x','Actual k+1'),('vx_lipm_k1_mps','LIPM k+1'),('vx_srbd_k1_mps','SRBD k+1'),('vx_actual_k_mps','Hold actual k')]:
            ax[0].plot(t,1000*a[key],label=label,lw=1)
        ax[1].plot(t,1000*a['vx_ff_mps'],label='Selected FF (applied at interval start)',lw=1)
        ax[1].plot(t,1000*a['vel_x'],label='Actual interval end',lw=1)
        ax[1].plot(t,1000*a['vx_command_mps'],'--',label='Command',lw=1)
        for z in ax: z.grid(alpha=.25); z.legend(ncol=2); z.set_ylabel('vx [mm/s]')
        ax[1].set_xlabel('Interval end time [s]'); fig.tight_layout(); fig.savefig(out/'velocity_aligned.png',dpi=150); plt.close(fig)
    return result


def analyze_case(folder,row,mode,v,duration,plot):
    files=list(folder.glob('*_summary.json')); require(len(files)==1,'Missing/ambiguous native summary')
    j=json.loads(files[0].read_text(encoding='utf-8')); row.update(j); check_summary(j,v,duration)
    stem=files[0].name.removesuffix('_summary.json'); ctl=folder/(stem+'_control.csv'); phy=folder/(stem+'_physics.csv')
    row.update(control_metrics(ctl,1,duration))
    row.update(qp_metrics(ctl,duration))
    row.update(velocity_metrics(ctl,mode,duration,folder,plot))
    pm=physics_metrics(phy,duration,folder/'step_events.csv')
    if duration==16.:
        for key in ('dsp_match_1to6s','ssp_match_1to6s'): pm[key.replace('1to6s','1to16s')]=pm.pop(key)
    row.update(pm)
    row.update(distance_abs_error_mm=1000*abs(j['dx_m']-j['request_m']),distance_signed_error_mm=1000*(j['dx_m']-j['request_m']),
        com_x_rmse_mm=1000*j['com_ref_rmse_m'][0],com_y_rmse_mm=1000*j['com_ref_rmse_m'][1],com_z_rmse_mm=1000*j['com_ref_rmse_m'][2],status='ok')
    return j


def deltas(rows):
    fields=('distance_abs_error_mm','rmse_vx_mps','rmse_cycle_mean_vx_mps','com_x_rmse_mm','com_y_rmse_mm','com_z_rmse_mm','max_tilt_deg','max_abs_yaw_deg','rmse_fz_N','stance_torque_rmse_Nm','ssp_match_1to6s','dsp_match_1to6s','ssp_match_1to16s','dsp_match_1to16s','flight_fraction','swing_xyz_rmse_mm','swing_z_rmse_mm','touchdown_abs_delay_median_ms','stance_velocity_ff_rms_Nm','stance_velocity_ff_peak_Nm','controller_p95_ms','controller_over_20ms','qp_p95_ms','qp_max_violation')
    out=[]
    for v in (.02,.06):
        base=next((r for r in rows if r['mode']=='lipm_k' and r['vx_mps']==v and r['status']=='ok'),None)
        if base is None: continue
        for r in rows:
            if r['mode']=='lipm_k' or r['vx_mps']!=v or r['status']!='ok': continue
            for k in fields:
                a,b=base.get(k),r.get(k)
                if a is None or b is None: continue
                out.append(dict(mode=r['mode'],vx_mps=v,metric=k,baseline=a,candidate=b,delta=b-a,delta_pct=100*(b-a)/abs(a) if abs(a)>1e-15 else None))
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--check',action='store_true'); p.add_argument('--dry-run',action='store_true')
    p.add_argument('--gui',action='store_true'); p.add_argument('--no-plot',action='store_true')
    p.add_argument('--duration',type=float,choices=(6.,16.),default=6.)
    p.add_argument('--out',type=Path); p.add_argument('--timeout',type=float,default=300.)
    p.add_argument('--reanalyze',type=Path,help='Read existing logs without rerunning simulations')
    p.add_argument('--worker',choices=MODES,help=argparse.SUPPRESS); p.add_argument('--worker-vx',type=float,choices=(.02,.06),help=argparse.SUPPRESS)
    a=p.parse_args(); root=a.root.resolve()
    if not math.isfinite(a.timeout) or a.timeout<=0: p.error('Positive timeout required')
    if a.worker:
        if a.out is None or a.worker_vx is None: p.error('Missing worker settings')
        worker(root,a.worker,a.worker_vx,a.duration,a.out,a.gui,not a.no_plot); return 0
    cases=[(mode,v) for v in (.02,.06) for mode in MODES]
    if a.reanalyze:
        if a.check or a.dry_run or a.out: p.error('--reanalyze is a separate operation')
        out=a.reanalyze.resolve(); info=json.loads((out/'manifest.json').read_text(encoding='utf-8'))
        require(info['reference_commit']==REV and info['expected_git_blobs']==EXPECTED_BLOBS and info['case_order']==[list(c) for c in cases],'Unexpected result manifest')
        duration=float(info['duration_s']); require(duration in (6.,16.),'Unexpected duration')
    else:
        hashes=check_source(root)
        print('CHECK PASS: source matches bal05 + exact6_active a720365 (LF/CRLF accepted).',flush=True)
        if a.check: return 0
        duration=a.duration; out=(a.out or root/'main copy'/'velocity_feedforward_results'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')).resolve()
        if not a.dry_run:
            out.mkdir(parents=True,exist_ok=False)
            git=subprocess.run(['git','rev-parse','HEAD'],cwd=root,capture_output=True,text=True).stdout.strip()
            info=dict(reference_commit=REV,git_head=git,expected_git_blobs=EXPECTED_BLOBS,source_sha256=hashes,script_sha256=sha(Path(__file__)),versions=versions(),python=sys.version,
                planning=EXPECTED_PLANNING,srbd=EXPECTED_SRBD,srbd_formulation='exact6_active',modes=list(MODES),case_order=cases,duration_s=duration,gui=a.gui,eval_start_s=1,threads=1,
                velocity_gain=2.,back_emf=.8,velocity_expressions=EXPRS,formula='tau_v=Kv*b_e/l_v*v*S (planned stance only)',time_alignment='actual k from state before control; actual k+1 from vel_x after physics; predictions all from solve at k',solver_mode='native OSQP; no fallback')
            (out/'manifest.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
    rows=[]; failed=False
    for mode,v in cases:
        folder=out/f'{mode}_{1000*v:g}mmps'
        row=dict(mode=mode,vx_mps=v,status='error',folder=folder.name)
        cmd=[sys.executable,str(Path(__file__).resolve()),'--root',str(root),'--worker',mode,'--worker-vx',str(v),'--duration',str(duration),'--out',str(folder)]
        if a.gui: cmd+=['--gui']
        if a.no_plot: cmd+=['--no-plot']
        print(f'{mode} | vx={v:g} m/s | {duration:g} s',flush=True)
        if a.dry_run: print(subprocess.list2cmdline(cmd)); continue
        try:
            if not a.reanalyze:
                folder.mkdir(); require(check_source(root)==hashes,'Source changed during test')
                with (folder/'run.log').open('w',encoding='utf-8') as log:
                    ret=subprocess.run(cmd,cwd=root,stdout=log,stderr=subprocess.STDOUT,timeout=a.timeout)
                require(ret.returncode==0,f'Worker exit {ret.returncode}; see run.log')
                require(check_source(root)==hashes,'Source changed during test')
            j=analyze_case(folder,row,mode,v,duration,not a.no_plot)
            if not j['walking_diagnostic_pass']: failed=True
            print(f"  completed | pass={j['walking_diagnostic_pass']} | dx={1000*j['dx_m']:.3f} mm | cycle RMSE={1000*j['rmse_cycle_mean_vx_mps']:.3f} mm/s | controller P95={row['controller_p95_ms']:.3f} ms | QP solved={row['qp_solved']}, inaccurate={row['qp_solved_inaccurate']}",flush=True)
        except Exception as e:
            row.update(status='error',error=str(e)); failed=True; print('  FAILED:',e,flush=True)
            if folder.is_dir(): (folder/'analysis_error.log').write_text(traceback.format_exc(),encoding='utf-8')
        rows.append(row)
        suffix='_recovered' if a.reanalyze else ''
        dump_csv(out/f'comparison{suffix}.csv',rows)
        d=deltas(rows)
        if d: dump_csv(out/f'paired_deltas{suffix}.csv',d)
    if not a.dry_run: print('Results:',out,flush=True)
    return int(failed)


if __name__=='__main__':
    raise SystemExit(main())

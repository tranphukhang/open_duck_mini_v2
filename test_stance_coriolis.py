"""TH3 stance Coriolis/centrifugal feedforward OFF, gravity ON. Optional TH1 A/B in main copy. No source edits."""
import argparse
import csv
import hashlib
import importlib
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import statistics as st
import subprocess
import sys
from datetime import datetime

DT=.02
STEP=.2
DSP=.04
SSP=.16
PHYS_DT=.0005
TOL=1e-7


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
    return dict(eval_physics_samples=n,dsp_match=md/nd,ssp_match=ms/ns,flight_fraction=flight/n,
                both_fraction=both/n,both_outside_dsp_fraction=outside/ns,median_dsp_overlap_ms=median(overlaps),
                rmse_fz_dsp_N=math.sqrt(fd/(2*nd)),rmse_fz_ssp_N=math.sqrt(fs/(2*ns)),
                event_steps=len(events),touchdown_observed_steps=len(delays),
                touchdown_no_liftoff_steps=sum(r['touchdown_status']=='no_liftoff' for r in events),
                touchdown_missing_by_dsp_end_steps=sum(r['touchdown_status']=='not_by_next_dsp_end' for r in events),
                touchdown_delay_median_ms=median(delays),touchdown_abs_delay_median_ms=median([abs(x) for x in delays]),
                touchdown_late_steps=sum(x>PHYS_DT*1000+1e-6 for x in delays),
                touchdown_early_steps=sum(x<-PHYS_DT*1000-1e-6 for x in delays))


def worker(a):
    """Patch only the stance feedforward result in this child process."""
    import numpy as np
    import mujoco as mj
    mod=importlib.import_module('main copy.dynamics_feedforward')
    original=mod.StanceTorqueController
    diagnostics=[]

    class CoriolisAblation(original):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.gravity_data=mj.MjData(self.model)
            self.checked=False

        def compute(self,data,state,wrench_F,active,**kwargs):
            ff=super().compute(data,state,wrench_F,active,**kwargs)
            scratch=self.gravity_data
            scratch.qpos[:]=data.qpos
            scratch.mocap_pos[:]=data.mocap_pos
            scratch.mocap_quat[:]=data.mocap_quat
            # Cross-check scratch state and bias at the actual velocity once.
            if not self.checked:
                scratch.qvel[:]=data.qvel
                mj.mj_fwdPosition(self.model,scratch)
                mj.mj_fwdVelocity(self.model,scratch)
                if not np.allclose(scratch.qfrc_bias,data.qfrc_bias,rtol=1e-8,atol=1e-8):
                    raise RuntimeError('Scratch bias disagrees with live bias')
                self.checked=True
            # Same q and gravity; zero generalized velocity (including base).
            scratch.qvel[:]=0.
            mj.mj_fwdPosition(self.model,scratch)
            mj.mj_fwdVelocity(self.model,scratch)
            gravity=np.where(ff.active_joints,scratch.qfrc_bias[self.kin.dof_ids],0.)
            coriolis=ff.bias-gravity
            require(np.allclose(ff.inertia,0.,atol=1e-12) and np.allclose(ff.passive_comp,0.,atol=1e-12),'Unexpected inertia or passive compensation in baseline')
            removed=coriolis if a.coriolis=='off' else np.zeros_like(coriolis)
            new_bias=ff.bias-removed
            new_tau=ff.tau_des-removed
            if not np.allclose(new_tau,new_bias+ff.inertia+ff.passive_comp+ff.contact_comp+ff.velocity_comp,atol=1e-10,rtol=1e-10):
                raise RuntimeError('Torque decomposition mismatch')
            if not np.isfinite(np.r_[gravity,coriolis,new_tau]).all():
                raise RuntimeError('Nonfinite gravity decomposition')
            row={'time_s':float(data.time),'coriolis_mode':a.coriolis}
            for j,active_joint in enumerate(ff.active_joints):
                if not active_joint: continue
                diagnostics.append(dict(row,joint_index=j,gravity_Nm=float(gravity[j]),
                    coriolis_Nm=float(coriolis[j]),contact_Nm=float(ff.contact_comp[j]),
                    velocity_Nm=float(ff.velocity_comp[j]),removed_Nm=float(removed[j]),
                    tau_before_Nm=float(ff.tau_des[j]),tau_after_Nm=float(new_tau[j])))
            # Preserve the physical floating-base residual; only joint FF changes.
            if a.coriolis=='off' and not np.allclose(new_bias,gravity,atol=1e-10,rtol=1e-10):
                raise RuntimeError('Gravity-only bias mismatch')
            return ff if a.coriolis=='on' else replace(ff,bias=new_bias,tau_des=new_tau)

    mod.StanceTorqueController=CoriolisAblation
    w=importlib.import_module('main copy.test_walking_controller')
    sys.argv=[str(Path(__file__).resolve()),'--hz','50','--vx',str(a.vx[0]),
              '--duration',str(a.duration),'--dsp-ms','40','--ssp-ms','160','--height-mm','8',
              '--emf','.8','--velocity-gain','2','--qy','15','--qvy','1','--discretization','euler',
              '--ik-base','nominal','--swing-lookahead','1','--out',str(a.out),'--plot']
    if not a.headless: sys.argv+=['--gui','--view-speed',str(a.view_speed),'--view-hold',str(a.view_hold)]
    print('Stance gravity feedforward: on | Coriolis feedforward:',a.coriolis,flush=True)
    try:
        w.main()
    finally:
        dump_csv(a.out/'coriolis_components.csv',diagnostics)


def coriolis_metrics(path,mode,duration):
    with path.open(newline='',encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
    rows=[r for r in rows if 1-TOL<=float(r['time_s'])<duration-TOL]
    expected=round((duration-1)/STEP)*((2*10)+(8*5))
    require(len(rows)==expected,'Missing gravity diagnostic rows')
    keys=['gravity_Nm','coriolis_Nm','contact_Nm','velocity_Nm','removed_Nm','tau_before_Nm','tau_after_Nm']
    out={}
    for k in keys:
        vals=[float(r[k]) for r in rows]
        require(all(math.isfinite(x) for x in vals),'Nonfinite torque diagnostic')
        out[k.replace('_Nm','_rms_Nm')]=rms(vals)
        out[k.replace('_Nm','_peak_Nm')]=max(map(abs,vals))
    for r in rows:
        require(r['coriolis_mode']==mode,'Wrong ablation mode')
        g=float(r['coriolis_Nm']); removed=float(r['removed_Nm'])
        require(abs(removed-(g if mode=='off' else 0.))<1e-9 and abs(float(r['tau_before_Nm'])-removed-float(r['tau_after_Nm']))<1e-9,'Coriolis removal mismatch')
        expected_tau=float(r['gravity_Nm'])+float(r['contact_Nm'])+float(r['velocity_Nm'])+(g if mode=='on' else 0.)
        require(abs(expected_tau-float(r['tau_after_Nm']))<1e-9,'Gravity/contact/velocity retention mismatch')
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--vx',type=float,nargs='+',default=[.02,.06]); p.add_argument('--duration',type=float,default=6.)
    p.add_argument('--headless',action='store_true'); p.add_argument('--view-speed',type=float,default=.5)
    p.add_argument('--view-hold',type=float,default=3.); p.add_argument('--out',type=Path); p.add_argument('--dry-run',action='store_true')
    p.add_argument('--timeout',type=float,default=300.)
    p.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    p.add_argument('--compare',action='store_true',help='Also rerun TH1 baseline (gravity and Coriolis ON)')
    p.add_argument('--coriolis',choices=['on','off'],default='off',help=argparse.SUPPRESS)
    a=p.parse_args(); root=Path(__file__).resolve().parent; src=root/'main copy'
    if not (src/'run.py').is_file(): p.error('Place script in repo root')
    if not a.vx or len(set(a.vx))!=len(a.vx) or any(not math.isfinite(v) or not 0<v<=.06 for v in a.vx): p.error('Use distinct vx in (0, .06]')
    if not math.isfinite(a.duration) or a.duration<2 or abs(a.duration/STEP-round(a.duration/STEP))>TOL: p.error('Duration >=2 s and multiple of .2 s')
    if not all(math.isfinite(x) for x in (a.view_speed,a.view_hold,a.timeout)) or a.view_speed<=0 or a.view_hold<0 or a.timeout<=0: p.error('Invalid timing options')
    if a.worker:
        if a.out is None or len(a.vx)!=1: p.error('Invalid child arguments')
        worker(a); return 0
    out=(a.out or src/'coriolis_ff_results'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')).resolve()
    modes=('on','off') if a.compare else ('off',)
    source_names=['config.py','swing_trajectory.py','walking_controller.py','test_walking_controller.py','dynamics_feedforward.py','inverse_bam.py','standing_controller.py']
    snapshot={name:(src/name).read_bytes() for name in source_names}
    if not a.dry_run:
        out.mkdir(parents=True,exist_ok=False)
        for name,b in snapshot.items(): (out/('snapshot_'+name)).write_bytes(b)
        git=subprocess.run(['git','rev-parse','HEAD'],cwd=root,capture_output=True,text=True)
        (out/'manifest.json').write_text(json.dumps(dict(commit=git.stdout.strip() if git.returncode==0 else None,
            sha256={k:hashlib.sha256(b).hexdigest() for k,b in snapshot.items()},vx=a.vx,duration=a.duration,gui=not a.headless,
            view_speed=a.view_speed,view_hold=a.view_hold,eval_start_s=1,lookahead=1,gravity_mode="on",coriolis_modes=list(modes),touchdown_debounce_samples=4,
            note="Gravity always retained; only Coriolis/centrifugal bias is optionally removed. Scratch gravity computation and diagnostics are included in timing."),indent=2))
    rows=[]; env=os.environ.copy(); failed=False
    for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'): env[key]='1'
    for v in a.vx:
        for mode in modes:
            folder=out/f'coriolis_{mode}_{v*1000:g}mmps'
            cmd=[sys.executable,str(Path(__file__).resolve()),'--worker','--coriolis',mode,'--vx',str(v),'--duration',str(a.duration),'--out',str(folder),'--view-speed',str(a.view_speed),'--view-hold',str(a.view_hold)]
            if a.headless: cmd.append('--headless')
            print(f'\n[CORIOLIS {mode.upper()} | GRAVITY ON] vx={v:g} m/s',flush=True)
            if a.dry_run: print(subprocess.list2cmdline(cmd)); continue
            folder.mkdir(); row=dict(gravity_ff="on",coriolis_ff=mode,vx_mps=v,status='error',folder=str(folder))
            try:
                require(all((src/k).read_bytes()==b for k,b in snapshot.items()),'Source changed during sweep')
                with (folder/'run.log').open('w',encoding='utf-8') as f:
                    ret=subprocess.run(cmd,cwd=root,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=max(a.timeout,a.duration/a.view_speed+a.view_hold+60) if not a.headless else a.timeout)
                require(ret.returncode==0,f'Process exit {ret.returncode}; see run.log')
                files=list(folder.glob('*_summary.json')); require(len(files)==1,'Missing/ambiguous summary')
                j=json.loads(files[0].read_text(encoding='utf-8')); row.update(j)
                expected=dict(hz=50,vx_mps=v,dsp_ms=40,ssp_ms=160,height_mm=8,lipm_dt_s=.02,lipm_steps=40,lipm_horizon_s=.8,srbd_dt_s=.02,srbd_steps=10,srbd_horizon_s=.2,swing_lookahead=1,emf=.8,velocity_gain=2,qy=15,qvy=1)
                require(all(math.isclose(float(j[k]),x,abs_tol=1e-9) for k,x in expected.items()) and j['gui']==(not a.headless) and j['ik_base']=='nominal' and j['discretization']=='euler' and not j['split'],'Baseline mismatch')
                if j['stop']!='completed' or abs(j['time_s']-a.duration)>=TOL:
                    row['status']='incomplete'; raise ValueError('Incomplete simulation: '+j['stop'])
                stem=files[0].name.removesuffix('_summary.json')
                row.update(control_metrics(folder/(stem+'_control.csv'),1,a.duration))
                row.update(coriolis_metrics(folder/'coriolis_components.csv',mode,a.duration))
                row.update(physics_metrics(folder/(stem+'_physics.csv'),a.duration,folder/'step_events.csv'))
                row['distance_rel_error']=abs(j['dx_m']-j['request_m'])/abs(j['request_m']); row['status']='ok'
                print(f"DSP={row['dsp_match']:.2%} SSP={row['ssp_match']:.2%} swing Z RMSE={row['swing_z_rmse_mm']:.3f} mm; touchdown observed {row['touchdown_observed_steps']}/{row['event_steps']}",flush=True)
            except (OSError,ValueError,KeyError,TypeError,RuntimeError,subprocess.TimeoutExpired) as e:
                row['error']=str(e); failed=True; print('FAILED:',e,flush=True)
            rows.append(row); dump_csv(out/'comparison.csv',rows)
    if a.dry_run: return 0
    pairs=[]
    keys=['gravity_rms_Nm','gravity_peak_Nm','coriolis_rms_Nm','coriolis_peak_Nm','contact_rms_Nm','velocity_rms_Nm','removed_rms_Nm','tau_after_rms_Nm','stance_torque_rmse_Nm','swing_z_rmse_mm','swing_xyz_rmse_mm','end_ssp_z_abs_error_mean_mm','last_swing_cmd_landing_gap_mean_mm','dsp_match','ssp_match','median_dsp_overlap_ms','touchdown_observed_steps','touchdown_abs_delay_median_ms','touchdown_missing_by_dsp_end_steps','rmse_vx_mps','rmse_cycle_mean_vx_mps','distance_rel_error','max_tilt_deg','rmse_fz_N','controller_p95_ms']
    for v in a.vx:
        rr=[r for r in rows if r['vx_mps']==v and r['status']=='ok']
        if len(rr)!=2: continue
        x=next(r for r in rr if r['coriolis_ff']=='on'); y=next(r for r in rr if r['coriolis_ff']=='off')
        for key in keys:
            z0,z1=x.get(key),y.get(key)
            pairs.append(dict(vx_mps=v,metric=key,coriolis_on=z0,coriolis_off=z1,delta_off_minus_on=z1-z0 if z0 is not None and z1 is not None else None))
    dump_csv(out/'paired_metrics.csv',pairs)
    print('\nResults:',out,flush=True); return int(failed)

if __name__=='__main__': raise SystemExit(main())

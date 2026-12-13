"""A/B swing Z profile on gravity-compensated baseline 77ae733. No source edits."""
import argparse
import csv
import hashlib
import importlib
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
    return dict(eval_physics_samples=n,dsp_match_1to6s=md/nd,ssp_match_1to6s=ms/ns,flight_fraction=flight/n,
                both_fraction=both/n,both_outside_dsp_fraction=outside/ns,median_dsp_overlap_ms=median(overlaps),
                rmse_fz_dsp_N=math.sqrt(fd/(2*nd)),rmse_fz_ssp_N=math.sqrt(fs/(2*ns)),
                event_steps=len(events),touchdown_observed_steps=len(delays),
                touchdown_no_liftoff_steps=sum(r['touchdown_status']=='no_liftoff' for r in events),
                touchdown_missing_by_dsp_end_steps=sum(r['touchdown_status']=='not_by_next_dsp_end' for r in events),
                touchdown_delay_median_ms=median(delays),touchdown_abs_delay_median_ms=median([abs(x) for x in delays]),
                touchdown_late_steps=sum(x>PHYS_DT*1000+1e-6 for x in delays),
                touchdown_early_steps=sum(x<-PHYS_DT*1000-1e-6 for x in delays))



def poly6_class(base):
    class Poly6(base):
        def sample(self, t):
            p, v, a = super().sample(t)  # preserve XY exactly
            T = self.duration
            s = min(1., max(0., float(t) / T))
            h = self.height
            # Quintic endpoint-height interpolation: handles tiny non-flat
            # home offsets without losing zero endpoint Z velocity/acceleration.
            dz = self.end[2] - self.start[2]
            b = 10*s**3 - 15*s**4 + 6*s**5
            db = 30*s**2*(1-s)**2
            ddb = 60*s*(1-s)*(1-2*s)
            p[2] = self.start[2] + dz*b + 64*h*s**3*(1-s)**3
            v[2] = (dz*db + 192*h*s**2*(1-s)**2*(1-2*s))/T
            a[2] = (dz*ddb + 384*h*s*(1-s)*(1-5*s+5*s*s))/T**2
            if t < 0 or t > T:
                v[2] = a[2] = 0.
            return p, v, a
    return Poly6


def install(shape):
    tr = importlib.import_module('main copy.swing_trajectory')
    if shape == 'poly6':
        tr.SwingTrajectory = poly6_class(tr.SwingTrajectory)
    # Footstep planner may already hold an imported reference.
    fp = importlib.import_module('main copy.footstep_planner')
    fp.SwingTrajectory = tr.SwingTrajectory
    return tr.SwingTrajectory


def worker(shape, args):
    require(shape in ('bezier','poly6'),'Invalid profile')
    install(shape)
    native=importlib.import_module('main copy.test_walking_controller')
    sys.argv=[sys.argv[0],*args]
    native.main()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gui',action='store_true'); p.add_argument('--dry-run',action='store_true')
    p.add_argument('--compact',action='store_true',help='Remove physics CSV only after successful detailed analysis')
    p.add_argument('--out',type=Path); p.add_argument('--timeout',type=float,default=300.)
    a=p.parse_args(); root=Path(__file__).resolve().parent; src=root/'main copy'
    names=['config.py','walking_controller.py','dynamics_feedforward.py','inverse_bam.py','standing_controller.py','test_walking_controller.py','srbd_mpc.py','srbd_model.py','swing_trajectory.py','motion_planner.py','footstep_planner.py','test_standing_controller.py','run.py']
    if not all((src/n).is_file() for n in names): p.error('Place script in repo root with current main copy sources')
    if b'# Swing gravity compensation (A/B validated, gain = 1).' not in (src/'walking_controller.py').read_bytes(): p.error('Swing gravity baseline missing; use commit 77ae733 or its unchanged successor')
    if not math.isfinite(a.timeout) or a.timeout<=0: p.error('Invalid timeout')
    snap={n:(src/n).read_bytes() for n in names}
    out=(a.out or src/'swing_poly6_gravity_results'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')).resolve()
    if not a.dry_run:
        out.mkdir(parents=True,exist_ok=False)
        git=subprocess.run(['git','rev-parse','HEAD'],cwd=root,capture_output=True,text=True)
        (out/'manifest.json').write_text(json.dumps(dict(commit=git.stdout.strip(),sha256={k:hashlib.sha256(b).hexdigest() for k,b in snap.items()},swing_gravity_gain=1,shape=['bezier','poly6'],vx=[.02,.06],duration_s=6,eval_start_s=1,gui=a.gui,compact=a.compact,gravity_source='stance gravity scratch at measured q, zero velocity',formula='q_IK + G_sw / kp in both cases; only Z trajectory changes; no swing EMF compensation',poly6_z='z0 + (z1-z0)*(10*s**3-15*s**4+6*s**5) + 64*h*s**3*(1-s)**3'),indent=2),encoding='utf-8')
    rows=[]; failed=False; env=os.environ.copy()
    for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): env[k]='1'
    for shape in ('bezier','poly6'):
        for v in (.02,.06):
            folder=out/f'{shape}_{v*1000:g}mmps'
            cmd=[sys.executable,str(Path(__file__).resolve()),'--worker',shape,'--hz','50','--vx',str(v),'--duration','6','--dsp-ms','40','--ssp-ms','160','--height-mm','8','--emf','.8','--velocity-gain','2','--qy','15','--qvy','1','--discretization','euler','--ik-base','nominal','--swing-lookahead','1','--plot','--out',str(folder)]
            if a.gui: cmd+=['--gui','--view-speed','.5','--view-hold','3']
            print(f'Z={shape}, swing gravity=1, vx={v:g}',flush=True)
            if a.dry_run: print(subprocess.list2cmdline(cmd)); continue
            folder.mkdir(); row=dict(shape=shape,swing_gravity_gain=1,vx_mps=v,status='error',folder=folder.name)
            try:
                require(all((src/n).read_bytes()==b for n,b in snap.items()),'Source changed during test')
                with (folder/'run.log').open('w',encoding='utf-8') as log:
                    ret=subprocess.run(cmd,cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=a.timeout)
                require(ret.returncode==0,f'Process exit {ret.returncode}; see run.log')
                files=list(folder.glob('*_summary.json')); require(len(files)==1,'Missing/ambiguous summary')
                j=json.loads(files[0].read_text(encoding='utf-8')); row.update(j)
                expected=dict(hz=50,vx_mps=v,dsp_ms=40,ssp_ms=160,height_mm=8,lipm_dt_s=.02,lipm_steps=40,lipm_horizon_s=.8,srbd_dt_s=.02,srbd_steps=10,srbd_horizon_s=.2,swing_lookahead=1,emf=.8,velocity_gain=2,qy=15,qvy=1)
                require(all(math.isclose(float(j[k]),x,abs_tol=1e-9) for k,x in expected.items()) and j['ik_base']=='nominal' and j['discretization']=='euler' and not j['split'],'Baseline mismatch')
                row['status']='incomplete'
                require(j['stop']=='completed' and abs(j['time_s']-6)<TOL,'Incomplete simulation: '+j['stop'])
                stem=files[0].name.removesuffix('_summary.json'); phy=folder/(stem+'_physics.csv')
                row.update(control_metrics(folder/(stem+'_control.csv'),1,6))
                row.update(physics_metrics(phy,6,folder/'step_events.csv'))
                row.update(distance_rel_error=abs(j['dx_m']-j['request_m'])/abs(j['request_m']),status='ok')
                if a.compact: phy.unlink()
                print(f"  {j['stop']} | pass={j['walking_diagnostic_pass']} | swing Z RMSE={row['swing_z_rmse_mm']:.3f} mm | XYZ RMSE={row['swing_xyz_rmse_mm']:.3f} mm | touchdown={row['touchdown_delay_median_ms']} ms",flush=True)
            except (OSError,ValueError,KeyError,TypeError,RuntimeError,subprocess.TimeoutExpired) as e:
                row['error']=str(e); failed=True; print('  FAILED:',e,flush=True)
            rows.append(row); dump_csv(out/'comparison.csv',rows)
    if a.dry_run: return 0
    print('Results:',out,flush=True); return int(failed)

if __name__=='__main__':
    if len(sys.argv)>2 and sys.argv[1]=='--worker': worker(sys.argv[2],sys.argv[3:])
    else: raise SystemExit(main())

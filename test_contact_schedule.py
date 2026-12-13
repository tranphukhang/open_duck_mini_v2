#!/usr/bin/env python3
"""Sweep DSP/SSP on main copy only. Run from repository root.
No source modifications; standard-library orchestration, current environment runs MuJoCo.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import statistics as st
import subprocess
import sys
from datetime import datetime

CASES = [('TH1', 40, 160), ('TH2', 20, 180), ('TH3', 60, 140), ('TH4', 80, 120)]
MPC_KEYS = ('lipm_dt_s', 'lipm_steps', 'lipm_horizon_s', 'srbd_dt_s', 'srbd_steps', 'srbd_horizon_s')


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def ratio(n, d):
    return n/d if d else None


def physics_metrics(path, duration):
    # Same definitions as report: loads >1 N; physics samples at interval start.
    # CSV Fz is expressed in the command contact frame, whose z is floor normal.
    n = nd = ns = md = ms = both = flight = outside = 0
    fz2d = fz2s = peak = 0.0
    overlaps = {}
    dt = None
    with path.open(newline='', encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            t = float(r['t_start_s']); h = float(r['t_end_s'])-t
            if t < 1-1e-8 or t >= duration-1e-8:
                continue
            if dt is None: dt = h
            if not math.isclose(h, dt, abs_tol=1e-8):
                raise ValueError('Nonuniform physics sampling')
            p = tuple(int(r['plan_'+s]) for s in 'LR')
            a = tuple(int(r['load_'+s]) for s in 'LR')
            fz = [float(r['w_meas_at_cmdF_'+s+'_fz']) for s in 'LR']
            cmd = [float(r['w_cmd_F_'+s+'_fz']) for s in 'LR']
            if not all(map(math.isfinite, fz+cmd)) or any(a[i] != int(fz[i]>1) for i in range(2)):
                raise ValueError('Invalid force data or load threshold mismatch')
            e2 = sum((x-y)**2 for x,y in zip(fz,cmd))
            n += 1; both += int(all(a)); flight += int(not any(a)); peak = max(peak,*fz)
            j = int(r['step']); o = overlaps.setdefault(j,[0,0,0])
            o[0] += 1; o[1] += int(all(a)); o[2] += int(all(p) and all(a))
            if all(p):
                nd += 1; md += int(a==p); fz2d += e2
            elif sum(p)==1:
                ns += 1; ms += int(a==p); fz2s += e2; outside += int(all(a))
            else:
                raise ValueError('Unexpected planned flight')
    if not n or not nd or not ns:
        raise ValueError('No complete evaluation window / missing DSP or SSP')
    expected = round((duration-1)/dt)
    if n != expected:
        raise ValueError(f'Incomplete physics samples: {n}/{expected}')
    step_n = round(.2/dt)
    complete = [o for o in overlaps.values() if o[0]==step_n]
    if not complete:
        raise ValueError('No full step in evaluation window')
    return dict(eval_samples=n, physics_dt_ms=dt*1000, dsp_match=md/nd, ssp_match=ms/ns,
                both_fraction=both/n, flight_fraction=flight/n, both_outside_dsp_fraction=outside/ns,
                median_both_ms=st.median(o[1]*dt*1000 for o in complete),
                median_both_in_dsp_ms=st.median(o[2]*dt*1000 for o in complete),
                rmse_fz_dsp_N=math.sqrt(fz2d/(2*nd)), rmse_fz_ssp_N=math.sqrt(fz2s/(2*ns)), peak_fz_N=peak)


def aggregate(rows, velocities):
    out=[]
    for case,d,s in CASES:
        rr=[r for r in rows if r['case']==case]
        ok=[r for r in rr if r['status']=='ok']
        a=dict(case=case,dsp_ms=d,ssp_ms=s,valid_runs=len(ok),expected_runs=len(velocities),
               eligible=False, contact_screen=False)
        if len(ok)==len(velocities):
            a.update(min_dsp_match=min(r['dsp_match'] for r in ok),
                     min_ssp_match=min(r['ssp_match'] for r in ok),
                     mean_balanced_match=st.mean((r['dsp_match']+r['ssp_match'])/2 for r in ok),
                     min_median_both_in_dsp_ms=min(r['median_both_in_dsp_ms'] for r in ok),
                     max_flight_fraction=max(r['flight_fraction'] for r in ok),
                     mean_distance_rel_error=st.mean(r['distance_rel_error'] for r in ok),
                     mean_cycle_vx_rmse_mps=st.mean(r['rmse_cycle_mean_vx_mps'] for r in ok),
                     max_tilt_deg=max(r['max_tilt_deg'] for r in ok),
                     mean_rmse_fz_dsp_N=st.mean(r['rmse_fz_dsp_N'] for r in ok),
                     max_controller_p95_ms=max(r['controller_p95_ms'] for r in ok),
                     max_overrun_fraction=max(r['overrun_fraction'] for r in ok),
                     all_walk_pass=all(r['walking_diagnostic_pass'] for r in ok))
            # Exploratory gates only, not physical validation standards.
            a['eligible']=a['all_walk_pass'] and a['min_ssp_match']>=.80 and a['max_flight_fraction']<=.01
            a['contact_screen']=a['eligible'] and a['min_dsp_match']>=.50 and a['min_ssp_match']>=.90 and a['min_median_both_in_dsp_ms']>0
        out.append(a)
    # Prioritize contact at BOTH velocities, then velocity and displacement tracking.
    ranked=sorted((a for a in out if a['eligible']),key=lambda a:(not a['contact_screen'],-a['min_dsp_match'],-a['mean_balanced_match'],a['mean_cycle_vx_rmse_mps'],a['mean_distance_rel_error'],a['max_tilt_deg']))
    for i,a in enumerate(ranked,1): a['rank']=i
    return ranked+[a for a in out if not a['eligible']]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--duration',type=float,default=6.)
    p.add_argument('--vx',type=float,nargs='+',default=[.02,.06])
    p.add_argument('--out',type=Path,default=None)
    p.add_argument('--plot',action='store_true',help='Save native plots for each run')
    gui=p.add_mutually_exclusive_group()
    gui.add_argument('--gui',dest='gui',action='store_true',help='Show MuJoCo viewer (default)')
    gui.add_argument('--headless',dest='gui',action='store_false',help='Disable viewer')
    p.set_defaults(gui=True)
    p.add_argument('--view-speed',type=float,default=.5,help='Maximum playback speed relative to real time')
    p.add_argument('--view-hold',type=float,default=3.,help='Seconds to hold the final pose before auto-closing')
    p.add_argument('--dry-run',action='store_true',help='Print commands without simulation')
    p.add_argument('--timeout',type=float,default=300.,help='Seconds per subprocess')
    a=p.parse_args()
    root=a.repo.resolve(); src=root/'main copy'
    if not (src/'run.py').is_file() or not (src/'config.py').is_file():
        p.error('Place script in repo root or pass --repo /path/to/open_duck_mini_v2')
    if not math.isfinite(a.duration) or a.duration<2 or abs(a.duration/.2-round(a.duration/.2))>1e-8:
        p.error('Duration must be >=2 s and a multiple of 0.2 s')
    if len(set(a.vx))!=len(a.vx) or any(not math.isfinite(v) or v<=0 or v>.06 for v in a.vx):
        p.error('Use distinct positive vx values <= 0.06 m/s')
    if not math.isfinite(a.timeout) or a.timeout<=0: p.error('Invalid timeout')
    if not math.isfinite(a.view_speed) or a.view_speed<=0 or not math.isfinite(a.view_hold) or a.view_hold<0:
        p.error('Invalid viewer speed/hold')
    timeout=max(a.timeout,a.duration/a.view_speed+a.view_hold+60) if a.gui else a.timeout
    output=(a.out.resolve() if a.out else src/'contact_schedule_results'/datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    config_path=src/'config.py'; config_bytes=config_path.read_bytes(); config_hash=hashlib.sha256(config_bytes).hexdigest()
    if not a.dry_run:
        output.mkdir(parents=True,exist_ok=False)
        (output/'config_snapshot.py').write_bytes(config_bytes)
        git=subprocess.run(['git','rev-parse','HEAD'],cwd=root,capture_output=True,text=True) if (root/'.git').exists() else None
        (output/'manifest.json').write_text(json.dumps(dict(commit=git.stdout.strip() if git and git.returncode==0 else None,config_sha256=config_hash,python=sys.executable,cases=CASES,vx=a.vx,duration=a.duration,gui=a.gui,view_speed=a.view_speed,view_hold=a.view_hold,timeout_s=timeout),indent=2))
    rows=[]; mpc=None
    env=os.environ.copy()
    # One thread for consistent, sequential timing; no parallel simulations.
    for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'): env[name]='1'
    for case,d,s in CASES:
        for v in a.vx:
            folder=output/f'{case}_D{d}_S{s}_{v*1000:g}mmps'
            cmd=[sys.executable,'-m','main copy.run','--hz','50','--vx',str(v),'--duration',str(a.duration),'--dsp-ms',str(d),'--ssp-ms',str(s),'--height-mm','8','--emf','0.8','--velocity-gain','2','--qy','15','--qvy','1','--discretization','euler','--ik-base','nominal','--swing-lookahead','1','--out',str(folder)]
            if a.gui: cmd.extend(['--gui','--view-speed',str(a.view_speed),'--view-hold',str(a.view_hold)])
            if a.plot: cmd.append('--plot')
            print(f'\n[{case}] DSP/SSP={d}/{s} ms, vx={v:g} m/s',flush=True)
            if a.gui: print('Viewer will close automatically at the end; closing early marks this run incomplete.',flush=True)
            if a.dry_run:
                import shlex
                print(shlex.join(cmd)); continue
            folder.mkdir()
            row=dict(case=case,dsp_ms=d,ssp_ms=s,vx_mps=v,status='error',folder=str(folder))
            try:
                if config_path.read_bytes()!=config_bytes: raise ValueError('config.py changed during sweep')
                with (folder/'run.log').open('w',encoding='utf-8') as log:
                    ret=subprocess.run(cmd,cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=timeout)
                if ret.returncode: raise RuntimeError(f'Process exit {ret.returncode}; see run.log')
                files=list(folder.glob('*_summary.json'))
                if len(files)!=1: raise ValueError('Expected exactly one summary JSON')
                j=json.loads(files[0].read_text(encoding='utf-8'))
                sig=tuple(j[k] for k in MPC_KEYS)
                if mpc is None: mpc=sig
                if sig!=mpc: raise ValueError('MPC settings changed between runs')
                if j.get('gui') is not a.gui: raise ValueError('GUI setting mismatch')
                if any(not math.isclose(float(j[k]),x,abs_tol=1e-8) for k,x in [('hz',50),('vx_mps',v),('dsp_ms',d),('ssp_ms',s),('height_mm',8)]): raise ValueError('Run settings mismatch')
                row.update({k:j.get(k) for k in MPC_KEYS+('stop','time_s','request_m','dx_m','dy_m','max_tilt_deg','rmse_vx_mps','rmse_cycle_mean_vx_mps','rmse_fz_N','stance_torque_rmse_Nm','qp_p95_ms','qp_max_violation','controller_p95_ms','controller_overruns','max_q_jump_deg','stance_pwm_cmd_saturated_fraction','stance_angle_clip_fraction','stance_infeasible_fraction','walking_diagnostic_pass')})
                if j['stop']!='completed' or not math.isclose(j['time_s'],a.duration,abs_tol=1e-6): raise ValueError('Incomplete walk: '+j['stop'])
                stem=files[0].name.removesuffix('_summary.json')
                row.update(physics_metrics(folder/(stem+'_physics.csv'),a.duration))
                row['distance_rel_error']=abs(j['dx_m']-j['request_m'])/abs(j['request_m'])
                row['overrun_fraction']=j['controller_overruns']/j['control_samples']
                row['status']='ok'
                print(f"DSP={row['dsp_match']:.1%}, SSP={row['ssp_match']:.1%}, overlap={row['median_both_in_dsp_ms']:.2f} ms, P95={row['controller_p95_ms']:.2f} ms",flush=True)
            except (OSError,RuntimeError,ValueError,KeyError,TypeError,subprocess.TimeoutExpired) as e:
                row['error']=str(e); print('FAILED:',e,flush=True)
            rows.append(row); write_csv(output/'runs.csv',rows)
    if a.dry_run: return 0
    ranked=aggregate(rows,a.vx); write_csv(output/'ranking.csv',ranked)
    best=next((r for r in ranked if r['eligible']),None)
    complete=all(r['status']=='ok' for r in rows)
    decision=dict(all_runs_complete=complete,mpc=dict(zip(MPC_KEYS,mpc)) if mpc else None,
                  candidate=best, recommendation=(best['case'] if complete and best and best['contact_screen'] else None),
                  note='Exploratory screening only; no hardware or hard real-time certification. If recommendation is null, do not adopt a new schedule based solely on this sweep.')
    (output/'decision.json').write_text(json.dumps(decision,indent=2,allow_nan=False),encoding='utf-8')
    print('\n=== CONTACT SCHEDULE RANKING ===')
    for r in ranked:
        print(r['case'], f"DSP min={r.get('min_dsp_match',0):.1%} SSP min={r.get('min_ssp_match',0):.1%}", 'rank='+str(r.get('rank','--')), 'screen='+str(r['contact_screen']))
    print('Recommendation:',decision['recommendation'] or 'NONE (review diagnostics)')
    if best: print('Provisional candidate:',best['case'])
    print('Results:',output)
    return 0 if complete else 1

if __name__=='__main__':
    raise SystemExit(main())

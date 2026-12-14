#!/usr/bin/env python3
"""18-s velocity tracking ablation on main copy (V7 bal05 exact6_active).
Place at repository root beside compare_velocity_ff.py and
compare_velocity_ff_source.py. No edits to the controller files.
GUI on by default. Run: python compare_velocity_ff_variable.py
"""
import argparse
import csv
import importlib
import json
import math
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import compare_velocity_ff as ab
import compare_velocity_ff_source as src

DT = .02
DURATION = 18.
RAMPS = ((0., .8, .02), (6., .8, .06), (12., .8, .04))
MODES = {'OFF': 0., 'COMMAND': 2., 'LIPM': 2.}
COLORS = src.COLORS
STAGES = ((0., 6., .02), (6., 12., .06), (12., 18., .04))


def command(t):
    t = np.asarray(t, dtype=float)
    v = np.zeros_like(t)
    old = 0.
    for start, dur, new in RAMPS:
        u = np.clip((t-start)/dur, 0., 1.)
        v += (new-old)*u**3*(10+u*(-15+6*u))
        old = new
    return v


def displacement(t):
    t = np.asarray(t, dtype=float)
    x = np.zeros_like(t)
    old = 0.
    for start, dur, new in RAMPS:
        d = t-start
        u = np.clip(d/dur, 0., 1.)
        x += (new-old)*(dur*u**4*(2.5+u*(-3+u))+np.maximum(d-dur, 0.))
        old = new
    return x


def install_profile(test):
    """Initialize the complete command preview BEFORE the first control tick.
    Reinitialize only the nominal planner, not the robot or the actuator.
    The standard WalkingController still executes all subsequent control ticks.
    """
    original = test.WalkingController
    VelocityPreview = importlib.import_module('main copy.velocity_preview').VelocityPreview
    class VariableController(original):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            if not math.isclose(self.planning.ramp_duration, .8):
                raise RuntimeError('Unexpected baseline ramp duration')
            self.profile = VelocityPreview(initial=0., ramps=RAMPS)
            self.planner.reset(self.com_home, self.feet_home, self.profile)
            t = np.arange(0., DURATION+DT/2, DT)
            if not np.allclose(self.profile.velocity(t), command(t), atol=1e-12, rtol=0):
                raise RuntimeError('Command profile mismatch')
            if not np.allclose(self.profile.integrate(0., t), displacement(t), atol=1e-12, rtol=0):
                raise RuntimeError('Command integral mismatch')
    test.WalkingController = VariableController


def worker(mode, argv):
    # In a fresh process: profile subclass first, then existing source subclass.
    sys.path.insert(0, str(Path.cwd()))
    test = importlib.import_module('main copy.test_walking_controller')
    install_profile(test)
    rc = src.worker(mode, argv)
    folder = Path(argv[argv.index('--out')+1])
    for path in folder.glob('*_summary.json'):
        s = json.loads(path.read_text(encoding='utf-8'))
        s.update(command_profile='quintic_0p02_0p06_0p04', command_ramps=RAMPS,
                 planned_duration_s=DURATION, planned_displacement_m=float(displacement(DURATION)),
                 initial_target_vx_mps=.02)
        path.write_text(json.dumps(s, indent=2, allow_nan=False), encoding='utf-8')
    return rc


def load_case(folder, mode):
    s, c, p = ab.load_case(folder)
    expected = {'hz':50, 'dsp_ms':40., 'ssp_ms':160., 'height_mm':8., 'emf':.8,
                'velocity_gain':MODES[mode], 'qy':15., 'qvy':1., 'lipm_dt_s':DT,
                'lipm_steps':40, 'srbd_dt_s':DT, 'srbd_steps':10, 'swing_lookahead':1,
                'discretization':'euler', 'split':False, 'ik_base':'nominal',
                'mpc_weight_profile':'bal05', 'srbd_formulation':'exact6_active',
                'ff_source':mode, 'command_profile':'quintic_0p02_0p06_0p04'}
    for k, v in expected.items():
        if s.get(k) != v:
            raise RuntimeError(f'{mode}: {k}={s.get(k)!r}, expected {v!r}')
    if c is None or p is None:
        raise RuntimeError(f'{mode}: no simulation samples; stop={s.get("stop")}')
    if s['stop']=='completed' and not math.isclose(s['time_s'], DURATION, abs_tol=1e-7):
        raise RuntimeError('Duration mismatch')
    if not math.isclose(s['request_m'], float(displacement(s['time_s'])), abs_tol=1e-8):
        raise RuntimeError('Requested displacement does not match full profile')
    path = next(folder.glob('*_control.csv'))
    c.update(ab.read_columns(path, ['com_ref_x','com_ref_y','com_z','com_ref_z',
                                    'vx_ff_mps','vx_lipm_k_mps','vx_command_k_mps',
                                    'rpy_deg_roll','rpy_deg_pitch','rpy_deg_yaw']))
    for k, target in [('vx_command_k_mps', command(c['t_start_s'])),
                      ('vx_command_mps', command(c['t_end_s'])),
                      ('vx_ff_mps', command(c['t_start_s']) if mode=='COMMAND' else c['vx_lipm_k_mps'])]:
        if not np.allclose(c[k], target, atol=1e-10, rtol=0):
            raise RuntimeError(f'{mode}: invalid {k}')
    if mode=='OFF' and any(np.any(np.abs(c[k])>1e-12) for k in c if k.startswith('tau_v_')):
        raise RuntimeError('OFF compensation is nonzero')
    return s, c, p


def run_case(repo, folder, mode, a):
    folder.mkdir(parents=True, exist_ok=False)
    cmd = [sys.executable, str(Path(__file__).resolve()), '--worker', mode,
           '--hz','50','--vx','.02','--duration',str(DURATION),
           '--dsp-ms','40','--ssp-ms','160','--height-mm','8','--emf','0.8',
           '--velocity-gain',str(MODES[mode]),'--qy','15','--qvy','1',
           '--discretization','euler','--ik-base','nominal','--swing-lookahead','1',
           '--stop-tilt','60','--out',str(folder.resolve())]
    if not a.no_gui:
        cmd += ['--gui','--view-speed',str(a.view_speed),'--view-hold',str(a.view_hold)]
    (folder/'command.json').write_text(json.dumps(cmd,indent=2),encoding='utf-8')
    print(f'\n>>> {mode} | Kv={MODES[mode]:g} | 0.02 -> 0.06 -> 0.04 m/s',flush=True)
    with (folder/'run.log').open('w',encoding='utf-8') as log:
        rc = subprocess.run(cmd,cwd=repo,stdout=log,stderr=subprocess.STDOUT).returncode
    if rc:
        raise RuntimeError(f'Exit {rc}: {folder / "run.log"}')
    r=load_case(folder,mode)
    print(f'    {r[0]["stop"]} | t={r[0]["time_s"]:.4f} s | dx={1000*r[0]["dx_m"]:.2f} mm',flush=True)
    return r


def complete_end(case):
    c=case[1]
    full=np.isclose(c['t_end_s']-c['t_start_s'],DT,atol=1e-8,rtol=0)
    if not full.any(): return 0.
    return round(float(c['t_end_s'][full][-1])/DT)*DT


def windows(end):
    yield 'overall',0.,DURATION
    for i,(lo,hi,v) in enumerate(STAGES,1):
        yield f'stage{i}_all',lo,hi
        yield f'stage{i}_ramp',lo,lo+.8
        yield f'stage{i}_steady',lo+.8,hi


def evaluate_group(group, cases):
    """All cases in a group share exact complete-tick windows; no extrapolation.
    Also evaluate ON pair separately so an OFF fall cannot hide stage 3.
    """
    end=min(complete_end(r) for r in cases.values())
    metrics=[]; joints=[]; coverage=[]
    for name,lo,requested_hi in windows(end):
        hi=min(end,requested_hi)
        coverage.append(dict(group=group,window=name,requested_start_s=lo,
                             requested_end_s=requested_hi,observed_end_s=hi if hi>lo else None,
                             coverage_fraction=max(0.,hi-lo)/(requested_hi-lo),
                             complete=hi>=requested_hi-1e-8))
        if hi<=lo+1e-8: continue
        ref=None
        for mode,(s,c,p) in cases.items():
            m=(c['t_start_s']>=lo-1e-8)&(c['t_end_s']<=hi+1e-8)
            pm=(p['t_start_s']>=lo-1e-8)&(p['t_end_s']<=hi+1e-8)
            t=c['t_end_s'][m]
            if not len(t): raise RuntimeError('Missing complete ticks')
            if ref is None: ref=t
            elif t.shape!=ref.shape or not np.allclose(t,ref,atol=1e-8,rtol=0):
                raise RuntimeError('Comparison timestamps differ')
            e=(c['vel_x']-c['vx_command_mps'])[m]
            n=len(e)//20
            # Windows begin at gait boundaries. Exclude trailing partial gait.
            before=np.flatnonzero(np.isclose(c['t_end_s'],lo,atol=1e-8,rtol=0))
            x0=c['com_x'][before[-1]] if len(before) else (c['com_x'][-1]-s['dx_m'] if lo==0 else np.nan)
            dx=float(c['com_x'][m][-1]-x0)
            metrics.append(dict(group=group,window=name,mode=mode,start_s=lo,end_s=hi,
                complete=hi>=requested_hi-1e-8,control_samples=len(t),gait_cycles=n,
                request_dx_m=float(displacement(hi)-displacement(lo)),actual_dx_m=dx,
                mean_vx_mps=float(np.mean(c['vel_x'][m])),
                rmse_vx_mps=ab.rmse(e),rmse_cycle_vx_mps=ab.rmse(e[:n*20].reshape(n,20).mean(1)) if n else None,
                rmse_com_x_m=ab.rmse((c['com_x']-c['com_ref_x'])[m]),
                rmse_com_y_m=ab.rmse((c['com_y']-c['com_ref_y'])[m]),
                rmse_com_z_m=ab.rmse((c['com_z']-c['com_ref_z'])[m]),
                rmse_vy_mps=ab.rmse(c['vel_y'][m]),max_tilt_deg=float(c['tilt_deg'][m].max()),
                contact_match=float(np.mean((p['plan_L'][pm]==p['load_L'][pm])&(p['plan_R'][pm]==p['load_R'][pm]))),
                controller_p95_ms=float(np.percentile(c['controller_ms'][m],95)),
                qp_p95_ms=float(np.percentile(c['qp_ms'][m],95)),
                controller_overruns=int(np.sum(c['controller_ms'][m]>20.))))
            for leg in ab.LEGS:
                stance=pm&(p['plan_'+leg]>.5)
                for j in ab.JOINTS:
                    k=f'{leg}_{j}'
                    joints.append(dict(group=group,window=name,mode=mode,joint=k,phase='scheduled_stance',
                        start_s=lo,end_s=hi,samples=int(stance.sum()),
                        q_rmse_deg=ab.rmse(np.rad2deg(p['q_'+k][stance]-p['q_cmd_'+k][stance])),
                        tau_rmse_Nm=ab.rmse(p['tau_actual_'+k][stance]-p['tau_cmd_'+k][stance]),
                        dq_rms_rad_s=ab.rmse(p['dq_'+k][stance])))
    return metrics,joints,coverage


def plots(root,cases):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    t=np.linspace(0,DURATION,901)
    fig,ax=plt.subplots(5,1,figsize=(12,12),sharex=True)
    ax[0].plot(t,command(t),'k--',label='Command')
    ax[1].plot(t,command(t),'k--',label='Command')
    ax[2].plot(t,1000*displacement(t),'k--',label='Integrated command')
    for mode,(s,c,p) in cases.items():
        tt=c['t_end_s']; col=COLORS[mode]
        ax[0].plot(tt,c['vel_x'],color=col,label=mode,alpha=.8)
        n=int(complete_end((s,c,p))/DT+1e-6)//20
        if n:
            ax[1].plot(tt[:n*20].reshape(n,20).mean(1),c['vel_x'][:n*20].reshape(n,20).mean(1),color=col,label=mode)
        x0=c['com_x'][-1]-s['dx_m']
        ax[2].plot(tt,1000*(c['com_x']-x0),color=col,label=mode)
        ax[3].plot(tt,1000*(c['com_x']-c['com_ref_x']),color=col,label=mode)
        ax[4].plot(tt,c['tilt_deg'],color=col,label=mode)
    for a,y in zip(ax,['CoM vx [m/s]','Gait-mean vx [m/s]','CoM X displacement [mm]','CoM X error [mm]','Base tilt [deg]']):
        a.set_ylabel(y); a.grid(alpha=.25); a.legend(ncol=4); a.set_xlim(0,DURATION)
        for lo,_,_ in STAGES: a.axvspan(lo,lo+.8,color='grey',alpha=.1)
    ax[-1].set_xlabel('Time [s]');fig.tight_layout();fig.savefig(root/'tracking_comparison.png',dpi=170);plt.close(fig)
    fig,ax=plt.subplots(3,1,figsize=(12,7),sharex=True)
    for mode,(s,c,p) in cases.items():
        col=COLORS[mode]; tt=c['t_start_s']
        ax[0].step(tt,c['vx_ff_mps'] if mode!='OFF' else np.zeros_like(tt),where='post',color=col,label=mode)
        ax[1].step(tt,c['tau_v_L_hip_pitch'],where='post',color=col,label=mode)
        ax[2].step(tt,c['tau_v_L_ankle'],where='post',color=col,label=mode)
    for a,y in zip(ax,['Effective FF velocity [m/s]','Left hip pitch FF [Nm]','Left ankle FF [Nm]']):
        a.set_ylabel(y);a.grid(alpha=.25);a.legend(ncol=3);a.set_xlim(0,DURATION)
    ax[-1].set_xlabel('Time [s]');fig.tight_layout();fig.savefig(root/'feedforward_comparison.png',dpi=170);plt.close(fig)
    # Fixed zoom of two gait cycles during each plateau. Do not clip all curves
    # to an early OFF failure; plot each case only where it actually has data.
    for i,(lo,hi,v) in enumerate(STAGES,1):
        a0,b0=lo+2.,lo+2.8
        active={m:r for m,r in cases.items() if complete_end(r)>a0+1e-8}
        if not active: continue
        ref=max(active.values(),key=complete_end)[2]
        fig,axes=plt.subplots(5,2,figsize=(13,11),sharex=True)
        for j,joint in enumerate(ab.JOINTS):
            for k,leg in enumerate(ab.LEGS):
                a=axes[j,k];ab.shade(a,ref,leg,a0,b0)
                for mode,(_,c,p) in active.items():
                    tt=p['t_end_s']; start=p['t_start_s']; m=(tt>=a0-1e-9)&(tt<=b0+1e-9); mc=(start>=a0-1e-9)&(start<=b0+1e-9)
                    n=f'{leg}_{joint}'
                    a.plot(tt[m],np.rad2deg(p['q_'+n][m]),color=COLORS[mode],lw=1.3)
                    a.step(start[mc],np.rad2deg(p['q_cmd_'+n][mc]),where='post',color=COLORS[mode],ls='--',lw=.8,alpha=.7)
                a.set_xlim(a0,b0);a.set_ylabel(joint.replace('_',' ')+' [deg]');a.grid(alpha=.2)
                if j==0:a.set_title('Left leg' if k==0 else 'Right leg')
                if j==4:a.set_xlabel('Time [s]')
        handles=[Line2D([0],[0],color=COLORS[m],label=m) for m in active]
        handles += [Patch(facecolor='#dcefe5',label='Scheduled stance'),Patch(facecolor='#fff0d5',label='Scheduled swing')]
        fig.suptitle(f'Stage {i}: {v:.2f} m/s | solid: measured, dashed: command')
        fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.955),ncol=5)
        fig.tight_layout(rect=(0,0,1,.92));fig.savefig(root/f'stage{i}_joint_angles.png',dpi=170);plt.close(fig)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo',type=Path,default=Path(__file__).resolve().parent)
    ap.add_argument('--out',type=Path)
    ap.add_argument('--no-gui',action='store_true')
    ap.add_argument('--view-speed',type=float,default=.5)
    ap.add_argument('--view-hold',type=float,default=1.5)
    ap.add_argument('--no-plots',action='store_true')
    a=ap.parse_args()
    if not (math.isfinite(a.view_speed) and a.view_speed>0 and math.isfinite(a.view_hold) and a.view_hold>=0):ap.error('Invalid viewer settings')
    repo=a.repo.resolve()
    if not (repo/'main copy'/'test_walking_controller.py').is_file():ap.error('Missing main copy/test_walking_controller.py')
    root=(a.out or repo/'velocity_ff_variable_results'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')).resolve()
    root.mkdir(parents=True,exist_ok=False)
    (root/'scenario.json').write_text(json.dumps(dict(duration_s=DURATION,ramps=RAMPS,control_dt_s=DT,expected_dx_m=float(displacement(DURATION)),modes=MODES),indent=2),encoding='utf-8')
    cases={}; failures=[]
    for mode in MODES:
        try: cases[mode]=run_case(repo,root/mode,mode,a)
        except Exception as e:
            failures.append(dict(mode=mode,error=str(e)));print(f'ERROR {mode}: {e}',file=sys.stderr,flush=True)
    ab.write_table(root/'summary_all.csv',[dict(mode=m,**r[0]) for m,r in cases.items()])
    metrics=[];joints=[];coverage=[]
    groups={m:{m:r} for m,r in cases.items()}
    if len(cases)==3:groups['ALL_COMMON']=cases
    if {'COMMAND','LIPM'}<=cases.keys():groups['ON_PAIR_COMMON']={m:cases[m] for m in ('COMMAND','LIPM')}
    for group,subset in groups.items():
        try:
            m,j,c=evaluate_group(group,subset);metrics.extend(m);joints.extend(j);coverage.extend(c)
        except Exception as e:failures.append(dict(mode=group,error=str(e)))
    ab.write_table(root/'stage_metrics.csv',metrics)
    ab.write_table(root/'stance_joint_metrics.csv',joints)
    ab.write_table(root/'window_coverage.csv',coverage)
    if cases and not a.no_plots:
        try:plots(root,cases)
        except Exception as e:failures.append(dict(mode='plot',error=str(e)))
    (root/'failures.json').write_text(json.dumps(failures,indent=2),encoding='utf-8')
    print(f'\nResults: {root}',flush=True)
    return int(bool(failures))


if __name__=='__main__':
    if len(sys.argv)>2 and sys.argv[1]=='--worker':
        raise SystemExit(worker(sys.argv[2],sys.argv[3:]))
    raise SystemExit(main())

#!/usr/bin/env python3
"""A/B velocity feedforward experiment for main copy (V7 bal05 exact6_active).
Copy to repository root, run: python compare_velocity_ff.py (GUI on by default).
Use --no-gui for headless batch runs.
Uses existing test_walking_controller; does not edit the controller.
"""
import argparse
import csv
import json
import math
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

JOINTS = ('hip_yaw', 'hip_roll', 'hip_pitch', 'knee', 'ankle')
LEGS = ('L', 'R')
TARGETS = (0.02, 0.06)
MODES = {'OFF': 0.0, 'ON': 2.0}
COLORS = {'OFF': '#c44e52', 'ON': '#1766a6'}


def read_columns(path, columns):
    # Read only needed columns from the full-resolution CSV.
    with path.open(newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        missing = set(columns) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f'{path.name}: missing columns {sorted(missing)}')
        rows = [[float(row[k]) for k in columns] for row in reader]
    arr = np.asarray(rows, dtype=float).reshape(-1, len(columns))
    return dict(zip(columns, arr.T))


def load_case(folder):
    paths = list(folder.glob('*_summary.json'))
    if len(paths) != 1:
        raise RuntimeError(f'Expected exactly one summary in {folder}; got {len(paths)}')
    summary = json.loads(paths[0].read_text(encoding='utf-8'))
    prefix = paths[0].name[:-len('_summary.json')]
    if not summary.get('physics_samples') or not summary.get('control_samples'):
        return summary, None, None
    joint_names = [f'{s}_{j}' for s in LEGS for j in JOINTS]
    phycols = ['t_start_s', 't_end_s', 'plan_L', 'plan_R', 'load_L', 'load_R']
    phycols += [f'{k}_{j}' for k in ('q', 'q_cmd', 'dq', 'tau_cmd', 'tau_actual') for j in joint_names]
    ctlcols = ['t_start_s', 't_end_s', 'vx_command_mps', 'vel_x', 'vel_y', 'vel_ref_x', 'com_x', 'com_y', 'tilt_deg', 'controller_ms', 'qp_ms']
    ctlcols += [f'tau_v_{s}_{j}' for s in LEGS for j in ('hip_pitch', 'ankle')]
    phy = read_columns(folder / f'{prefix}_physics.csv', phycols)
    ctl = read_columns(folder / f'{prefix}_control.csv', ctlcols)
    return summary, ctl, phy


def run_case(repo, folder, vx, mode, duration, *, gui=True, view_speed=.5, view_hold=1.5):
    folder.mkdir(parents=True, exist_ok=False)
    cmd = [sys.executable, '-m', 'main copy.test_walking_controller',
           '--hz', '50', '--vx', str(vx), '--duration', str(duration),
           '--dsp-ms', '40', '--ssp-ms', '160', '--height-mm', '8',
           '--emf', '0.8', '--velocity-gain', str(MODES[mode]),
           '--qy', '15', '--qvy', '1', '--discretization', 'euler',
           '--ik-base', 'nominal', '--swing-lookahead', '1', '--stop-tilt', '60',
           '--out', str(folder.resolve())]
    if gui:
        cmd += ['--gui', '--view-speed', str(view_speed), '--view-hold', str(view_hold)]
    (folder / 'command.json').write_text(json.dumps(cmd, indent=2), encoding='utf-8')
    print(f'\n>>> vx={vx:.2f} m/s | velocity FF {mode} | Kv={MODES[mode]:g}', flush=True)
    with (folder / 'run.log').open('w', encoding='utf-8') as log:
        rc = subprocess.run(cmd, cwd=repo, stdout=log, stderr=subprocess.STDOUT).returncode
    if rc != 0:
        raise RuntimeError(f'Process exit={rc}; see {folder / "run.log"}')
    result = load_case(folder)
    s, ctl, _ = result
    if s.get('velocity_gain') != MODES[mode] or not math.isclose(s['vx_mps'], vx):
        raise RuntimeError('Run metadata mismatch')
    if s.get('srbd_formulation') != 'exact6_active' or s.get('mpc_weight_profile') != 'bal05':
        raise RuntimeError(f'Unexpected baseline: {s.get("srbd_formulation")}, {s.get("mpc_weight_profile")}')
    if ctl is not None and mode == 'OFF':
        if any(np.any(np.abs(ctl[k]) > 1e-12) for k in ctl if k.startswith('tau_v_')):
            raise RuntimeError('Velocity FF OFF contains nonzero compensation')
    print(f'    {s.get("stop")} | t={s.get("time_s")} s | dx={s.get("dx_m")} m', flush=True)
    return result


def rmse(x):
    return float(np.sqrt(np.mean(np.square(x)))) if len(x) else None


def write_table(path, rows):
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        fields = list(dict.fromkeys(k for row in rows for k in row))
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def shade(ax, phy, leg, lo, hi):
    # Scheduled phase over [t_start, t_end); both legs are stance in DSP.
    state = phy[f'plan_{leg}'].astype(bool)
    a, b = phy['t_start_s'], phy['t_end_s']
    edges = np.r_[0, np.flatnonzero(state[1:] != state[:-1]) + 1, len(state)]
    for i, j in zip(edges[:-1], edges[1:]):
        left, right = max(lo, a[i]), min(hi, b[j-1])
        if right > left:
            ax.axvspan(left, right, color='#dcefe5' if state[i] else '#fff0d5', alpha=.7, lw=0, zorder=0)


def compare_plots(root, vx, cases, zoom_start, zoom_end):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    available = {m: r for m, r in cases.items() if r[1] is not None and r[2] is not None}
    if not available:
        return
    tag = f'vx{round(vx*1000):02d}mmps'
    # Full-duration plots retain early stops instead of extrapolating.
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    for mode, (s, c, p) in available.items():
        t = c['t_end_s']; col = COLORS[mode]
        axes[0].plot(t, c['vel_x'], color=col, label=mode)
        axes[1].plot(t, c['vel_y'], color=col, label=mode)
        axes[2].plot(t, c['tilt_deg'], color=col, label=mode)
    _, c, _ = max(available.values(), key=lambda r: r[0]['time_s'])
    axes[0].plot(c['t_end_s'], c['vx_command_mps'], 'k--', label='Command')
    for ax, label in zip(axes, ('CoM vx [m/s]', 'CoM vy [m/s]', 'Base tilt [deg]')):
        ax.set_ylabel(label); ax.grid(alpha=.25); ax.legend()
    axes[-1].set_xlabel('Time [s]'); fig.suptitle(f'Velocity FF A/B | vx={vx:.2f} m/s')
    fig.tight_layout(); fig.savefig(root / f'{tag}_tracking.png', dpi=170); plt.close(fig)
    # Use shared valid interval for direct comparisons and never fake data after failure.
    hi = min(r[0]['time_s'] for r in available.values())
    lo, end = (zoom_start, min(zoom_end, hi)) if hi > zoom_start else (0., hi)
    if end <= lo:
        return
    ref = next(iter(available.values()))[2]
    legends = [Line2D([0],[0], color=COLORS[m], label=m) for m in available]
    legends += [Patch(facecolor='#dcefe5', label='Scheduled stance'), Patch(facecolor='#fff0d5', label='Scheduled swing')]
    # All ten measured joint angles; dashed lines are commands.
    fig, axes = plt.subplots(5, 2, figsize=(13, 11), sharex=True)
    for i, joint in enumerate(JOINTS):
        for j, leg in enumerate(LEGS):
            ax = axes[i,j]; shade(ax, ref, leg, lo, end)
            for mode, (_, _, p) in available.items():
                t = p['t_end_s']; mask = (t >= lo-1e-9) & (t <= end+1e-9)
                name = f'{leg}_{joint}'
                ax.plot(t[mask], np.rad2deg(p[f'q_{name}'][mask]), color=COLORS[mode], lw=1.3)
                # Command is valid from t_start, use held step display.
                tc = p['t_start_s']; mc = (tc >= lo-1e-9) & (tc <= end+1e-9)
                ax.step(tc[mc], np.rad2deg(p[f'q_cmd_{name}'][mc]), where='post', color=COLORS[mode], ls='--', alpha=.65, lw=.9)
            ax.set_ylabel(joint.replace('_',' ')+' [deg]'); ax.grid(alpha=.18); ax.set_xlim(lo,end)
            if i==0: ax.set_title('Left leg' if j==0 else 'Right leg')
            if i==4: ax.set_xlabel('Time [s]')
    fig.suptitle(f'Joint angles | vx={vx:.2f} m/s | solid: measured, dashed: command')
    fig.legend(handles=legends, loc='upper center', bbox_to_anchor=(.5,.955), ncol=4)
    fig.tight_layout(rect=(0,0,1,.92)); fig.savefig(root/f'{tag}_joint_angles.png',dpi=170); plt.close(fig)
    # Only hip pitch and ankle receive empirical velocity feedforward.
    for field, ylabel, scale in [('dq','Joint velocity [rad/s]',1.), ('tau','Torque [N m]',1.)]:
        fig, axes = plt.subplots(2,2,figsize=(12,6),sharex=True)
        for i, joint in enumerate(('hip_pitch','ankle')):
            for j, leg in enumerate(LEGS):
                ax=axes[i,j]; shade(ax,ref,leg,lo,end)
                name=f'{leg}_{joint}'
                for mode, (_, _, p) in available.items():
                    t=p['t_end_s']; keep=(t>=lo-1e-9)&(t<=end+1e-9)&(p[f'plan_{leg}']>0.5)
                    k=f'dq_{name}' if field=='dq' else f'tau_actual_{name}'
                    y=np.where(keep,p[k]*scale,np.nan)
                    ax.plot(t,y,color=COLORS[mode],lw=1.2)
                    if field=='tau':
                        ax.plot(t,np.where(keep,p[f'tau_cmd_{name}'],np.nan),color=COLORS[mode],ls='--',lw=.9,alpha=.65)
                ax.set_title(f'{leg} {joint}'); ax.set_ylabel(ylabel); ax.set_xlim(lo,end); ax.grid(alpha=.2)
                if i==1: ax.set_xlabel('Time [s]')
        fig.suptitle(f'{ylabel} | stance only | vx={vx:.2f} m/s'+(' | solid: measured, dashed: desired' if field=='tau' else ''))
        fig.legend(handles=legends,loc='upper center',bbox_to_anchor=(.5,.93),ncol=4)
        fig.tight_layout(rect=(0,0,1,.88)); fig.savefig(root/f'{tag}_stance_{field}.png',dpi=170); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--duration', type=float, default=6.)
    ap.add_argument('--repo', type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument('--out', type=Path, default=None)
    ap.add_argument('--zoom-start', type=float, default=2.)
    ap.add_argument('--zoom-end', type=float, default=2.8)
    ap.add_argument('--no-plots', action='store_true')
    ap.add_argument('--no-gui', action='store_true', help='Run without MuJoCo viewer (GUI enabled by default)')
    ap.add_argument('--view-speed', type=float, default=.5, help='Viewer playback speed (default: 0.5)')
    ap.add_argument('--view-hold', type=float, default=1.5, help='Hold final viewer frame in seconds (default: 1.5)')
    a = ap.parse_args()
    if not math.isfinite(a.duration) or a.duration <= 0 or abs(round(a.duration/.02)*.02-a.duration)>1e-9:
        ap.error('--duration must be a positive multiple of 0.02 s')
    if not (math.isfinite(a.zoom_start) and math.isfinite(a.zoom_end) and 0 <= a.zoom_start < a.zoom_end):
        ap.error('Invalid zoom range')
    if not (math.isfinite(a.view_speed) and a.view_speed > 0 and math.isfinite(a.view_hold) and a.view_hold >= 0):
        ap.error('Invalid viewer speed or hold time')
    repo = a.repo.resolve()
    if not (repo/'main copy'/'test_walking_controller.py').is_file():
        ap.error('Copy this script to the repo root, or specify --repo')
    root = (a.out or repo/'velocity_ff_results'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')).resolve()
    root.mkdir(parents=True,exist_ok=False)
    summaries=[]; joints=[]; failures=[]; common=[]
    for vx in TARGETS:
        cases={}
        for mode in MODES:
            folder=root/f'vx{round(vx*1000):02d}mmps_{mode}'
            try:
                cases[mode]=run_case(repo,folder,vx,mode,a.duration,gui=not a.no_gui,view_speed=a.view_speed,view_hold=a.view_hold)
                summaries.append({'mode':mode,**cases[mode][0]})
            except Exception as e:
                failures.append({'vx_mps':vx,'mode':mode,'error':str(e)})
                print(f'    ERROR: {e}',file=sys.stderr,flush=True)
        valid={m:r for m,r in cases.items() if r[1] is not None and r[2] is not None}
        # A/B metrics over identical observed intervals, after the 0.8 s ramp.
        if len(valid)==2:
            end=min(r[0]['time_s'] for r in valid.values()); start=.8
            for mode,(s,c,p) in valid.items():
                cm=(c['t_start_s']>=start-1e-9)&(c['t_end_s']<=end+1e-9)
                pm=(p['t_start_s']>=start-1e-9)&(p['t_end_s']<=end+1e-9)
                common.append(dict(vx_mps=vx,mode=mode,start_s=start,end_s=end,control_samples=int(cm.sum()),
                    rmse_vx_mps=rmse((c['vel_x']-c['vx_command_mps'])[cm]),
                    rmse_vy_mps=rmse(c['vel_y'][cm]),
                    max_tilt_deg=float(np.max(c['tilt_deg'][cm])) if cm.any() else None,
                    contact_match=float(np.mean((p['plan_L'][pm]==p['load_L'][pm])&(p['plan_R'][pm]==p['load_R'][pm]))) if pm.any() else None))
                for leg in LEGS:
                    stance=pm&(p[f'plan_{leg}']>0.5)
                    for j in ('hip_pitch','ankle'):
                        n=f'{leg}_{j}'; qerr=np.rad2deg(p[f'q_{n}']-p[f'q_cmd_{n}']); terr=p[f'tau_actual_{n}']-p[f'tau_cmd_{n}']
                        joints.append(dict(vx_mps=vx,mode=mode,joint=n,phase='scheduled_stance',start_s=start,end_s=end,
                            samples=int(stance.sum()),q_rmse_deg=rmse(qerr[stance]),tau_rmse_Nm=rmse(terr[stance]),
                            dq_rms_rad_s=rmse(p[f'dq_{n}'][stance])))
        if not a.no_plots:
            try:
                compare_plots(root,vx,cases,a.zoom_start,a.zoom_end)
            except Exception as e:
                failures.append({'vx_mps':vx,'mode':'plot','error':str(e)})
                print(f'Plot error: {e}',file=sys.stderr)
        write_table(root/'summary_all.csv',summaries)
        write_table(root/'comparison_common_window.csv',common)
        write_table(root/'stance_joint_metrics.csv',joints)
        (root/'failures.json').write_text(json.dumps(failures,indent=2),encoding='utf-8')
    print(f'\nResults: {root}')
    return int(bool(failures))


if __name__=='__main__':
    raise SystemExit(main())

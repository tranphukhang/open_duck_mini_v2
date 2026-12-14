#!/usr/bin/env python3
"""V7 bal05 exact6_active: OFF vs LIPM vs COMMAND velocity feedforward.
Place beside compare_velocity_ff.py at repository root. No edits to main copy.
Default: six fresh simulations, GUI on. --reuse-ab PATH runs only COMMAND
and reads previous OFF/ON logs. Command source is the same ramped command at t_k.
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

MODES = {'OFF': 0., 'LIPM': 2., 'COMMAND': 2.}
COLORS = {'OFF': '#b74c4c', 'LIPM': '#1766a6', 'COMMAND': '#268453'}


def install_source(test, mode):
    """Override only the vx_ref keyword supplied to stance torque computation."""
    original = test.WalkingController
    used = {}
    class SourceController(original):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            torque_compute = self.torque.compute
            def compute(data, state, wrench_F, active, *, vx_ref=0., **kw):
                t = float(state.time)
                v_lipm = float(vx_ref)
                v_cmd = float(self.profile.velocity(t))
                v_used = v_cmd if mode == 'COMMAND' else v_lipm
                result = torque_compute(data, state, wrench_F, active,
                                        vx_ref=v_used, **kw)
                # Verify the actual compensation, including the scheduled stance mask.
                direction = np.array([0.,0.,1.,0.,-1.,0.,0.,-1.,0.,1.])
                expected = (self.torque.velocity_gain * self.torque.b_e * v_used /
                            self.torque.velocity_length * direction * np.repeat(active,5))
                if not np.allclose(result.velocity_comp, expected, rtol=1e-10, atol=1e-12):
                    raise RuntimeError('Unexpected velocity compensation')
                used[round(t, 8)] = (v_lipm, v_cmd, v_used)
                return result
            self.torque.compute = compute
    test.WalkingController = SourceController
    return used


def worker(mode, argv):
    test = importlib.import_module('main copy.test_walking_controller')
    used = install_source(test, mode)
    out = Path(argv[argv.index('--out')+1])
    sys.argv = [test.__file__, *argv]
    test.main()
    # Existing controller logs label p.com_vel[0,0] as vx_ff even for an
    # overridden source. Correct that diagnostic, without altering simulation.
    for path in out.glob('*_control.csv'):
        with path.open(newline='', encoding='utf-8-sig') as f:
            reader = csv.DictReader(f); fields = list(reader.fieldnames or []); rows = list(reader)
        if not rows:
            continue
        fields += ['vx_lipm_k_mps', 'vx_command_k_mps', 'ff_source']
        for row in rows:
            vl, vc, vu = used[round(float(row['t_start_s']), 8)]
            if not math.isclose(float(row['vx_ff_mps']), vl, abs_tol=1e-10):
                raise RuntimeError('Baseline source diagnostic changed')
            row.update(vx_ff_mps=vu, vx_lipm_k_mps=vl, vx_command_k_mps=vc, ff_source=mode)
        tmp = path.with_suffix('.tmp')
        with tmp.open('w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
        tmp.replace(path)
    for path in out.glob('*_summary.json'):
        s = json.loads(path.read_text(encoding='utf-8'))
        s['ff_source'] = mode
        path.write_text(json.dumps(s, indent=2, allow_nan=False), encoding='utf-8')
    return 0


def run_case(repo, folder, vx, mode, a):
    folder.mkdir(parents=True, exist_ok=False)
    cmd = [sys.executable, str(Path(__file__).resolve()), '--worker', mode,
           '--hz','50','--vx',str(vx),'--duration',str(a.duration),
           '--dsp-ms','40','--ssp-ms','160','--height-mm','8','--emf','0.8',
           '--velocity-gain',str(MODES[mode]),'--qy','15','--qvy','1',
           '--discretization','euler','--ik-base','nominal','--swing-lookahead','1',
           '--stop-tilt','60','--out',str(folder.resolve())]
    if not a.no_gui:
        cmd += ['--gui','--view-speed',str(a.view_speed),'--view-hold',str(a.view_hold)]
    (folder/'command.json').write_text(json.dumps(cmd,indent=2),encoding='utf-8')
    print(f'\n>>> vx={vx:.2f} | {mode} | Kv={MODES[mode]:g}',flush=True)
    with (folder/'run.log').open('w',encoding='utf-8') as log:
        rc=subprocess.run(cmd,cwd=repo,stdout=log,stderr=subprocess.STDOUT).returncode
    if rc:
        raise RuntimeError(f'Exit {rc}: {folder / "run.log"}')
    return load(folder,vx,mode,a.duration)


def load(folder,vx,mode,duration):
    s,c,p=ab.load_case(folder)
    expected={'hz':50,'dsp_ms':40.,'ssp_ms':160.,'height_mm':8.,'emf':.8,
              'velocity_gain':MODES[mode],'qy':15.,'qvy':1.,'lipm_dt_s':.02,
              'lipm_steps':40,'srbd_dt_s':.02,'srbd_steps':10,'swing_lookahead':1,
              'discretization':'euler','split':False,'ik_base':'nominal',
              'mpc_weight_profile':'bal05','srbd_formulation':'exact6_active'}
    for k,v in expected.items():
        if s.get(k)!=v: raise RuntimeError(f'{folder}: {k}={s.get(k)}; expected {v}')
    if not math.isclose(s['vx_mps'],vx): raise RuntimeError('Target mismatch')
    if mode=='COMMAND' and s.get('ff_source')!='COMMAND': raise RuntimeError('Missing command-source metadata')
    if s.get('stop')=='completed' and not math.isclose(s['time_s'],duration,abs_tol=1e-7):
        raise RuntimeError('Duration mismatch')
    if c is None or p is None: raise RuntimeError(f'No simulation samples: {folder}')
    f=next(folder.glob('*_control.csv'))
    c.update(ab.read_columns(f,['com_ref_x','com_ref_y','vx_ff_mps']))
    t=c['t_start_s']; u=np.clip(t/.8,0,1); cmd=vx*u**3*(10+u*(-15+6*u))
    c['vx_command_k_mps']=cmd
    if mode=='COMMAND' and not np.allclose(c['vx_ff_mps'],cmd,atol=1e-10,rtol=0):
        raise RuntimeError('COMMAND source does not match ramp at t_k')
    if mode=='OFF' and any(np.any(np.abs(c[k])>1e-12) for k in c if k.startswith('tau_v_')):
        raise RuntimeError('OFF compensation is nonzero')
    print(f'    {s["stop"]} | time={s["time_s"]:.4f} s | dx={s.get("dx_m",float("nan"))*1000:.2f} mm',flush=True)
    return s,c,p


def metrics(vx,cases,lo,hi,name):
    """Only complete control ticks, same sample times in all modes."""
    rows=[]; joints=[]; reference=None
    for mode,(s,c,p) in cases.items():
        m=(c['t_start_s']>=lo-1e-8)&(c['t_end_s']<=hi+1e-8)
        if not m.any(): continue
        t=c['t_end_s'][m]
        if reference is None: reference=t
        elif t.shape!=reference.shape or not np.allclose(t,reference,atol=1e-8,rtol=0):
            raise RuntimeError('Unequal control sampling windows')
        pm=(p['t_start_s']>=lo-1e-8)&(p['t_end_s']<=hi+1e-8)
        e=(c['vel_x']-c['vx_command_mps'])[m]
        v=c['vel_x'][m]; cyc=20; n=len(e)//cyc
        rows.append(dict(vx_mps=vx,mode=mode,window=name,start_s=lo,end_s=hi,
            control_samples=len(t),mean_vx_mps=float(np.mean(v)),rmse_vx_mps=ab.rmse(e),
            rmse_cycle_vx_mps=ab.rmse(e[:n*cyc].reshape(n,cyc).mean(axis=1)) if n else None,
            rmse_com_x_m=ab.rmse((c['com_x']-c['com_ref_x'])[m]),
            rmse_com_y_m=ab.rmse((c['com_y']-c['com_ref_y'])[m]),
            rmse_vy_mps=ab.rmse(c['vel_y'][m]),max_tilt_deg=float(c['tilt_deg'][m].max()),
            contact_match=float(np.mean((p['plan_L'][pm]==p['load_L'][pm])&(p['plan_R'][pm]==p['load_R'][pm]))),
            controller_p95_ms=float(np.percentile(c['controller_ms'][m],95))))
        for leg in ab.LEGS:
            mask=pm&(p['plan_'+leg]>.5)
            for j in ('hip_pitch','ankle'):
                k=f'{leg}_{j}'
                joints.append(dict(vx_mps=vx,mode=mode,window=name,joint=k,phase='scheduled_stance',
                    samples=int(mask.sum()),q_rmse_deg=ab.rmse(np.rad2deg(p['q_'+k][mask]-p['q_cmd_'+k][mask])),
                    tau_rmse_Nm=ab.rmse(p['tau_actual_'+k][mask]-p['tau_cmd_'+k][mask])))
    return rows,joints


def source_plot(root,vx,cases):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(4,1,figsize=(11,10),sharex=True)
    for mode,(s,c,p) in cases.items():
        t=c['t_end_s']; color=COLORS[mode]
        axs[0].plot(t,c['vel_x'],color=color,label=mode)
        axs[1].plot(t,1000*(c['com_x']-c['com_ref_x']),color=color,label=mode)
        axs[2].plot(t,c['tilt_deg'],color=color,label=mode)
        axs[3].step(c['t_start_s'],c['vx_ff_mps'] if mode!='OFF' else np.zeros_like(t),where='post',color=color,label=mode)
    c=max(cases.values(),key=lambda r:r[0]['time_s'])[1]
    axs[0].plot(c['t_end_s'],c['vx_command_mps'],'k--',label='Command')
    for ax,lab in zip(axs,['CoM vx [m/s]','CoM x error [mm]','Tilt [deg]','Effective FF source [m/s]']):
        ax.set_ylabel(lab); ax.grid(alpha=.25); ax.legend(ncol=4)
    axs[-1].set_xlabel('Time [s]'); fig.suptitle(f'Velocity FF source | vx={vx:.2f} m/s')
    fig.tight_layout(); fig.savefig(root/f'vx{round(vx*1000)}mmps_source_comparison.png',dpi=170); plt.close(fig)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--duration',type=float,default=6.)
    ap.add_argument('--repo',type=Path,default=Path(__file__).resolve().parent)
    ap.add_argument('--out',type=Path)
    ap.add_argument('--reuse-ab',type=Path,help='Previous velocity_ff_results timestamp directory (OFF and ON)')
    ap.add_argument('--no-gui',action='store_true'); ap.add_argument('--view-speed',type=float,default=.5)
    ap.add_argument('--view-hold',type=float,default=1.5); ap.add_argument('--no-plots',action='store_true')
    a=ap.parse_args()
    if not math.isfinite(a.duration) or a.duration<=0 or abs(round(a.duration/.02)*.02-a.duration)>1e-9: ap.error('duration must be a positive multiple of .02')
    if a.reuse_ab and not math.isclose(a.duration,6.): ap.error('reuse-ab supported for original 6 s experiment only')
    if not (math.isfinite(a.view_speed) and a.view_speed>0 and math.isfinite(a.view_hold) and a.view_hold>=0): ap.error('Invalid viewer settings')
    repo=a.repo.resolve()
    if not (repo/'main copy'/'test_walking_controller.py').is_file(): ap.error('Missing main copy/test_walking_controller.py')
    root=(a.out or repo/'velocity_ff_source_results'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')).resolve()
    root.mkdir(parents=True,exist_ok=False)
    summaries=[]; common=[]; joints=[]; failures=[]
    ab.COLORS.update(COLORS)
    for vx in ab.TARGETS:
        cases={}
        for mode in MODES:
            tag=f'vx{round(vx*1000)}mmps_'
            try:
                reused=bool(a.reuse_ab and mode!='COMMAND')
                folder=(a.reuse_ab/(tag+('ON' if mode=='LIPM' else 'OFF'))).resolve() if reused else root/(tag+mode)
                r=load(folder,vx,mode,a.duration) if reused else run_case(repo,folder,vx,mode,a)
                cases[mode]=r; summaries.append({**r[0],'mode':mode,'reused':reused,'data_dir':str(folder)})
            except Exception as e:
                failures.append(dict(vx_mps=vx,mode=mode,error=str(e))); print(f'ERROR: {e}',file=sys.stderr)
        if len(cases)==3:
            hi=math.floor((min(r[0]['time_s'] for r in cases.values())+1e-8)/.02)*.02
            for name,end in [('common',hi),('pre_fall_0p8_to_3s',min(hi,3.))]:
                if end>.8:
                    m,j=metrics(vx,cases,.8,end,name); common.extend(m); joints.extend(j)
        if cases and not a.no_plots:
            try:
                ab.compare_plots(root,vx,cases,2.,2.8)
                source_plot(root,vx,cases)
            except Exception as e:
                failures.append(dict(vx_mps=vx,mode='plot',error=str(e))); print(f'Plot error: {e}',file=sys.stderr)
        ab.write_table(root/'summary_all.csv',summaries)
        ab.write_table(root/'comparison_common_window.csv',common)
        ab.write_table(root/'stance_joint_metrics.csv',joints)
        (root/'failures.json').write_text(json.dumps(failures,indent=2),encoding='utf-8')
    print(f'\nResults: {root}'); return int(bool(failures))


if __name__=='__main__':
    if len(sys.argv)>2 and sys.argv[1]=='--worker':
        raise SystemExit(worker(sys.argv[2],sys.argv[3:]))
    raise SystemExit(main())

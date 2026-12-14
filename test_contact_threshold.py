"""Run native V7 bal05 + exact6_active baseline, then audit contact thresholds.
Run from repository root: python test_contact_threshold.py --gui
Two native simulations (20/60 mm/s); no source modifications or controller patches.
--input reads existing physics logs; --reanalyze recovers a prior run.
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


THRESHOLDS = (1., .5, .1, .01, .001, 0.)
LABELS = [f'fz_gt_{x:g}N' for x in THRESHOLDS] + ['contact_count_gt_0']
COLUMNS = ['t_start_s','t_end_s','step','plan_L','plan_R','load_L','load_R','count_L','count_R','w_meas_at_cmdF_L_fz','w_meas_at_cmdF_R_fz']


def read_log(path):
    with path.open(newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        missing = set(COLUMNS)-set(reader.fieldnames or [])
        if missing:
            raise ValueError(f'{path}: missing columns {sorted(missing)}')
        a = np.array([[float(r[k]) for k in COLUMNS] for r in reader], dtype=float)
    if a.ndim != 2 or not len(a) or not np.isfinite(a).all():
        raise ValueError(f'{path}: empty/nonfinite data')
    t, te, step = a[:,:3].T
    dt = float(np.median(te-t))
    if dt <= 0 or not np.allclose(te-t, dt, atol=1e-8, rtol=0) or not np.allclose(t[1:], te[:-1], atol=1e-8, rtol=0):
        raise ValueError(f'{path}: inconsistent physics clock')
    if not np.isin(a[:,3:7], [0,1]).all() or np.any(a[:,7:9]<0) or not np.equal(a[:,7:9],np.floor(a[:,7:9])).all():
        raise ValueError(f'{path}: invalid plan/load/count')
    p, load, count, fz = a[:,3:5].astype(bool), a[:,5:7].astype(bool), a[:,7:9].astype(int), a[:,9:11]
    if not np.array_equal(load, fz>1):
        raise ValueError(f'{path}: logged load differs from Fz>1N; inspect reference frame and threshold')
    return t,te,step.astype(int),dt,p,count,fz


def pct(mask):
    return 100*float(np.mean(mask)) if len(mask) else float('nan')


def longest(mask,dt):
    edges = np.flatnonzero(np.diff(np.r_[False,mask,False].astype(int)))
    return float(np.max(edges[1::2]-edges[::2])*dt*1000) if len(edges) else 0.


def write_csv(path, rows):
    if rows:
        with path.open('w',newline='',encoding='utf-8-sig') as f:
            w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)


def analyze(path,start,end,out,plot=True):
    t,te,step,dt,p,count,fz=read_log(path)
    if t[0]>start+1e-8 or te[-1]<end-1e-8:
        raise ValueError(f'{path}: incomplete requested interval [{start},{end})')
    keep=(t>=start-1e-8)&(t<end-1e-8)
    t,te,step,p,count,fz=(a[keep] for a in (t,te,step,p,count,fz))
    dsp=p.all(1);ssp=p.sum(1)==1
    if not dsp.any() or not ssp.any(): raise ValueError('Need DSP and SSP samples')
    ids=np.unique(step[dsp]); groups=[(j,(step==j)&dsp) for j in ids]
    weaker=fz.min(1); rows=[]; events=[]; signals=[fz>x for x in THRESHOLDS]+[count>0]
    name=path.name.removesuffix('_physics.csv'); m=re.search(r'(\d+)mmps',name); v=int(m.group(1)) if m else name
    for label,c in zip(LABELS,signals):
        both=c.all(1); neither=~c.any(1); match=(p==c).all(1)
        overlap=[]; longest_runs=[]
        for j,g in groups:
            ms=float(both[g].sum()*dt*1000); run=longest(both[g],dt)
            overlap.append(ms);longest_runs.append(run)
            events.append(dict(vx_mmps=v,criterion=label,step=int(j),planned_dsp_ms=float(g.sum()*dt*1000),both_contact_ms=ms,longest_continuous_both_ms=run,weak_fz_max_N=float(weaker[g].max())))
        rows.append(dict(vx_mmps=v,criterion=label,samples=len(t),dsp_samples=int(dsp.sum()),ssp_samples=int(ssp.sum()),dsp_match_pct=pct(match[dsp]),ssp_match_pct=pct(match[ssp]),overall_match_pct=pct(match),both_in_dsp_samples=int((both&dsp).sum()),both_in_dsp_total_ms=float((both&dsp).sum()*dt*1000),both_in_ssp_pct=pct(both[ssp]),neither_contact_pct=pct(neither),dsp_steps_with_both=int(np.count_nonzero(overlap)),dsp_steps_total=len(ids),median_dsp_overlap_ms=float(np.median(overlap)),max_dsp_overlap_ms=float(max(overlap)),max_continuous_dsp_overlap_ms=float(max(longest_runs)),weak_fz_dsp_mean_N=float(weaker[dsp].mean()),weak_fz_dsp_p95_N=float(np.percentile(weaker[dsp],95)),weak_fz_dsp_max_N=float(weaker[dsp].max())))
    # Raw signal diagnostics: count and force need not agree near zero load.
    cc=count>0
    diagnostics=dict(vx_mmps=v,dt_ms=1000*dt,count_positive_but_fz_nonpositive_foot_samples=int((cc&(fz<=0)).sum()),count_zero_but_fz_positive_foot_samples=int((~cc&(fz>0)).sum()),weak_fz_dsp_min_N=float(weaker[dsp].min()),weak_fz_dsp_mean_N=float(weaker[dsp].mean()),weak_fz_dsp_p95_N=float(np.percentile(weaker[dsp],95)),weak_fz_dsp_max_N=float(weaker[dsp].max()))
    if plot:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(figsize=(10,4.7),layout='constrained')
        x=np.arange(len(rows)); w=.36
        ax.bar(x-w/2,[r['dsp_match_pct'] for r in rows],w,label='DSP match')
        ax.bar(x+w/2,[r['ssp_match_pct'] for r in rows],w,label='SSP match')
        ax.set_xticks(x,[f'Fz > {n:g} N' for n in THRESHOLDS]+['Count > 0'],rotation=20,ha='right');ax.set_ylim(0,105);ax.set_ylabel('Match (%)');ax.set_title(f'Contact criterion comparison | {v} mm/s');ax.legend();ax.grid(axis='y',alpha=.2)
        fig.savefig(out/f'{name}_thresholds.png',dpi=160);plt.close(fig)
        # Show the DSP with the greatest positive-force overlap and neighboring SSP.
        best=max(groups,key=lambda item: int(((fz>0).all(1)&item[1]).sum()))[1]
        lo=max(start,float(t[best][0])-.04);hi=min(end,float(te[best][-1])+.16); g=(t>=lo-1e-8)&(t<hi-1e-8)
        fig,ax=plt.subplots(3,1,sharex=True,figsize=(11,7),layout='constrained')
        for a in ax:
            a.fill_between(te[g],0,1,where=dsp[g],step='post',transform=a.get_xaxis_transform(),alpha=.12,label='planned DSP')
        for i,s in enumerate('LR'):
            ax[0].plot(te[g],fz[g,i],label=s);ax[1].step(te[g],count[g,i],where='post',label=s)
        ax[0].axhline(1,ls='--',lw=1,label='1 N');ax[0].set_ylabel('Fz (N)');ax[1].set_ylabel('Contact count')
        ax[2].plot(te[g],weaker[g],label='min(Fz L, Fz R)');ax[2].axhline(1,ls='--',lw=1);ax[2].set_ylabel('Weak foot Fz (N)');ax[2].set_xlabel('Time (s)');ax[2].set_ylim(bottom=min(-.02,float(weaker[g].min())),top=max(1.1,min(10.,float(weaker[g].max())*1.1)))
        for a in ax:a.grid(alpha=.2);a.legend(loc='upper right')
        fig.suptitle(f'Contact forces and counts | {v} mm/s');fig.savefig(out/f'{name}_detail.png',dpi=160);plt.close(fig)
        fig,axes=plt.subplots(2,1,sharex=True,figsize=(12,5),layout='constrained')
        for i,s in enumerate('LR'):
            for k,(label,signal) in enumerate((('Plan',p),('Fz > 1 N',fz>1),('Fz > 0 N',fz>0),('Count > 0',cc))):
                axes[i].step(te,signal[:,i].astype(float)*.7+1.2*k,where='pre',label=label,lw=.9)
            axes[i].set_yticks([.35+1.2*k for k in range(4)],['Plan','Fz > 1 N','Fz > 0 N','Count > 0'])
            axes[i].set_ylabel(s+' foot');axes[i].grid(axis='x',alpha=.2)
        axes[-1].set_xlabel('Time (s)');fig.suptitle(f'Planned vs measured contact | {v} mm/s')
        fig.savefig(out/f'{name}_contact_timeline.png',dpi=160);plt.close(fig)
    return rows,events,diagnostics


def native_command(root,folder,v,duration,gui,plot):
    cmd=[sys.executable,'-m','main copy.test_walking_controller',
         '--hz','50','--vx',str(v),'--duration',str(duration),
         '--dsp-ms','40','--ssp-ms','160','--height-mm','8','--emf','.8',
         '--velocity-gain','2','--qy','15','--qvy','1','--discretization','euler',
         '--ik-base','nominal','--swing-lookahead','1','--out',str(folder)]
    if gui: cmd+=['--gui','--view-speed','.5','--view-hold','1.5']
    if plot: cmd+=['--plot']
    return cmd


def single_file(folder,suffix):
    files=sorted(folder.glob('*'+suffix))
    require(len(files)==1,f'{folder}: expected one {suffix}, found {len(files)}')
    return files[0]


def analyze_native(folder,v,duration,start,end,out,plot):
    j=json.loads(single_file(folder,'_summary.json').read_text(encoding='utf-8-sig'))
    check_summary(j,v,duration)
    f=single_file(folder,'_physics.csv')
    rr,ee,dd=analyze(f,start,end,out,plot)
    require(abs(dd['dt_ms']-.5)<1e-7,'Expected 0.5 ms physics sampling')
    require(len(rr)==len(LABELS),'Unexpected number of contact criteria')
    # Verify that the original 1 N criterion reproduces native summary for its exact interval.
    if start==1 and end==6:
        require(abs(rr[0]['dsp_match_pct']/100-j['dsp_match_1to6s'])<1e-10 and abs(rr[0]['ssp_match_pct']/100-j['ssp_match_1to6s'])<1e-10,'Native 1 N contact statistics mismatch')
    return rr,ee,dd,j


def print_rows(rr):
    print('criterion             DSP match    SSP match   DSP overlap total (ms)',flush=True)
    for r in rr:
        print(f"{r['criterion']:<21} {r['dsp_match_pct']:9.3f}% {r['ssp_match_pct']:9.3f}% {r['both_in_dsp_total_ms']:12.3f}",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--check',action='store_true');p.add_argument('--dry-run',action='store_true')
    p.add_argument('--gui',action='store_true');p.add_argument('--no-plot',action='store_true')
    p.add_argument('--duration',type=float,choices=(6.,16.),default=6.)
    p.add_argument('--start',type=float,default=1.);p.add_argument('--end',type=float)
    p.add_argument('--out',type=Path);p.add_argument('--timeout',type=float,default=300.)
    p.add_argument('--input',type=Path,help='Offline mode: existing physics CSV or folder')
    p.add_argument('--reanalyze',type=Path,help='Recover analysis from a previous native run')
    a=p.parse_args();root=a.root.resolve();duration=a.duration
    if not math.isfinite(a.timeout) or a.timeout<=0:p.error('Positive timeout required')
    if a.input and a.reanalyze:p.error('--input and --reanalyze are mutually exclusive')
    if (a.input or a.reanalyze) and (a.check or a.dry_run):p.error('Offline mode cannot use --check or --dry-run')
    if a.reanalyze:
        if a.out:p.error('--reanalyze uses its original output directory')
        out=a.reanalyze.resolve();info=json.loads((out/'manifest.json').read_text(encoding='utf-8'))
        require(info['reference_commit']==REV and info['speeds_mps']==[.02,.06],'Unexpected result manifest')
        duration=float(info['duration_s'])
    else:
        out=(a.out or root/'main copy'/'contact_threshold_results'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')).resolve()
    end=duration if a.end is None else a.end
    if not np.isfinite([a.start,end]).all() or not 0<=a.start<end:p.error('Require 0 <= start < end')
    if not a.input and end>duration:p.error('End must not exceed simulation duration')
    if not a.input and not a.reanalyze:
        hashes=check_source(root)
        print('CHECK PASS: source matches bal05 + exact6_active a720365 (LF/CRLF accepted).',flush=True)
        if a.check:return 0
        if a.dry_run:
            for v in (.02,.06):print(subprocess.list2cmdline(native_command(root,out/f'baseline_{1000*v:g}mmps',v,duration,a.gui,not a.no_plot)))
            return 0
        out.mkdir(parents=True,exist_ok=False)
        git=subprocess.run(['git','rev-parse','HEAD'],cwd=root,capture_output=True,text=True).stdout.strip()
        info=dict(reference_commit=REV,git_head=git,source_sha256=hashes,script_sha256=sha(Path(__file__)),versions=versions(),python=sys.version,planning=EXPECTED_PLANNING,srbd=EXPECTED_SRBD,srbd_formulation='exact6_active',speeds_mps=[.02,.06],duration_s=duration,gui=a.gui,thresholds_N=list(THRESHOLDS),criteria=LABELS,eval_start_s=a.start,eval_end_s=end,physics_dt_s=PHYS_DT,method='Native baseline simulation; threshold changes only in offline analysis')
        (out/'manifest.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
    rows=[];events=[];diag=[];runs=[];failed=False
    if a.input:
        path=a.input.resolve()
        if path.is_file():files=[path]
        elif path.is_dir():files=sorted(path.glob('*_physics.csv')) or sorted(path.glob('lipm_k_*/*_physics.csv'))
        else:files=[]
        if not files:p.error(f'No baseline physics CSV in {path}')
        out.mkdir(parents=True,exist_ok=False)
        for f in files:
            print(f'\n{f.name}',flush=True)
            rr,ee,dd=analyze(f,a.start,end,out,not a.no_plot)
            rows.extend(rr);events.extend(ee);diag.append(dd);print_rows(rr)
        (out/'inputs.txt').write_text(f'interval=[{a.start}, {end})\n'+'\n'.join(str(f) for f in files),encoding='utf-8')
    else:
        for v in (.02,.06):
            folder=out/f'baseline_{1000*v:g}mmps'
            record=dict(vx_mps=v,folder=folder.name,status='error')
            print(f'\nBaseline | vx={v:g} m/s | {duration:g} s',flush=True)
            try:
                if not a.reanalyze:
                    folder.mkdir()
                    require(check_source(root)==hashes,'Source changed during test')
                    cmd=native_command(root,folder,v,duration,a.gui,not a.no_plot)
                    with (folder/'run.log').open('w',encoding='utf-8') as log:
                        ret=subprocess.run(cmd,cwd=root,stdout=log,stderr=subprocess.STDOUT,timeout=a.timeout)
                    require(ret.returncode==0,f'Native process exit {ret.returncode}; see run.log')
                    require(check_source(root)==hashes,'Source changed during test')
                # Preserve native summary even when analysis rejects a failed or incomplete run.
                record.update(json.loads(single_file(folder,'_summary.json').read_text(encoding='utf-8-sig')))
                rr,ee,dd,j=analyze_native(folder,v,duration,a.start,end,out,not a.no_plot)
                rows.extend(rr);events.extend(ee);diag.append(dd)
                record.update(status='ok')
                print(f"  completed | pass={j['walking_diagnostic_pass']} | dx={1000*j['dx_m']:.3f} mm",flush=True)
                print_rows(rr)
                if not j['walking_diagnostic_pass']:failed=True
            except Exception as e:
                failed=True;record.update(status='error',error=str(e));print('  FAILED:',e,flush=True)
                if folder.is_dir():(folder/'analysis_error.log').write_text(traceback.format_exc(),encoding='utf-8')
            runs.append(record)
            # Save each run immediately to preserve successful partial results.
            suffix='_recovered' if a.reanalyze else ''
            write_csv(out/f'run_summary{suffix}.csv',runs)
            write_csv(out/f'comparison{suffix}.csv',rows);write_csv(out/f'dsp_per_step{suffix}.csv',events);write_csv(out/f'diagnostics{suffix}.csv',diag)
    if a.input:
        write_csv(out/'comparison.csv',rows);write_csv(out/'dsp_per_step.csv',events);write_csv(out/'diagnostics.csv',diag)
    print('\nResults:',out,flush=True)
    return int(failed)

if __name__=='__main__':
    raise SystemExit(main())

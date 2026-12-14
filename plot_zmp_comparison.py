"""Plot nominal, LIPM predicted, SRBD commanded and measured ZMP (V7).
Run from repository root: python plot_zmp_comparison.py
If logs are missing: python plot_zmp_comparison.py --rerun --gui
Requires numpy, matplotlib; rerun additionally requires test_dsp_load_transfer.py.
No controller source modifications.
"""
import argparse
import csv
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

DT = .02
PHYS_DT = .0005
STEP = .2
DSP = .04
CYCLE = .4
SPEEDS = (20, 60)
SIGNALS = ('ref', 'lipm', 'cmd', 'meas')
LABELS = ('Nominal ZMP', 'LIPM predicted ZMP', 'SRBD wrench ZMP', 'Actual wrench ZMP')
STYLES = ('--', '-.', '-', '-')
COLORS = ('#222222', '#3366bb', '#e08020', '#15967c')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path, columns):
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        require(set(columns) <= set(reader.fieldnames or []), f'Missing columns: {path}')
        data = [[float(row[k]) for k in columns] for row in reader]
    a = np.asarray(data, dtype=float)
    require(a.ndim == 2 and len(a), f'Empty CSV: {path}')
    return dict(zip(columns, a.T))


def load(folder):
    cols = ['t_start_s', 't_end_s', 'step', 'stance']
    cols += [f'zmp_{s}_{a}_{k}' for s in ('ref', 'lipm') for a in 'xy' for k in ('k','k1')]
    cols += [f'zmp_cmd_{a}' for a in 'xy']
    c = read(folder / 'preview_extra.csv', cols)
    m = read(folder / 'physics_extra.csv', ['t_end_s', 'zmp_meas_x', 'zmp_meas_y'])
    t0, t1, t = c['t_start_s'], c['t_end_s'], m['t_end_s']
    require(np.isfinite(t).all() and np.isfinite(t0).all() and np.isfinite(t1).all(), 'Invalid timestamps')
    require(np.allclose(t0, np.arange(len(t0))*DT, atol=1e-7, rtol=0) and np.allclose(t1,t0+DT,atol=1e-7,rtol=0), 'Incomplete/nonbaseline control grid')
    n = round(DT/PHYS_DT)
    require(len(t)==len(t0)*n and np.allclose(t,(np.arange(len(t))+1)*PHYS_DT,atol=1e-7,rtol=0), 'Incomplete/nonbaseline physics grid')
    k = np.repeat(np.arange(len(t0)), n)
    frac = np.tile(np.arange(1,n+1)/n,len(t0))
    require(np.array_equal(c['step'],np.arange(len(t0))//10), 'Unexpected step schedule')
    d = {'time':t,'k':k,'dsp':k%10<2,'step':c['step'][k].astype(int)}
    for a in 'xy':
        for s in ('ref','lipm'):
            d[s+a] = 1000*((1-frac)*c[f'zmp_{s}_{a}_k'][k]+frac*c[f'zmp_{s}_{a}_k1'][k])
        d['cmd'+a] = 1000*c['zmp_cmd_'+a][k]
        d['meas'+a] = 1000*m['zmp_meas_'+a]
    return d,c


def write_csv(path, rows):
    require(bool(rows), f'No rows: {path}')
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def metrics(d,v,start):
    tail=d['time']-PHYS_DT>=start-1e-8
    rows=[]
    for phase,mask in [('all',tail),('DSP',tail & d['dsp']),('SSP',tail & ~d['dsp'])]:
        for a in 'xy':
            for x,y in [('lipm','ref'),('cmd','ref'),('meas','ref'),('cmd','lipm'),('meas','lipm'),('meas','cmd')]:
                valid=mask & np.isfinite(d[x+a]) & np.isfinite(d[y+a]); e=d[x+a][valid]-d[y+a][valid]
                rows.append(dict(vx_mmps=v,phase=phase,axis=a,comparison=f'{x}_minus_{y}',total_samples=int(mask.sum()),valid_samples=len(e),rmse_mm=float(np.sqrt(np.mean(e**2))) if len(e) else '',mae_mm=float(np.mean(np.abs(e))) if len(e) else '',bias_mm=float(np.mean(e)) if len(e) else '',max_abs_mm=float(np.max(np.abs(e))) if len(e) else ''))
    return rows


def phase_average(d,start):
    # Complete gait cycles only; preserve exact right-end physics sample alignment.
    n=round(CYCLE/PHYS_DT); nc=len(d['time'])//n; first=int(np.ceil((start-1e-8)/CYCLE))
    require(nc>first,'No complete gait cycles for averaging')
    bins=round(DT/PHYS_DT); t=(np.arange(n//bins)+.5)*DT*1000
    avg={}
    for a in 'xy':
        for s in SIGNALS:
            x=d[s+a][:nc*n].reshape(nc,n)[first:]
            if a=='x':
                # Remove forward displacement between cycles with one shared origin.
                ref=d['refx'][:nc*n].reshape(nc,n)[first:]
                x=x-ref[:,0,None]
            z=x.reshape(nc-first,n//bins,bins)
            avg[s+a]=np.nanmean(z,axis=(0,2))
    return t,avg,nc-first


def shade(ax,lo,hi,relative=0.,scale=1.):
    for j in range(max(0,int(np.floor(lo/STEP))),int(np.ceil(hi/STEP))+1):
        a=max(lo,j*STEP); b=min(hi,j*STEP+DSP)
        if b>a: ax.axvspan((a-relative)*scale,(b-relative)*scale,color='0.85',alpha=.55,zorder=-5)


def traces(ax,d,c,a,lo,hi,relative=0.,scale=1.):
    t=d['time']; mask=(t>lo+1e-8)&(t<=hi+1e-8)
    require(mask.any(),'Empty plot window')
    # Use native planner nodes for reference/predicted, true ZOH for SRBD,
    # and native 0.5 ms samples for measured. Do not smooth measured data.
    nodes=np.r_[c['t_start_s'],c['t_end_s'][-1]]
    ids=(nodes>=lo-1e-8)&(nodes<=hi+1e-8)
    for i,s in enumerate(('ref','lipm')):
        y=1000*np.r_[c[f'zmp_{s}_{a}_k'],c[f'zmp_{s}_{a}_k1'][-1]]
        ax.plot((nodes[ids]-relative)*scale,y[ids],STYLES[i],color=COLORS[i],lw=1.6,label=LABELS[i])
    sel=(c['t_start_s']<hi-1e-8)&(c['t_end_s']>lo+1e-8)
    edges=np.r_[c['t_start_s'][sel],c['t_end_s'][sel][-1]]
    ax.stairs(1000*c['zmp_cmd_'+a][sel],(edges-relative)*scale,color=COLORS[2],lw=1.5,label=LABELS[2],baseline=None)
    ax.plot((t[mask]-relative)*scale,d['meas'+a][mask],color=COLORS[3],lw=1.15,label=LABELS[3])
    shade(ax,lo,hi,relative,scale); ax.set_xlim((lo-relative)*scale,(hi-relative)*scale)
    ax.set_ylabel(f'ZMP {a.upper()} (mm)'); ax.grid(alpha=.2); ax.legend(loc='best',fontsize=8,ncol=2)


def plot_speed(plt,d,c,v,out,start,cycle_start,dpi):
    end=float(c['t_end_s'][-1]); lo=cycle_start; hi=lo+CYCLE
    require(lo>=0 and hi<=end+1e-7,'Requested cycle outside run')
    require(abs(lo/CYCLE-round(lo/CYCLE))<1e-7,'--cycle-start must align to 0.4 s gait cycle')
    for name,l,h,rel,scale in [('full',0,end,0,1),('cycle',lo,hi,lo,1000),('dsp_zoom',max(0,lo-.04),lo+.08,lo,1000)]:
        for a in 'xy':
            fig,ax=plt.subplots(figsize=(13,4.7),layout='constrained')
            traces(ax,d,c,a,l,h,rel,scale)
            ax.set_xlabel('Time (s)' if scale==1 else 'Time relative to cycle start (ms)')
            ax.set_title(f'{v} mm/s | {name} | gray = nominal DSP')
            fig.savefig(out/f'zmp_{a}_{name}_{v}mmps.png',dpi=dpi)
            if not plt.isinteractive(): plt.close(fig)
    t,avg,n=phase_average(d,start)
    write_csv(out/f'phase_average_{v}mmps.csv',[dict(phase_ms=float(tt),**{k:float(x[i]) for k,x in avg.items()}) for i,tt in enumerate(t)])
    for a in 'xy':
        fig,ax=plt.subplots(figsize=(12,4.7),layout='constrained')
        for i,s in enumerate(SIGNALS): ax.plot(t,avg[s+a],STYLES[i],color=COLORS[i],lw=1.7,marker='.',label=LABELS[i])
        shade(ax,0,CYCLE,0,1000);ax.set(xlim=(0,400),xlabel='Gait phase (ms)',ylabel=f'ZMP {a.upper()} (mm)',title=f'{v} mm/s | {n} complete cycles | 20 ms bin means'+(' | shared X origin removed per cycle' if a=='x' else ''))
        ax.legend(ncol=2);ax.grid(alpha=.2);fig.savefig(out/f'zmp_{a}_phase_average_{v}mmps.png',dpi=dpi)
        if not plt.isinteractive(): plt.close(fig)
    return t,avg


def valid_run(p):
    return all((p/f'baseline_{v}mmps'/f).is_file() for v in SPEEDS for f in ('preview_extra.csv','physics_extra.csv'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--input',type=Path,help='Existing dsp_load_transfer_results/<timestamp>')
    p.add_argument('--rerun',action='store_true');p.add_argument('--gui',action='store_true',help='MuJoCo viewer for rerun')
    p.add_argument('--show',action='store_true',help='Open Matplotlib figures after saving')
    p.add_argument('--cycle-start',type=float,default=4.0);p.add_argument('--eval-start',type=float,default=1.0)
    p.add_argument('--out',type=Path);p.add_argument('--dpi',type=int,default=180)
    a=p.parse_args();root=a.root.resolve(); require(not(a.input and a.rerun),'Choose --input or --rerun')
    require(not a.gui or a.rerun,'--gui requires --rerun')
    require(np.isfinite([a.cycle_start,a.eval_start]).all() and a.eval_start>=0,'Invalid times')
    runs=root/'main copy'/'dsp_load_transfer_results'; stamp=datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    if a.rerun:
        helper=root/'test_dsp_load_transfer.py';require(helper.is_file(),f'Missing {helper}; restore from GitHub')
        source=runs/stamp
        cmd=[sys.executable,str(helper),'--root',str(root),'--out',str(source),'--no-plot']
        if a.gui: cmd.append('--gui')
        subprocess.run(cmd,cwd=root,check=True)
    elif a.input: source=a.input.resolve()
    else:
        candidates=sorted((x for x in runs.glob('*') if x.is_dir() and valid_run(x)),reverse=True)
        require(bool(candidates),'No complete DSP logs. Run with --rerun (optionally --gui).')
        source=candidates[0]
    require(valid_run(source),f'Missing input logs in {source}')
    out=(a.out or root/'main copy'/'zmp_comparison_results'/stamp).resolve();out.mkdir(parents=True,exist_ok=False)
    import matplotlib
    if not a.show: matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    if a.show: plt.ion()
    allrows=[];averages={}
    for v in SPEEDS:
        d,c=load(source/f'baseline_{v}mmps');allrows+=metrics(d,v,a.eval_start)
        averages[v]=plot_speed(plt,d,c,v,out,a.eval_start,a.cycle_start,a.dpi)
    write_csv(out/'zmp_rmse.csv',allrows)
    # Direct comparison of both speeds for the lateral ZMP.
    fig,axes=plt.subplots(2,1,figsize=(12,8),sharex=True,layout='constrained')
    for ax,v in zip(axes,SPEEDS):
        t,avg=averages[v]
        for i,s in enumerate(SIGNALS): ax.plot(t,avg[s+'y'],STYLES[i],color=COLORS[i],marker='.',label=LABELS[i])
        shade(ax,0,CYCLE,0,1000);ax.set_ylabel('ZMP Y (mm)');ax.set_title(f'{v} mm/s');ax.legend(ncol=2);ax.grid(alpha=.2)
    axes[-1].set(xlim=(0,400),xlabel='Gait phase (ms)');fig.savefig(out/'zmp_y_both_speeds.png',dpi=a.dpi)
    (out/'manifest.json').write_text(json.dumps(dict(source=str(source),eval_start_s=a.eval_start,cycle_start_s=a.cycle_start,dt_s=DT,physics_dt_s=PHYS_DT,dsp_s=DSP,ssp_s=STEP-DSP,method='Reference/LIPM linear interpolation for metrics; SRBD held per interval; measured native samples. Phase average 20 ms bins, complete cycles only.'),indent=2),encoding='utf-8')
    print('Input:',source);print('Results:',out)
    for r in allrows:
        if r['axis']=='y' and r['comparison'] in ('lipm_minus_ref','meas_minus_cmd'): print(f"{r['vx_mmps']} mm/s | {r['phase']} | {r['comparison']} | RMSE = {r['rmse_mm']} mm")
    if a.show: plt.ioff();plt.show()


if __name__=='__main__': main()

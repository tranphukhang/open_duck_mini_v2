#!/usr/bin/env python3
"""Sweep LIPM velocity feedforward gain and inverse-BAM EMF ratio (TH3 baseline).
Run from repo root. No edits to controller source. Standard library only.
"""
import argparse
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import subprocess
import sys
from datetime import datetime

ROOT = Path(__file__).resolve().parent
SRC = ROOT / 'main copy'
BASELINE = (2.0, 0.8)
FILES = ('config.py', 'walking_controller.py', 'dynamics_feedforward.py',
         'inverse_bam.py', 'standing_controller.py', 'test_walking_controller.py',
         'srbd_mpc.py', 'srbd_model.py', 'swing_trajectory.py', 'motion_planner.py')


def dump_csv(path, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    if not keys:
        return
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader(); w.writerows(rows)
    tmp.replace(path)


def verify_source():
    for name in FILES:
        if not (SRC / name).is_file():
            raise RuntimeError(f'Missing main copy/{name}; put script in repository root.')
    walking = (SRC / 'walking_controller.py').read_text(encoding='utf-8')
    ff = (SRC / 'dynamics_feedforward.py').read_text(encoding='utf-8')
    if 'vx_ref=float(p.com_vel[0,0])' not in walking:
        raise RuntimeError('LIPM velocity source not confirmed; inspect walking_controller.py.')
    if 'gravity=self.gravity_bias(data)' not in ff or 'parts=[gravity[idx]' not in ff:
        raise RuntimeError('TH3 gravity-only baseline not confirmed.')
    return {n: hashlib.sha256((SRC / n).read_bytes()).hexdigest() for n in FILES}


def cmd_for(a, kv, emf, vx, folder):
    cmd = [sys.executable, '-u', '-m', 'main copy.run', '--hz', '50',
           '--vx', str(vx), '--duration', '6', '--dsp-ms', '40', '--ssp-ms', '160',
           '--height-mm', '8', '--velocity-gain', str(kv), '--emf', str(emf),
           '--qy', '15', '--qvy', '1', '--discretization', 'euler',
           '--ik-base', 'nominal', '--swing-lookahead', '1', '--out', str(folder)]
    if a.gui:
        cmd += ['--gui', '--view-speed', '0.5', '--view-hold', '1.5']
    if not a.no_plots:
        cmd += ['--plot']
    return cmd


def summarize_case(folder, kv, emf, vx, returncode):
    row = dict(velocity_gain=kv, emf=emf, vx_mps=vx, folder=folder.name,
               returncode=returncode, status='error', eligible=False)
    files = list(folder.glob('*_summary.json'))
    if len(files) != 1:
        row['error'] = f'Expected one summary, found {len(files)}'; return row
    try:
        s = json.loads(files[0].read_text(encoding='utf-8'))
        for name, expected in [('vx_mps', vx), ('velocity_gain', kv), ('emf', emf),
                               ('hz', 50), ('dsp_ms', 40), ('ssp_ms', 160),
                               ('height_mm', 8), ('qy', 15), ('qvy', 1),
                               ('swing_lookahead', 1), ('lipm_steps', 40),
                               ('srbd_steps', 10), ('lipm_dt_s', .02), ('srbd_dt_s', .02)]:
            if abs(float(s[name]) - expected) > 1e-9:
                raise ValueError(f'Settings mismatch: {name}')
        if s['discretization'] != 'euler' or s['split'] or s['ik_base'] != 'nominal':
            raise ValueError('Controller configuration mismatch')
        for k, val in s.items():
            if k in row:
                continue
            row[k] = json.dumps(val) if isinstance(val, (list, dict)) else val
        completed = (s['stop'] == 'completed' and abs(s['time_s']-6) < 1e-6
                     and s['control_samples'] == 300 and s['physics_samples'] == 12000)
        row['status'] = 'completed' if completed else 'stopped'
        if returncode != 0:
            row['status'] = 'error'
        if 'request_m' in s and abs(s['request_m']) > 1e-12:
            row['distance_rel_error'] = abs(s['dx_m']-s['request_m'])/abs(s['request_m'])
        if s.get('rmse_cycle_mean_vx_mps') is not None:
            row['normalized_cycle_rmse'] = s['rmse_cycle_mean_vx_mps']/abs(vx)
        if s.get('com_ref_rmse_m'):
            row['com_x_rmse_m'] = s['com_ref_rmse_m'][0]
        # Native PASS = survival/progress, not contact fidelity. Add no flight
        # in steady evaluation [1,6) and reject truncated/failed simulations.
        row['eligible'] = (returncode == 0 and completed and s.get('walking_diagnostic_pass') is True
                           and s.get('neither_gt1N_1to6s') == 0
                           and math.isfinite(row.get('normalized_cycle_rmse', math.inf)))
    except (ValueError, KeyError, TypeError, OSError) as e:
        row.update(status='error', eligible=False, error=str(e))
    return row


def rank_pairs(rows, velocities):
    pairs = []
    for kv, emf in dict.fromkeys((r['velocity_gain'], r['emf']) for r in rows):
        group = [r for r in rows if r['velocity_gain'] == kv and r['emf'] == emf]
        ok = len(group) == len(velocities) and all(r['eligible'] for r in group)
        p = dict(velocity_gain=kv, emf=emf, runs=len(group), eligible=ok,
                 baseline=(kv, emf) == BASELINE)
        for r in group:
            tag = f"{r['vx_mps']*1000:g}mmps"
            for key in ('status', 'stop', 'time_s', 'walking_diagnostic_pass', 'dx_m',
                        'distance_rel_error', 'rmse_cycle_mean_vx_mps', 'rmse_vx_mps',
                        'max_tilt_deg', 'rmse_fz_N', 'stance_torque_rmse_Nm',
                        'dsp_match_1to6s', 'ssp_match_1to6s', 'neither_gt1N_1to6s',
                        'controller_p95_ms', 'controller_overruns'):
                p[f'{tag}_{key}'] = r.get(key)
        if ok:
            p['mean_normalized_cycle_rmse'] = sum(r['normalized_cycle_rmse'] for r in group)/len(group)
            p['mean_distance_rel_error'] = sum(r['distance_rel_error'] for r in group)/len(group)
            p['worst_tilt_deg'] = max(r['max_tilt_deg'] for r in group)
            p['min_ssp_match'] = min(r['ssp_match_1to6s'] for r in group)
        pairs.append(p)
    pairs.sort(key=lambda p: (not p['eligible'], p.get('mean_normalized_cycle_rmse', math.inf),
                              p.get('mean_distance_rel_error', math.inf)))
    for i, p in enumerate((p for p in pairs if p['eligible']), 1):
        p['rank'] = i
    return pairs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--kv', nargs='+', type=float, default=[1, 1.5, 2, 2.5, 3])
    ap.add_argument('--emf', nargs='+', type=float, default=[.4, .6, .8, 1])
    ap.add_argument('--vx', nargs='+', type=float, default=[.02, .06])
    ap.add_argument('--gui', action='store_true', help='Show each simulation; default headless')
    ap.add_argument('--no-plots', action='store_true')
    ap.add_argument('--compact', action='store_true', help='Delete only newly produced physics CSV after valid summary; keep controls, summaries, plots and logs')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--timeout', type=float, default=300, help='Per-case timeout in seconds')
    ap.add_argument('--out', type=Path, default=SRC/'lipm_velocity_emf_results')
    a = ap.parse_args()
    if not all(math.isfinite(x) and x >= 0 for x in a.kv) or not all(math.isfinite(x) and 0 <= x <= 1 for x in a.emf) or not all(math.isfinite(x) and 0 < x <= .06 for x in a.vx) or not math.isfinite(a.timeout) or a.timeout <= 0:
        ap.error('Require finite Kv>=0, 0<=EMF<=1, 0<vx<=0.06, timeout>0')
    a.kv, a.emf, a.vx = [list(dict.fromkeys(x)) for x in (a.kv, a.emf, a.vx)]
    hashes = verify_source()
    pairs = list(itertools.product(a.kv, a.emf))
    # Run reference first if included in requested grid.
    if BASELINE in pairs:
        pairs.remove(BASELINE); pairs.insert(0, BASELINE)
    cases = [(kv, emf, vx) for kv, emf in pairs for vx in a.vx]
    print(f'LIPM source | {len(pairs)} gain pairs x {len(a.vx)} velocities = {len(cases)} cases', flush=True)
    if a.dry_run:
        for kv, emf, vx in cases:
            print(f'Kv={kv:g}, EMF={emf:g}, vx={vx:g}:', subprocess.list2cmdline(cmd_for(a, kv, emf, vx, Path('CASE_DIR'))))
        return
    out = a.out.resolve()/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True, exist_ok=False)
    try:
        commit = subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
        dirty = subprocess.check_output(['git','status','--porcelain','--','main copy'],cwd=ROOT,text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = None, None
    manifest = dict(commit=commit, tracked_source_status_before=dirty, sha256=hashes,
                    velocity_source='LIPM p.com_vel[0,0]', gravity_only=True,
                    kv=a.kv, emf=a.emf, vx=a.vx, duration_s=6, gui=a.gui,
                    compact=a.compact, plots=not a.no_plots,
                    rank_rule='Both/all velocities: completed + native walking diagnostic + no flight in [1,6). Sort mean cycle RMSE / commanded vx, then mean relative distance error. Contact and runtime remain separate diagnostics.')
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    rows = []
    for i,(kv,emf,vx) in enumerate(cases,1):
        if verify_source() != hashes:
            raise RuntimeError('Controller source changed during sweep; stopping.')
        folder = out/f'kv{kv:g}_emf{emf:g}_{vx*1000:g}mmps'
        folder.mkdir()
        cmd = cmd_for(a,kv,emf,vx,folder)
        print(f'[{i}/{len(cases)}] Kv={kv:g}, EMF={emf:g}, vx={vx:g}',flush=True)
        with (folder/'run.log').open('w',encoding='utf-8') as log:
            log.write(subprocess.list2cmdline(cmd)+'\n'); log.flush()
            try:
                rc=subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=a.timeout).returncode
            except subprocess.TimeoutExpired:
                rc=124; log.write('\nSWEEP TIMEOUT\n')
            except OSError as e:
                rc=125; log.write(f'\nLAUNCH ERROR: {e}\n')
        row=summarize_case(folder,kv,emf,vx,rc)
        if a.compact and row['status'] in ('completed','stopped'):
            for p in folder.glob('*_physics.csv'):
                p.unlink()
        rows.append(row)
        dump_csv(out/'comparison.csv',rows)
        dump_csv(out/'ranking.csv',rank_pairs(rows,a.vx))
        print(f"  {row['status']} | pass={row.get('walking_diagnostic_pass')} | dx={row.get('dx_m')} | cycle RMSE={row.get('rmse_cycle_mean_vx_mps')}",flush=True)
    print('Results:',out)
    eligible=[p for p in rank_pairs(rows,a.vx) if p['eligible']]
    if eligible:
        print('Top eligible gain pair:',eligible[0]['velocity_gain'],eligible[0]['emf'], '| normalized cycle RMSE:',eligible[0]['mean_normalized_cycle_rmse'])
    else:
        print('No gain pair meets eligibility at all requested velocities.')

if __name__ == '__main__':
    main()

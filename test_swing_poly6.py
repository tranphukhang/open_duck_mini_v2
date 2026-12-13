"""A/B Z swing test for Open Duck V7, main copy. No source files modified."""
import argparse
import csv
import importlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime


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


def check_config():
    c = importlib.import_module('main copy.config').PlanningConfig()
    actual = (c.dt, c.dsp, c.ssp, c.swing_height, c.lipm_dt,
              c.horizon_ticks, c.srbd_dt, c.srbd_steps)
    expected = (.02, .04, .16, .008, .02, 40, .02, 10)
    if not all(math.isclose(x, y, abs_tol=1e-10) for x, y in zip(actual, expected)):
        raise RuntimeError(f'Baseline mismatch: {actual}; expected {expected}')


def worker(a):
    check_config()
    cls = install(a.shape)
    if a.mode == 'fixed':
        s = importlib.import_module('main copy.test_swing_controller')
        s.SwingTrajectory = cls
        m = s.mj.MjModel.from_xml_path(str(s.SCENE_PATH))
        k = s.RobotKinematics(m); ik = s.AnalyticalSwingIK(k); d = s.home(m)
        print(f'Fixed-base BAM | {a.shape} | 50 Hz | SSP 160 ms | H 8 mm | dx 8 mm', flush=True)
        for i in range(2):
            s.bam_case(k, ik, d, i, .16, .008, .008, 50)
        return
    w = importlib.import_module('main copy.test_walking_controller')
    # Native planner precheck, simulator, viewer and logging; all other
    # settings are identical to the previous contact-schedule experiment.
    sys.argv = [str(Path(__file__).resolve()), '--hz', '50', '--vx', str(a.vx[0]),
                '--duration', str(a.duration), '--dsp-ms', '40', '--ssp-ms', '160',
                '--height-mm', '8', '--emf', '0.8', '--velocity-gain', '2',
                '--qy', '15', '--qvy', '1', '--discretization', 'euler',
                '--ik-base', 'nominal', '--swing-lookahead', '1', '--out', str(a.out), '--plot']
    if not a.headless:
        sys.argv += ['--gui', '--view-speed', str(a.view_speed), '--view-hold', '3']
    print(f'Walking Z profile: {a.shape}', flush=True)
    w.main()


def contact_metrics(path, duration):
    n = nd = ns = md = ms = flight = 0
    with path.open(newline='', encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            t = float(r['t_start_s'])
            if t < 1-1e-8 or t >= duration-1e-8:
                continue
            p = tuple(int(r['plan_'+s]) for s in 'LR')
            a = tuple(int(r['load_'+s]) for s in 'LR')
            n += 1; flight += int(not any(a))
            if all(p): nd += 1; md += int(a == p)
            elif sum(p) == 1: ns += 1; ms += int(a == p)
    if not n or not nd or not ns:
        raise RuntimeError('No complete contact evaluation window')
    return dict(dsp_match=md/nd, ssp_match=ms/ns, flight_fraction=flight/n)


def save_table(path, rows):
    if not rows: return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=['walk','fixed','both'], default='walk')
    p.add_argument('--shape', choices=['both','bezier','poly6'], default='both')
    p.add_argument('--vx', type=float, nargs='+', default=[.02,.06])
    p.add_argument('--duration', type=float, default=6.)
    p.add_argument('--headless', action='store_true')
    p.add_argument('--view-speed', type=float, default=.5)
    p.add_argument('--out', type=Path)
    p.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    a = p.parse_args()
    if not all(math.isfinite(x) and 0 < x <= .06 for x in a.vx) or len(set(a.vx)) != len(a.vx):
        p.error('Use distinct positive vx <= 0.06 m/s')
    if not math.isfinite(a.duration) or a.duration < 2 or abs(a.duration/.2-round(a.duration/.2)) > 1e-8:
        p.error('Duration must be >= 2 s and a multiple of 0.2 s')
    if not math.isfinite(a.view_speed) or a.view_speed <= 0: p.error('Invalid view speed')
    if a.worker:
        worker(a); return 0
    root = Path(__file__).resolve().parent
    if not (root/'main copy'/'run.py').is_file(): p.error('Place this script in repository root')
    out = (a.out or root/'main copy'/'swing_poly6_results'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')).resolve()
    out.mkdir(parents=True, exist_ok=False)
    shapes = ['bezier','poly6'] if a.shape == 'both' else [a.shape]
    modes = ['fixed','walk'] if a.mode == 'both' else [a.mode]
    env = os.environ.copy()
    for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:
        env[key] = '1'
    rows=[]; failed=False
    for mode in modes:
        for vx in (a.vx if mode=='walk' else [a.vx[0]]):
            for shape in shapes:
                folder = out/(f'{shape}_{vx*1000:g}mmps' if mode=='walk' else f'fixed_{shape}')
                folder.mkdir()
                cmd = [sys.executable, str(Path(__file__).resolve()), '--worker', '--mode', mode, '--shape', shape,
                       '--vx', str(vx), '--duration', str(a.duration), '--out', str(folder), '--view-speed', str(a.view_speed)]
                if a.headless: cmd.append('--headless')
                print(f'\n[{mode}] {shape} | output: {folder}', flush=True)
                with (folder/'run.log').open('w', encoding='utf-8') as log:
                    # Show native progress while retaining complete logs.
                    proc = subprocess.Popen(cmd, cwd=root, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                            text=True, encoding='utf-8', errors='replace', bufsize=1)
                    for line in proc.stdout:
                        log.write(line); log.flush(); print(line, end='', flush=True)
                    rc = proc.wait()
                row = dict(mode=mode, shape=shape, vx_mps=vx if mode=='walk' else '', status='ok', folder=str(folder))
                try:
                    if rc: raise RuntimeError(f'Child exit {rc}')
                    if mode=='walk':
                        files=list(folder.glob('*_summary.json'))
                        if len(files)!=1: raise RuntimeError('Missing/ambiguous native summary')
                        s=json.loads(files[0].read_text(encoding='utf-8'))
                        row.update(s)
                        if s['stop']!='completed' or not math.isclose(s['time_s'],a.duration,abs_tol=1e-6):
                            raise RuntimeError(f'Incomplete simulation: {s["stop"]}')
                        row.update(contact_metrics(files[0].with_name(files[0].name.replace('_summary.json','_physics.csv')), a.duration))
                except (OSError, ValueError, KeyError, RuntimeError) as e:
                    row['status']='error'; row['error']=str(e); failed=True
                rows.append(row); save_table(out/'comparison.csv',rows)
    print(f'\nResults: {out}', flush=True)
    return int(failed)

if __name__=='__main__':
    raise SystemExit(main())

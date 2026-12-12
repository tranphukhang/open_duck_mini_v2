"""Replace adaptive feet air time with applied step duration reward.
Base: open_duck_mini_v2 main, commit 853777c. Run from repository root.
"""
from pathlib import Path
import argparse

ROOT = Path('capture_point/rl_mjlab')


def replace_once(s, old, new, name):
    if s.count(old) != 1:
        raise RuntimeError(f'{name}: expected exactly one match for {old[:120]!r}; no files changed')
    return s.replace(old, new, 1)


DURATION_BLOCK = '''# ==========================================================
# 3. APPLIED STEP DURATION AND BASE ANGULAR VELOCITY
# ==========================================================

def step_duration_reward(env: ModelBasedEnv) -> torch.Tensor:
    """Prefer longer applied steps; return a reward rate in [0, 1].

    Evaluate every control tick, including ticks when timing cannot change.
    RewardManager integrates the rate using dt. Never use requested timing.
    """
    output = env.model_based_manager.output
    if output is None:
        raise RuntimeError("Missing executed Model-Based output")

    ticks = output.step_ticks.float()
    score = ((ticks - STEP_TICKS_MIN) /
             (STEP_TICKS_MAX - STEP_TICKS_MIN)).clamp(0.0, 1.0)
    return torch.where(output.valid.bool(), score, torch.zeros_like(score))


'''


def update_rewards(s):
    s = replace_once(s, 'from .robot_cfg import ROBOT_NAME, COM_VEL_SENSOR_NAME\n',
                     'from .robot_cfg import ROBOT_NAME, COM_VEL_SENSOR_NAME\nfrom .adaptive_action import STEP_TICKS_MIN, STEP_TICKS_MAX\n', 'rewards.py')
    start = '# ==========================================================\n# 3. ADAPTIVE FEET AIR TIME AND BASE ANGULAR VELOCITY\n# ==========================================================\n'
    end = 'def base_ang_vel_l2(env: ModelBasedEnv) -> torch.Tensor:'
    if s.count(start) != 1 or s.count(end) != 1:
        raise RuntimeError('rewards.py: expected one air-time section and angular velocity function')
    i, j = s.index(start), s.index(end)
    if j <= i or 'class AdaptiveAirTimeTracker:' not in s[i:j] or 'def adaptive_feet_air_time(' not in s[i:j]:
        raise RuntimeError('rewards.py: unexpected air-time section')
    return s[:i] + DURATION_BLOCK + s[j:]


def update_env(s):
    def r(old, new=''):
        nonlocal s
        s = replace_once(s, old, new, 'env.py')
    r('from .rewards import AdaptiveAirTimeTracker\n')
    r('''        # Allocate before RewardManager initialization. Only policy mode has
        # a contact sensor and an air-time reward.
        if not self.manual_commands:
            self.air_time_tracker = AdaptiveAirTimeTracker(self.num_envs, self.device)

''')
    r('''        if not self.manual_commands:
            self.air_time_tracker.reset(env_ids)
''')
    return s


def update_cfg(s):
    def r(old, new=''):
        nonlocal s
        s = replace_once(s, old, new, 'env_cfg.py')
    r('    adaptive_feet_air_time,\n', '    step_duration_reward,\n')
    r('''# Fixed thresholds (s), not rescaled independently for each step duration.
FEET_AIR_TIME_MIN = 0.12
FEET_AIR_TIME_MAX = 0.20

''')
    r('    "adaptive_feet_air_time": 0.005,\n', '    "step_duration_reward": 0.02,\n')
    r('''        # 3. Measured swing air time; reward once at touchdown.
        "adaptive_feet_air_time": RewardTermCfg(
            func=adaptive_feet_air_time,
            weight=REWARD_WEIGHTS["adaptive_feet_air_time"],
            params={"min_air": FEET_AIR_TIME_MIN, "max_air": FEET_AIR_TIME_MAX},
        ),''', '''        # 3. Prefer longer applied steps (reward rate, every control tick).
        "step_duration_reward": RewardTermCfg(
            func=step_duration_reward,
            weight=REWARD_WEIGHTS["step_duration_reward"],
        ),''')
    return s


def update_train(s):
    def r(old, new=''):
        nonlocal s
        s = replace_once(s, old, new, 'train.py')
    r('    FEET_AIR_TIME_MIN,\n    FEET_AIR_TIME_MAX,\n')
    r('self.sums = torch.zeros(24,', 'self.sums = torch.zeros(21,')
    r('        air = env.air_time_tracker  # executed reward tick, before next observation\n')
    r('''            (air.last_air_s * 1000.0).sum(),
            (air.last_ref_s * 1000.0).sum(),
            air.last_landed.float().sum(), ang_vel_l2.sum(),
''', '            ang_vel_l2.sum(),\n')
    r('            "Adaptive/feet_air_touchdown_count": a[22],\n')
    r('"Adaptive/base_ang_vel_rms_rad_s": max(0.0, a[23] / (3 * n)) ** 0.5,',
      '"Adaptive/base_ang_vel_rms_rad_s": max(0.0, a[20] / (3 * n)) ** 0.5,')
    r('''            ("Adaptive/feet_air_time_ms", a[20], a[22]),
            ("Adaptive/feet_air_time_ref_ms", a[21], a[22]),
''')
    r('''    print(f"Adaptive feet air time (s): min={FEET_AIR_TIME_MIN}, max={FEET_AIR_TIME_MAX}; "
          f"weight={REWARD_WEIGHTS['adaptive_feet_air_time']}")
''', '''    print(f"Applied step duration reward: ticks={STEP_TICKS_MIN}..{STEP_TICKS_MAX}; "
          f"weight={REWARD_WEIGHTS['step_duration_reward']}")
''')
    return s


UPDATES = {'rewards.py': update_rewards, 'env.py': update_env,
           'env_cfg.py': update_cfg, 'train.py': update_train}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='validate without modifying files')
    args = parser.parse_args()
    if not ROOT.is_dir():
        raise SystemExit('Run from the repository root.')
    changes = {}
    for name, update in UPDATES.items():
        path = ROOT / name
        new = update(path.read_text(encoding='utf-8'))
        for stale in ('AdaptiveAirTimeTracker', 'air_time_tracker', 'adaptive_feet_air_time', 'FEET_AIR_TIME_MIN', 'FEET_AIR_TIME_MAX'):
            if stale in new:
                raise RuntimeError(f'{name}: stale reference {stale!r}')
        compile(new, str(path), 'exec')
        changes[path] = new
    # Validate all sources before writing any of them.
    for path, new in changes.items():
        if not args.check:
            path.write_text(new, encoding='utf-8')
        print(('Validated ' if args.check else 'Updated ') + str(path))
    print('PASS: all anchors matched; updated sources compile.')


if __name__ == '__main__':
    main()

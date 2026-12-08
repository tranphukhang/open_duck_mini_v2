#!/usr/bin/env python3
"""Update Open Duck Mini V2 adaptive CP/swing PPO (24D actor, 28D critic).

Usage from repository root:
    python update_adaptive_rl.py --dry-run
    python update_adaptive_rl.py

Or: python update_adaptive_rl.py --root /path/to/open_duck_mini_v2
No third-party packages are required to run this updater.
"""
from __future__ import annotations

import argparse
import ast
from datetime import datetime
from pathlib import Path
import shutil
import sys
import textwrap


OBSERVATIONS = '''from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from .env import ModelBasedEnv


FOOT_CONTACT_SENSOR_NAME = "feet_contact"


def dcm_error(env: ModelBasedEnv) -> torch.Tensor:
    """DCM error XY at the prepared time t_k, planning frame (m)."""
    return env.model_based_manager.dcm_error


def velocity_command(env: ModelBasedEnv) -> torch.Tensor:
    """Reference X velocity in world-parallel axes (m/s)."""
    return env.velocity_command[:, :1]


def actual_foot_positions(env: ModelBasedEnv) -> torch.Tensor:
    """Actual foot positions in body frame: [Lx,Ly,Lz,Rx,Ry,Rz] (m)."""
    return env.model_based_manager.actual_foot_positions_b


def gait_phase(env: ModelBasedEnv) -> torch.Tensor:
    """[sin(phi), cos(phi)] over the complete gait cycle."""
    return env.model_based_manager.gait_phase


def previous_requested_action(env: ModelBasedEnv) -> torch.Tensor:
    """Previous policy action after tanh, before physical mapping."""
    return env.action_manager.get_term("adaptive_action").requested_action


def applied_swing_height(env: ModelBasedEnv) -> torch.Tensor:
    """Height actually latched by the Model-Based controller (m)."""
    return env.model_based_manager.controller.applied_swing_height.unsqueeze(-1)


def actual_foot_contacts(env: ModelBasedEnv) -> torch.Tensor:
    """Actual contacts in [left, right] order; critic only."""
    sensor = env.scene[FOOT_CONTACT_SENSOR_NAME]
    found = sensor.data.found
    if found is None:
        raise RuntimeError("Foot contact sensor requires the found field.")
    return (found[:, env.foot_contact_ids] > 0).float()


def reference_foot_contacts(env: ModelBasedEnv) -> torch.Tensor:
    """Planned contacts at current time, critic only."""
    contact = env.model_based_manager.controller.contact
    if contact is None:
        # Observation manager probes shapes before the first controller reset.
        return torch.ones_like(env.velocity_command)
    return contact.float()
'''

REWARDS = '''from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from .robot_cfg import ROBOT_NAME, COM_VEL_SENSOR_NAME
from .observations import actual_foot_contacts

if TYPE_CHECKING:
    from .env import ModelBasedEnv


def tracking_lin_vel(env: ModelBasedEnv, std: float = 0.1) -> torch.Tensor:
    """Whole-robot CoM horizontal velocity tracking in world axes."""
    actual = env.scene[f"{ROBOT_NAME}/{COM_VEL_SENSOR_NAME}"].data[:, :2]
    error = (env.velocity_command - actual).square().sum(dim=-1)
    return torch.exp(-error / std**2)


def gait_contact_score(contact_actual: torch.Tensor, contact_ref: torch.Tensor) -> torch.Tensor:
    """Both correct: +1; one wrong: -0.5; both wrong: -1."""
    if (contact_actual.shape != contact_ref.shape
            or contact_ref.ndim != 2 or contact_ref.shape[1] != 2):
        raise ValueError("Contact tensors must have shape (num_envs, 2).")
    mismatch = ((contact_actual > 0.5) != (contact_ref > 0.5)).sum(dim=1)
    return (1.0 - 1.5 * mismatch.float()).clamp_min(-1.0)


def gait_contact_matching(env: ModelBasedEnv) -> torch.Tensor:
    """Compare the executed tick's reference with contacts after physics."""
    output = env.model_based_manager.output
    if output is None:
        raise RuntimeError("Gait reward requires a Model-Based output.")
    contact_ref = output.contact
    contact_actual = actual_foot_contacts(env)
    reward = gait_contact_score(contact_actual, contact_ref)

    reference = contact_ref.bool()
    actual = contact_actual.bool()
    exact = (actual == reference).all(dim=1)
    ss = reference.sum(dim=1) == 1
    ds = reference.sum(dim=1) == 2

    def masked_rate(mask, condition):
        return (mask & condition).float().sum() / mask.float().sum().clamp_min(1.0)

    logs = env.extras.get("log")
    if isinstance(logs, dict):
        logs["Metrics/gait_exact_match_rate"] = exact.float().mean()
        logs["Metrics/gait_ss_match_rate"] = masked_rate(ss, exact)
        logs["Metrics/gait_ds_match_rate"] = masked_rate(ds, exact)
        logs["Metrics/gait_ss_double_contact_rate"] = masked_rate(ss, actual.all(dim=1))
    return reward


def action_rate_l2(env: ModelBasedEnv) -> torch.Tensor:
    """Smooth all three requested actions after tanh; first tick reset is zero."""
    term = env.action_manager.get_term("adaptive_action")
    delta = term.requested_action - term.previous_requested_action
    return delta.square().sum(dim=-1)


def termination_penalty(env: ModelBasedEnv) -> torch.Tensor:
    """Failures only, not ordinary time-limit truncation."""
    return env.termination_manager.terminated.float()
'''

MANAGER = '''from __future__ import annotations

import math
from typing import TYPE_CHECKING

import mujoco
import torch

from ..model_based.walk_controller import WalkConfig, WalkController, WalkOutput
from .robot_cfg import ROBOT_XML, JOINT_NAMES
from .state_adapter import StateAdapter

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


class ModelBasedManager:
    """Own a two-stage, batched Model-Based controller for MJLab."""

    def __init__(self, env: ManagerBasedRlEnv, config: WalkConfig | None = None):
        self.env = env
        self.num_envs = env.num_envs
        self.device = torch.device(env.device)
        self.config = config if config is not None else WalkConfig()

        if not math.isclose(self.config.dt, env.step_dt, rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError(f"Controller dt {self.config.dt} != environment dt {env.step_dt}")

        self.adapter = StateAdapter(env)
        self.nominal_model = mujoco.MjModel.from_xml_path(str(ROBOT_XML))
        self.controller = WalkController(
            model=self.nominal_model, num_envs=self.num_envs,
            config=self.config, device=self.device,
        )
        self.q_mb = torch.zeros(
            (self.num_envs, len(JOINT_NAMES)), dtype=torch.float32, device=self.device,
        )

        # Allocate before MJLab probes observation dimensions.
        self.dcm_error = self.q_mb.new_zeros((self.num_envs, 2))
        self.gait_phase = self.q_mb.new_zeros((self.num_envs, 2))
        self.gait_phase[:, 1] = 1.0
        self.actual_foot_positions_b = self.q_mb.new_zeros((self.num_envs, 6))
        self.output: WalkOutput | None = None
        self.initialized = False
        self.prepared = False

    @staticmethod
    def points_to_body(points_p, base_pos_p, base_rot_p):
        """Row-vector convention: p_B = (p_P - base_pos_P) @ R_PB."""
        return torch.bmm(points_p - base_pos_p[:, None, :], base_rot_p)

    @torch.no_grad()
    def _update_observation_buffers(self, state):
        controller = self.controller
        scheduler = controller.scheduler
        # The DCM errors below were prepared AFTER reanchor at t_k.
        omega = controller.capture_point.omega
        self.dcm_error.copy_(
            controller.com_position_error + controller.com_velocity_error / omega
        )
        phase = 2.0 * math.pi * torch.remainder(scheduler.t, self.config.period_phase) / self.config.period_phase
        self.gait_phase[:, 0] = torch.sin(phase)
        self.gait_phase[:, 1] = torch.cos(phase)
        base_pos_p, base_rot_p = self.adapter.read_base_pose()
        feet_b = self.points_to_body(state.feet_pos, base_pos_p, base_rot_p)
        self.actual_foot_positions_b.copy_(feet_b.reshape(self.num_envs, 6))

    @torch.no_grad()
    def reset(self, env_ids=None):
        state = self.adapter.read_robot_state()
        if env_ids is None:
            self.controller.reset_from_state(state)
            self.initialized = True
            self.output = None
        else:
            if not self.initialized or self.prepared:
                raise RuntimeError("Partial reset requires an initialized, finished tick")
            self.controller.reset_from_state(state, env_ids=env_ids)
            # Keep output of the executed tick for transition diagnostics.
        ids = slice(None) if env_ids is None else env_ids
        feet_b = self.points_to_body(state.feet_pos[ids], state.base_pos[ids], state.base_rot[ids])
        self.dcm_error[ids] = 0.0
        self.gait_phase[ids] = 0.0
        self.gait_phase[ids, 1] = 1.0
        self.actual_foot_positions_b[ids] = feet_b.flatten(start_dim=1)
        self.q_mb.copy_(self.controller.last_q_cmd)
        self.prepared = False

    @torch.no_grad()
    def prepare(self, velocity_command):
        if not self.initialized or self.prepared:
            raise RuntimeError("Invalid Model-Based preparation state")
        state = self.adapter.read_ground_truth()
        self.controller.prepare_from_state(state, velocity_command)
        self._update_observation_buffers(state)
        self.prepared = True

    @torch.no_grad()
    def step_prepared(self, *, cp_gain=None, swing_height=None):
        if not self.prepared:
            raise RuntimeError("Call prepare() before step_prepared()")
        self.output = self.controller.step_prepared(cp_gain=cp_gain, swing_height=swing_height)
        self.q_mb.copy_(self.output.q_cmd)
        self.prepared = False
        return self.output
'''

OBS_IMPORT = '''from .observations import (
    FOOT_CONTACT_SENSOR_NAME,
    dcm_error,
    velocity_command,
    actual_foot_positions,
    gait_phase,
    previous_requested_action,
    applied_swing_height,
    actual_foot_contacts,
    reference_foot_contacts,
)'''
REWARD_IMPORT = '''from .rewards import (
    tracking_lin_vel,
    gait_contact_matching,
    action_rate_l2,
    termination_penalty,
)'''
OBS_DIM = '''OBS_DIM = (
    2 + 1 + 3 + 3 + 3 + 6 + 2 + ACTION_DIM + 1
)  # 24D: common Actor observations'''
CRITIC_DIM = 'CRITIC_OBS_DIM = OBS_DIM + 2 + 2  # 28D: actual + reference contacts'
WEIGHTS = '''REWARD_WEIGHTS = {
    "tracking_lin_vel": 1.0,
    "gait_contact_matching": 0.5,
    "action_rate_l2": -0.005,
    "termination_penalty": -10.0,
}'''
OBS_TERMS = '''def get_observation_terms():
    return {
        "dcm_error": ObservationTermCfg(func=dcm_error),
        "velocity_command": ObservationTermCfg(func=velocity_command),
        "base_lin_vel": ObservationTermCfg(func=mdp.base_lin_vel),
        "base_ang_vel": ObservationTermCfg(
            func=mdp.builtin_sensor,
            params={"sensor_name": f"{ROBOT_NAME}/imu_ang_vel"},
        ),
        "projected_gravity": ObservationTermCfg(func=mdp.projected_gravity),
        "actual_foot_positions": ObservationTermCfg(func=actual_foot_positions),
        "gait_phase": ObservationTermCfg(func=gait_phase),
        "previous_requested_action": ObservationTermCfg(func=previous_requested_action),
        "applied_swing_height": ObservationTermCfg(func=applied_swing_height),
    }'''
OBS_CFG = '''def get_observation_cfg(manual_commands=False):
    if manual_commands:
        return {}
    critic_terms = get_observation_terms()
    critic_terms.update({
        "actual_foot_contacts": ObservationTermCfg(func=actual_foot_contacts),
        "reference_foot_contacts": ObservationTermCfg(func=reference_foot_contacts),
    })
    return {
        "policy": ObservationGroupCfg(
            terms=get_observation_terms(), concatenate_terms=True, enable_corruption=False,
        ),
        "critic": ObservationGroupCfg(
            terms=critic_terms, concatenate_terms=True, enable_corruption=False,
        ),
    }'''
REWARD_CFG = '''def get_reward_cfg():
    return {
        "tracking_lin_vel": RewardTermCfg(
            func=tracking_lin_vel, weight=REWARD_WEIGHTS["tracking_lin_vel"],
            params={"std": TRACKING_VEL_STD},
        ),
        "gait_contact_matching": RewardTermCfg(
            func=gait_contact_matching, weight=REWARD_WEIGHTS["gait_contact_matching"],
        ),
        "action_rate_l2": RewardTermCfg(
            func=action_rate_l2, weight=REWARD_WEIGHTS["action_rate_l2"],
        ),
        "termination_penalty": RewardTermCfg(
            func=termination_penalty, weight=REWARD_WEIGHTS["termination_penalty"],
        ),
    }'''
VALIDATE_ENV = '''def validate_policy_env(env):
    from .env_cfg import OBS_DIM, CRITIC_OBS_DIM, ACTION_DIM

    if env.manual_commands or not env.cfg.auto_reset:
        raise RuntimeError("Policy mode requires automatic commands and reset.")
    dims = env.observation_manager.group_obs_dim
    policy_dim = dims.get("policy")
    critic_dim = dims.get("critic")
    action_dim = env.action_manager.total_action_dim
    if (policy_dim != (OBS_DIM,) or critic_dim != (CRITIC_OBS_DIM,)
            or action_dim != ACTION_DIM or set(dims) != {"policy", "critic"}):
        raise RuntimeError(
            "Invalid asymmetric Actor-Critic dimensions: "
            f"policy={policy_dim}, critic={critic_dim}, action={action_dim}, "
            f"groups={tuple(dims.keys())}"
        )'''
VALIDATE_PLAY = '''def validate_observation(obs):
    for name, dim in (("policy", OBS_DIM), ("critic", CRITIC_OBS_DIM)):
        value = obs[name]
        expected = (NUM_ENVS, dim)
        if value.shape != expected:
            raise RuntimeError(f"Invalid {name} observation shape: expected {expected}, got {tuple(value.shape)}")
        if not torch.isfinite(value).all():
            raise FloatingPointError(f"{name} observation contains NaN/Inf.")'''
TRAIN_CHECK = '''for name, dim in (("policy", OBS_DIM), ("critic", CRITIC_OBS_DIM)):
    group_obs = obs[name]
    expected_shape = (args.num_envs, dim)
    if group_obs.shape != expected_shape:
        raise RuntimeError(
            f"Invalid {name} observation shape: expected {expected_shape}, got {tuple(group_obs.shape)}"
        )
    if not torch.isfinite(group_obs).all():
        raise RuntimeError(f"Initial {name} observation contains NaN/Inf.")
    print(f"Initial {name} observation: {tuple(group_obs.shape)}")

if not torch.equal(obs["policy"], obs["critic"][:, :OBS_DIM]):
    raise RuntimeError("Actor and Critic common observations differ.")'''


class UpdateError(RuntimeError):
    pass


def parse(source):
    return ast.parse(source)


def matching(nodes, predicate, label, optional=False):
    found = [node for node in nodes if predicate(node)]
    if not found and optional:
        return None
    if len(found) != 1:
        raise UpdateError(f"Expected one Python node for {label}, found {len(found)}")
    return found[0]


def top_function(source, name, optional=False):
    return matching(parse(source).body, lambda n: isinstance(n, ast.FunctionDef) and n.name == name,
                    f"function {name}", optional)


def assigns(node, name):
    return isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets)


def replace_lines(source, first, last, replacement):
    lines = source.splitlines(keepends=True)
    value = replacement.rstrip() + "\n" if replacement.strip() else ""
    return "".join(lines[:first - 1]) + value + "".join(lines[last:])


def replace_node(source, node, replacement):
    start = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])
    return replace_lines(source, start, node.end_lineno, replacement)


def set_assignment(source, name, replacement, optional=False):
    node = matching(parse(source).body, lambda n: assigns(n, name), name, optional)
    return replace_node(source, node, replacement) if node else source


def set_function(source, name, replacement, optional=False):
    node = top_function(source, name, optional)
    return replace_node(source, node, replacement) if node else source


def set_import(source, module, replacement):
    node = matching(parse(source).body, lambda n: isinstance(n, ast.ImportFrom) and n.level == 1 and n.module == module,
                    f"import .{module}")
    return replace_node(source, node, replacement)


def set_expression(source, node, replacement):
    # AST column offsets count UTF-8 bytes, not Python characters.
    data = source.encode("utf-8")
    lines = data.splitlines(keepends=True)
    a = sum(map(len, lines[:node.lineno - 1])) + node.col_offset
    b = sum(map(len, lines[:node.end_lineno - 1])) + node.end_col_offset
    return (data[:a] + replacement.encode("utf-8") + data[b:]).decode("utf-8")


def patch_env_cfg(source):
    source = set_import(source, "observations", OBS_IMPORT)
    source = set_import(source, "rewards", REWARD_IMPORT)
    source = set_assignment(source, "OBS_DIM", OBS_DIM)
    source = set_assignment(source, "CRITIC_OBS_DIM", CRITIC_DIM)
    source = set_assignment(source, "REWARD_WEIGHTS", WEIGHTS)
    source = set_assignment(source, "TRACKING_VEL_STD", "TRACKING_VEL_STD = 0.1")
    for name in ("TRACKING_ANG_VEL_STD", "REFERENCE_YAW_RATE", "TRACKING_HEIGHT_STD", "REFERENCE_BASE_HEIGHT"):
        source = set_assignment(source, name, "", optional=True)
    for name in ("joint_asset", "foot_asset", "get_critic_observation_terms"):
        source = set_function(source, name, "", optional=True)
    source = set_function(source, "get_observation_terms", OBS_TERMS)
    source = set_function(source, "get_observation_cfg", OBS_CFG)
    source = set_function(source, "get_reward_cfg", REWARD_CFG)
    return source


def patch_agent(source):
    for name in ("ACTOR_HIDDEN_DIMS", "CRITIC_HIDDEN_DIMS"):
        source = set_assignment(source, name, f"{name} = (64, 32)")
    node = top_function(source, "get_ppo_cfg")
    keyword = matching(ast.walk(node), lambda n: isinstance(n, ast.keyword) and n.arg == "obs_groups", "obs_groups")
    return set_expression(source, keyword.value, '{"actor": ("policy",), "critic": ("critic",)}')


def patch_train(source):
    # Preserve all user training settings and runner logic.
    source = source.replace('Observation mode: Symmetric Actor-Critic', 'Observation mode: Asymmetric Actor-Critic')
    source = source.replace('"Rate penalty: squared change of applied CP gains "\n        "(no height rate penalty)"',
                            '"Rate penalty: squared change of requested actions "\n        "(all 3 actions after tanh)"')
    source = source.replace('Checkpoint must match the current 52D', 'Checkpoint must match the current asymmetric')
    # Handle the original layout, or a previous version of this updater.
    if '"Actor and Critic common observations differ."' in source:
        return source
    main = top_function(source, "main")
    start = matching(ast.walk(main), lambda n: assigns(n, "policy_obs"), "train initial policy_obs")
    end = matching(ast.walk(main), lambda n: assigns(n, "runner") and isinstance(n.value, ast.Call)
                   and isinstance(n.value.func, ast.Name) and n.value.func.id == "MjlabOnPolicyRunner", "runner creation")
    if end.lineno <= start.lineno or end.col_offset != start.col_offset:
        raise UpdateError("Unexpected train.py initial observation validation layout")
    return replace_lines(source, start.lineno, end.lineno - 1,
                         textwrap.indent(TRAIN_CHECK, " " * start.col_offset) + "\n\n")


def patch_play(source):
    node = matching(parse(source).body, lambda n: isinstance(n, ast.ImportFrom) and n.level == 1 and n.module == "env_cfg", "play env_cfg import")
    if not any(alias.name == "CRITIC_OBS_DIM" for alias in node.names):
        names = [alias.name + (f" as {alias.asname}" if alias.asname else "") for alias in node.names]
        names.insert(names.index("OBS_DIM") + 1, "CRITIC_OBS_DIM")
        source = replace_node(source, node, "from .env_cfg import (\n" + "".join(f"    {name},\n" for name in names) + ")")
    source = set_function(source, "validate_observation", VALIDATE_PLAY)
    source = source.replace('        # Symmetric Actor-Critic:\n        # only the policy observation group exists.',
                            '        # Asymmetric Actor-Critic: validate both groups.')
    # Update the per-step finite check, not just the initial observation check.
    if 'obs["critic"]' not in source:
        nodes = [n for n in ast.walk(parse(source)) if isinstance(n, ast.AugAssign)
                 and isinstance(n.target, ast.Name) and n.target.id == "finite"
                 and 'obs["policy"]' in ast.get_source_segment(source, n)]
        if len(nodes) != 1:
            raise UpdateError("Could not uniquely locate play.py per-step policy finite check")
        n = nodes[0]
        indent = " " * n.col_offset
        source = replace_lines(source, n.lineno, n.end_lineno,
                               indent + 'finite &= torch.isfinite(obs["policy"]).all()\n' +
                               indent + 'finite &= torch.isfinite(obs["critic"]).all()')
    return source


def build_updates(root):
    originals = {}
    for name in ("observations.py", "rewards.py", "model_based_manager.py", "env_cfg.py", "agent_cfg.py", "env.py", "train.py", "play.py"):
        path = root / name
        if not path.is_file():
            raise UpdateError(f"Missing file: {path}")
        originals[name] = path.read_text(encoding="utf-8")
        ast.parse(originals[name], filename=str(path))
    # Guard against accidentally running on a different project/controller.
    action_src = (root / "adaptive_action.py").read_text(encoding="utf-8")
    dim = matching(parse(action_src).body, lambda n: assigns(n, "ACTION_DIM"), "ACTION_DIM")
    if ast.literal_eval(dim.value) != 3:
        raise UpdateError("This updater requires the existing 3D adaptive action.")
    for symbol in ("prepare_from_state", "step_prepared", "applied_swing_height", "com_position_error", "com_velocity_error"):
        if symbol not in (root.parent / "model_based" / "walk_controller.py").read_text(encoding="utf-8"):
            raise UpdateError(f"Incompatible walk_controller.py: missing {symbol}")
    updates = {
        "observations.py": OBSERVATIONS,
        "rewards.py": REWARDS,
        "model_based_manager.py": MANAGER,
        "env_cfg.py": patch_env_cfg(originals["env_cfg.py"]),
        "agent_cfg.py": patch_agent(originals["agent_cfg.py"]),
        "env.py": set_function(originals["env.py"], "validate_policy_env", VALIDATE_ENV),
        "train.py": patch_train(originals["train.py"]),
        "play.py": patch_play(originals["play.py"]),
    }
    for name, value in updates.items():
        updates[name] = value.rstrip() + "\n"
        compile(updates[name], str(root / name), "exec")
        print(f"Syntax OK: {name}")
    return originals, updates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Repository root (default: current directory)")
    parser.add_argument("--dry-run", action="store_true", help="Validate without modifying files")
    args = parser.parse_args()
    repo = args.root.expanduser().resolve()
    root = repo / "capture_point" / "rl_mjlab"
    try:
        if not root.is_dir():
            raise UpdateError(f"Repository not found at {repo}. Use --root /path/to/open_duck_mini_v2")
        originals, updates = build_updates(root)
        changed = [name for name in updates if updates[name] != originals[name]]
        if not changed:
            print("All files already match the new configuration.")
            return 0
        print("Files to update:", ", ".join(changed))
        if args.dry_run:
            print("DRY RUN OK: no files changed.")
            return 0
        backup = repo.parent / ("open_duck_rl_backup_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
        backup.mkdir(parents=True, exist_ok=False)
        for name in changed:
            shutil.copy2(root / name, backup / name)
        print(f"Backup: {backup}")
        try:
            for name in changed:
                (root / name).write_text(updates[name], encoding="utf-8")
                print(f"Updated: {name}")
        except OSError:
            for name in changed:
                shutil.copy2(backup / name, root / name)
            raise
        print("\nUPDATE COMPLETED: Actor 24D, Critic 28D, action 3D, hidden (64, 32), 4 rewards.")
        print("Train from scratch; old 52D checkpoints are incompatible.")
        return 0
    except (UpdateError, OSError, SyntaxError, ValueError) as exc:
        print(f"UPDATE FAILED: {exc}", file=sys.stderr)
        print("No files are written until all changes pass syntax validation.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

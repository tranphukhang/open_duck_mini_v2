
"""Export the trained adaptive CP/swing actor to portable ONNX.

Run from the repository root, in the original MJLab training environment:
    python -m capture_point.rl_mjlab.export_policy --checkpoint latest

The ONNX graph takes a raw float32 observation (1, 24) and returns
an already tanh-bounded action (1, 4). Do NOT apply tanh again.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import inspect
import json
import subprocess
import tempfile
from dataclasses import asdict
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn

from mjlab.utils.torch import configure_torch_backends

from .adaptive_action import (
    CP_GAIN_MIN, CP_GAIN_MAX, CP_GAIN_NOMINAL,
    SWING_HEIGHT_MIN, SWING_HEIGHT_MAX, SWING_HEIGHT_NOMINAL,
    bound_action, map_parameters, nominal_raw_action,
    STEP_TICKS_MIN, STEP_TICKS_NOMINAL, STEP_TICKS_MAX, STEP_CONTROL_DT,
)
from .agent_cfg import get_ppo_cfg, SEED
from ..rl_deploy.adaptive_action import AdaptiveActionMapper
from .diagnostics import DiagnosticVecEnv
from .env import ModelBasedEnv, validate_policy_env
from .env_cfg import OBS_DIM, ACTION_DIM, CONTROL_DT, PHYSICS_DT, DECIMATION, VX_RANGE
from .play import (
    DEVICE, DEFAULT_LOG_ROOT, find_checkpoint, get_evaluation_cfg,
    load_actor, validate_observation,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = REPO_ROOT / "capture_point" / "rl_deploy" / "policies"

OPSET = 13
MAX_IR_VERSION = 7
ATOL = 1e-5
SCHEMA_VERSION = 3


# Observation layout must match the Actor observation
# configuration in env_cfg.py exactly.
OBS_LAYOUT = [
    ("dcm_error", 2, "m", "planning, XY"),
    ("velocity_command", 1, "m/s", "world-aligned X"),
    ("base_lin_vel", 3, "m/s", "body, root-link origin"),
    ("base_ang_vel", 3, "rad/s", "imu_ang_vel sensor"),
    ("projected_gravity", 3, "unit vector", "body"),
    ("actual_foot_positions", 6, "m", "body, Lx Ly Lz Rx Ry Rz"),
    ("gait_phase", 2, "unitless", "sin(phi), cos(phi)"),
    ("previous_requested_action", 4, "unitless", "previous tanh action"),
]


class ExportActor(nn.Module):
    """Original RSL-RL deterministic actor, followed by training-time tanh."""

    def __init__(self, actor):
        super().__init__()

        # The RSL-RL export interface copies the trained normalizer and MLP.
        if callable(getattr(actor, "as_onnx", None)):

            # RSL-RL versions differ: some require the verbose argument.
            export_fn = actor.as_onnx

            if "verbose" in inspect.signature(export_fn).parameters:
                self.core = export_fn(verbose=False)
            else:
                self.core = export_fn()

        else:

            # Compatibility with earlier MLPModel versions: only plain Gaussian
            # is supported by this fallback. The parity test below is mandatory.
            if type(getattr(actor, "distribution", None)).__name__ != "GaussianDistribution":
                raise RuntimeError(
                    "Unsupported actor export interface/distribution"
                )

            self.core = nn.Sequential(
                copy.deepcopy(actor.obs_normalizer),
                copy.deepcopy(actor.mlp),
            )

    def forward(self, obs):
        return torch.tanh(self.core(obs))


def sha256(path):

    digest = hashlib.sha256()

    with path.open("rb") as stream:
        for chunk in iter(
            lambda: stream.read(1024 * 1024), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def package_version(name):

    try:
        return version(name)

    except PackageNotFoundError:
        return None


def git_info():

    try:

        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            text=True,
        ).strip()

        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"],
                cwd=REPO_ROOT,
                text=True,
            ).strip()
        )

        return {
            "commit": commit,
            "working_tree_dirty": dirty,
        }

    except (OSError, subprocess.CalledProcessError):

        return {
            "commit": None,
            "working_tree_dirty": None,
        }


def parse_args():

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--checkpoint",
        default="latest",
    )

    parser.add_argument(
        "--log-root",
        type=Path,
        default=REPO_ROOT / DEFAULT_LOG_ROOT,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
    )

    parser.add_argument(
        "--samples",
        type=int,
        default=100,
        help="Number of real policy observations from flat rollout",
    )

    parser.add_argument(
        "--vx",
        type=float,
        default=0.1,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
    )

    args = parser.parse_args()

    if args.samples < 1:
        parser.error("--samples must be positive")

    if not VX_RANGE[0] <= args.vx <= VX_RANGE[1]:
        parser.error(f"--vx must be in {VX_RANGE}")

    if not torch.cuda.is_available():
        parser.error(
            "CUDA is required to restore the actor "
            "in the MJLab environment"
        )

    return args


@torch.no_grad()
def restore_and_sample(checkpoint, args):
    """Use exactly the same strict actor-loading path as play.py."""

    torch.cuda.set_device(torch.device(DEVICE))

    configure_torch_backends()

    # Avoid TF32 differences in the GPU/CPU parity check.
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    cfg = get_evaluation_cfg(
        args.vx,
        args.seed,
        False,
        terrain_mode="flat",
    )

    env = None
    wrapped = None

    try:

        env = ModelBasedEnv(
            cfg,
            device=DEVICE,
        )

        validate_policy_env(env)

        wrapped = DiagnosticVecEnv(
            env,
            clip_actions=get_ppo_cfg().clip_actions,
        )

        obs = wrapped.get_observations()

        validate_observation(obs)

        actor = load_actor(
            wrapped,
            checkpoint,
        )

        actor.eval().requires_grad_(False)

        if list(actor.obs_groups) != ["policy"]:
            raise RuntimeError(
                f"Unexpected actor observation groups: "
                f"{actor.obs_groups}"
            )

        if not actor.obs_normalization:
            raise RuntimeError(
                "Expected the trained observation normalizer"
            )

        if actor.obs_dim != OBS_DIM:
            raise RuntimeError(
                f"Actor obs_dim mismatch: {actor.obs_dim}"
            )

        observations = []
        expected_raw = []
        expected_bounded = []

        for i in range(args.samples):

            validate_observation(obs)

            raw = actor(
                obs,
                stochastic_output=False,
            )

            if (
                raw.shape != (1, ACTION_DIM)
                or not torch.isfinite(raw).all()
            ):
                raise RuntimeError(
                    "Invalid deterministic actor output"
                )

            observations.append(
                obs["policy"].detach().cpu().clone()
            )

            expected_raw.append(
                raw.detach().cpu().clone()
            )

            expected_bounded.append(
                bound_action(raw).detach().cpu().clone()
            )

            if i + 1 < args.samples:
                obs = wrapped.step(raw)[0]

        walk_cfg = asdict(
            env.model_based_manager.config
        )

        export = (
            ExportActor(actor)
            .cpu()
            .float()
            .eval()
            .requires_grad_(False)
        )

        return (
            export,
            torch.cat(observations),
            torch.cat(expected_raw),
            torch.cat(expected_bounded),
            walk_cfg,
        )

    finally:

        try:

            if wrapped is not None:
                wrapped.finish_diagnostics()

        finally:

            if env is not None:
                env.close()


def check_close(name, actual, expected):

    actual = np.asarray(
        actual,
        dtype=np.float32,
    )

    expected = np.asarray(
        expected,
        dtype=np.float32,
    )

    if (
        actual.shape != expected.shape
        or not np.isfinite(actual).all()
        or not np.isfinite(expected).all()
    ):
        raise RuntimeError(
            f"{name}: invalid shape or non-finite data"
        )

    error = float(
        np.max(np.abs(actual - expected))
    )

    print(
        f"{name}: max abs error = {error:.3e}"
    )

    if error > ATOL:
        raise RuntimeError(
            f"{name}: error {error:.3e} > {ATOL:.1e}"
        )

    return error


@torch.no_grad()
def export_and_verify(
    model,
    samples,
    raw_ref,
    bounded_ref,
    path,
):

    # First prove the export wrapper preserves
    # the original RSL-RL actor.
    #
    # Evaluate with batch=1, as the final portable
    # model will be static batch=1.

    core_out = torch.cat([
        model.core(x)
        for x in samples.split(1)
    ])

    model_out = torch.cat([
        model(x)
        for x in samples.split(1)
    ])

    errors = {

        "raw_actor_max_abs": check_close(
            "Original vs export wrapper (raw)",
            core_out.numpy(),
            raw_ref.numpy(),
        ),

        "bounded_actor_max_abs": check_close(
            "Original vs export wrapper (tanh)",
            model_out.numpy(),
            bounded_ref.numpy(),
        ),
    }

    kwargs = dict(
        export_params=True,
        opset_version=OPSET,
        input_names=["observation"],
        output_names=["action"],
        do_constant_folding=True,
    )

    # The legacy exporter directly produces the
    # conservative opset-13 graph.
    #
    # Newer PyTorch defaults to dynamo=True;
    # older versions lack this argument.

    if "dynamo" in inspect.signature(
        torch.onnx.export
    ).parameters:
        kwargs["dynamo"] = False

    torch.onnx.export(
        model,
        (samples[:1].contiguous(),),
        str(path),
        **kwargs,
    )

    graph = onnx.load(str(path))

    onnx.checker.check_model(
        graph,
        full_check=True,
    )

    opsets = {
        entry.domain: int(entry.version)
        for entry in graph.opset_import
    }

    if opsets != {"": OPSET}:
        raise RuntimeError(
            f"Unexpected opset imports: {opsets}"
        )

    if not 1 <= graph.ir_version <= MAX_IR_VERSION:
        raise RuntimeError(
            f"ONNX IR {graph.ir_version} exceeds "
            f"target IR {MAX_IR_VERSION}; "
            "do not relabel the graph blindly"
        )

    if any(
        t.data_location == onnx.TensorProto.EXTERNAL
        for t in graph.graph.initializer
    ):
        raise RuntimeError(
            "Expected a self-contained ONNX file"
        )

    options = ort.SessionOptions()

    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1

    session = ort.InferenceSession(
        str(path),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )

    inputs = session.get_inputs()
    outputs = session.get_outputs()

    if (
        len(inputs) != 1
        or len(outputs) != 1
        or inputs[0].name != "observation"
        or outputs[0].name != "action"
        or inputs[0].type != "tensor(float)"
        or outputs[0].type != "tensor(float)"
        or inputs[0].shape != [1, OBS_DIM]
        or outputs[0].shape != [1, ACTION_DIM]
    ):
        raise RuntimeError(
            "ONNX input/output contract mismatch"
        )

    result = np.concatenate([
        session.run(
            ["action"],
            {
                "observation":
                    x.contiguous().numpy()
            },
        )[0]
        for x in samples.split(1)
    ], axis=0)

    errors["onnx_max_abs"] = check_close(
        "Original vs ONNX Runtime CPU",
        result,
        bounded_ref.numpy(),
    )

    if np.any(np.abs(result) > 1.0 + ATOL):
        raise RuntimeError(
            "ONNX action outside [-1, 1]"
        )

    gain_ref, height_ref, ticks_ref = map_parameters(
        bounded_ref
    )

    gain_onnx, height_onnx, ticks_onnx = map_parameters(
        torch.from_numpy(result)
    )

    errors["cp_gain_max_abs"] = check_close(
        "CP gain parity",
        gain_onnx.numpy(),
        gain_ref.numpy(),
    )

    errors["swing_height_max_abs_m"] = check_close(
        "Swing height parity (m)",
        height_onnx.numpy(),
        height_ref.numpy(),
    )

    # Timing is discrete. Small FP32 differences near a half-integer
    # must not be hidden by the continuous-action tolerance.
    if not torch.equal(ticks_ref, ticks_onnx):
        mismatch = int((ticks_ref != ticks_onnx).sum().item())
        raise RuntimeError(
            f"Step timing parity failed for {mismatch} sample(s): "
            "ONNX and original Actor crossed a rounding threshold."
        )
    errors["step_ticks_max_abs"] = 0

    return graph, errors


def make_metadata(
    checkpoint,
    onnx_path,
    graph,
    errors,
    args,
    walk_cfg,
    git,
):

    obs_layout = []
    start = 0

    for name, dim, unit, frame in OBS_LAYOUT:

        obs_layout.append({
            "name": name,
            "start": start,
            "stop_exclusive": start + dim,
            "dim": dim,
            "unit": unit,
            "frame": frame,
        })

        start += dim

    if start != OBS_DIM:
        raise RuntimeError(
            "Observation layout mismatch"
        )

    # Reset history matches AdaptiveAction.reset(),
    # not a zero vector.

    previous = bound_action(
        nominal_raw_action(
            torch.zeros(1, OBS_DIM)
        )
    )[0].tolist()

    return {

        "schema_version": SCHEMA_VERSION,

        "checkpoint": {
            "name": checkpoint.name,
            "run": checkpoint.parent.name,
            "sha256": sha256(checkpoint),
        },

        "export_source": git,

        "model": {

            "filename": "actor.onnx",
            "sha256": sha256(onnx_path),

            "opset": OPSET,
            "ir_version": int(graph.ir_version),
            "precision": "float32",

            "deterministic": True,
            "normalization_in_graph": True,
            "tanh_in_graph": True,

            "input": {
                "name": "observation",
                "shape": [1, OBS_DIM],
                "dtype": "float32",
            },

            "output": {
                "name": "action",
                "shape": [1, ACTION_DIM],
                "dtype": "float32",
                "range": [-1.0, 1.0],
                "semantics": (
                    "bounded requested action; "
                    "do not apply tanh again"
                ),
            },
        },

        "observation_layout": obs_layout,

        "action_mapping": {

            "order": [
                "cp_gain_x",
                "cp_gain_y",
                "swing_height_m",
                "step_ticks",
            ],

            "lower": [
                *CP_GAIN_MIN,
                SWING_HEIGHT_MIN,
                STEP_TICKS_MIN,
            ],

            "upper": [
                *CP_GAIN_MAX,
                SWING_HEIGHT_MAX,
                STEP_TICKS_MAX,
            ],

            "nominal": [
                *CP_GAIN_NOMINAL,
                SWING_HEIGHT_NOMINAL,
                STEP_TICKS_NOMINAL,
            ],

            "formula": (
                "first 3: lower + 0.5 * (action + 1) * (upper - lower); "
                "step ticks: round(nominal + 0.5 * (max - min) * action[3])"
            ),
            "step_timing": {
                "unit": "control_ticks",
                "dt_s": STEP_CONTROL_DT,
                "rounding": "nearest_ties_to_even",
                "update": "new_step_boundary_before_footstep_planning",
            },

            "reset_previous_action": previous,

            "swing_height_update": (
                "first half of planned SSP "
                "(0 <= swing phase < 0.5); "
                "held during second half of SSP and DSP"
            ),
        },

        "control": {

            "dt_s": CONTROL_DT,
            "physics_dt_s": PHYSICS_DT,
            "decimation": DECIMATION,
            "vx_range_m_s": VX_RANGE,

            "walk_config": walk_cfg,
        },

        "validation": {

            "samples": args.samples,
            "terrain": "flat",
            "vx_m_s": args.vx,
            "seed": args.seed,
            "absolute_tolerance": ATOL,

            **errors,
        },

        "versions": {

            name: package_version(name)

            for name in (
                "torch",
                "mjlab",
                "rsl-rl-lib",
                "onnx",
                "onnxruntime",
                "mujoco",
            )
        },
    }


def main():

    args = parse_args()

    if (OBS_DIM, ACTION_DIM) != (24, 4):
        raise RuntimeError(
            "Exporter expects the current "
            "24D/4D policy contract"
        )

    checkpoint = find_checkpoint(
        args.checkpoint,
        args.log_root,
    )

    out = args.output_dir.expanduser().resolve()

    targets = (
        out / "actor.onnx",
        out / "metadata.json",
    )

    if (
        not args.overwrite
        and any(p.exists() for p in targets)
    ):
        raise FileExistsError(
            f"Output already exists in {out}; "
            "use --overwrite or another --output-dir"
        )

    print(f"Checkpoint: {checkpoint}")
    print(f"Output: {out}")

    git = git_info()

    (
        model,
        obs,
        raw,
        bounded,
        walk_cfg,
    ) = restore_and_sample(
        checkpoint,
        args,
    )

    out.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Publish only after all parity and
    # compatibility checks pass.

    with tempfile.TemporaryDirectory(
        prefix="export_",
        dir=out,
    ) as tmp:

        path = Path(tmp) / "actor.onnx"

        graph, errors = export_and_verify(
            model,
            obs,
            raw,
            bounded,
            path,
        )

        metadata = make_metadata(
            checkpoint,
            path,
            graph,
            errors,
            args,
            walk_cfg,
            git,
        )

        # Check the actual NumPy deployment mapper against the Torch
        # mapper on identical bounded inputs, including exact ties.
        mapper = AdaptiveActionMapper(metadata)
        probes = torch.zeros((9, ACTION_DIM), dtype=torch.float32)
        probes[:, 3] = torch.tensor([-1., -.75, -.5, -.25, 0., .25, .5, .75, 1.])
        inputs = torch.cat((bounded.detach().cpu(), probes), dim=0)
        g, h, ticks = map_parameters(inputs)
        expected = torch.cat((g, h[:, None], ticks[:, None].float()), dim=1).numpy()
        mapped = np.stack([mapper.parameters(row.numpy())[0] for row in inputs])
        np.testing.assert_allclose(mapped[:, :3], expected[:, :3], atol=1e-7, rtol=0)
        np.testing.assert_array_equal(mapped[:, 3], expected[:, 3])
        metadata["validation"]["numpy_mapping_samples"] = int(len(inputs))
        metadata["validation"]["numpy_step_ticks_max_abs"] = 0

        meta_path = Path(tmp) / "metadata.json"

        meta_path.write_text(
            json.dumps(
                metadata,
                indent=2,
                allow_nan=False,
            ) + "\n",
            encoding="utf-8",
        )

        path.replace(targets[0])
        meta_path.replace(targets[1])

    print(
        f"ONNX opset: {OPSET} | "
        f"IR: {graph.ir_version} | FP32"
    )

    print(
        f"Observation dimension: {OBS_DIM}"
    )

    print(
        f"Action dimension: {ACTION_DIM}"
    )

    print(
        f"Metadata schema version: {SCHEMA_VERSION}"
    )

    print(
        f"PASS: {args.samples} observations "
        "verified against original actor"
    )

    print(
        f"Saved: {targets[0]} "
        f"({targets[0].stat().st_size / 1024:.1f} KiB)"
    )

    print(
        f"Saved: {targets[1]}"
    )

    print(
        "Output is already tanh-bounded. "
        "Do not apply tanh again."
    )


if __name__ == "__main__":
    main()

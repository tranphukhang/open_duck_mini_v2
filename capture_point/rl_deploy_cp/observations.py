
"""Actor observations for single-environment CPU MuJoCo deployment.

No MJLab/RSL-RL dependency. Build after WalkController.prepare_from_state()
and before step_prepared(). The caller refreshes MuJoCo data and owns the
previous requested (already tanh-bounded) action.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import math

import mujoco
import numpy as np
import torch

from ..cp_support_observation import support_relative_com_xy


OBS_LAYOUT = (
    ("dcm_error", 2),
    ("velocity_command", 1),
    ("base_lin_vel", 3),
    ("base_ang_vel", 3),
    ("projected_gravity", 3),
    ("actual_foot_positions", 6),
    ("gait_phase", 2),
    ("previous_requested_action", 2),
    ("com_lin_vel_xy", 2),
    ("com_support_pos_xy", 2),
)

OBS_DIM = 26


def _array(value):

    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()

    return np.asarray(
        value,
        dtype=np.float32,
    )


class ObservationBuilder:

    def __init__(self, model, metadata):

        self.model = model
        self.metadata = metadata

        expected = []
        start = 0

        for name, dim in OBS_LAYOUT:

            expected.append(
                (name, start, start + dim, dim)
            )

            start += dim

        actual = [
            (
                x["name"],
                x["start"],
                x["stop_exclusive"],
                x["dim"],
            )
            for x in metadata["observation_layout"]
        ]

        if actual != expected or start != OBS_DIM:

            raise ValueError(
                "Observation layout does not match exported policy."
            )

        self.base_id = int(
            model.body("base_link").id
        )

        self.foot_ids = [
            int(model.site(name).id)
            for name in ("L6_IK", "R6_IK")
        ]

        gyro_id = int(
            model.sensor("imu_ang_vel").id
        )

        if int(model.sensor_dim[gyro_id]) != 3:

            raise ValueError(
                "imu_ang_vel must be a 3D sensor."
            )

        adr = int(
            model.sensor_adr[gyro_id]
        )

        self.gyro_slice = slice(
            adr,
            adr + 3,
        )

        gravity = _array(
            model.opt.gravity
        )

        norm = np.linalg.norm(gravity)

        if not np.isfinite(norm) or norm <= 0:

            raise ValueError(
                "Invalid gravity."
            )

        self.gravity_w = gravity / norm

    def initial_previous_action(self):
        """Same reset history as AdaptiveAction.reset() during training."""

        action = _array(
            self.metadata["action_mapping"][
                "reset_previous_action"
            ]
        )

        if (
            action.shape != (2,)
            or not np.isfinite(action).all()
            or np.any(np.abs(action) > 1)
        ):

            raise ValueError(
                "Invalid reset previous action."
            )

        return action.reshape(1, 2).copy()

    def base_observations(self, data, state):
        """Root-link origin velocity, gyro, gravity and feet, all body-relative.

        MuJoCo cvel is [angular, linear] about the subtree COM in world axes.
        Shift to the base link origin before rotating into its body axes.
        This mirrors MJLab 1.6.1 EntityData.root_link_lin_vel_b.
        """

        base = self.base_id

        R_wb = _array(
            data.xmat[base]
        ).reshape(3, 3)

        p_w = _array(
            data.xpos[base]
        )

        c_w = _array(
            data.subtree_com[base]
        )

        cvel = _array(
            data.cvel[base]
        )

        v_w = cvel[3:] + np.cross(
            cvel[:3],
            p_w - c_w,
        )

        v_b = R_wb.T @ v_w

        gyro = _array(
            data.sensordata[self.gyro_slice]
        )

        gravity_b = R_wb.T @ self.gravity_w

        feet = _array(
            state.feet_pos
        )

        if feet.shape != (1, 2, 3):

            raise ValueError(
                "Expected one environment "
                "and two feet (L,R)."
            )

        # CPU estimator.update(data) uses world axes
        # and zero origin. Use measured, not planned foot positions.

        feet_b = (
            (feet[0] - p_w) @ R_wb
        ).reshape(6)

        return (
            v_b,
            gyro,
            gravity_b,
            feet_b,
        )

    @torch.no_grad()
    def build(
        self,
        data,
        state,
        controller,
        vx,
        previous_action,
    ):
        """Return contiguous raw float32 observation (1,26),
        before normalization.
        """

        if controller.n != 1:

            raise ValueError(
                "Deployment supports exactly one robot."
            )

        if controller._prepared_tick is None:

            raise RuntimeError(
                "Call prepare_from_state() "
                "before building observation."
            )

        if not bool(state.valid.all()):

            raise FloatingPointError(
                "Invalid robot state."
            )

        vx = float(vx)

        lo, hi = self.metadata["control"][
            "vx_range_m_s"
        ]

        if (
            not math.isfinite(vx)
            or vx < lo - 1e-7
            or vx > hi + 1e-7
        ):

            raise ValueError(
                f"Velocity command must be "
                f"in [{lo}, {hi}] m/s."
            )

        previous = _array(
            previous_action
        )

        if previous.shape not in (
            (2,),
            (1, 2),
        ):

            raise ValueError(
                "Expected previous action "
                "shape (2,) or (1,2)."
            )

        previous = previous.reshape(2)

        if (
            not np.isfinite(previous).all()
            or np.any(np.abs(previous) > 1 + 1e-6)
        ):

            raise ValueError(
                "Previous action must already "
                "be tanh-bounded."
            )

        # Match MJLab: both use the same scheduler at t_k,
        # before adaptive parameters and the scheduler clock advance.

        dcm = (
            controller.com_position_error
            + controller.com_velocity_error
            / controller.capture_point.omega
        )

        gait = controller.scheduler.gait_phase()

        (
            v_b,
            gyro,
            gravity_b,
            feet_b,
        ) = self.base_observations(
            data,
            state,
        )

        # Actor observation: 26D.
        #
        # The order must match training and
        # exported ONNX metadata exactly.

        obs = np.concatenate((

            # 1. DCM error XY: 2D.
            _array(dcm).reshape(2),

            # 2. Reference velocity X: 1D.
            np.array(
                [vx],
                dtype=np.float32,
            ),

            # 3. Base linear velocity: 3D.
            v_b,

            # 4. Base angular velocity: 3D.
            gyro,

            # 5. Projected gravity: 3D.
            gravity_b,

            # 6. Actual foot positions: 6D.
            feet_b,

            # 7. Gait phase: 2D.
            _array(gait).reshape(2),

            # 8. Previous requested action: 2D.
            previous,

            # 9. Measured CoM velocity XY (world-aligned): 2D.
            _array(state.com_vel[0, :2]).reshape(2),

            # 10. Actual CoM XY relative to scheduled support (world axes).
            _array(support_relative_com_xy(
                state.com_relative_to_feet, controller.contact,
            )).reshape(2),

        )).reshape(1, OBS_DIM)

        obs = np.ascontiguousarray(
            obs,
            dtype=np.float32,
        )

        if not np.isfinite(obs).all():

            raise FloatingPointError(
                "Observation contains NaN/Inf."
            )

        return obs


def main():
    """One-tick smoke test at the XML home state, with no physics rollout."""

    from .policy import (
        OnnxPolicy,
        DEFAULT_POLICY_DIR,
    )

    from ..model_based.walk_controller import (
        WalkConfig,
        WalkController,
    )

    root = Path(__file__).resolve().parents[2]

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--xml",
        type=Path,
        default=(
            root
            / "xmls"
            / "scene_flat_terrian_v6.xml"
        ),
    )

    parser.add_argument(
        "--policy-dir",
        type=Path,
        default=DEFAULT_POLICY_DIR,
    )

    args = parser.parse_args()

    policy = OnnxPolicy(
        args.policy_dir
    )

    model = mujoco.MjModel.from_xml_path(
        str(args.xml.resolve())
    )

    data = mujoco.MjData(model)

    home = int(
        model.key("home").id
    )

    mujoco.mj_resetDataKeyframe(
        model,
        data,
        home,
    )

    mujoco.mj_forward(
        model,
        data,
    )

    cfg_values = dict(
        policy.metadata["control"]["walk_config"]
    )

    for k in (
        "step_gain",
        "dcm_deadzone",
        "step_limit",
    ):

        cfg_values[k] = tuple(
            cfg_values[k]
        )

    cfg = WalkConfig(
        **cfg_values
    )

    controller = WalkController(
        model,
        num_envs=1,
        config=cfg,
        device="cpu",
    )

    controller.reset(data)

    builder = ObservationBuilder(
        model,
        policy.metadata,
    )

    state = controller.estimator.update(
        data
    )

    controller.prepare_from_state(
        state,
        [0.0, 0.0],
    )

    obs = builder.build(
        data,
        state,
        controller,
        0.0,
        builder.initial_previous_action(),
    )

    # --------------------------------------------------
    # Validate observation shape and contents
    # --------------------------------------------------

    if obs.shape != (1, OBS_DIM):

        raise RuntimeError(
            f"Unexpected observation shape: {obs.shape}"
        )

    if obs.dtype != np.float32:

        raise RuntimeError(
            f"Unexpected observation dtype: {obs.dtype}"
        )

    print(
        f"Observation: {obs.shape} {obs.dtype}"
    )

    start = 0

    for name, dim in OBS_LAYOUT:

        print(
            f"  {name:28s}: "
            f"{obs[0, start:start + dim]}"
        )

        start += dim

    # Initial gait phase.

    np.testing.assert_allclose(
        obs[0, 18:20],
        [0, 1],
        atol=1e-6,
        rtol=0,
    )

    # Previous requested action at reset.

    np.testing.assert_allclose(
        obs[0, 20:22],
        builder.initial_previous_action()[0],
        atol=1e-7,
        rtol=0,
    )

    np.testing.assert_allclose(
        obs[0, 22:24], _array(state.com_vel[0, :2]), atol=1e-7, rtol=0,
    )

    # Initial DSP: actual CoM minus mean of both actual foot positions.
    np.testing.assert_allclose(
        obs[0, 24:26],
        _array(state.com_pos[0, :2] - state.feet_pos[0, :, :2].mean(dim=0)),
        atol=1e-7, rtol=0,
    )

    # Projected gravity must be a unit vector.

    np.testing.assert_allclose(
        np.linalg.norm(obs[0, 9:12]),
        1.0,
        atol=1e-6,
        rtol=0,
    )

    # Validate the velocity formula against
    # MuJoCo's XBODY velocity API.

    spatial = np.zeros(
        6,
        dtype=np.float64,
    )

    mujoco.mj_objectVelocity(
        model,
        data,
        mujoco.mjtObj.mjOBJ_XBODY,
        builder.base_id,
        spatial,
        1,
    )

    np.testing.assert_allclose(
        obs[0, 3:6],
        spatial[3:],
        atol=1e-6,
        rtol=0,
    )

    # --------------------------------------------------
    # Standalone ONNX inference
    # --------------------------------------------------

    action = policy(obs)

    print(
        f"Bounded action (home observation): "
        f"{action[0]}"
    )

    # Finish the prepared tick with nominal
    # settings, without stepping physics.

    controller.step_prepared()

    print(
        "PASS: 26D MuJoCo observation "
        "+ standalone ONNX inference."
    )

    print(
        "Smoke test only: no walking rollout "
        "or cross-backend parity assertion."
    )


if __name__ == "__main__":
    main()

from dataclasses import dataclass
from pathlib import Path
import math
import torch


DEFAULT_SCENE_XML = (Path(__file__).resolve().parents[2]
                     / "xmls" / "scene_flat_terrain_v8.xml")


@dataclass(frozen=True)
class BaselineConfig:
    # Torch
    device: str = "cpu"
    dtype: torch.dtype = torch.float64

    # Frequencies [Hz]
    control_hz: int = 50
    physics_hz: int = 2000

    # Default gait timing [ticks]
    default_step_ticks: int = 10
    default_dsp_ticks: int = 3

    # Swing foot clearance [m]
    first_swing_height: float = 0.012
    swing_height: float = 0.0075

    # LIPM-MPC parameters
    gravity: float = 9.81                 # [m/s^2]
    lipm_com_height: float = 0.1871354    # [m], settled V8 home CoM height
    lipm_prediction_steps: int = 30      # N

    # LIPM-MPC cost weights
    lipm_zmp_weight: float = 1.0
    lipm_velocity_weight: float = 0.16
    lipm_jerk_weight: float = 4.5e-7

    # Scale the lateral deviation from the command-based body position
    body_lateral_scale: float = 0.5

    # Attitude PD (roll, pitch)
    attitude_kp: tuple = (1.0, 1.0)       # Dimensionless
    attitude_kd: tuple = (0.04, 0.04)     # [s]
    attitude_gyro_cutoff_hz: float = 8.0  # [Hz]
    attitude_max_ref: float = math.radians(6.0)        # [rad], vector norm
    attitude_max_ref_rate: float = math.radians(90.0) # [rad/s], vector norm

    # QP solver numerical settings
    qp_max_iterations: int = 32
    qp_constraint_tol: float = 1e-6

    # Weighted QP-IK task weights
    ik_body_position_weights: tuple = (0.5, 0.5, 1.0)
    ik_body_orientation_weights: tuple = (0.012, 0.012, 0.015)
    ik_swing_position_weights: tuple = (0.5, 0.5, 0.5)
    ik_swing_orientation_weights: tuple = (0.001, 0.01, 0.01)
    ik_velocity_smooth_weight: float = 1e-5

    # Joint velocity limit [rad/s]
    ik_max_joint_speed: float = 5.0

    # Initial standing and command ramp [ticks]
    stand_ticks: int = 20
    ramp_ticks: int = 20

    # Stopping
    closing_steps: int = 1
    zmp_stop_blend_ticks: int = 10

    # BAM actuator model
    bam_motor_name: str = 'feetech_sts3215_7_4V'
    bam_model_name: str = 'm5'
    bam_voltage: float = 7.4             # [V]
    bam_kp_main: float = 32.0            # Firmware gain: hip/knee
    bam_kp_ankle: float = 16.0           # Firmware gain: ankle
    actuator_command_delay: float = 0.005  # [s]

    def __post_init__(self):
        if self.control_hz <= 0 or self.physics_hz <= 0:
            raise ValueError("Invalid frequency")
        if self.physics_hz % self.control_hz != 0:
            raise ValueError("Invalid physics/control ratio")
        if not 0 < self.default_dsp_ticks < self.default_step_ticks:
            raise ValueError("Invalid gait timing")
        if self.stand_ticks < 0 or self.ramp_ticks < 0:
            raise ValueError("Invalid startup timing")
        if self.closing_steps < 0 or self.zmp_stop_blend_ticks <= 0:
            raise ValueError("Invalid stopping timing")
        for name, gains in (
            ("attitude_kp", self.attitude_kp),
            ("attitude_kd", self.attitude_kd),
        ):
            if len(gains) != 2 or any(
                not math.isfinite(g) or g < 0.0 for g in gains
            ):
                raise ValueError(f"Invalid {name}")
        if not 0.0 < self.attitude_gyro_cutoff_hz < self.control_hz / 2.0:
            raise ValueError("Invalid attitude gyro cutoff frequency")
        if (not math.isfinite(self.attitude_max_ref)
                or self.attitude_max_ref <= 0.0):
            raise ValueError("Invalid attitude reference limit")
        if (not math.isfinite(self.attitude_max_ref_rate)
                or self.attitude_max_ref_rate <= 0.0):
            raise ValueError("Invalid attitude reference rate limit")

    @property
    def control_dt(self) -> float:
        return 1.0 / self.control_hz

    @property
    def physics_dt(self) -> float:
        return 1.0 / self.physics_hz

    @property
    def physics_substeps(self) -> int:
        return self.physics_hz // self.control_hz

    @property
    def default_ssp_ticks(self) -> int:
        return self.default_step_ticks - self.default_dsp_ticks

    @property
    def default_step_time(self) -> float:
        return self.default_step_ticks * self.control_dt

    @property
    def default_dsp_time(self) -> float:
        return self.default_dsp_ticks * self.control_dt

    @property
    def default_ssp_time(self) -> float:
        return self.default_ssp_ticks * self.control_dt
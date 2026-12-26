import torch

from .config import BaselineConfig
from .kinematics import RobotKinematics


class PoseReference:
    def __init__(self, cfg: BaselineConfig, kinematics: RobotKinematics):
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        self.dtype = cfg.dtype

        if not 0.0 <= cfg.body_lateral_scale <= 1.0:
            raise ValueError('Invalid body lateral scale')

        # Use the actual home pose of the robot model.
        home = kinematics.home()
        self.home_body_pos = home['body_pos'][0].clone()
        self.home_body_rot = home['body_rot'][0].clone()
        self.home_com_pos = home['com_pos'][0].clone()
        self.home_feet_rot = home['feet_rot'][0].clone()
        self.home_feet_yaw = home['feet_yaw'][0].clone()
        self.home_center_xy = home['feet_pos'][0, :, :2].mean(dim=0)

    def _tensor(self, values):
        return torch.as_tensor(
            values, device=self.device, dtype=self.dtype
        )

    @staticmethod
    def rotation_z(yaw):
        c = torch.cos(yaw)
        s = torch.sin(yaw)
        zero = torch.zeros_like(yaw)
        one = torch.ones_like(yaw)

        return torch.stack([
             c, -s, zero,
             s,  c, zero,
             zero, zero, one,
        ], dim=-1).reshape(*yaw.shape, 3, 3)

    @staticmethod
    def rotation_yx(roll_pitch):
        """Construct R_y(pitch) R_x(roll) for ZYX Euler angles."""
        roll, pitch = roll_pitch.unbind(dim=-1)

        cr = torch.cos(roll)
        sr = torch.sin(roll)
        cp = torch.cos(pitch)
        sp = torch.sin(pitch)
        zero = torch.zeros_like(roll)

        return torch.stack([
            cp,       sp * sr,   sp * cr,
            zero,     cr,       -sr,
            -sp,      cp * sr,   cp * cr,
        ], dim=-1).reshape(*roll.shape, 3, 3)

    def compute(self, com_xy_ref, center_xy_ref, yaw_ref,
                feet_pos_ref, feet_yaw_ref,
                body_position_correction=None,
                frame_yaw_world=None,
                roll_pitch_ref=None):
        """Construct body and foot references for Weighted QP-IK.

        All inputs correspond to the next control tick k+1.
        com_xy_ref:  [N, 2]
        center_xy_ref: [N, 2], command-based nominal feet center
        yaw_ref: [N]
        feet_pos_ref: [N, 2, 3]
        feet_yaw_ref: [N, 2]
        body_position_correction: optional [N, 3], in nominal body frame
        frame_yaw_world: optional [N], current planning frame yaw in world
        roll_pitch_ref: optional [N, 2], absolute roll/pitch reference [rad]
        """
        com_xy = self._tensor(com_xy_ref)
        center_xy = self._tensor(center_xy_ref)
        yaw = self._tensor(yaw_ref)
        feet_pos = self._tensor(feet_pos_ref)
        feet_yaw = self._tensor(feet_yaw_ref)

        N = com_xy.shape[0]
        if com_xy.shape != (N, 2) or center_xy.shape != (N, 2):
            raise ValueError('Invalid CoM or nominal center shape')
        if yaw.shape != (N,):
            raise ValueError('Invalid body yaw shape')
        if feet_pos.shape != (N, 2, 3) or feet_yaw.shape != (N, 2):
            raise ValueError('Invalid foot reference shapes')

        # 1. Body position derived from the predicted CoM displacement.
        # 2. Nominal body position derived from commanded motion.
        if frame_yaw_world is not None:
            frame_yaw = self._tensor(frame_yaw_world)
            if frame_yaw.shape != (N,):
                raise ValueError('Invalid planning frame yaw shape')

        # The home offsets are fixed in the nominal BODY frame, not world.
        # yaw is the nominal heading in the current planning frame.
        R_local_body = self.rotation_z(yaw)[:, :2, :2]
        body_com_offset = self.home_body_pos[:2] - self.home_com_pos[:2]
        body_center_offset = self.home_body_pos[:2] - self.home_center_xy
        p_before = com_xy + R_local_body @ body_com_offset
        p_nominal = center_xy + R_local_body @ body_center_offset

        # 3. Reduce only the lateral deviation in the nominal body frame.
        y_axis = torch.stack([
            -torch.sin(yaw), torch.cos(yaw)
        ], dim=-1)

        deviation = p_before - p_nominal
        lateral_deviation = (deviation * y_axis).sum(dim=-1, keepdim=True)

        p_xy_ref = p_before - (
            (1.0 - self.cfg.body_lateral_scale)
            * lateral_deviation * y_axis
        )

        # 4. Keep the baseline body height equal to home.
        z_ref = self.home_body_pos[2].expand(N, 1)
        body_pos_ref = torch.cat([p_xy_ref, z_ref], dim=-1)

        # 5. Body orientation: nominal yaw and attitude PD reference.
        R_yaw = self.rotation_z(yaw)

        if roll_pitch_ref is None:
            # Preserve the home reference for standalone nominal tests.
            body_rot_ref = R_yaw @ self.home_body_rot
        else:
            rp = self._tensor(roll_pitch_ref)
            if rp.shape != (N, 2):
                raise ValueError('Invalid roll/pitch reference shape')

            # ZYX: R_z(yaw) R_y(pitch_ref) R_x(roll_ref).
            body_rot_ref = R_yaw @ self.rotation_yx(rp)

        # Optional body position correction for future RL experiments.
        # Zero correction reproduces the model-based baseline.
        if body_position_correction is not None:
            delta = self._tensor(body_position_correction)
            if delta.shape != (N, 3):
                raise ValueError('Invalid body correction shape')
            body_pos_ref = body_pos_ref + (
                R_yaw @ delta[..., None]
            ).squeeze(-1)

        # 6. Foot orientation: preserve the home foot orientation,
        # while changing the heading according to the swing trajectory.
        delta_yaw = feet_yaw - self.home_feet_yaw
        feet_rot_ref = (
            self.rotation_z(delta_yaw) @ self.home_feet_rot
        )

        return {
            'body_pos_ref': body_pos_ref,
            'body_rot_ref': body_rot_ref,
            'feet_pos_ref': feet_pos.clone(),
            'feet_rot_ref': feet_rot_ref,
        }
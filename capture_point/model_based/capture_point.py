import torch


class CapturePoint:
    def __init__(self, com_height, step_gain=(0.4, 0.3),
                 step_limit=(0.04, 0.03), min_step_width=0.12,
                 device="cpu", *, dcm_deadzone=(0.0, 0.0), gravity=9.81):
        self.device = torch.device(device)
        self.com_height = com_height
        self.g = gravity
        self.omega = (self.g / self.com_height) ** 0.5

        # Nominal gains remain available for the original Model-Based API.
        self.step_gain = torch.tensor(step_gain, dtype=torch.float32, device=self.device)
        self.step_limit = torch.tensor(step_limit, dtype=torch.float32, device=self.device)
        self.dcm_deadzone = torch.tensor(dcm_deadzone, dtype=torch.float32, device=self.device)
        if (self.dcm_deadzone.shape != (2,)
                or not bool(torch.isfinite(self.dcm_deadzone).all())
                or bool((self.dcm_deadzone < 0).any())):
            raise ValueError("dcm_deadzone must contain two finite nonnegative values (m)")
        self.min_step_width = min_step_width

    def compute_dcm_error(self, com_meas, vcom_meas, com_state):
        # Same DCM definition and planning frame as the original controller.
        omega = self.omega
        dcm_meas = com_meas[:, :2] + vcom_meas[:, :2] / omega
        dcm_plan = com_state[:, :, 0] + com_state[:, :, 1] / omega
        return dcm_meas, dcm_plan, dcm_meas - dcm_plan

    def compute_correction_components(self, dcm_error, *, step_gain=None):
        """Return three corrections (B,2), in metres.

        raw: K_CP * e_DCM (diagnostic without dead-zone).
        dead-zone: K_CP * D(e_DCM) (before saturation).
        saturated: clamp(dead-zone correction, +/- step_limit).
        The dead-zone is applied to DCM error, independently of CP gain.
        step_gain is optional: (2,) or (B,2). No shared gain mutation.
        The caller is responsible for bounding adaptive parameters.
        """
        gain = self.step_gain if step_gain is None else torch.as_tensor(
            step_gain, dtype=dcm_error.dtype, device=dcm_error.device,
        )
        if gain.shape not in ((2,), dcm_error.shape):
            raise ValueError("step_gain must have shape (2,) or (B,2)")
        # Preserve the original raw correction for diagnostics only.
        correction_raw = gain * dcm_error
        # Fixed DCM-error dead-zone BEFORE applying the adaptive CP gain.
        dcm_error_dz = torch.sign(dcm_error) * torch.clamp(
            torch.abs(dcm_error) - self.dcm_deadzone, min=0.0
        )
        correction_dz = gain * dcm_error_dz
        correction = torch.clamp(correction_dz, min=-self.step_limit, max=self.step_limit)
        return correction_raw, correction_dz, correction

    def correct_landing(self, nominal_landing, correction, stance, stance_y):
        corrected_landing = nominal_landing.clone()
        corrected_landing[:, :2] += correction
        landing_y = torch.where(
            stance == 0,
            torch.minimum(corrected_landing[:, 1], stance_y - self.min_step_width),
            torch.maximum(corrected_landing[:, 1], stance_y + self.min_step_width),
        )
        corrected_landing[:, 1] = landing_y
        return corrected_landing

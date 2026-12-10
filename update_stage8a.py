"""Stage 8A: connect MJLab command preview to the model-based controller.
Run from the repository root: python update_stage8a.py
Baseline: c8c1e35854c34a68e8145b73a1798c6234aaf220.
"""
from pathlib import Path
import os
import tempfile

ROOT = Path(__file__).resolve().parent
PATH = ROOT / 'capture_point' / 'rl_mjlab' / 'env.py'

REPLACEMENTS = [
    (
        'from ..model_based.walk_controller import WalkConfig\n',
        'from ..model_based.walk_controller import WalkConfig\n'
        'from ..model_based.velocity_preview import VelocityPreview\n',
    ),
    (
        '''        return self.command_manager.get_term(
            "twist"
        ).vel_command_w[:, :2]''',
        '''        return self.command_manager.get_term(
            "twist"
        ).get_velocity_preview()''',
    ),
    (
        '''        cmd = torch.as_tensor(
            velocity_command,
            dtype=torch.float32,
            device=self.device,
        )

        if cmd.shape == (2,):

            cmd = cmd.unsqueeze(0).expand(
                self.num_envs, -1
            )

        if cmd.shape != (self.num_envs, 2):
            raise ValueError(
                f"Invalid velocity command shape: "
                f"{cmd.shape}"
            )

        self.velocity_command.copy_(cmd)

        # Prepare the current Model-Based state and
        # update the Model-Based observation buffers.

        self.model_based_manager.prepare(
            self.velocity_command
        )''',
        '''        # Keep the complete known ramp for planning, but expose
        # only its instantaneous value to existing observations/rewards.
        if isinstance(velocity_command, VelocityPreview):
            preview = velocity_command
            if (
                preview.num_envs != self.num_envs
                or preview.base.device != self.velocity_command.device
                or preview.base.dtype != torch.float32
                or preview.delta.shape[1] < 1
            ):
                raise ValueError(
                    "Preview must match environment batch, device and float32 dtype"
                )

            cmd = preview.velocity_at(0.0)
            # Match the controller's per-row invalid-preview fallback.
            # The original preview still reaches the controller so its
            # validity flag and CPU error behavior are preserved.
            valid = (
                torch.isfinite(preview.base).all(dim=1)
                & torch.isfinite(preview.delta).all(dim=(1, 2))
                & torch.isfinite(preview.start).all(dim=1)
                & torch.isfinite(preview.duration).all(dim=1)
                & (preview.duration >= 0).all(dim=1)
            )
            cmd = torch.where(valid[:, None], cmd, 0.0)
        else:
            # Legacy manual command interface: (2,) or (B,2).
            cmd = torch.as_tensor(
                velocity_command,
                dtype=torch.float32,
                device=self.device,
            )
            if cmd.shape == (2,):
                cmd = cmd.unsqueeze(0).expand(self.num_envs, -1)
            if cmd.shape != (self.num_envs, 2):
                raise ValueError(
                    f"Invalid velocity command shape: {cmd.shape}"
                )
            preview = VelocityPreview.constant(cmd)
            valid = torch.isfinite(cmd).all(dim=1)
            cmd = torch.where(valid[:, None], cmd, 0.0)

        # Prepare first; a rejected CPU input leaves the public command
        # buffer unchanged. The controller owns the preview snapshot.
        self.model_based_manager.prepare(preview)
        self.velocity_command.copy_(cmd)''',
    ),
    (
        '        """Legacy manual baseline with fixed Model-Based parameters."""',
        '        """Manual baseline: velocity tensor or preview, fixed gait parameters."""',
    ),
]


def update_source(source):
    # Inspect all anchors before applying any replacements.
    states = []
    for old, new in REPLACEMENTS:
        n_new = source.count(new)
        n_old = source.count(old)
        # An old import can be a prefix of the new import block.
        if n_new == 1 and (n_old == 0 or (old in new and n_old == 1)):
            states.append('new')
        elif n_new == 0 and n_old == 1:
            states.append('old')
        else:
            raise RuntimeError(f'Unexpected anchor counts: old={n_old}, new={n_new}: {old[:90]!r}')
    if all(s == 'new' for s in states):
        return source
    if not all(s == 'old' for s in states):
        raise RuntimeError('Partial Stage 8A update detected; no changes written.')
    for old, new in REPLACEMENTS:
        source = source.replace(old, new, 1)
    compile(source, str(PATH), 'exec')
    return source


def main():
    if not PATH.is_file():
        raise SystemExit(f'File not found: {PATH}\nPlace this script in the repository root.')
    raw = PATH.read_bytes()
    source = raw.decode('utf-8')
    crlf = '\r\n' in source
    source = source.replace('\r\n', '\n')
    updated = update_source(source)
    if updated == source:
        print('Stage 8A already applied; no changes written.')
        return
    payload = (updated.replace('\n', '\r\n') if crlf else updated).encode('utf-8')
    fd, tmp = tempfile.mkstemp(prefix='env_stage8a_', suffix='.tmp', dir=PATH.parent)
    try:
        with os.fdopen(fd, 'wb') as f:
            f.write(payload)
        os.replace(tmp, PATH)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    print('Updated:', PATH.relative_to(ROOT))
    print('Stage 8A patch applied successfully.')


if __name__ == '__main__':
    main()

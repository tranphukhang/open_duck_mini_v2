import torch


def quat_normalize(q):
    """Normalize quaternion in MuJoCo order [w, x, y, z]."""
    return q / torch.linalg.vector_norm(
        q, dim=-1, keepdim=True
    ).clamp_min(1e-12)


def quat_conjugate(q):
    """Quaternion conjugate; inverse for a unit quaternion."""
    return torch.cat([q[..., :1], -q[..., 1:]], dim=-1)


def quat_multiply(a, b):
    """Hamilton quaternion multiplication."""
    aw, av = a[..., :1], a[..., 1:]
    bw, bv = b[..., :1], b[..., 1:]

    return torch.cat([
        aw*bw - (av*bv).sum(dim=-1, keepdim=True),
        aw*bv + bw*av + torch.linalg.cross(av, bv, dim=-1),
    ], dim=-1)


def quat_from_rotvec(rotvec):
    """Convert a rotation vector to a unit quaternion."""
    angle = torch.linalg.vector_norm(rotvec, dim=-1, keepdim=True)

    return torch.cat([
        torch.cos(0.5 * angle),
        0.5 * torch.sinc(angle / (2.0 * torch.pi)) * rotvec,
    ], dim=-1)


def quat_to_matrix(q):
    """Convert a quaternion [w, x, y, z] to a rotation matrix."""
    q = quat_normalize(q)
    w, x, y, z = q.unbind(dim=-1)

    return torch.stack([
        1 - 2*(y*y + z*z), 2*(x*y - w*z),     2*(x*z + w*y),
        2*(x*y + w*z),     1 - 2*(x*x + z*z), 2*(y*z - w*x),
        2*(x*z - w*y),     2*(y*z + w*x),     1 - 2*(x*x + y*y),
    ], dim=-1).reshape(*q.shape[:-1], 3, 3)


def matrix_to_quat(R):
    """Stable matrix-to-quaternion conversion using the largest component."""
    m00, m01, m02 = R[..., 0, :].unbind(dim=-1)
    m10, m11, m12 = R[..., 1, :].unbind(dim=-1)
    m20, m21, m22 = R[..., 2, :].unbind(dim=-1)

    q_abs = torch.stack([
        1 + m00 + m11 + m22,
        1 + m00 - m11 - m22,
        1 - m00 + m11 - m22,
        1 - m00 - m11 + m22,
    ], dim=-1).clamp_min(0.0).sqrt()

    candidates = torch.stack([
        torch.stack([q_abs[..., 0].square(), m21-m12, m02-m20, m10-m01], dim=-1),
        torch.stack([m21-m12, q_abs[..., 1].square(), m10+m01, m02+m20], dim=-1),
        torch.stack([m02-m20, m10+m01, q_abs[..., 2].square(), m12+m21], dim=-1),
        torch.stack([m10-m01, m02+m20, m12+m21, q_abs[..., 3].square()], dim=-1),
    ], dim=-2)

    candidates = candidates / (2.0 * q_abs[..., None].clamp_min(0.1))
    idx = q_abs.argmax(dim=-1)
    idx = idx[..., None, None].expand(*idx.shape, 1, 4)
    q = torch.gather(candidates, dim=-2, index=idx).squeeze(-2)

    return quat_normalize(q)


def rotation_vector(R):
    """Rotation vector representing the shortest rotation of R."""
    q = matrix_to_quat(R)
    q = torch.where(q[..., :1] < 0, -q, q)
    vector = q[..., 1:]
    n = torch.linalg.vector_norm(vector, dim=-1, keepdim=True)
    angle = 2.0 * torch.atan2(n, q[..., :1])

    scale = torch.where(
        n > 1e-10,
        angle / n.clamp_min(1e-12),
        torch.full_like(n, 2.0)
    )
    return scale * vector


def rotation_z(yaw):
    """Rotation matrix around the Z axis."""
    c = torch.cos(yaw)
    s = torch.sin(yaw)
    zero = torch.zeros_like(yaw)
    one = torch.ones_like(yaw)

    return torch.stack([
        c, -s, zero,
        s,  c, zero,
        zero, zero, one,
    ], dim=-1).reshape(*yaw.shape, 3, 3)


def yaw_from_matrix(R):
    return torch.atan2(R[..., 1, 0], R[..., 0, 0])
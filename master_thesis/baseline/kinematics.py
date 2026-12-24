import torch

from .config import BaselineConfig


class RobotKinematics:
    JOINT_NAMES = (
        'L_hip_yaw', 'L_hip_roll', 'L_hip_pitch', 'L_knee', 'L_ankle',
        'R_hip_yaw', 'R_hip_roll', 'R_hip_pitch', 'R_knee', 'R_ankle',
    )
    FOOT_SITE_NAMES = ('L6_new', 'R6_new')

    def __init__(self, cfg: BaselineConfig, model):
        import mujoco

        self.cfg = cfg
        self.device = torch.device(cfg.device)
        self.dtype = cfg.dtype

        if model.nq != 17 or model.nv != 16:
            raise ValueError('Expected V8 model with nq=17 and nv=16')

        # Resolve names from the compiled MuJoCo model once.
        def get_id(obj_type, name):
            idx = mujoco.mj_name2id(model, obj_type, name)
            if idx < 0:
                raise ValueError(f'Model object not found: {name}')
            return idx

        self.base_id = get_id(mujoco.mjtObj.mjOBJ_BODY, 'base_link')
        self.joint_ids = [
            get_id(mujoco.mjtObj.mjOBJ_JOINT, name)
            for name in self.JOINT_NAMES
        ]
        self.site_ids = [
            get_id(mujoco.mjtObj.mjOBJ_SITE, name)
            for name in self.FOOT_SITE_NAMES
        ]
        self.home_id = get_id(mujoco.mjtObj.mjOBJ_KEY, 'home')

        # Check the floating-base and hinge-joint layout.
        free_id = get_id(mujoco.mjtObj.mjOBJ_JOINT, 'floating_base')
        if (int(model.jnt_qposadr[free_id]) != 0
                or int(model.jnt_dofadr[free_id]) != 0
                or int(model.jnt_bodyid[free_id]) != self.base_id
                or int(model.jnt_type[free_id]) != int(mujoco.mjtJoint.mjJNT_FREE)):
            raise ValueError('Invalid floating-base layout')

        qpos_addresses = [int(model.jnt_qposadr[j]) for j in self.joint_ids]
        dof_addresses = [int(model.jnt_dofadr[j]) for j in self.joint_ids]
        if qpos_addresses != list(range(7, 17)) or dof_addresses != list(range(6, 16)):
            raise ValueError('Unexpected V8 joint ordering')

        for j in self.joint_ids:
            if int(model.jnt_type[j]) != int(mujoco.mjtJoint.mjJNT_HINGE):
                raise ValueError('Expected ten hinge joints')

        # Topological ordering: floating base, left leg, right leg.
        joint_body_ids = [int(model.jnt_bodyid[j]) for j in self.joint_ids]
        self.link_ids = [self.base_id] + joint_body_ids
        link_index = {body_id: i for i, body_id in enumerate(self.link_ids)}

        self.parent_indices = []
        for i, body_id in enumerate(joint_body_ids):
            parent_id = int(model.body_parentid[body_id])
            parent = link_index[parent_id]
            if parent >= i + 1:
                raise ValueError('Invalid kinematic tree ordering')
            self.parent_indices.append(parent)

        # Fixed link transforms in the parent frame.
        self.relative_pos = self._float(model.body_pos[joint_body_ids])
        self.relative_rot = self.quat_to_matrix(
            self._float(model.body_quat[joint_body_ids])
        )

        # Hinge origins and axes in their local link frames.
        self.joint_local_pos = self._float(model.jnt_pos[self.joint_ids])
        self.joint_local_axis = self._float(model.jnt_axis[self.joint_ids])
        self.joint_local_axis = self.joint_local_axis / torch.linalg.vector_norm(
            self.joint_local_axis, dim=-1, keepdim=True
        )
        self.joint_zero = self._float(model.qpos0[qpos_addresses])

        # Constant Rodrigues rotation matrices.
        self.axis_skew = self.skew(self.joint_local_axis)
        self.axis_skew2 = self.axis_skew @ self.axis_skew
        self.I3 = torch.eye(3, device=self.device, dtype=self.dtype)

        # Site transforms relative to the corresponding ankle links.
        self.site_link_indices = torch.tensor([
            link_index[int(model.site_bodyid[s])] for s in self.site_ids
        ], device=self.device, dtype=torch.long)
        self.site_local_pos = self._float(model.site_pos[self.site_ids])
        self.site_local_rot = self.quat_to_matrix(
            self._float(model.site_quat[self.site_ids])
        )

        # Mass properties of the robot links, excluding the floor.
        self.link_mass = self._float(model.body_mass[self.link_ids])
        self.link_com_local = self._float(model.body_ipos[self.link_ids])
        self.total_mass = self.link_mass.sum()

        # Joint limits and the home keyframe.
        joint_range = self._float(model.jnt_range[self.joint_ids])
        self.joint_lower = joint_range[:, 0].clone()
        self.joint_upper = joint_range[:, 1].clone()
        self.q_home = self._float(model.key_qpos[self.home_id])

        # Determine which joints affect each foot site.
        joint_index = {body_id: j for j, body_id in enumerate(joint_body_ids)}
        ancestors = []
        for site_id in self.site_ids:
            mask = [False] * 10
            body = int(model.site_bodyid[site_id])
            while body != self.base_id:
                if body in joint_index:
                    mask[joint_index[body]] = True
                body = int(model.body_parentid[body])
                if body == 0:
                    raise ValueError('Foot site is not attached to the robot')
            ancestors.append(mask)

        self.foot_ancestors = torch.tensor(
            ancestors, device=self.device, dtype=torch.bool
        )
        self.task_ancestors = torch.cat([
            torch.zeros((1, 10), device=self.device, dtype=torch.bool),
            self.foot_ancestors
        ], dim=0)

    def _float(self, values):
        return torch.tensor(values, device=self.device, dtype=self.dtype)

    @staticmethod
    def skew(v):
        """Skew-symmetric matrix satisfying skew(v) @ w = v cross w."""
        x, y, z = v.unbind(dim=-1)
        zero = torch.zeros_like(x)
        return torch.stack([
            zero, -z, y,
            z, zero, -x,
            -y, x, zero,
        ], dim=-1).reshape(*v.shape[:-1], 3, 3)

    @staticmethod
    def quat_to_matrix(q):
        """Convert a MuJoCo quaternion [w, x, y, z] to a rotation matrix."""
        q = q / torch.linalg.vector_norm(
            q, dim=-1, keepdim=True
        ).clamp_min(1e-12)
        w, x, y, z = q.unbind(dim=-1)

        return torch.stack([
            1 - 2*(y*y + z*z), 2*(x*y - w*z),     2*(x*z + w*y),
            2*(x*y + w*z),     1 - 2*(x*x + z*z), 2*(y*z - w*x),
            2*(x*z - w*y),     2*(y*z + w*x),     1 - 2*(x*x + y*y),
        ], dim=-1).reshape(*q.shape[:-1], 3, 3)

    @staticmethod
    def yaw_from_matrix(R):
        return torch.atan2(R[..., 1, 0], R[..., 0, 0])

    def forward(self, q):
        """Batched forward kinematics from q [N, 17]."""
        q = torch.as_tensor(q, device=self.device, dtype=self.dtype)
        if q.ndim != 2 or q.shape[1] != 17:
            raise ValueError('Expected q shape [N, 17]')

        p_base = q[:, :3]
        R_base = self.quat_to_matrix(q[:, 3:7])

        # All joint rotations relative to the model reference configuration.
        theta = q[:, 7:] - self.joint_zero
        sin_theta = torch.sin(theta)[..., None, None]
        cos_theta = torch.cos(theta)[..., None, None]
        R_hinge = (
            self.I3 + sin_theta * self.axis_skew
            + (1.0 - cos_theta) * self.axis_skew2
        )

        link_pos = [p_base]
        link_rot = [R_base]
        joint_pos = []
        joint_axis = []

        for j, parent in enumerate(self.parent_indices):
            pp = link_pos[parent]
            Rp = link_rot[parent]

            # Link pose before applying the hinge rotation.
            p0 = pp + (Rp @ self.relative_pos[j])
            R0 = Rp @ self.relative_rot[j]

            # Joint origin and unit axis in the planning frame.
            pj = p0 + (R0 @ self.joint_local_pos[j])
            aj = R0 @ self.joint_local_axis[j]

            # Rotate the link about its joint origin.
            Rj = R0 @ R_hinge[:, j]
            p_link = pj - (Rj @ self.joint_local_pos[j])

            link_pos.append(p_link)
            link_rot.append(Rj)
            joint_pos.append(pj)
            joint_axis.append(aj)

        p_links = torch.stack(link_pos, dim=1)
        R_links = torch.stack(link_rot, dim=1)
        p_joints = torch.stack(joint_pos, dim=1)
        a_joints = torch.stack(joint_axis, dim=1)

        # Forward kinematics of the L6_new and R6_new sites.
        p_ankle = p_links[:, self.site_link_indices]
        R_ankle = R_links[:, self.site_link_indices]
        feet_pos = p_ankle + (
            R_ankle @ self.site_local_pos[..., None]
        ).squeeze(-1)
        feet_rot = R_ankle @ self.site_local_rot

        # Robot center of mass.
        link_com = p_links + (
            R_links @ self.link_com_local[..., None]
        ).squeeze(-1)
        com_pos = (
            link_com * self.link_mass[None, :, None]
        ).sum(dim=1) / self.total_mass

        return {
            'body_pos': p_base,
            'body_rot': R_base,
            'feet_pos': feet_pos,
            'feet_rot': feet_rot,
            'feet_yaw': self.yaw_from_matrix(feet_rot),
            'joint_pos': p_joints,
            'joint_axis': a_joints,
            'link_pos': p_links,
            'link_rot': R_links,
            'com_pos': com_pos,
        }

    def point_jacobians(self, fk, points, ancestor_mask):
        """Geometric Jacobian for body-attached points.

        points:        [N, P, 3] in the planning frame
        ancestor_mask: [P, 10] indicating influencing hinge joints
        returns:       [N, P, 6, 16] (linear rows, then angular rows)
        """
        points = torch.as_tensor(
            points, device=self.device, dtype=self.dtype
        )
        mask = torch.as_tensor(
            ancestor_mask, device=self.device, dtype=self.dtype
        )
        N, P = points.shape[:2]
        if points.shape != (N, P, 3) or mask.shape != (P, 10):
            raise ValueError('Invalid point Jacobian inputs')

        # Free joint: linear velocity in world, angular velocity in base frame.
        r = points - fk['body_pos'][:, None, :]
        R_base = fk['body_rot'][:, None].expand(-1, P, -1, -1)
        I = self.I3.expand(N, P, 3, 3)
        Jp_base = torch.cat([I, -self.skew(r) @ R_base], dim=-1)
        Jr_base = torch.cat([torch.zeros_like(I), R_base], dim=-1)

        # Revolute joint: a_j x (p - p_j), and a_j for angular velocity.
        arm = points[:, :, None, :] - fk['joint_pos'][:, None, :, :]
        axis = fk['joint_axis'][:, None, :, :].expand_as(arm)
        enabled = mask[None, :, :, None]

        Jp_joint = (
            torch.linalg.cross(axis, arm, dim=-1) * enabled
        ).transpose(-1, -2)
        Jr_joint = (axis * enabled).transpose(-1, -2)

        Jp = torch.cat([Jp_base, Jp_joint], dim=-1)
        Jr = torch.cat([Jr_base, Jr_joint], dim=-1)
        return torch.cat([Jp, Jr], dim=-2)

    def jacobians(self, fk):
        """Jacobians of base_link and both foot sites."""
        points = torch.cat([
            fk['body_pos'][:, None, :], fk['feet_pos']
        ], dim=1)
        J = self.point_jacobians(fk, points, self.task_ancestors)
        return {
            'J_body': J[:, 0],
            'J_feet': J[:, 1:],
        }

    def home(self):
        """Forward kinematics at the model's home keyframe."""
        return self.forward(self.q_home[None, :])
from __future__ import annotations

import mujoco
import numpy as np

from utils.mujoco_utils import actuator_joint_id, joint_dof_indices, joint_qpos_slice, joint_range, name_or_empty
from utils.transform_utils import quat_error_vector


class DampedLeastSquaresIK:
    def __init__(
        self,
        model: mujoco.MjModel,
        controllable_joint_names: list[str] | None = None,
        damping: float = 0.05,
        step_size: float = 0.3,
        max_dq: float = 0.05,
    ):
        self.model = model
        self.damping = damping
        self.step_size = step_size
        self.max_dq = max_dq
        self.joint_ids = self._select_joints(controllable_joint_names or [])
        self.dof_ids = [dof for jid in self.joint_ids for dof in joint_dof_indices(model, jid)]
        self.qpos_indices = [joint_qpos_slice(model, jid).start for jid in self.joint_ids]
        names = [name_or_empty(model, mujoco.mjtObj.mjOBJ_JOINT, jid) for jid in self.joint_ids]
        print(f"IK controllable joints ({len(names)}): {names}")
        if not self.dof_ids:
            print("Warning: IK has no controllable DoFs. Check actuator mappings or config controllable_joints.")

    def _select_joints(self, names: list[str]) -> list[int]:
        if names:
            joint_ids = []
            for name in names:
                jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
                if jid < 0:
                    print(f"Warning: configured IK joint not found: {name}")
                    continue
                jtype = int(self.model.jnt_type[jid])
                if jtype not in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
                    print(f"Warning: skipping non hinge/slide IK joint: {name}")
                    continue
                joint_ids.append(jid)
            return joint_ids

        actuated = []
        seen = set()
        for act_id in range(self.model.nu):
            jid = actuator_joint_id(self.model, act_id)
            if jid is None or jid in seen:
                continue
            jtype = int(self.model.jnt_type[jid])
            if jtype in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
                seen.add(jid)
                actuated.append(jid)
        return actuated

    def _solve_delta(self, data: mujoco.MjData, body_name: str, error: np.ndarray, include_rot: bool) -> tuple[np.ndarray, dict]:
        body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if body_id < 0:
            raise ValueError(f"Unknown IK body: {body_name}")
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))
        mujoco.mj_jacBody(self.model, data, jacp, jacr, body_id)
        full_jac = np.vstack([jacp, jacr]) if include_rot else jacp
        jac = full_jac[:, self.dof_ids]
        if jac.size == 0:
            return data.qpos.copy(), {"ok": False, "reason": "no controllable dofs"}
        lam2 = self.damping * self.damping
        dq_small = jac.T @ np.linalg.solve(jac @ jac.T + lam2 * np.eye(jac.shape[0]), error)
        dq_small = np.clip(dq_small * self.step_size, -self.max_dq, self.max_dq)
        q_target = data.qpos.copy()
        for local, qpos_idx in enumerate(self.qpos_indices):
            q_target[qpos_idx] += dq_small[local]
        q_target = self.apply_joint_limits(q_target)
        return q_target, {"ok": True, "error_norm": float(np.linalg.norm(error)), "dq_norm": float(np.linalg.norm(dq_small))}

    def solve_position(self, data: mujoco.MjData, body_name: str, target_pos: np.ndarray) -> tuple[np.ndarray, dict]:
        body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        error = np.asarray(target_pos, dtype=float) - np.asarray(data.xpos[body_id], dtype=float)
        return self._solve_delta(data, body_name, error, include_rot=False)

    def solve_pose(
        self,
        data: mujoco.MjData,
        body_name: str,
        target_pos: np.ndarray,
        target_quat: np.ndarray,
    ) -> tuple[np.ndarray, dict]:
        body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        current_quat = np.empty(4)
        mujoco.mju_mat2Quat(current_quat, data.xmat[body_id])
        pos_error = np.asarray(target_pos, dtype=float) - np.asarray(data.xpos[body_id], dtype=float)
        rot_error = quat_error_vector(current_quat, np.asarray(target_quat, dtype=float))
        return self._solve_delta(data, body_name, np.concatenate([pos_error, rot_error]), include_rot=True)

    def apply_joint_limits(self, q_target: np.ndarray) -> np.ndarray:
        q_target = np.asarray(q_target, dtype=float).copy()
        for jid in self.joint_ids:
            jr = joint_range(self.model, jid)
            if jr is None:
                continue
            sl = joint_qpos_slice(self.model, jid)
            q_target[sl.start] = np.clip(q_target[sl.start], jr[0], jr[1])
        return q_target


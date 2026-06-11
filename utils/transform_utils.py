from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


def quat_to_mat(quat_wxyz: np.ndarray) -> np.ndarray:
    quat = np.asarray(quat_wxyz, dtype=float)
    return Rotation.from_quat([quat[1], quat[2], quat[3], quat[0]]).as_matrix()


def mat_to_quat(mat: np.ndarray) -> np.ndarray:
    quat_xyzw = Rotation.from_matrix(mat).as_quat()
    return np.array([quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]], dtype=float)


def quat_to_rpy(quat_wxyz: np.ndarray) -> np.ndarray:
    quat = np.asarray(quat_wxyz, dtype=float)
    return Rotation.from_quat([quat[1], quat[2], quat[3], quat[0]]).as_euler("xyz", degrees=False)


def rpy_to_quat(rpy: np.ndarray) -> np.ndarray:
    quat_xyzw = Rotation.from_euler("xyz", rpy).as_quat()
    return np.array([quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]], dtype=float)


def pose_position_error(current_pos: np.ndarray, target_pos: np.ndarray) -> np.ndarray:
    return np.asarray(target_pos, dtype=float) - np.asarray(current_pos, dtype=float)


def quat_error_vector(current_wxyz: np.ndarray, target_wxyz: np.ndarray) -> np.ndarray:
    current = Rotation.from_quat([current_wxyz[1], current_wxyz[2], current_wxyz[3], current_wxyz[0]])
    target = Rotation.from_quat([target_wxyz[1], target_wxyz[2], target_wxyz[3], target_wxyz[0]])
    return (target * current.inv()).as_rotvec()


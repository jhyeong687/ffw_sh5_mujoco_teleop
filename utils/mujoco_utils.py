from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import Iterable

import mujoco
import numpy as np


def name_or_empty(model: mujoco.MjModel, obj_type: int, obj_id: int) -> str:
    """Return a MuJoCo object name, or a stable fallback when unnamed."""
    if obj_id < 0:
        return ""
    name = mujoco.mj_id2name(model, obj_type, obj_id)
    return name or f"unnamed_{obj_id}"


def names_for_type(model: mujoco.MjModel, obj_type: int, count: int) -> list[str]:
    return [name_or_empty(model, obj_type, i) for i in range(count)]


def load_model(xml_path: str) -> tuple[mujoco.MjModel, mujoco.MjData]:
    xml_path = os.path.abspath(os.path.expanduser(xml_path))
    if not os.path.exists(xml_path):
        raise FileNotFoundError(f"MuJoCo XML does not exist: {xml_path}")
    model = mujoco.MjModel.from_xml_path(xml_path)
    data = mujoco.MjData(model)
    return model, data


def ensure_mjpython_on_macos() -> None:
    """Re-run the current script with mjpython when MuJoCo passive viewer needs it."""
    if sys.platform != "darwin":
        return
    if os.environ.get("FFW_SH5_MJPYTHON_REEXEC") == "1":
        return
    if os.path.basename(sys.executable) == "mjpython":
        return
    candidate = os.path.join(os.path.dirname(sys.executable), "mjpython")
    if not os.path.exists(candidate):
        raise RuntimeError(
            "MuJoCo passive viewer on macOS requires mjpython. "
            "Run this command with .venv/bin/mjpython instead of python."
        )
    print(f"macOS detected: re-launching with {candidate}")
    os.environ["FFW_SH5_MJPYTHON_REEXEC"] = "1"
    os.execv(candidate, [candidate, *sys.argv])


def reset_to_preferred_keyframe(model: mujoco.MjModel, data: mujoco.MjData) -> str | None:
    preferred = ("home", "init", "default", "stand")
    key_names = names_for_type(model, mujoco.mjtObj.mjOBJ_KEY, model.nkey)
    chosen_id: int | None = None
    chosen_name: str | None = None
    for keyword in preferred:
        for key_id, key_name in enumerate(key_names):
            if keyword in key_name.lower():
                chosen_id = key_id
                chosen_name = key_name
                break
        if chosen_id is not None:
            break
    if chosen_id is None and model.nkey > 0:
        chosen_id = 0
        chosen_name = key_names[0]

    if chosen_id is None:
        mujoco.mj_resetData(model, data)
    else:
        mujoco.mj_resetDataKeyframe(model, data, chosen_id)
    mujoco.mj_forward(model, data)
    return chosen_name


def actuator_ctrl_range(model: mujoco.MjModel, actuator_id: int, default: tuple[float, float] = (-1.0, 1.0)) -> tuple[float, float]:
    limited = bool(model.actuator_ctrllimited[actuator_id])
    if limited:
        lo, hi = model.actuator_ctrlrange[actuator_id]
        if np.isfinite(lo) and np.isfinite(hi) and lo < hi:
            return float(lo), float(hi)
    return default


def actuator_joint_id(model: mujoco.MjModel, actuator_id: int) -> int | None:
    """Best-effort mapping from an actuator to the joint it drives."""
    trntype = int(model.actuator_trntype[actuator_id])
    if trntype == int(mujoco.mjtTrn.mjTRN_JOINT):
        joint_id = int(model.actuator_trnid[actuator_id, 0])
        return joint_id if joint_id >= 0 else None
    return None


def joint_qpos_slice(model: mujoco.MjModel, joint_id: int) -> slice:
    qadr = int(model.jnt_qposadr[joint_id])
    jtype = int(model.jnt_type[joint_id])
    if jtype == int(mujoco.mjtJoint.mjJNT_FREE):
        width = 7
    elif jtype == int(mujoco.mjtJoint.mjJNT_BALL):
        width = 4
    else:
        width = 1
    return slice(qadr, qadr + width)


def joint_dof_indices(model: mujoco.MjModel, joint_id: int) -> list[int]:
    dadr = int(model.jnt_dofadr[joint_id])
    jtype = int(model.jnt_type[joint_id])
    if jtype == int(mujoco.mjtJoint.mjJNT_FREE):
        width = 6
    elif jtype == int(mujoco.mjtJoint.mjJNT_BALL):
        width = 3
    else:
        width = 1
    return list(range(dadr, dadr + width))


def joint_range(model: mujoco.MjModel, joint_id: int) -> tuple[float, float] | None:
    if bool(model.jnt_limited[joint_id]):
        lo, hi = model.jnt_range[joint_id]
        if np.isfinite(lo) and np.isfinite(hi) and lo < hi:
            return float(lo), float(hi)
    return None


def model_summary(model: mujoco.MjModel) -> str:
    return (
        f"bodies={model.nbody}, joints={model.njnt}, dofs={model.nv}, "
        f"actuators={model.nu}, geoms={model.ngeom}, cameras={model.ncam}, keyframes={model.nkey}"
    )


def print_model_summary(model: mujoco.MjModel, xml_path: str | None = None) -> None:
    if xml_path:
        print(f"Model path: {os.path.abspath(xml_path)}")
    print(f"Model summary: {model_summary(model)}")


def body_pose(model: mujoco.MjModel, data: mujoco.MjData, body_name: str) -> tuple[np.ndarray, np.ndarray]:
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if body_id < 0:
        raise ValueError(f"Unknown body: {body_name}")
    pos = np.array(data.xpos[body_id], dtype=float)
    quat = np.empty(4, dtype=float)
    mujoco.mju_mat2Quat(quat, data.xmat[body_id])
    return pos, quat


def set_qpos_if_compatible(model: mujoco.MjModel, data: mujoco.MjData, qpos: Iterable[float]) -> None:
    values = np.asarray(list(qpos), dtype=float)
    if values.shape[0] != model.nq:
        raise ValueError(f"Pose qpos length {values.shape[0]} does not match model.nq {model.nq}")
    data.qpos[:] = values
    mujoco.mj_forward(model, data)


@dataclass
class ActuatorInfo:
    id: int
    name: str
    joint_id: int | None
    joint_name: str | None
    ctrl_min: float
    ctrl_max: float
    reason: str

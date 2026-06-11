from __future__ import annotations

import argparse
import os
import sys
import time

import mujoco
import mujoco.viewer
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from controllers.gripper_controller import GripperController  # noqa: E402
from controllers.ik_controller import DampedLeastSquaresIK  # noqa: E402
from controllers.smoothing import clip_max_delta  # noqa: E402
from utils.model_introspection import end_effector_candidates  # noqa: E402
from utils.mujoco_utils import actuator_joint_id, body_pose, ensure_mjpython_on_macos, joint_qpos_slice, load_model, print_model_summary, reset_to_preferred_keyframe  # noqa: E402


def load_config(path: str) -> dict:
    if not path or not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def qpos_target_to_ctrl(model: mujoco.MjModel, data: mujoco.MjData, q_target: np.ndarray) -> None:
    for act_id in range(model.nu):
        jid = actuator_joint_id(model, act_id)
        if jid is None:
            continue
        sl = joint_qpos_slice(model, jid)
        if sl.stop - sl.start == 1:
            data.ctrl[act_id] = q_target[sl.start]


def run_ik_teleop(args: argparse.Namespace, record: bool = False):
    from utils.logger import EpisodeLogger

    ensure_mjpython_on_macos()
    cfg = load_config(args.config)
    model, data = load_model(args.xml)
    print_model_summary(model, args.xml)
    reset_to_preferred_keyframe(model, data)
    candidates = end_effector_candidates(model)
    ee_body = args.ee_body or cfg.get("teleop", {}).get("end_effector_body") or (candidates[0].name if candidates else None)
    if not ee_body:
        raise RuntimeError("No end-effector body selected. Run inspect_model.py and pass --ee-body BODY_NAME.")
    if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, ee_body) < 0:
        raise RuntimeError(f"End-effector body not found: {ee_body}")
    print(f"Using end-effector body: {ee_body}")

    teleop_cfg = cfg.get("teleop", {})
    ik = DampedLeastSquaresIK(
        model,
        controllable_joint_names=teleop_cfg.get("controllable_joints", []),
        damping=teleop_cfg.get("damping", 0.05),
        step_size=teleop_cfg.get("ik_step_size", 0.3),
        max_dq=teleop_cfg.get("max_dq", 0.05),
    )
    gripper = GripperController(model, cfg.get("gripper", {}).get("actuator_names", []))
    pos_step = float(teleop_cfg.get("position_step", 0.01))
    rot_step = float(teleop_cfg.get("rotation_step", 0.05))
    current_pos, current_quat = body_pose(model, data, ee_body)
    target_pos = current_pos.copy()
    target_quat = current_quat.copy()
    state = {"paused": False, "running": True, "pose_mode": False, "show_contact": False}
    logger = EpisodeLogger(cfg.get("logging", {}).get("output_dir", "data"))
    if record:
        logger.start()

    def key_callback(keycode: int) -> None:
        nonlocal target_pos, target_quat
        ch = chr(keycode).lower() if 0 <= keycode < 256 else ""
        if keycode == 256:
            state["running"] = False
        elif ch == "w":
            target_pos[0] += pos_step
        elif ch == "s":
            target_pos[0] -= pos_step
        elif ch == "a":
            target_pos[1] += pos_step
        elif ch == "d":
            target_pos[1] -= pos_step
        elif ch == "q":
            target_pos[2] += pos_step
        elif ch == "e":
            target_pos[2] -= pos_step
        elif ch in "jli kuo".replace(" ", ""):
            axis = {"u": [1, 0, 0], "o": [-1, 0, 0], "i": [0, 1, 0], "k": [0, -1, 0], "j": [0, 0, -1], "l": [0, 0, 1]}[ch]
            delta = Rotation.from_rotvec(rot_step * np.asarray(axis)).as_quat()
            current = Rotation.from_quat([target_quat[1], target_quat[2], target_quat[3], target_quat[0]])
            updated = Rotation.from_quat(delta) * current
            xyzw = updated.as_quat()
            target_quat = np.array([xyzw[3], xyzw[0], xyzw[1], xyzw[2]])
            state["pose_mode"] = True
        elif ch == "z":
            gripper.open_both()
        elif ch == "x":
            gripper.close_both()
        elif ch == "r":
            reset_to_preferred_keyframe(model, data)
            pos, quat = body_pose(model, data, ee_body)
            target_pos = pos.copy()
            target_quat = quat.copy()
        elif ch == "p":
            state["paused"] = not state["paused"]
        elif ch == "c":
            state["show_contact"] = not state["show_contact"]
        elif ch == "b":
            logger.start()
        elif ch == "n":
            logger.stop_and_save()

    last_status = 0.0
    previous_ctrl = data.ctrl.copy()
    with mujoco.viewer.launch_passive(model, data, key_callback=key_callback) as viewer:
        while viewer.is_running() and state["running"]:
            start = time.time()
            if state["pose_mode"]:
                q_target, debug = ik.solve_pose(data, ee_body, target_pos, target_quat)
            else:
                q_target, debug = ik.solve_position(data, ee_body, target_pos)
            qpos_target_to_ctrl(model, data, q_target)
            data.ctrl[:] = clip_max_delta(previous_ctrl, data.ctrl, 0.05)
            previous_ctrl[:] = data.ctrl
            gripper.apply(data)
            if not state["paused"]:
                mujoco.mj_step(model, data)
            pos, quat = body_pose(model, data, ee_body)
            if logger.active:
                logger.record_step(model, data, {"ee_pos": pos, "ee_quat": quat, "target_ee_pos": target_pos, "target_ee_quat": target_quat})
            if time.time() - last_status > 0.5:
                print(
                    f"t={data.time:.2f} ee={ee_body} pos={np.round(pos, 4)} target={np.round(target_pos, 4)} "
                    f"err={np.linalg.norm(target_pos - pos):.4f} contacts={data.ncon} mode={'pose' if state['pose_mode'] else 'position'} "
                    f"logging={logger.active} ik={debug}"
                )
                last_status = time.time()
            viewer.sync()
            sleep = model.opt.timestep - (time.time() - start)
            if sleep > 0:
                time.sleep(sleep)
    if logger.active:
        logger.stop_and_save()


def main() -> None:
    parser = argparse.ArgumentParser(description="Keyboard Cartesian IK teleoperation.")
    parser.add_argument("--xml", required=True)
    parser.add_argument("--ee-body", default=None)
    parser.add_argument("--config", default="configs/teleop_config.yaml")
    run_ik_teleop(parser.parse_args())


if __name__ == "__main__":
    main()

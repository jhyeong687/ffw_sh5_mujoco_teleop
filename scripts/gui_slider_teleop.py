from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import queue
import sys
import time
from typing import Any

import mujoco
import numpy as np
import yaml

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from controllers.gripper_controller import GripperController  # noqa: E402
from controllers.joint_position_controller import JointPositionController  # noqa: E402
from controllers.smoothing import clip_max_delta  # noqa: E402
from utils.logger import EpisodeLogger  # noqa: E402
from utils.model_introspection import end_effector_candidates  # noqa: E402
from utils.mujoco_utils import body_pose, ensure_mjpython_on_macos, load_model, print_model_summary, reset_to_preferred_keyframe  # noqa: E402
from utils.pose_io import generate_pose_name, get_pose, load_poses, save_pose  # noqa: E402
from utils.transform_utils import quat_to_rpy  # noqa: E402


def load_config(path: str) -> dict:
    if not path or not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def gui_process(
    actuator_meta: list[dict[str, Any]],
    ee_names: list[str],
    initial_ee: str,
    command_queue: mp.Queue,
    status_queue: mp.Queue,
    monitor_update_hz: float,
) -> None:
    import dearpygui.dearpygui as dpg

    running = True
    slider_tags: dict[int, str] = {}
    latest_status = {
        "time": 0.0,
        "contact_count": 0,
        "paused": False,
        "qpos": [],
        "qvel": [],
        "ctrl": [],
        "ee_pos": [],
        "ee_quat": [],
        "ee_rpy": [],
        "logging": "idle",
        "pose_status": "",
    }

    def actuator_group(name: str) -> str:
        lower = name.lower()
        if "finger_l" in lower:
            return "Left Hand"
        if "finger_r" in lower:
            return "Right Hand"
        if "arm_l" in lower:
            return "Left Arm"
        if "arm_r" in lower:
            return "Right Arm"
        if "head" in lower:
            return "Head"
        if "wheel" in lower or "lift" in lower:
            return "Base / Lift"
        return "Other"

    def send(command: str, **payload: Any) -> None:
        command_queue.put({"command": command, **payload})

    def set_actuator(sender, app_data, user_data) -> None:
        send("set_actuator", actuator_id=int(user_data), value=float(app_data))

    def apply_filter(sender, app_data) -> None:
        needle = (app_data or "").lower()
        for meta in actuator_meta:
            dpg.configure_item(slider_tags[meta["id"]], show=needle in meta["name"].lower())

    def set_ee(sender, app_data) -> None:
        send("set_ee", name=app_data)

    def request_quit() -> None:
        nonlocal running
        running = False
        send("quit")

    dpg.create_context()
    with dpg.theme() as app_theme:
        with dpg.theme_component(dpg.mvAll):
            dpg.add_theme_color(dpg.mvThemeCol_WindowBg, (22, 24, 27, 255))
            dpg.add_theme_color(dpg.mvThemeCol_ChildBg, (29, 32, 36, 255))
            dpg.add_theme_color(dpg.mvThemeCol_PopupBg, (34, 37, 42, 255))
            dpg.add_theme_color(dpg.mvThemeCol_Border, (68, 74, 82, 255))
            dpg.add_theme_color(dpg.mvThemeCol_FrameBg, (41, 46, 52, 255))
            dpg.add_theme_color(dpg.mvThemeCol_FrameBgHovered, (52, 59, 67, 255))
            dpg.add_theme_color(dpg.mvThemeCol_FrameBgActive, (62, 72, 82, 255))
            dpg.add_theme_color(dpg.mvThemeCol_Button, (48, 58, 70, 255))
            dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, (67, 88, 109, 255))
            dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, (78, 119, 146, 255))
            dpg.add_theme_color(dpg.mvThemeCol_Header, (42, 56, 67, 255))
            dpg.add_theme_color(dpg.mvThemeCol_HeaderHovered, (57, 78, 92, 255))
            dpg.add_theme_color(dpg.mvThemeCol_Tab, (38, 43, 49, 255))
            dpg.add_theme_color(dpg.mvThemeCol_TabHovered, (69, 89, 105, 255))
            dpg.add_theme_color(dpg.mvThemeCol_TabActive, (57, 74, 88, 255))
            dpg.add_theme_color(dpg.mvThemeCol_SliderGrab, (117, 166, 188, 255))
            dpg.add_theme_color(dpg.mvThemeCol_SliderGrabActive, (144, 202, 226, 255))
            dpg.add_theme_style(dpg.mvStyleVar_WindowPadding, 14, 12)
            dpg.add_theme_style(dpg.mvStyleVar_FramePadding, 8, 5)
            dpg.add_theme_style(dpg.mvStyleVar_ItemSpacing, 8, 7)
            dpg.add_theme_style(dpg.mvStyleVar_WindowRounding, 7)
            dpg.add_theme_style(dpg.mvStyleVar_ChildRounding, 6)
            dpg.add_theme_style(dpg.mvStyleVar_FrameRounding, 5)
            dpg.add_theme_style(dpg.mvStyleVar_GrabRounding, 5)

    dpg.create_viewport(title="FFW-SH5 Teleoperation Console", width=620, height=980)
    dpg.bind_theme(app_theme)

    grouped: dict[str, list[dict[str, Any]]] = {}
    for meta in actuator_meta:
        grouped.setdefault(actuator_group(meta["name"]), []).append(meta)

    with dpg.window(label="AI Worker FFW-SH5 Teleoperation", width=600, height=950):
        dpg.add_text("AI Worker FFW-SH5")
        dpg.add_text("MuJoCo Teleoperation Console")
        with dpg.group(horizontal=True):
            dpg.add_text("RUN", tag="run_state_text")
            dpg.add_text("t=0.00", tag="time_text")
            dpg.add_text("contacts=0", tag="contact_text")
        dpg.add_separator()

        with dpg.collapsing_header(label="Simulation Controls", default_open=True):
            with dpg.group(horizontal=True):
                dpg.add_button(label="Reset", width=88, callback=lambda: send("reset"))
                dpg.add_button(label="Pause", width=88, callback=lambda: send("pause"))
                dpg.add_button(label="Save Pose", width=100, callback=lambda: send("save_pose"))
                dpg.add_button(label="Load Pose", width=100, callback=lambda: send("load_pose"))
                dpg.add_button(label="Quit", width=78, callback=request_quit)
            with dpg.group(horizontal=True):
                dpg.add_button(label="Record", width=110, callback=lambda: send("start_recording"))
                dpg.add_button(label="Stop + Save", width=130, callback=lambda: send("stop_recording"))
                dpg.add_text("", tag="pose_status")

        with dpg.collapsing_header(label="End-Effector Monitor", default_open=True):
            if ee_names:
                dpg.add_combo(ee_names, label="Active body", default_value=initial_ee, width=240, callback=set_ee)
            with dpg.table(header_row=False, borders_innerH=True, borders_outerH=True, policy=dpg.mvTable_SizingStretchProp):
                dpg.add_table_column()
                dpg.add_table_column()
                for label, tag in (("Position", "ee_pos"), ("Quaternion", "ee_quat"), ("RPY", "ee_rpy")):
                    with dpg.table_row():
                        dpg.add_text(label)
                        dpg.add_text("-", tag=tag)

        with dpg.collapsing_header(label="Hand Controls", default_open=True):
            with dpg.group(horizontal=True):
                dpg.add_button(label="Open L", width=86, callback=lambda: send("gripper", action="open_left"))
                dpg.add_button(label="Close L", width=86, callback=lambda: send("gripper", action="close_left"))
                dpg.add_button(label="Open R", width=86, callback=lambda: send("gripper", action="open_right"))
                dpg.add_button(label="Close R", width=86, callback=lambda: send("gripper", action="close_right"))
                dpg.add_button(label="Open Both", width=100, callback=lambda: send("gripper", action="open_both"))
                dpg.add_button(label="Close Both", width=104, callback=lambda: send("gripper", action="close_both"))

        with dpg.collapsing_header(label="Actuator Sliders", default_open=True):
            dpg.add_input_text(label="Search", width=260, hint="arm_r, finger_l, lift...", callback=apply_filter)
            with dpg.tab_bar():
                for group_name in ("Base / Lift", "Head", "Left Arm", "Right Arm", "Left Hand", "Right Hand", "Other"):
                    metas = grouped.get(group_name, [])
                    if not metas:
                        continue
                    with dpg.tab(label=group_name):
                        with dpg.child_window(height=330, border=True):
                            for meta in metas:
                                tag = f"slider_{meta['id']}"
                                slider_tags[meta["id"]] = tag
                                dpg.add_slider_float(
                                    label=f"{meta['id']:02d}  {meta['name']}",
                                    tag=tag,
                                    min_value=float(meta["ctrl_min"]),
                                    max_value=float(meta["ctrl_max"]),
                                    default_value=0.0,
                                    callback=set_actuator,
                                    user_data=meta["id"],
                                    width=390,
                                )

        with dpg.collapsing_header(label="State Monitor", default_open=True):
            dpg.add_text("qpos: -", tag="qpos_monitor", wrap=560)
            dpg.add_text("qvel: -", tag="qvel_monitor", wrap=560)
            dpg.add_text("ctrl: -", tag="ctrl_monitor", wrap=560)

        with dpg.collapsing_header(label="Logging", default_open=True):
            dpg.add_text("idle", tag="logging_status")

    dpg.setup_dearpygui()
    dpg.show_viewport()
    last_update = 0.0
    while dpg.is_dearpygui_running() and running:
        try:
            while True:
                latest_status.update(status_queue.get_nowait())
        except queue.Empty:
            pass

        now = time.time()
        if now - last_update > 1.0 / max(1.0, monitor_update_hz):
            dpg.set_value("run_state_text", "PAUSED" if latest_status["paused"] else "RUNNING")
            dpg.set_value("time_text", f"t={float(latest_status['time']):.2f}")
            dpg.set_value("contact_text", f"contacts={int(latest_status['contact_count'])}")
            dpg.set_value("qpos_monitor", "qpos: " + np.array2string(np.asarray(latest_status["qpos"])[:20], precision=3, suppress_small=True))
            dpg.set_value("qvel_monitor", "qvel: " + np.array2string(np.asarray(latest_status["qvel"])[:20], precision=3, suppress_small=True))
            dpg.set_value("ctrl_monitor", "ctrl: " + np.array2string(np.asarray(latest_status["ctrl"])[:20], precision=3, suppress_small=True))
            dpg.set_value("ee_pos", "ee pos: " + np.array2string(np.asarray(latest_status["ee_pos"]), precision=4))
            dpg.set_value("ee_quat", "ee quat: " + np.array2string(np.asarray(latest_status["ee_quat"]), precision=4))
            dpg.set_value("ee_rpy", "ee rpy: " + np.array2string(np.asarray(latest_status["ee_rpy"]), precision=4))
            dpg.set_value("logging_status", latest_status["logging"])
            dpg.set_value("pose_status", latest_status["pose_status"])
            last_update = now
        dpg.render_dearpygui_frame()
    dpg.destroy_context()
    send("quit")


def main() -> None:
    parser = argparse.ArgumentParser(description="Video-style DearPyGui slider teleoperation.")
    parser.add_argument("--xml", required=True)
    parser.add_argument("--config", default="configs/teleop_config.yaml")
    args = parser.parse_args()
    ensure_mjpython_on_macos()
    cfg = load_config(args.config)
    pose_path = cfg.get("poses", {}).get("path", "data/saved_poses.json")
    log_cfg = cfg.get("logging", {})

    model, data = load_model(args.xml)
    print_model_summary(model, args.xml)
    reset_to_preferred_keyframe(model, data)

    joint_controller = JointPositionController(model)
    joint_controller.reset_targets_from_current_ctrl(data)
    gripper = GripperController(
        model,
        actuator_names=cfg.get("gripper", {}).get("actuator_names", []),
        mode=cfg.get("gripper", {}).get("mode", "both"),
        open_value=cfg.get("gripper", {}).get("open_value"),
        close_value=cfg.get("gripper", {}).get("close_value"),
    )
    logger = EpisodeLogger(log_cfg.get("output_dir", "data"), log_cfg.get("save_rgb", False), log_cfg.get("camera_name"))

    ee_names = [candidate.name for candidate in end_effector_candidates(model)]
    active_ee = cfg.get("teleop", {}).get("end_effector_body") or (ee_names[0] if ee_names else "")
    monitor_hz = float(cfg.get("gui", {}).get("monitor_update_hz", 10))
    command_queue: mp.Queue = mp.Queue()
    status_queue: mp.Queue = mp.Queue(maxsize=3)
    process = mp.Process(
        target=gui_process,
        args=(joint_controller.metadata(), ee_names, active_ee, command_queue, status_queue, monitor_hz),
        daemon=True,
    )
    process.start()

    state = {"paused": False, "running": True, "pose_status": ""}
    previous_ctrl = data.ctrl.copy()
    last_monitor = 0.0

    def publish_status() -> None:
        ee_pos = np.full(3, np.nan)
        ee_quat = np.full(4, np.nan)
        ee_rpy = np.full(3, np.nan)
        if active_ee:
            try:
                ee_pos, ee_quat = body_pose(model, data, active_ee)
                ee_rpy = quat_to_rpy(ee_quat)
            except ValueError:
                pass
        status = {
            "time": float(data.time),
            "contact_count": int(data.ncon),
            "paused": bool(state["paused"]),
            "qpos": data.qpos.copy(),
            "qvel": data.qvel.copy(),
            "ctrl": data.ctrl.copy(),
            "ee_pos": ee_pos,
            "ee_quat": ee_quat,
            "ee_rpy": ee_rpy,
            "logging": f"recording frames={len(logger.frames)}" if logger.active else "idle",
            "pose_status": state["pose_status"],
        }
        try:
            status_queue.put_nowait(status)
        except queue.Full:
            pass

    def process_commands() -> None:
        nonlocal active_ee
        try:
            while True:
                command = command_queue.get_nowait()
                name = command.get("command")
                if name == "set_actuator":
                    joint_controller.set_target(int(command["actuator_id"]), float(command["value"]))
                    logger.add_action({"time": data.time, "type": "slider", **command})
                elif name == "reset":
                    reset_to_preferred_keyframe(model, data)
                    joint_controller.reset_targets_from_current_ctrl(data)
                    state["pose_status"] = "Reset simulation"
                elif name == "pause":
                    state["paused"] = not state["paused"]
                elif name == "save_pose":
                    pose_name = generate_pose_name(pose_path)
                    save_pose(pose_path, pose_name, data.qpos, data.ctrl)
                    state["pose_status"] = f"Saved {pose_name}"
                elif name == "load_pose":
                    poses = load_poses(pose_path)
                    if not poses:
                        state["pose_status"] = "No saved poses"
                        continue
                    pose_name = sorted(poses)[-1]
                    pose = get_pose(pose_path, pose_name)
                    if pose and len(pose["qpos"]) == model.nq:
                        data.qpos[:] = np.asarray(pose["qpos"], dtype=float)
                        if len(pose.get("ctrl", [])) == model.nu:
                            data.ctrl[:] = np.asarray(pose["ctrl"], dtype=float)
                            joint_controller.reset_targets_from_current_ctrl(data)
                        mujoco.mj_forward(model, data)
                        state["pose_status"] = f"Loaded {pose_name}"
                    else:
                        state["pose_status"] = f"Pose incompatible: {pose_name}"
                elif name == "start_recording":
                    logger.start()
                elif name == "stop_recording":
                    path = logger.stop_and_save()
                    state["pose_status"] = path or "Not saved"
                elif name == "set_ee":
                    active_ee = command["name"]
                elif name == "gripper":
                    getattr(gripper, command["action"])()
                    for act_id, value in gripper.targets.items():
                        joint_controller.set_target(act_id, value)
                elif name == "quit":
                    state["running"] = False
        except queue.Empty:
            pass

    import mujoco.viewer

    try:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            while viewer.is_running() and state["running"]:
                start = time.time()
                process_commands()
                smoothed = clip_max_delta(previous_ctrl, joint_controller.targets, 0.05)
                previous_ctrl[:] = smoothed
                data.ctrl[:] = smoothed
                if logger.active:
                    extra = {}
                    if active_ee:
                        try:
                            pos, quat = body_pose(model, data, active_ee)
                            extra = {"ee_pos": pos, "ee_quat": quat}
                        except ValueError:
                            pass
                    logger.record_step(model, data, extra)
                if not state["paused"]:
                    mujoco.mj_step(model, data)
                if time.time() - last_monitor > 1.0 / max(1.0, monitor_hz):
                    publish_status()
                    last_monitor = time.time()
                viewer.sync()
                sleep = model.opt.timestep - (time.time() - start)
                if sleep > 0:
                    time.sleep(sleep)
    except KeyboardInterrupt:
        print("\nTeleoperation stopped.")
    finally:
        state["running"] = False
        if process.is_alive():
            process.terminate()
            process.join(timeout=1.0)


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()

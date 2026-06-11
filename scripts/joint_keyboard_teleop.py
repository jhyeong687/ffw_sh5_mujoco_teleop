from __future__ import annotations

import argparse
import os
import sys
import time

import mujoco
import mujoco.viewer

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from controllers.joint_position_controller import JointPositionController  # noqa: E402
from utils.mujoco_utils import ensure_mjpython_on_macos, joint_qpos_slice, load_model, print_model_summary, reset_to_preferred_keyframe  # noqa: E402
from utils.pose_io import generate_pose_name, save_pose  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Keyboard actuator-level teleoperation.")
    parser.add_argument("--xml", required=True)
    parser.add_argument("--pose-path", default="data/saved_poses.json")
    parser.add_argument("--step", type=float, default=0.02)
    args = parser.parse_args()
    ensure_mjpython_on_macos()

    model, data = load_model(args.xml)
    print_model_summary(model, args.xml)
    reset_to_preferred_keyframe(model, data)
    controller = JointPositionController(model)
    controller.reset_targets_from_current_ctrl(data)
    for meta in controller.metadata():
        print(f"{meta['id']:3d}: {meta['name']} joint={meta['joint_name']} range=({meta['ctrl_min']:.3f}, {meta['ctrl_max']:.3f})")

    state = {"selected": 0, "paused": False, "running": True}

    def selected_meta() -> dict:
        return controller.metadata()[state["selected"]]

    def key_callback(keycode: int) -> None:
        ch = chr(keycode) if 0 <= keycode < 256 else ""
        if keycode == 256:
            state["running"] = False
        elif ch == "[":
            state["selected"] = (state["selected"] - 1) % max(1, model.nu)
        elif ch == "]":
            state["selected"] = (state["selected"] + 1) % max(1, model.nu)
        elif ch in ("-", "_"):
            controller.set_target(state["selected"], controller.targets[state["selected"]] - args.step)
        elif ch in ("=", "+"):
            controller.set_target(state["selected"], controller.targets[state["selected"]] + args.step)
        elif ch.lower() == "r":
            reset_to_preferred_keyframe(model, data)
            controller.reset_targets_from_current_ctrl(data)
        elif ch.lower() == "p":
            state["paused"] = not state["paused"]
        elif ch.lower() == "s":
            name = generate_pose_name(args.pose_path)
            save_pose(args.pose_path, name, data.qpos, data.ctrl)
            print(f"Saved pose '{name}' to {args.pose_path}")

    last_status = 0.0
    with mujoco.viewer.launch_passive(model, data, key_callback=key_callback) as viewer:
        while viewer.is_running() and state["running"]:
            start = time.time()
            controller.apply(data)
            if not state["paused"]:
                mujoco.mj_step(model, data)
            if time.time() - last_status > 0.5 and model.nu:
                meta = selected_meta()
                qpos = None
                if meta["joint_id"] is not None:
                    qpos = data.qpos[joint_qpos_slice(model, meta["joint_id"])]
                print(
                    f"t={data.time:.2f} selected={meta['id']}:{meta['name']} "
                    f"target={controller.targets[state['selected']]:.4f} ctrl={data.ctrl[state['selected']]:.4f} "
                    f"joint={meta['joint_name']} qpos={qpos}"
                )
                last_status = time.time()
            viewer.sync()
            sleep = model.opt.timestep - (time.time() - start)
            if sleep > 0:
                time.sleep(sleep)


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import os
import sys
import time

import mujoco
import mujoco.viewer
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from utils.mujoco_utils import ensure_mjpython_on_macos, load_model, print_model_summary  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay a saved teleoperation episode.")
    parser.add_argument("--xml", required=True)
    parser.add_argument("--episode", required=True)
    args = parser.parse_args()
    ensure_mjpython_on_macos()

    model, data = load_model(args.xml)
    print_model_summary(model, args.xml)
    episode = np.load(args.episode, allow_pickle=True)
    qpos = episode["qpos"]
    ctrl = episode["ctrl"] if "ctrl" in episode else None
    times = episode["time"] if "time" in episode else np.arange(len(qpos)) * model.opt.timestep
    state = {"paused": False, "running": True, "index": 0}

    def key_callback(keycode: int) -> None:
        ch = chr(keycode).lower() if 0 <= keycode < 256 else ""
        if keycode == 256:
            state["running"] = False
        elif ch == "p":
            state["paused"] = not state["paused"]
        elif ch == "r":
            state["index"] = 0

    with mujoco.viewer.launch_passive(model, data, key_callback=key_callback) as viewer:
        last_wall = time.time()
        while viewer.is_running() and state["running"]:
            if not state["paused"]:
                i = state["index"]
                if i >= len(qpos):
                    state["index"] = 0
                    i = 0
                data.qpos[:] = qpos[i]
                if ctrl is not None and ctrl.shape[1] == model.nu:
                    data.ctrl[:] = ctrl[i]
                mujoco.mj_forward(model, data)
                viewer.sync()
                if i + 1 < len(times):
                    dt = max(0.0, float(times[i + 1] - times[i]))
                else:
                    dt = model.opt.timestep
                elapsed = time.time() - last_wall
                if dt > elapsed:
                    time.sleep(dt - elapsed)
                last_wall = time.time()
                state["index"] += 1
            else:
                viewer.sync()
                time.sleep(0.02)


if __name__ == "__main__":
    main()

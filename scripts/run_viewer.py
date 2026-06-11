from __future__ import annotations

import argparse
import os
import sys
import time

import mujoco
import mujoco.viewer

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from utils.mujoco_utils import ensure_mjpython_on_macos, load_model, print_model_summary, reset_to_preferred_keyframe  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a basic MuJoCo viewer.")
    parser.add_argument("--xml", required=True)
    args = parser.parse_args()
    ensure_mjpython_on_macos()

    model, data = load_model(args.xml)
    print_model_summary(model, args.xml)
    key = reset_to_preferred_keyframe(model, data)
    print(f"Reset state: keyframe '{key}'" if key else "Reset state: mj_resetData")

    paused = {"value": False}

    def key_callback(keycode: int) -> None:
        ch = chr(keycode).lower() if 0 <= keycode < 256 else ""
        if ch == "p":
            paused["value"] = not paused["value"]
            print("Paused" if paused["value"] else "Running")
        elif ch == "r":
            chosen = reset_to_preferred_keyframe(model, data)
            print(f"Reset to {chosen or 'default data'}")

    with mujoco.viewer.launch_passive(model, data, key_callback=key_callback) as viewer:
        while viewer.is_running():
            start = time.time()
            if not paused["value"]:
                mujoco.mj_step(model, data)
            viewer.sync()
            sleep = model.opt.timestep - (time.time() - start)
            if sleep > 0:
                time.sleep(sleep)


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import os
import sys

import mujoco

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from utils.model_introspection import (  # noqa: E402
    controllable_joint_candidates,
    end_effector_candidates,
    gripper_actuator_candidates,
    print_named_list,
)
from utils.mujoco_utils import load_model, names_for_type, print_model_summary  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect a MuJoCo model and suggest teleoperation names.")
    parser.add_argument("--xml", required=True, help="Path to MuJoCo XML")
    args = parser.parse_args()

    model, _ = load_model(args.xml)
    print_model_summary(model, args.xml)
    print_named_list("Body names", names_for_type(model, mujoco.mjtObj.mjOBJ_BODY, model.nbody))
    print_named_list("Joint names", names_for_type(model, mujoco.mjtObj.mjOBJ_JOINT, model.njnt))
    print_named_list("Actuator names", names_for_type(model, mujoco.mjtObj.mjOBJ_ACTUATOR, model.nu))
    print_named_list("Geom names", names_for_type(model, mujoco.mjtObj.mjOBJ_GEOM, model.ngeom))
    print_named_list("Camera names", names_for_type(model, mujoco.mjtObj.mjOBJ_CAMERA, model.ncam))
    print_named_list("Keyframe names", names_for_type(model, mujoco.mjtObj.mjOBJ_KEY, model.nkey))
    mocap = [names_for_type(model, mujoco.mjtObj.mjOBJ_BODY, model.nbody)[i] for i in range(model.nbody) if model.body_mocapid[i] >= 0]
    print_named_list("Mocap bodies", mocap)

    print("\nA. End-effector body candidates:")
    for candidate in end_effector_candidates(model)[:30]:
        print(f"  score={candidate.score:2d} body={candidate.name} reason={candidate.reason}")
    if end_effector_candidates(model):
        print(f"  Try: --ee-body {end_effector_candidates(model)[0].name}")

    print("\nB. Gripper/finger actuator candidates:")
    for candidate in gripper_actuator_candidates(model)[:40]:
        print(f"  score={candidate.score:2d} actuator={candidate.name} reason={candidate.reason}")

    print("\nC. Possible controllable joints:")
    for candidate in controllable_joint_candidates(model)[:80]:
        print(f"  joint={candidate.name} reason={candidate.reason}")
    print("\nIf IK is unstable, copy a smaller joint subset into configs/teleop_config.yaml.")


if __name__ == "__main__":
    main()


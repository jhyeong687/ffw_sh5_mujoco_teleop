from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from scripts.keyboard_ik_teleop import run_ik_teleop  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect teleoperation demonstrations with IK controls.")
    parser.add_argument("--xml", required=True)
    parser.add_argument("--ee-body", default=None)
    parser.add_argument("--config", default="configs/teleop_config.yaml")
    args = parser.parse_args()
    print("Recording controls: B begin recording, N stop/save, R reset, P pause, Esc quit.")
    run_ik_teleop(args, record=False)


if __name__ == "__main__":
    main()


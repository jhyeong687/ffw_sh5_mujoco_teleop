from __future__ import annotations

import json
import os
from datetime import datetime
from typing import Any

import numpy as np


def load_poses(path: str) -> dict[str, Any]:
    path = os.path.abspath(os.path.expanduser(path))
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_pose(path: str, name: str, qpos: np.ndarray, ctrl: np.ndarray) -> None:
    path = os.path.abspath(os.path.expanduser(path))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    poses = load_poses(path)
    poses[name] = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "qpos": np.asarray(qpos, dtype=float).tolist(),
        "ctrl": np.asarray(ctrl, dtype=float).tolist(),
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(poses, f, indent=2)


def get_pose(path: str, name: str) -> dict[str, Any] | None:
    return load_poses(path).get(name)


def generate_pose_name(path: str) -> str:
    poses = load_poses(path)
    index = 1
    while f"pose_{index:03d}" in poses:
        index += 1
    return f"pose_{index:03d}"


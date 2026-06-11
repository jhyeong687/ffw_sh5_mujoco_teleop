from __future__ import annotations

import os
from datetime import datetime
from typing import Any

import mujoco
import numpy as np

from utils.model_introspection import object_body_candidates
from utils.mujoco_utils import body_pose


class EpisodeLogger:
    def __init__(self, output_dir: str = "data", save_rgb: bool = False, camera_name: str | None = None):
        self.output_dir = output_dir
        self.save_rgb = save_rgb
        self.camera_name = camera_name
        self.active = False
        self.frames: list[dict[str, Any]] = []
        self.actions: list[Any] = []

    def start(self) -> None:
        os.makedirs(self.output_dir, exist_ok=True)
        self.active = True
        self.frames = []
        self.actions = []
        print("Episode recording started.")

    def add_action(self, action: Any) -> None:
        if self.active:
            self.actions.append(action)

    def record_step(self, model: mujoco.MjModel, data: mujoco.MjData, extra: dict[str, Any] | None = None) -> None:
        if not self.active:
            return
        extra = extra or {}
        object_pos = []
        object_quat = []
        object_names = []
        for candidate in object_body_candidates(model):
            try:
                pos, quat = body_pose(model, data, candidate.name)
            except ValueError:
                continue
            object_names.append(candidate.name)
            object_pos.append(pos)
            object_quat.append(quat)
        frame = {
            "time": float(data.time),
            "qpos": np.array(data.qpos, dtype=float),
            "qvel": np.array(data.qvel, dtype=float),
            "ctrl": np.array(data.ctrl, dtype=float),
            "ee_pos": np.asarray(extra.get("ee_pos", np.full(3, np.nan)), dtype=float),
            "ee_quat": np.asarray(extra.get("ee_quat", np.full(4, np.nan)), dtype=float),
            "target_ee_pos": np.asarray(extra.get("target_ee_pos", np.full(3, np.nan)), dtype=float),
            "target_ee_quat": np.asarray(extra.get("target_ee_quat", np.full(4, np.nan)), dtype=float),
            "contact_count": int(data.ncon),
            "object_pos": np.asarray(object_pos, dtype=float) if object_pos else np.empty((0, 3)),
            "object_quat": np.asarray(object_quat, dtype=float) if object_quat else np.empty((0, 4)),
            "object_names": object_names,
        }
        self.frames.append(frame)

    def stop_and_save(self) -> str | None:
        if not self.active:
            print("Episode recording was not active.")
            return None
        self.active = False
        if not self.frames:
            print("No frames recorded; nothing saved.")
            return None

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = os.path.join(self.output_dir, f"episode_{ts}.npz")
        keys = [
            "time",
            "qpos",
            "qvel",
            "ctrl",
            "ee_pos",
            "ee_quat",
            "target_ee_pos",
            "target_ee_quat",
            "contact_count",
        ]
        arrays = {key: np.asarray([frame[key] for frame in self.frames]) for key in keys}
        arrays["actions"] = np.asarray(self.actions, dtype=object)
        arrays["object_pos"] = np.asarray([frame["object_pos"] for frame in self.frames], dtype=object)
        arrays["object_quat"] = np.asarray([frame["object_quat"] for frame in self.frames], dtype=object)
        arrays["object_names"] = np.asarray(self.frames[-1]["object_names"], dtype=object)
        np.savez_compressed(path, **arrays)
        print(f"Saved episode: {path} ({len(self.frames)} frames)")
        return path


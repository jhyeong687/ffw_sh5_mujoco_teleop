from __future__ import annotations

import mujoco
import numpy as np

from utils.model_introspection import GRIPPER_KEYWORDS, GRIPPER_PRIMARY_KEYWORDS, actuator_infos, keyword_score


class GripperController:
    def __init__(
        self,
        model: mujoco.MjModel,
        actuator_names: list[str] | None = None,
        mode: str = "both",
        open_value: float | None = None,
        close_value: float | None = None,
    ):
        self.model = model
        self.mode = mode
        self.open_value = open_value
        self.close_value = close_value
        self.infos = actuator_infos(model)
        self.targets: dict[int, float] = {}
        self.groups = {"left": [], "right": [], "unknown": []}
        self._detect(actuator_names or [])

    def _detect(self, actuator_names: list[str]) -> None:
        explicit = set(actuator_names)
        for info in self.infos:
            searchable = f"{info.name} {info.joint_name or ''}"
            primary_score, _ = keyword_score(searchable, GRIPPER_PRIMARY_KEYWORDS)
            score, _ = keyword_score(searchable, GRIPPER_KEYWORDS)
            if explicit and info.name not in explicit:
                continue
            if not explicit and (not score or not primary_score):
                continue
            lower = searchable.lower()
            group = "unknown"
            if "left" in lower or "_l" in lower or "-l" in lower:
                group = "left"
            elif "right" in lower or "_r" in lower or "-r" in lower:
                group = "right"
            self.groups[group].append(info.id)
        print("Detected gripper/hand actuators:")
        for group, ids in self.groups.items():
            names = [self.infos[i].name for i in ids]
            print(f"  {group}: {names if names else 'none'}")

    def detect_gripper_actuators(self) -> dict[str, list[int]]:
        return {key: value.copy() for key, value in self.groups.items()}

    def _value_for(self, act_id: int, close: bool) -> float:
        info = self.infos[act_id]
        if close and self.close_value is not None:
            return float(np.clip(self.close_value, info.ctrl_min, info.ctrl_max))
        if (not close) and self.open_value is not None:
            return float(np.clip(self.open_value, info.ctrl_min, info.ctrl_max))
        return info.ctrl_max if close else info.ctrl_min

    def _set_group(self, group: str, close: bool) -> None:
        for act_id in self.groups.get(group, []):
            self.targets[act_id] = self._value_for(act_id, close)

    def open_left(self) -> None:
        self._set_group("left", close=False)

    def close_left(self) -> None:
        self._set_group("left", close=True)

    def open_right(self) -> None:
        self._set_group("right", close=False)

    def close_right(self) -> None:
        self._set_group("right", close=True)

    def open_both(self) -> None:
        for group in ("left", "right", "unknown"):
            self._set_group(group, close=False)

    def close_both(self) -> None:
        for group in ("left", "right", "unknown"):
            self._set_group(group, close=True)

    def apply(self, data: mujoco.MjData) -> None:
        for act_id, value in self.targets.items():
            data.ctrl[act_id] = value

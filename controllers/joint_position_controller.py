from __future__ import annotations

from typing import Any

import mujoco
import numpy as np

from utils.model_introspection import actuator_infos


class JointPositionController:
    def __init__(self, model: mujoco.MjModel):
        self.model = model
        self.infos = actuator_infos(model)
        self.name_to_id = {info.name: info.id for info in self.infos}
        self.targets = np.zeros(model.nu, dtype=float)

    def get_ctrl_ranges(self) -> list[tuple[float, float]]:
        return [(info.ctrl_min, info.ctrl_max) for info in self.infos]

    def metadata(self) -> list[dict[str, Any]]:
        return [info.__dict__.copy() for info in self.infos]

    def resolve_actuator(self, actuator_name_or_id: str | int) -> int:
        if isinstance(actuator_name_or_id, int):
            return actuator_name_or_id
        if actuator_name_or_id not in self.name_to_id:
            raise KeyError(f"Unknown actuator: {actuator_name_or_id}")
        return self.name_to_id[actuator_name_or_id]

    def set_target(self, actuator_name_or_id: str | int, value: float) -> float:
        act_id = self.resolve_actuator(actuator_name_or_id)
        lo, hi = self.get_ctrl_ranges()[act_id]
        clipped = float(np.clip(value, lo, hi))
        self.targets[act_id] = clipped
        return clipped

    def set_targets(self, values: np.ndarray) -> None:
        values = np.asarray(values, dtype=float)
        for act_id, value in enumerate(values[: self.model.nu]):
            self.set_target(act_id, float(value))

    def apply(self, data: mujoco.MjData) -> None:
        if self.model.nu:
            data.ctrl[:] = self.targets

    def reset_targets_from_current_ctrl(self, data: mujoco.MjData) -> None:
        if self.model.nu:
            self.targets[:] = np.asarray(data.ctrl, dtype=float)


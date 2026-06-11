from __future__ import annotations

import numpy as np


class ExponentialMovingAverage:
    def __init__(self, alpha: float = 0.25):
        self.alpha = float(np.clip(alpha, 0.0, 1.0))
        self.value: np.ndarray | None = None

    def reset(self, value: np.ndarray | None = None) -> None:
        self.value = None if value is None else np.asarray(value, dtype=float).copy()

    def update(self, target: np.ndarray) -> np.ndarray:
        target = np.asarray(target, dtype=float)
        if self.value is None:
            self.value = target.copy()
        else:
            self.value = self.alpha * target + (1.0 - self.alpha) * self.value
        return self.value.copy()


def clip_max_delta(current: np.ndarray, target: np.ndarray, max_delta: float | np.ndarray) -> np.ndarray:
    current = np.asarray(current, dtype=float)
    target = np.asarray(target, dtype=float)
    delta = np.clip(target - current, -np.asarray(max_delta), np.asarray(max_delta))
    return current + delta


def low_pass(previous: np.ndarray, target: np.ndarray, alpha: float) -> np.ndarray:
    alpha = float(np.clip(alpha, 0.0, 1.0))
    return alpha * np.asarray(target, dtype=float) + (1.0 - alpha) * np.asarray(previous, dtype=float)


from typing import Optional

import cv2
import numpy as np

from data_augmentation.augmentation_classes.interface import Augmentation
from data_augmentation.utilities.data_formatting import validate_bgr_uint8


class Saturation(Augmentation):
    """Random saturation in HSV. Tune via strength (1–10) in apply_one."""

    _sat_max = 0.95

    def __init__(self, *, seed: Optional[int] = None) -> None:
        super().__init__(seed=seed)
        self._name = "Saturation"

    def _compute_parameters(self, strength: int) -> dict[str, float]:
        s = max(1, min(10, strength)) / 10.0
        return {"effective_sat": self._sat_max * s}

    def apply_one(self, frame: np.ndarray, *, strength: int = 6) -> np.ndarray:
        frame = validate_bgr_uint8(frame)
        params = self._compute_parameters(strength)
        sat = params["effective_sat"]
        factor = 1.0 + sat
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        hsv = hsv.astype(np.float32)
        hsv[..., 1] = np.clip(hsv[..., 1] * factor, 0.0, 255.0)
        hsv = hsv.astype(np.uint8)
        out = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        return out

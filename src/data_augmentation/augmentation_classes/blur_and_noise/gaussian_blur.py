"""Gaussian blur augmentation. Strength 1–10 controls blur sigma."""
from __future__ import annotations

from typing import Any, Optional

import cv2
import numpy as np

from data_augmentation.augmentation_classes.interface import Augmentation
from data_augmentation.utilities.data_formatting import validate_ndarray, ensure_uint8


class GaussianBlur(Augmentation[np.ndarray]):
    """Gaussian blur. Tune via strength (1–10) in apply_one."""

    _sigma_min = 0.2
    _sigma_max = 2.8

    def __init__(self, *, seed: Optional[int] = None) -> None:
        super().__init__(seed=seed)
        self._name = "Gaussian Blur"

    def _compute_parameters(self, strength: int) -> dict[str, Any]:
        t = (max(1, min(10, strength)) - 1) / 9.0
        sigma = (1.0 - t) * self._sigma_min + t * self._sigma_max
        return {"sigma": float(sigma)}

    def apply_one(self, frame: np.ndarray, *, strength: int = 6) -> np.ndarray:
        frame = validate_ndarray(frame)
        params = self._compute_parameters(strength)
        sigma = max(0.0, params["sigma"])
        if sigma <= 0:
            return np.asarray(frame).copy()
        # (0, 0) lets OpenCV derive kernel size from sigma
        out = cv2.GaussianBlur(frame, (0, 0), sigma)
        return ensure_uint8(out)

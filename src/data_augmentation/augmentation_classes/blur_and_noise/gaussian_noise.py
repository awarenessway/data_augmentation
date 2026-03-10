"""Gaussian noise augmentation. Strength 1–10 controls noise sigma."""
from __future__ import annotations

from typing import Any, Optional

import numpy as np

from data_augmentation.augmentation_classes.interface import Augmentation
from data_augmentation.utilities.data_formatting import validate_ndarray, ensure_uint8


class GaussianNoise(Augmentation[np.ndarray]):
    """Add Gaussian noise. Tune via strength (1–10) in apply_one."""

    _sigma_min = 2.0
    _sigma_max = 28.0

    def __init__(self, *, seed: Optional[int] = None) -> None:
        super().__init__(seed=seed)
        self._name = "Gaussian Noise"

    def _compute_parameters(self, strength: int) -> dict[str, Any]:
        t = (max(1, min(10, strength)) - 1) / 9.0
        sigma = (1.0 - t) * self._sigma_min + t * self._sigma_max
        return {"sigma": float(sigma)}

    def apply_one(self, frame: np.ndarray, *, strength: int = 6) -> np.ndarray:
        frame = validate_ndarray(frame)
        params = self._compute_parameters(strength)
        sigma = max(0.0, params["sigma"])
        img = frame.astype(np.float64, copy=True)
        # Deterministic: same strength -> same noise pattern
        rng = np.random.default_rng(seed=strength)
        noise = rng.normal(0, sigma, size=img.shape).astype(np.float64)
        out = img + noise
        return ensure_uint8(out)

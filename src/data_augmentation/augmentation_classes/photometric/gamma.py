from __future__ import annotations

from typing import Any, Optional

import numpy as np

from data_augmentation.augmentation_classes.interface import Augmentation
from data_augmentation.utilities.data_formatting import to_float01, back_to_dtype, validate_ndarray


class GammaJitter(Augmentation[np.ndarray]):
    _min_gamma = 0.38
    _max_gamma = 1.72

    def __init__(self, *, seed: Optional[int] = None) -> None:
        super().__init__(seed=seed)
        self._name = "Gamma"

    def _compute_parameters(self, strength: int) -> dict[str, Any]:
        t = (max(1, min(10, strength)) - 1) / 9.0
        lo = (1.0 - t) * 0.96 + t * self._min_gamma
        hi = (1.0 - t) * 1.04 + t * self._max_gamma
        if hi < lo:
            lo, hi = hi, lo
        return {"min_gamma": float(lo), "max_gamma": float(hi), "t": t}

    def apply_one(self, frame: np.ndarray, *, strength: int = 6) -> np.ndarray:
        frame = validate_ndarray(frame)
        img01, was_uint8 = to_float01(frame)
        params = self._compute_parameters(strength)
        gamma = params["min_gamma"] + (params["max_gamma"] - params["min_gamma"]) * params["t"]
        out = np.power(img01, gamma, dtype=np.float32)
        out = np.clip(out, 0.0, 1.0)
        return back_to_dtype(out, like=frame, was_uint8=was_uint8)

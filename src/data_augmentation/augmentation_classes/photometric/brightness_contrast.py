from __future__ import annotations

from typing import Any, Optional

import numpy as np

from data_augmentation.augmentation_classes.interface import Augmentation
from data_augmentation.utilities.data_formatting import to_float01, back_to_dtype, validate_ndarray


class BrightnessContrastJitter(Augmentation[np.ndarray]):
    """Random brightness and contrast jitter. Tune via strength (1–10) in apply_one."""

    _brightness_max = 0.20
    _contrast_max = 0.24
    per_channel = False

    def __init__(self, *, seed: Optional[int] = None) -> None:
        super().__init__(seed=seed)
        self._name = "Brightness"

    def _compute_parameters(self, strength: int) -> dict[str, Any]:
        s = max(1, min(10, strength)) / 10.0
        return {
            "brightness": self._brightness_max * s,
            "contrast": self._contrast_max * s,
        }

    def apply_one(self, frame: np.ndarray, *, strength: int = 6) -> np.ndarray:
        frame = validate_ndarray(frame)
        img01, was_uint8 = to_float01(frame)
        params = self._compute_parameters(strength)
        b_range, c_range = params["brightness"], params["contrast"]
        b = 0.5 * b_range
        c = 1.0 + 0.5 * c_range
        if img01.ndim == 3 and img01.shape[2] > 1 and self.per_channel:
            ch = img01.shape[2]
            b = np.full(ch, b, dtype=np.float32)
            c = np.full(ch, c, dtype=np.float32)
        if img01.ndim == 2:
            mean = float(img01.mean())
            out = (img01 - mean) * float(c) + mean + float(b)
        else:
            mean = img01.mean(axis=(0, 1), keepdims=True)
            if isinstance(b, np.ndarray):
                b = b.reshape(1, 1, -1)
                c = c.reshape(1, 1, -1)
            out = (img01 - mean) * c + mean + b
        out = np.clip(out, 0.0, 1.0)
        return back_to_dtype(out, like=frame, was_uint8=was_uint8)

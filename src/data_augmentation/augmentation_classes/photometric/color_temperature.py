from typing import Optional

import numpy as np

from data_augmentation.augmentation_classes.interface import Augmentation
from data_augmentation.utilities.data_formatting import validate_bgr_uint8


class ColorTemperatureShift(Augmentation):
    """White-balance / color temperature (warm <-> cool). Tune via strength (1–10) in apply_one."""

    _max_shift = 0.58
    keep_luma = True

    def __init__(self, *, seed: Optional[int] = None) -> None:
        super().__init__(seed=seed)
        self._name = "Color Temp."

    def _compute_parameters(self, strength: int) -> dict[str, float]:
        s = max(1, min(10, strength)) / 10.0
        return {"effective_shift": self._max_shift * s}

    def apply_one(self, frame: np.ndarray, *, strength: int = 6) -> np.ndarray:
        frame = validate_bgr_uint8(frame)
        params = self._compute_parameters(strength)
        shift = params["effective_shift"]
        t = 0.5 * shift
        img = frame.astype(np.float32)
        gain_b = 1.0 - t
        gain_g = 1.0
        gain_r = 1.0 + t
        gains = np.array([gain_b, gain_g, gain_r], dtype=np.float32).reshape(1, 1, 3)
        out = img * gains
        if self.keep_luma:
            mean_in = float(img.mean())
            mean_out = float(out.mean())
            if mean_out > 1e-6:
                out *= (mean_in / mean_out)
        out = np.clip(out, 0.0, 255.0).astype(np.uint8)
        return out

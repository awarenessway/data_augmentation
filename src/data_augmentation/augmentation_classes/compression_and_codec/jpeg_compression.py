from typing import Optional, Tuple, Any

import numpy as np

from data_augmentation.augmentation_classes.compression_and_codec.utilities import (
    _clamp_int,
    _lerp,
    _jpeg_roundtrip_bgr,
)
from data_augmentation.augmentation_classes.interface import Augmentation
from data_augmentation.utilities.data_formatting import validate_bgr_uint8, ensure_uint8, validate_ndarray


class JpegCompression(Augmentation[np.ndarray]):
    _QUAL_MILD = (75, 95)
    _QUAL_FULL_DEFAULT = (10, 100)
    _quality_range: Optional[Tuple[int, int]] = None
    assume_bgr = True

    def __init__(self, *, seed: Optional[int] = None) -> None:
        super().__init__(seed=seed)
        self._name = "JPEG"

    def _compute_parameters(self, strength: int) -> dict[str, Any]:
        t = (max(1, min(10, strength)) - 1) / 9.0
        if self._quality_range is not None:
            q0, q1 = self._quality_range
            full_lo = _clamp_int(min(q0, q1), 1, 100)
            full_hi = _clamp_int(max(q0, q1), 1, 100)
        else:
            full_lo, full_hi = self._QUAL_FULL_DEFAULT[0], self._QUAL_FULL_DEFAULT[1]
        q_min = int(round(_lerp(self._QUAL_MILD[0], full_lo, t)))
        q_max = int(round(_lerp(self._QUAL_MILD[1], full_hi, t)))
        q_min = _clamp_int(q_min, 1, 100)
        q_max = _clamp_int(q_max, 1, 100)
        if q_min > q_max:
            q_min, q_max = q_max, q_min
        return {"q_min": q_min, "q_max": q_max}

    def apply_one(self, frame: np.ndarray, *, strength: int = 6) -> np.ndarray:
        img = validate_bgr_uint8(frame) if self.assume_bgr else ensure_uint8(validate_ndarray(frame))
        params = self._compute_parameters(strength)
        q = (params["q_min"] + params["q_max"]) // 2
        out = _jpeg_roundtrip_bgr(img, quality=q)
        return out

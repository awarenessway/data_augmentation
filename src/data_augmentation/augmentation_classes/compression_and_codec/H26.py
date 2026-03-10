from typing import Optional, Tuple, Any

import numpy as np

from data_augmentation.augmentation_classes.compression_and_codec.utilities import (
    _clamp_int,
    _lerp,
    CodecName,
    _h26x_roundtrip_single_frame,
)
from data_augmentation.augmentation_classes.interface import Augmentation
from data_augmentation.utilities.data_formatting import validate_bgr_uint8, ensure_uint8, validate_ndarray


class H26xRecompression(Augmentation[np.ndarray]):
    _CRF_STRENGTH_1 = (4, 10)
    _CRF_STRENGTH_10 = (20, 26)
    codec: CodecName = "h264"
    _crf_range: Optional[Tuple[int, int]] = None
    preset = "veryfast"
    assume_bgr = True

    def __init__(self, *, seed: Optional[int] = None) -> None:
        super().__init__(seed=seed)
        self._name = "H26x"

    def _compute_parameters(self, strength: int) -> dict[str, Any]:
        t = (max(1, min(10, strength)) - 1) / 9.0
        if self._crf_range is not None:
            c0, c1 = self._crf_range
            full_lo = _clamp_int(min(c0, c1), 0, 51)
            full_hi = _clamp_int(max(c0, c1), 0, 51)
            crf_min = int(round(_lerp(self._CRF_STRENGTH_1[0], full_lo, t)))
            crf_max = int(round(_lerp(self._CRF_STRENGTH_1[1], full_hi, t)))
        else:
            crf_min = int(round(_lerp(self._CRF_STRENGTH_1[0], self._CRF_STRENGTH_10[0], t)))
            crf_max = int(round(_lerp(self._CRF_STRENGTH_1[1], self._CRF_STRENGTH_10[1], t)))
        crf_min = _clamp_int(crf_min, 0, 51)
        crf_max = _clamp_int(crf_max, 0, 51)
        if crf_min > crf_max:
            crf_min, crf_max = crf_max, crf_min
        return {"crf_min": crf_min, "crf_max": crf_max}

    def apply_one(self, frame: np.ndarray, *, strength: int = 6) -> np.ndarray:
        img = validate_bgr_uint8(frame) if self.assume_bgr else ensure_uint8(validate_ndarray(frame))
        params = self._compute_parameters(strength)
        crf = (params["crf_min"] + params["crf_max"]) // 2
        out, _ = _h26x_roundtrip_single_frame(img, codec=self.codec, crf=int(crf), preset=self.preset)
        return out

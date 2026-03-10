from typing import Optional, Tuple, Any

import numpy as np

from data_augmentation.augmentation_classes.compression_and_codec.utilities import (
    _clamp_int,
    _lerp,
    _jpeg_roundtrip_bgr,
    _down_up,
    _blockiness,
    _posterize,
)
from data_augmentation.augmentation_classes.interface import Augmentation
from data_augmentation.utilities.data_formatting import validate_bgr_uint8, ensure_uint8, validate_ndarray


class BitrateReduction(Augmentation[np.ndarray]):
    _SCALE_MILD = (0.85, 0.98)
    _SCALE_FULL = (0.65, 0.88)
    _BLOCK_MILD = (4, 10)
    _BLOCK_FULL = (6, 14)
    _BITS_MILD = (6, 8)
    _BITS_FULL = (5, 8)
    _QUAL_MILD = (55, 85)
    _QUAL_FULL = (40, 65)
    _scale_range: Optional[Tuple[float, float]] = None
    _block_range: Optional[Tuple[int, int]] = None
    _posterize_bits_range: Optional[Tuple[int, int]] = None
    _jpeg_quality_range: Optional[Tuple[int, int]] = None
    assume_bgr = True

    def __init__(self, *, seed: Optional[int] = None) -> None:
        super().__init__(seed=seed)
        self._name = "Bitrate Red."

    def _compute_parameters(self, strength: int) -> dict[str, Any]:
        t = (max(1, min(10, strength)) - 1) / 9.0
        if self._scale_range is not None:
            s_lo, s_hi = float(min(self._scale_range)), float(max(self._scale_range))
        else:
            s_lo = _lerp(self._SCALE_MILD[0], self._SCALE_FULL[0], t)
            s_hi = _lerp(self._SCALE_MILD[1], self._SCALE_FULL[1], t)
        if self._block_range is not None:
            b_lo, b_hi = int(min(self._block_range)), int(max(self._block_range))
        else:
            b_lo = int(round(_lerp(self._BLOCK_MILD[0], self._BLOCK_FULL[0], t)))
            b_hi = int(round(_lerp(self._BLOCK_MILD[1], self._BLOCK_FULL[1], t)))
            b_lo, b_hi = min(b_lo, b_hi), max(b_lo, b_hi)
        if self._posterize_bits_range is not None:
            bits_lo, bits_hi = int(min(self._posterize_bits_range)), int(max(self._posterize_bits_range))
        else:
            bits_lo = int(round(_lerp(self._BITS_MILD[0], self._BITS_FULL[0], t)))
            bits_hi = int(round(_lerp(self._BITS_MILD[1], self._BITS_FULL[1], t)))
            bits_lo, bits_hi = min(bits_lo, bits_hi), max(bits_lo, bits_hi)
        if self._jpeg_quality_range is not None:
            q_lo, q_hi = int(min(self._jpeg_quality_range)), int(max(self._jpeg_quality_range))
        else:
            q_lo = int(round(_lerp(self._QUAL_MILD[0], self._QUAL_FULL[0], t)))
            q_hi = int(round(_lerp(self._QUAL_MILD[1], self._QUAL_FULL[1], t)))
            q_lo, q_hi = min(q_lo, q_hi), max(q_lo, q_hi)
        return {"scale_lo": s_lo, "scale_hi": s_hi, "block_lo": b_lo, "block_hi": b_hi,
                "bits_lo": bits_lo, "bits_hi": bits_hi, "q_lo": q_lo, "q_hi": q_hi}

    def apply_one(self, frame: np.ndarray, *, strength: int = 6) -> np.ndarray:
        img = validate_bgr_uint8(frame) if self.assume_bgr else ensure_uint8(validate_ndarray(frame))
        params = self._compute_parameters(strength)
        scale = (params["scale_lo"] + params["scale_hi"]) / 2.0
        block = (params["block_lo"] + params["block_hi"]) // 2
        bits = (_clamp_int(params["bits_lo"], 2, 8) + _clamp_int(params["bits_hi"], 2, 8)) // 2
        q = (_clamp_int(params["q_lo"], 1, 100) + _clamp_int(params["q_hi"], 1, 100)) // 2
        out = _down_up(img, scale=scale)
        out = _blockiness(out, block=block)
        out = _posterize(out, bits=bits)
        out = _jpeg_roundtrip_bgr(out, quality=q)
        return out

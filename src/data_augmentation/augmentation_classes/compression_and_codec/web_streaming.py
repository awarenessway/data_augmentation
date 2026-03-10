from typing import Optional, Tuple

import cv2
import numpy as np

from data_augmentation.augmentation_classes.compression_and_codec.utilities import (
    _clamp_int,
    _lerp,
    _jpeg_roundtrip_bgr,
    _down_up,
    _blockiness,
    _odd_kernel,
    _mild_ringing,
)
from data_augmentation.augmentation_classes.interface import Augmentation
from data_augmentation.utilities.data_formatting import validate_bgr_uint8, ensure_uint8, validate_ndarray


class WebStreamingArtifacts(Augmentation[np.ndarray]):
    _SCALE_MILD = (0.75, 0.95)
    _SCALE_FULL = (0.55, 0.88)
    _BLOCK_MILD = (4, 8)
    _BLOCK_FULL = (6, 16)
    _QUAL_MILD = (50, 80)
    _QUAL_FULL = (35, 65)
    _RING_AMT_MILD = (0.0, 0.15)
    _RING_AMT_FULL = (0.0, 0.35)
    _RING_RAD_MILD = (3, 5)
    _RING_RAD_FULL = (3, 7)
    _scale_range: Optional[Tuple[float, float]] = None
    _block_range: Optional[Tuple[int, int]] = None
    _jpeg_quality_range: Optional[Tuple[int, int]] = None
    _ringing_amount_range: Optional[Tuple[float, float]] = None
    _ringing_radius_range: Optional[Tuple[int, int]] = None
    assume_bgr = True

    def __init__(self, *, seed: Optional[int] = None) -> None:
        super().__init__(seed=seed)
        self._name = "Web Streaming"

    def _compute_parameters(self, strength: int) -> dict:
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
        if self._jpeg_quality_range is not None:
            q_lo, q_hi = int(min(self._jpeg_quality_range)), int(max(self._jpeg_quality_range))
        else:
            q_lo = int(round(_lerp(self._QUAL_MILD[0], self._QUAL_FULL[0], t)))
            q_hi = int(round(_lerp(self._QUAL_MILD[1], self._QUAL_FULL[1], t)))
            q_lo, q_hi = min(q_lo, q_hi), max(q_lo, q_hi)
        if self._ringing_amount_range is not None:
            r_amt_lo, r_amt_hi = float(min(self._ringing_amount_range)), float(max(self._ringing_amount_range))
        else:
            r_amt_lo = _lerp(self._RING_AMT_MILD[0], self._RING_AMT_FULL[0], t)
            r_amt_hi = _lerp(self._RING_AMT_MILD[1], self._RING_AMT_FULL[1], t)
        if self._ringing_radius_range is not None:
            r_rad_lo, r_rad_hi = int(min(self._ringing_radius_range)), int(max(self._ringing_radius_range))
        else:
            r_rad_lo = int(round(_lerp(self._RING_RAD_MILD[0], self._RING_RAD_FULL[0], t)))
            r_rad_hi = int(round(_lerp(self._RING_RAD_MILD[1], self._RING_RAD_FULL[1], t)))
            r_rad_lo, r_rad_hi = min(r_rad_lo, r_rad_hi), max(r_rad_lo, r_rad_hi)
        return {"scale_lo": s_lo, "scale_hi": s_hi, "block_lo": b_lo, "block_hi": b_hi,
                "q_lo": q_lo, "q_hi": q_hi, "r_amt_lo": r_amt_lo, "r_amt_hi": r_amt_hi,
                "r_rad_lo": r_rad_lo, "r_rad_hi": r_rad_hi}

    def apply_one(self, frame: np.ndarray, *, strength: int = 6) -> np.ndarray:
        img = validate_bgr_uint8(frame) if self.assume_bgr else ensure_uint8(validate_ndarray(frame))
        params = self._compute_parameters(strength)
        scale = (params["scale_lo"] + params["scale_hi"]) / 2.0
        block = (params["block_lo"] + params["block_hi"]) // 2
        q = (_clamp_int(params["q_lo"], 1, 100) + _clamp_int(params["q_hi"], 1, 100)) // 2
        ring_amt = (params["r_amt_lo"] + params["r_amt_hi"]) / 2.0
        ring_rad = (params["r_rad_lo"] + params["r_rad_hi"]) // 2
        out = _down_up(img, scale=scale)
        out = _blockiness(out, block=block)
        out = cv2.GaussianBlur(out, (_odd_kernel(3), _odd_kernel(3)), 0)
        out = _mild_ringing(out, amount=ring_amt, radius=ring_rad)
        out = _jpeg_roundtrip_bgr(out, quality=q)
        return out

"""FFT masking: attenuate frequencies by a strength-dependent radial mask."""
from __future__ import annotations

from typing import Any, Optional

import numpy as np

from data_augmentation.augmentation_classes.interface import Augmentation
from data_augmentation.augmentation_classes.frequency_domain.fft_utils import (
    _radial_grid,
    fft2_channels,
    ifft2_channels,
)
from data_augmentation.utilities.data_formatting import (
    validate_ndarray,
    to_float01,
    back_to_dtype,
    ensure_uint8,
)


class FFTMasking(Augmentation[np.ndarray]):
    """Attenuate high frequencies via a radial mask in FFT space. Strength 1-10."""

    _attenuation_min = 0.0
    _attenuation_max = 0.85
    _radius_scale = 0.4

    def __init__(self, *, seed: Optional[int] = None) -> None:
        super().__init__(seed=seed)
        self._name = "FFT Masking"

    def _compute_parameters(self, strength: int) -> dict[str, Any]:
        t = (max(1, min(10, strength)) - 1) / 9.0
        attenuation = (1.0 - t) * self._attenuation_min + t * self._attenuation_max
        return {"attenuation": float(attenuation)}

    def apply_one(self, frame: np.ndarray, *, strength: int = 6) -> np.ndarray:
        frame = validate_ndarray(frame)
        img01, was_uint8 = to_float01(frame)
        if img01.ndim == 2:
            img01 = img01[:, :, np.newaxis]
        h, w = img01.shape[0], img01.shape[1]
        params = self._compute_parameters(strength)
        att = max(0.0, min(1.0, params["attenuation"]))
        if att <= 0:
            return ensure_uint8(np.asarray(frame).copy())
        r = _radial_grid(h, w)
        r_max = max(1.0, np.sqrt(h * h + w * w) / 2.0)
        r0 = r_max * self._radius_scale
        mask = 1.0 - att * np.exp(-(r / r0) ** 2)
        mask = mask.astype(np.float64)
        if mask.ndim == 2:
            mask = mask[:, :, np.newaxis]
        fft_img = fft2_channels(img01.astype(np.float64))
        fft_masked = fft_img * mask
        out01 = ifft2_channels(fft_masked)
        out01 = np.clip(out01, 0.0, 1.0)
        if frame.ndim == 2:
            out01 = out01[:, :, 0]
        return back_to_dtype(out01, like=frame, was_uint8=was_uint8)

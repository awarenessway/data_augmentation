"""Bandpass perturbation: multiply a frequency annulus by a strength-dependent factor."""
from __future__ import annotations

from typing import Any, Optional

import numpy as np

from data_augmentation.augmentation_classes.interface import Augmentation
from data_augmentation.augmentation_classes.frequency_domain.fft_utils import (
    _radial_grid,
    fft2_channels,
    ifft2_channels,
)
from data_augmentation.utilities.data_formatting import validate_ndarray, to_float01, back_to_dtype, ensure_uint8


class BandpassPerturbation(Augmentation[np.ndarray]):
    """Perturb a band of frequencies (annulus) in FFT space. Tune via strength (1–10)."""

    _delta_min = 0.0
    _delta_max = 0.45
    _r_inner_frac = 0.12
    _r_outer_frac = 0.35

    def __init__(self, *, seed: Optional[int] = None) -> None:
        super().__init__(seed=seed)
        self._name = "Bandpass Perturb."

    def _compute_parameters(self, strength: int) -> dict[str, Any]:
        t = (max(1, min(10, strength)) - 1) / 9.0
        delta = (1.0 - t) * self._delta_min + t * self._delta_max
        return {"delta": float(delta)}

    def apply_one(self, frame: np.ndarray, *, strength: int = 6) -> np.ndarray:
        frame = validate_ndarray(frame)
        img01, was_uint8 = to_float01(frame)
        if img01.ndim == 2:
            img01 = img01[:, :, np.newaxis]
        h, w = img01.shape[0], img01.shape[1]
        params = self._compute_parameters(strength)
        delta = params["delta"]
        if delta <= 0:
            return ensure_uint8(np.asarray(frame).copy())
        r = _radial_grid(h, w)
        r_max = max(1.0, np.sqrt(h * h + w * w) / 2.0)
        r_inner = r_max * self._r_inner_frac
        r_outer = r_max * self._r_outer_frac
        band = (r >= r_inner) & (r <= r_outer)
        multiplier = 1.0 + delta
        mask = np.where(band, multiplier, 1.0).astype(np.float64)
        if mask.ndim == 2:
            mask = mask[:, :, np.newaxis]
        fft_img = fft2_channels(img01.astype(np.float64))
        fft_perturbed = fft_img * mask
        out01 = ifft2_channels(fft_perturbed)
        out01 = np.clip(out01, 0.0, 1.0)
        if frame.ndim == 2:
            out01 = out01[:, :, 0]
        return back_to_dtype(out01, like=frame, was_uint8=was_uint8)

"""Shared FFT helpers for frequency-domain augmentations."""
from __future__ import annotations

import numpy as np


def _radial_grid(h: int, w: int) -> np.ndarray:
    """Return (h, w) array of distances from center (DC component after fftshift)."""
    cy, cx = h // 2, w // 2
    y = np.arange(h, dtype=np.float64) - cy
    x = np.arange(w, dtype=np.float64) - cx
    yy, xx = np.meshgrid(y, x, indexing="ij")
    return np.sqrt(yy * yy + xx * xx)


def fft2_channels(img: np.ndarray) -> np.ndarray:
    """(H, W) or (H, W, C) float -> FFT (complex) per channel, fftshifted."""
    if img.ndim == 2:
        f = np.fft.fft2(img)
        return np.fft.fftshift(f)[:, :, np.newaxis]
    out = np.empty_like(img, dtype=np.complex128)
    for c in range(img.shape[2]):
        f = np.fft.fft2(img[:, :, c])
        out[:, :, c] = np.fft.fftshift(f)
    return out


def ifft2_channels(fft_img: np.ndarray) -> np.ndarray:
    """FFT (complex) per channel, fftshifted -> (H, W) or (H, W, C) float real."""
    if fft_img.ndim == 2:
        f = np.fft.ifftshift(fft_img[:, :, 0])
        out = np.fft.ifft2(f).real
        return out
    out = np.empty((fft_img.shape[0], fft_img.shape[1], fft_img.shape[2]), dtype=np.float64)
    for c in range(fft_img.shape[2]):
        f = np.fft.ifftshift(fft_img[:, :, c])
        out[:, :, c] = np.fft.ifft2(f).real
    return out

from __future__ import annotations

from typing import Any, Tuple
import numpy as np


def validate_ndarray(frame: Any) -> np.ndarray:
    if not isinstance(frame, np.ndarray):
        raise TypeError(f"Expected numpy.ndarray, got {type(frame)}")
    if frame.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D image array, got shape {frame.shape}")
    return frame


def validate_bgr_uint8(frame: Any) -> np.ndarray:
    frame = validate_ndarray(frame)
    if frame.dtype != np.uint8:
        raise TypeError(f"Expected uint8 image (OpenCV style), got dtype={frame.dtype}")
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 BGR uint8 image, got shape {frame.shape}")
    return frame


def to_float01(img: np.ndarray) -> Tuple[np.ndarray, bool]:
    """
    Convert image to float32 in [0, 1].
    Returns (img01, was_uint8).
    """
    img = validate_ndarray(img)

    if img.dtype == np.uint8:
        return img.astype(np.float32) / 255.0, True

    imgf = img.astype(np.float32, copy=False)
    if imgf.size and imgf.max() > 1.5:
        imgf = imgf / 255.0
    return np.clip(imgf, 0.0, 1.0), False


def back_to_dtype(img01: np.ndarray, *, like: np.ndarray, was_uint8: bool) -> np.ndarray:
    """
    Convert float [0, 1] back to original dtype.
    """
    img01 = np.clip(img01, 0.0, 1.0)

    if was_uint8 or like.dtype == np.uint8:
        return (img01 * 255.0 + 0.5).astype(np.uint8)

    return img01.astype(like.dtype, copy=False)


def ensure_uint8(img: np.ndarray) -> np.ndarray:
    if img.dtype == np.uint8:
        return img
    imgf = img.astype(np.float32, copy=False)
    if imgf.max() <= 1.5:
        imgf = imgf * 255.0
    return np.clip(imgf, 0.0, 255.0).astype(np.uint8)


def bgr_to_rgb_if_needed(img: np.ndarray, assume_bgr: bool) -> np.ndarray:
    if img.ndim == 2:
        return img
    if img.shape[2] != 3:
        return img
    if not assume_bgr:
        return img
    # BGR -> RGB
    return img[..., ::-1]

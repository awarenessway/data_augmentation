from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path
from typing import Any, Literal, Optional, Tuple

import cv2  # type: ignore
import numpy as np

CodecName = Literal["h264", "h265"]


def _clamp_int(v: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, int(v)))


def _lerp(a: float, b: float, t: float) -> float:
    """Linear interpolation: (1-t)*a + t*b. t in [0, 1]. Used for strength scaling."""
    return (1.0 - t) * a + t * b


def _odd_kernel(k: int) -> int:
    k = int(k)
    if k <= 1:
        return 1
    return k if (k % 2 == 1) else (k + 1)


def _jpeg_roundtrip_bgr(img_bgr_u8: np.ndarray, *, quality: int) -> np.ndarray:
    quality = _clamp_int(quality, 1, 100)
    ok, enc = cv2.imencode(".jpg", img_bgr_u8, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("cv2.imencode('.jpg') failed")
    out = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    if out is None:
        raise RuntimeError("cv2.imdecode failed")
    return out


def _down_up(img_bgr_u8: np.ndarray, *, scale: float) -> np.ndarray:
    h, w = img_bgr_u8.shape[:2]
    scale = float(scale)
    if scale <= 0:
        return img_bgr_u8
    nh = max(1, int(round(h * scale)))
    nw = max(1, int(round(w * scale)))
    small = cv2.resize(img_bgr_u8, (nw, nh), interpolation=cv2.INTER_AREA)
    back = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    return back


def _blockiness(img_bgr_u8: np.ndarray, *, block: int) -> np.ndarray:
    block = _clamp_int(block, 2, 64)
    h, w = img_bgr_u8.shape[:2]
    hh = (h // block) * block
    ww = (w // block) * block
    if hh < block or ww < block:
        return img_bgr_u8

    core = img_bgr_u8[:hh, :ww].astype(np.float32)
    core = core.reshape(hh // block, block, ww // block, block, 3).mean(axis=(1, 3), keepdims=True)
    core = np.repeat(np.repeat(core, block, axis=1), block, axis=3).reshape(hh, ww, 3)
    out = img_bgr_u8.copy()
    out[:hh, :ww] = np.clip(core, 0, 255).astype(np.uint8)
    return out


def _posterize(img_bgr_u8: np.ndarray, *, bits: int) -> np.ndarray:
    bits = _clamp_int(bits, 2, 8)
    shift = 8 - bits
    out = (img_bgr_u8 >> shift) << shift
    return out


def _mild_ringing(img_bgr_u8: np.ndarray, *, amount: float, radius: int) -> np.ndarray:
    """
    Small unsharp mask to emulate ringing/edge halos after aggressive encoding.
    """
    amount = float(amount)
    if amount <= 0:
        return img_bgr_u8
    radius = _odd_kernel(_clamp_int(radius, 1, 31))
    blurred = cv2.GaussianBlur(img_bgr_u8, (radius, radius), 0)
    # unsharp: img + amount*(img - blurred)
    sharp = cv2.addWeighted(img_bgr_u8, 1.0 + amount, blurred, -amount, 0.0)
    return np.clip(sharp, 0, 255).astype(np.uint8)


def _ffmpeg_available() -> bool:
    try:
        subprocess.run(["ffmpeg", "-version"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        return True
    except Exception:
        return False


def _h26x_roundtrip_single_frame(
    img_bgr_u8: np.ndarray,
    *,
    codec: CodecName,
    crf: int,
    preset: str = "veryfast",
    pix_fmt: Optional[str] = None,
) -> Tuple[np.ndarray, dict[str, Any]]:
    """
    Encode a 1-frame MP4 using ffmpeg (libx264/libx265), then decode the first frame.
    Falls back to approximate JPEG-like roundtrip if ffmpeg isn't available.

    If pix_fmt is None: low CRF (<=12) uses yuv444p (no chroma subsampling) so impact
    scales gradually from strength 1 to 10; high CRF uses yuv420p for stronger compression.
    """
    meta_extra: dict[str, Any] = {}
    h, w = img_bgr_u8.shape[:2]
    crf_cl = _clamp_int(crf, 0, 51)
    if pix_fmt is None:
        pix_fmt = "yuv444p" if crf_cl <= 12 else "yuv420p"

    if not _ffmpeg_available():
        meta_extra["ffmpeg_used"] = False
        meta_extra["fallback"] = "jpeg_approx"
        # Approximate H.26 artifacts using crf: low crf = mild, high crf = strong.
        # Map crf [0, 51] to t in [0, 1]; use t to lerp scale, block size, jpeg quality.
        crf_cl = _clamp_int(crf, 0, 51)
        t = crf_cl / 51.0
        scale = 1.0 - t * 0.35
        scale = max(0.5, min(1.0, scale))
        block = 4 + int(t * 10)
        block = _clamp_int(block, 4, 14)
        jpeg_quality = int(round(95 - t * 55))
        jpeg_quality = _clamp_int(jpeg_quality, 20, 95)
        approx = _down_up(img_bgr_u8, scale=scale)
        approx = _blockiness(approx, block=block)
        approx = _jpeg_roundtrip_bgr(approx, quality=jpeg_quality)
        return approx, meta_extra

    meta_extra["ffmpeg_used"] = True

    # Use temp dir; write a PNG, encode to mp4, then decode.
    with tempfile.TemporaryDirectory(prefix="smaf_aug_") as td:
        td_path = Path(td)
        in_png = td_path / "frame.png"
        out_mp4 = td_path / "out.mp4"
        out_png = td_path / "decoded.png"

        # Write input frame losslessly to avoid pre-artifacts.
        ok = cv2.imwrite(str(in_png), img_bgr_u8)
        if not ok:
            raise RuntimeError("cv2.imwrite failed while writing temporary PNG")

        # codec selection
        vcodec = "libx264" if codec == "h264" else "libx265"

        # Encode a 1-frame video.
        # -loop 1: loop image, -t 0.04 to force at least 1 frame at 25fps
        cmd_encode = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-loop",
            "1",
            "-i",
            str(in_png),
            "-t",
            "0.04",
            "-r",
            "25",
            "-vf",
            f"scale={w}:{h}:flags=bicubic",
            "-c:v",
            vcodec,
            "-preset",
            preset,
            "-crf",
            str(_clamp_int(crf, 0, 51)),
            "-pix_fmt",
            pix_fmt,
            str(out_mp4),
        ]
        subprocess.run(cmd_encode, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        # Decode first frame back to PNG.
        cmd_decode = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(out_mp4),
            "-vframes",
            "1",
            str(out_png),
        ]
        subprocess.run(cmd_decode, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        decoded = cv2.imread(str(out_png), cv2.IMREAD_COLOR)
        if decoded is None:
            raise RuntimeError("ffmpeg decode produced no readable frame")

        return decoded, meta_extra
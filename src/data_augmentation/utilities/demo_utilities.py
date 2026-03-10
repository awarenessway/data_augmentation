from __future__ import annotations

from pathlib import Path
from typing import Union
import math

import numpy as np
import cv2

from data_augmentation.utilities.data_formatting import ensure_uint8
from data_augmentation.utilities.load_save_image import load_image


def _safe_filename(name: str) -> str:
    keep = []
    for ch in name.strip().lower():
        if ch.isalnum():
            keep.append(ch)
        elif ch in (" ", "-", "_", "."):
            keep.append("_")
    s = "".join(keep)
    while "__" in s:
        s = s.replace("__", "_")
    return s.strip("_") or "aug"


def _resize_to(out: np.ndarray, *, w: int, h: int) -> np.ndarray:
    if out.shape[:2] == (h, w):
        return out
    return cv2.resize(out, (w, h), interpolation=cv2.INTER_LINEAR)


def build_contact_sheet_bgr(
        *,
        panels: list[tuple[str, np.ndarray]],  # (title, BGR uint8 image)
        cell_w: int,
        cell_h: int,
        ncols: int,
        pad: int = 16,
        header_h: int = 42,
) -> np.ndarray:
    """
    Build a single BGR uint8 contact sheet with titles.
    """
    ncols = max(1, int(ncols))
    n = len(panels)
    nrows = math.ceil(n / ncols)

    sheet_w = pad + ncols * (cell_w + pad)
    sheet_h = pad + nrows * (header_h + cell_h + pad)

    sheet = np.full((sheet_h, sheet_w, 3), 245, dtype=np.uint8)

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.65
    thickness = 1

    for i, (title, img) in enumerate(panels):
        r, c = divmod(i, ncols)

        x0 = pad + c * (cell_w + pad)
        y0 = pad + r * (header_h + cell_h + pad)

        # title area
        cv2.rectangle(sheet, (x0, y0), (x0 + cell_w, y0 + header_h), (235, 235, 235), -1)

        # shorten long titles
        t = title.replace("\n", " ").strip()
        if len(t) > 30:
            t = t[:27] + "..."

        # draw title
        text_org = (x0 + 8, y0 + int(header_h * 0.7))
        cv2.putText(sheet, t, text_org, font, font_scale, (30, 30, 30), thickness, cv2.LINE_AA)

        # image area
        y_img = y0 + header_h
        img = ensure_uint8(img)
        img = _resize_to(img, w=cell_w, h=cell_h)
        sheet[y_img : y_img + cell_h, x0 : x0 + cell_w] = img

        # thin border
        cv2.rectangle(sheet, (x0, y_img), (x0 + cell_w, y_img + cell_h), (210, 210, 210), 1)

    return sheet

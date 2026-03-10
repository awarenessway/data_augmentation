from __future__ import annotations

from pathlib import Path
from typing import Union

import cv2
import numpy as np

from data_augmentation.utilities.data_formatting import ensure_uint8


def load_image(image: Union[str, Path, np.ndarray]) -> np.ndarray:
    if isinstance(image, np.ndarray):
        return image
    p = str(image)
    try:
        img = cv2.imread(p, cv2.IMREAD_UNCHANGED)
        if img is None:
            raise ValueError(f"cv2.imread failed for: {p}")
        return img
    except Exception:
        from PIL import Image  # type: ignore
        return np.array(Image.open(p))


def save_augmented(
    self,
    image: Union[str, Path, np.ndarray],
    output_root: Path = Path("test_images/augmented"),
) -> None:
    img = ensure_uint8(load_image(image))
    orig_h, orig_w = img.shape[:2]
    if isinstance(image, (str, Path)):
        filename = Path(image).stem
    else:
        filename = "image"
    out_dir = output_root / filename
    out_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_dir / "original.jpg"), img)
    for aug in self.augmentations:
        name = getattr(aug, "name", aug.__class__.__name__)
        try:
            out = aug(img)
            if isinstance(out, (list, tuple)):
                out = out[0]
            out = ensure_uint8(np.asarray(out))
            if out.shape[:2] != (orig_h, orig_w):
                out = cv2.resize(out, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
            safe_name = name.lower().replace(" ", "_")
            out_path = out_dir / f"{safe_name}.jpg"
            cv2.imwrite(str(out_path), out)
        except Exception as e:
            print(f"Skipping {name}: {e}")

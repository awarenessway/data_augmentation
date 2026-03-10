from __future__ import annotations

from pathlib import Path
from typing import Sequence, Union, Any
import tkinter as tk

import cv2
import numpy as np
import matplotlib.pyplot as plt

from data_augmentation import AugmentationFactory, AugmentationType
from data_augmentation.utilities.data_formatting import ensure_uint8, bgr_to_rgb_if_needed
from data_augmentation.utilities.demo_utilities import _safe_filename, _resize_to, build_contact_sheet_bgr
from data_augmentation.utilities.load_save_image import load_image


class AugmentationDemo:
    """
    Show original + augmented images in a grid.

    The width of the images adapts to (most of) the screen width while preserving aspect ratio.
    Guards are in place to avoid gigantic figures (which can appear to "run forever").
    """

    def __init__(
        self,
        augmentations: Sequence[Any],
        ncols: int = 3,
        assume_bgr: bool = True,
        *,
        screen_fill: float = 0.95,     # use 95% of screen width
        dpi: int = 110,                # figure DPI
        max_fig_w_in: float = 18.0,    # cap figure size to prevent huge renders
        max_fig_h_in: float = 24.0,
    ):
        if ncols < 1:
            raise ValueError("ncols must be >= 1")
        if not (0.1 <= screen_fill <= 1.0):
            raise ValueError("screen_fill must be in [0.1, 1.0]")

        self.augmentations = augmentations
        self.ncols = ncols
        self.assume_bgr = assume_bgr

        self.screen_fill = float(screen_fill)
        self.dpi = int(dpi)
        self.max_fig_w_in = float(max_fig_w_in)
        self.max_fig_h_in = float(max_fig_h_in)

    def _get_screen_width(self) -> int:
        """
        Get screen width using tkinter.
        Falls back to a reasonable default if the environment can't provide it.
        """
        try:
            root = tk.Tk()
            root.withdraw()
            width = int(root.winfo_screenwidth())
            root.destroy()
            return max(800, width)
        except Exception:
            return 1200

    def show(self, image: Union[str, Path, np.ndarray]) -> None:
        img = ensure_uint8(load_image(image))

        panels = [("Original", img)]

        for aug in self.augmentations:
            name = getattr(aug, "name", aug.__class__.__name__)
            out = aug(img)
            if isinstance(out, (list, tuple)):
                out = out[0]
            out = ensure_uint8(np.asarray(out))
            panels.append((name, out))
        n = len(panels)
        ncols = self.ncols
        nrows = (n + ncols - 1) // ncols

        # ---- screen-adaptive sizing with guards ----
        screen_w_px = self._get_screen_width()
        usable_w_px = int(screen_w_px * self.screen_fill)

        img_h, img_w = img.shape[:2]
        aspect = img_h / img_w  # h/w

        # Target per-cell width based on screen, but DO NOT upscale beyond original width.
        cell_w_px = min(usable_w_px / ncols, float(img_w))
        cell_h_px = cell_w_px * aspect

        # Figure size in inches
        fig_w_in = usable_w_px / self.dpi
        fig_h_in = (cell_h_px * nrows) / self.dpi

        # Cap figure dimensions (avoid enormous renders)
        scale = 1.0
        if fig_w_in > self.max_fig_w_in:
            scale = min(scale, self.max_fig_w_in / fig_w_in)
        if fig_h_in > self.max_fig_h_in:
            scale = min(scale, self.max_fig_h_in / fig_h_in)

        fig_w_in *= scale
        fig_h_in *= scale

        fig, axes = plt.subplots(
            nrows=nrows,
            ncols=ncols,
            figsize=(fig_w_in, fig_h_in),
            dpi=self.dpi,
        )

        axes = np.array(axes).reshape(nrows, ncols)

        # ---- render ----
        for i, (title, panel) in enumerate(panels):
            r, c = divmod(i, ncols)
            ax = axes[r, c]

            panel = ensure_uint8(panel)
            panel = bgr_to_rgb_if_needed(panel, assume_bgr=self.assume_bgr)

            if panel.ndim == 2:
                ax.imshow(panel, cmap="gray")
            else:
                ax.imshow(panel)

            ax.set_title(title, fontsize=10)
            ax.axis("off")

        # hide empty cells
        for i in range(n, nrows * ncols):
            r, c = divmod(i, ncols)
            axes[r, c].axis("off")

        plt.tight_layout()
        plt.show()

    def save_all(
            self,
            image: Union[str, Path, np.ndarray],
            *,
            output_root: Path = Path("test_images/augmented"),
            contact_sheet_name: str = "contact_sheet.jpg",
    ) -> Path:
        """
        Saves:
          - original.jpg
          - one image per augmentation (same size as original)
          - contact_sheet.jpg (grid)

        Returns output directory.
        """
        img = ensure_uint8(load_image(image))
        orig_h, orig_w = img.shape[:2]

        if isinstance(image, (str, Path)):
            filename = Path(image).stem
        else:
            filename = "image"

        out_dir = output_root / filename
        out_dir.mkdir(parents=True, exist_ok=True)

        # Build panels once (BGR uint8), always same size as original
        panels: list[tuple[str, np.ndarray]] = [("Original", img)]
        cv2.imwrite(str(out_dir / "original.jpg"), img)

        for aug in self.augmentations:
            name = getattr(aug, "name", aug.__class__.__name__)
            safe = _safe_filename(name)

            try:
                out = aug(img)
                if isinstance(out, (list, tuple)):
                    out = out[0]
                out = ensure_uint8(np.asarray(out))
                out = _resize_to(out, w=orig_w, h=orig_h)

                cv2.imwrite(str(out_dir / f"{safe}.jpg"), out)
                panels.append((name, out))
            except Exception as e:
                # keep the sheet stable, but do not save a broken output
                panels.append((f"{name} (ERROR)", img.copy()))
                print(f"Skipping save for {name}: {e}")

        # Save contact sheet
        sheet = build_contact_sheet_bgr(
            panels=panels,
            cell_w=orig_w,
            cell_h=orig_h,
            ncols=self.ncols,
            pad=16,
            header_h=42,
        )
        cv2.imwrite(str(out_dir / contact_sheet_name), sheet)

        return out_dir



def demo(image_path: Path | str, seed: int = 123) -> None:
    image_path = Path(image_path)
    factory = AugmentationFactory(
        [AugmentationType.PHOTOMETRIC, AugmentationType.COMPRESSION_AND_CODEC],
        min_strength=3,
        max_strength=7,
        seed=seed,
    )
    mgr = AugmentationDemo(
        augmentations=factory.generators,
        ncols=3,
        assume_bgr=True,
    )

    mgr.show(image_path)
    outdir = mgr.save_all(image_path)
    print(f"Saved augmented images to {outdir}")



if __name__ == "__main__":
    demo("test_images/Filippo.jpg")
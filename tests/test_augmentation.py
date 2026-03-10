from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

from data_augmentation import AugmentationType, AugmentationFactory

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# Prefer installed package; otherwise use src for editable/development.
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
_src = PROJECT_ROOT / "src"
if _src.is_dir() and str(_src) not in sys.path:
    sys.path.insert(0, str(_src))


# Folder containing images to use for tests and contact sheets.
INPUT_DIR = Path("/home/filippo/work/datasets/real_images/img_align_celeba")
OUTPUT_DIR = PROJECT_ROOT / "test_results"
DEFAULT_STRENGTH = 6

ALL_CATEGORIES = [
    AugmentationType.PHOTOMETRIC,
    AugmentationType.COMPRESSION_AND_CODEC,
    AugmentationType.BLUR_AND_NOISE,
    AugmentationType.FREQUENCY_DOMAIN,
]


def _factory(seed: int = 42, min_strength: int = 3, max_strength: int = 7) -> AugmentationFactory:
    """Factory with all categories and fixed seed for reproducible contact sheets."""
    return AugmentationFactory(
        ALL_CATEGORIES,
        min_strength=min_strength,
        max_strength=max_strength,
        seed=seed,
    )


def image_paths(limit: int | None = None) -> list[Path]:
    """Sorted paths to .jpg images in INPUT_DIR, optionally limited."""
    if not INPUT_DIR.is_dir():
        return []
    paths = sorted(INPUT_DIR.glob("*.jpg"))
    return paths[:limit] if limit is not None else paths


def generate_sheet(
    image_path: Path,
    output_dir: Path = OUTPUT_DIR,
    strength: int = DEFAULT_STRENGTH,
    seed: int = 42,
) -> Path:
    """
    Build original + augmented panels, render contact sheet, save as
    <stem>_strength<strength>.jpg in output_dir. Returns path to saved file.
    """
    import cv2
    from data_augmentation.utilities.load_save_image import load_image
    from data_augmentation.utilities.data_formatting import ensure_uint8
    from data_augmentation.utilities.demo_utilities import build_contact_sheet_bgr

    img = ensure_uint8(load_image(image_path))
    h, w = img.shape[:2]
    factory = _factory(seed=seed)
    panels: list[tuple[str, np.ndarray]] = [("Original", img)]
    for aug in factory.generators:
        out = aug(img, strength=strength)
        if isinstance(out, (list, tuple)):
            out = out[0]
        panels.append((getattr(aug, "name", aug.__class__.__name__), ensure_uint8(np.asarray(out))))

    sheet = build_contact_sheet_bgr(panels=panels, cell_w=w, cell_h=h, pad=16, header_h=42)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{image_path.stem}_strength{strength}.jpg"
    cv2.imwrite(str(out_path), sheet)
    return out_path


def generate_sheets(count: int, strength: int = DEFAULT_STRENGTH, seed: int = 42) -> list[Path]:
    """Generate contact sheets for the first `count` images. Returns list of output paths."""
    paths = image_paths(limit=count)
    if not paths:
        raise FileNotFoundError(f"No images in {INPUT_DIR}")
    return [generate_sheet(p, OUTPUT_DIR, strength, seed) for p in paths]


def generate_strength_sheets(
    image_path: Path,
    output_dir: Path = OUTPUT_DIR,
    seed: int = 42,
) -> Path:
    """
    For one image, generate 10 contact sheets (strength 1..10). Save to
    output_dir / <stem> / strength1.jpg ... strength10.jpg. Returns the folder path.
    """
    import cv2
    from data_augmentation.utilities.load_save_image import load_image
    from data_augmentation.utilities.data_formatting import ensure_uint8
    from data_augmentation.utilities.demo_utilities import build_contact_sheet_bgr

    stem = image_path.stem
    folder = output_dir / stem
    folder.mkdir(parents=True, exist_ok=True)
    img = ensure_uint8(load_image(image_path))
    h, w = img.shape[:2]
    factory = _factory(seed=seed)
    for s in range(1, 11):
        panels: list[tuple[str, np.ndarray]] = [("Original", img)]
        for aug in factory.generators:
            out = aug(img, strength=s)
            if isinstance(out, (list, tuple)):
                out = out[0]
            panels.append((getattr(aug, "name", aug.__class__.__name__), ensure_uint8(np.asarray(out))))
        sheet = build_contact_sheet_bgr(panels=panels, cell_w=w, cell_h=h, pad=16, header_h=42)
        cv2.imwrite(str(folder / f"strength{s}.jpg"), sheet)
    return folder


class TestAugmentationSheets:
    """Generate and assert augmentation contact sheets."""

    def _skip_if_no_images(self, need: int = 1):
        paths = image_paths(limit=need)
        if len(paths) < need:
            import pytest
            pytest.skip(f"Need at least {need} images in {INPUT_DIR}")

    def test_single(self):
        """One image → one sheet file."""
        self._skip_if_no_images(1)
        out = generate_sheets(1, seed=123)
        assert len(out) == 1
        assert out[0].is_file()
        assert out[0].name.endswith(f"_strength{DEFAULT_STRENGTH}.jpg")

    def test_batch(self):
        """Multiple images → one sheet per image, no subfolders."""
        self._skip_if_no_images(3)
        out = generate_sheets(3, seed=456)
        assert len(out) == 3
        for p in out:
            assert p.is_file()
            assert p.parent == OUTPUT_DIR
        assert len(set(p.parent for p in out)) == 1

    def test_strength(self):
        """One image → folder with strength1.jpg .. strength10.jpg."""
        self._skip_if_no_images(1)
        paths = image_paths(limit=1)
        folder = generate_strength_sheets(paths[0], seed=789)
        assert folder.is_dir()
        for s in range(1, 11):
            p = folder / f"strength{s}.jpg"
            assert p.is_file(), f"Missing {p}"

    def test_factory_augment_image(self):
        """Factory.augment_image(base_image, N) returns stacked array of shape (N, H, W, C)."""
        self._skip_if_no_images(1)
        from data_augmentation.utilities.load_save_image import load_image
        from data_augmentation.utilities.data_formatting import ensure_uint8

        paths = image_paths(limit=1)
        img = ensure_uint8(load_image(paths[0]))
        factory = _factory(seed=999)
        N = 5
        out = factory.augment_image(img, N)
        assert out.shape[0] == N
        assert out.shape[1:] == img.shape[:]
        assert out.dtype == np.uint8


if __name__ == "__main__":
    paths = image_paths(limit=10)
    if not paths:
        print(f"No images in {INPUT_DIR}", file=sys.stderr)
        sys.exit(1)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for i, p in enumerate(paths, 1):
        print(f"[{i}/{len(paths)}] {p.name} -> {p.stem}/strength1..10.jpg")
        generate_strength_sheets(p, OUTPUT_DIR, seed=700 + i)
    print(f"Done. Strength sheets in {OUTPUT_DIR}/<stem>/")

"""
Data augmentation: photometric and compression/codec augmentations with a factory API.
"""
from __future__ import annotations

from data_augmentation.augmentation_classes.factory import (
    AugmentationFactory,
    AugmentationType,
)
from data_augmentation.augmentation_classes.interface import (
    Augmentation,
    AugmentationResult,
)

__all__ = [
    "Augmentation",
    "AugmentationFactory",
    "AugmentationResult",
    "AugmentationType",
]

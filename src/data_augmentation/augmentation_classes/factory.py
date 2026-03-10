"""
Category enum and factory for producing augmented images from a base image.
"""
from __future__ import annotations

import random
from enum import Enum
from typing import Optional, Type

import numpy as np

from data_augmentation.augmentation_classes.interface import Augmentation
from data_augmentation.augmentation_classes.photometric.brightness_contrast import BrightnessContrastJitter
from data_augmentation.augmentation_classes.photometric.color_temperature import ColorTemperatureShift
from data_augmentation.augmentation_classes.photometric.gamma import GammaJitter
from data_augmentation.augmentation_classes.photometric.saturation import Saturation
from data_augmentation.augmentation_classes.compression_and_codec.bitrate_reduction import BitrateReduction
from data_augmentation.augmentation_classes.compression_and_codec.jpeg_compression import JpegCompression
from data_augmentation.augmentation_classes.compression_and_codec.H26 import H26xRecompression
from data_augmentation.augmentation_classes.compression_and_codec.web_streaming import WebStreamingArtifacts
from data_augmentation.augmentation_classes.blur_and_noise.gaussian_blur import GaussianBlur
from data_augmentation.augmentation_classes.blur_and_noise.gaussian_noise import GaussianNoise
from data_augmentation.augmentation_classes.frequency_domain.fft_masking import FFTMasking
from data_augmentation.augmentation_classes.frequency_domain.bandpass_perturbation import BandpassPerturbation
from data_augmentation.utilities.data_formatting import ensure_uint8


class AugmentationType(Enum):
    """Categories of data augmentation (aligned with docs/data_augmentation_types.md)."""

    PHOTOMETRIC = "photometric"
    COMPRESSION_AND_CODEC = "compression_and_codec"
    BLUR_AND_NOISE = "blur_and_noise"
    FREQUENCY_DOMAIN = "frequency_domain"


_DEFAULT_KWARGS: dict[Type[Augmentation], dict] = {
    BrightnessContrastJitter: {},
    GammaJitter: {},
    ColorTemperatureShift: {},
    Saturation: {},
    BitrateReduction: {},
    JpegCompression: {},
    H26xRecompression: {},
    WebStreamingArtifacts: {},
    GaussianBlur: {},
    GaussianNoise: {},
    FFTMasking: {},
    BandpassPerturbation: {},
}

_REGISTRY: dict[AugmentationType, list[Type[Augmentation]]] = {
    AugmentationType.PHOTOMETRIC: [
        BrightnessContrastJitter,
        GammaJitter,
        ColorTemperatureShift,
        Saturation,
    ],
    AugmentationType.COMPRESSION_AND_CODEC: [
        JpegCompression,
        H26xRecompression,
        WebStreamingArtifacts,
        BitrateReduction,
    ],
    AugmentationType.BLUR_AND_NOISE: [
        GaussianBlur,
        GaussianNoise,
    ],
    AugmentationType.FREQUENCY_DOMAIN: [
        FFTMasking,
        BandpassPerturbation,
    ],
}


def _get_augmentation_classes(categories: list[AugmentationType]) -> list[Type[Augmentation]]:
    """Return a flat list of augmentation classes for the given categories (no dedup)."""
    classes: list[Type[Augmentation]] = []
    for cat in categories:
        classes.extend(_REGISTRY.get(cat, []))
    return classes


def _make_augmentation(cls: Type[Augmentation], seed: Optional[int]) -> Augmentation:
    """Instantiate an augmentation with default kwargs and optional seed."""
    kwargs = _DEFAULT_KWARGS.get(cls, {}).copy()
    kwargs["seed"] = seed
    return cls(**kwargs)


class AugmentationFactory:
    """
    Factory that produces augmented images from a base image using a fixed set of
    generators (one per augmentation class in the selected categories). Strength
    is chosen at random in [min_strength, max_strength] for each image.

    If N images are requested and G generators are selected:
    - If G >= N: pick N generators at random (with replacement if N > G); each generates one image.
    - If G < N: each generator generates one image (G images), then repeat with remaining N - G until N images are produced.
    """

    def __init__(
        self,
        categories: list[AugmentationType],
        min_strength: int = 3,
        max_strength: int = 7,
        *,
        seed: Optional[int] = None,
    ) -> None:
        if not categories:
            raise ValueError("categories must not be empty")
        if not (1 <= min_strength <= max_strength <= 10):
            raise ValueError("min_strength and max_strength must be in [1, 10] with min_strength <= max_strength")
        self.categories = list(categories)
        self.min_strength = min_strength
        self.max_strength = max_strength
        self._rng = random.Random(seed)
        classes = _get_augmentation_classes(self.categories)
        if not classes:
            raise ValueError("No augmentation classes registered for the given categories")
        self._generators: list[Augmentation] = [
            _make_augmentation(cls, seed=self._rng.randint(0, 2**31 - 1))
            for cls in classes
        ]

    @property
    def generators(self) -> list[Augmentation]:
        """Read-only list of augmentation instances (one per class in categories)."""
        return self._generators

    def _pick_generators(self, n: int) -> list[Augmentation]:
        """Pick n generators at random. If n <= G, sample without replacement; if n > G, with replacement."""
        G = len(self._generators)
        if n <= 0:
            return []
        if n <= G:
            return self._rng.sample(self._generators, n)
        return [self._rng.choice(self._generators) for _ in range(n)]

    def augment_image(
        self,
        base_image: np.ndarray,
        number_of_images: int,
        *,
        strength: Optional[int] = None,
    ) -> np.ndarray:
        """
        Produce augmented images: N requested, G generators. If G >= N, pick N generators;
        if G < N, each generator runs once, then repeat for remaining until N images are generated.

        If strength is set, use min_strength=strength and max_strength=strength+1 for this call;
        otherwise use the factory's min_strength and max_strength.

        Returns
        -------
        np.ndarray
            Stacked array of shape (number_of_images, H, W) or (number_of_images, H, W, C), uint8.
        """
        if number_of_images < 1:
            raise ValueError("number_of_images must be >= 1")
        if strength is not None:
            min_s = strength
            max_s = strength + 1
        else:
            min_s = self.min_strength
            max_s = self.max_strength
        base_image = ensure_uint8(np.asarray(base_image))
        G = len(self._generators)
        out_list: list[np.ndarray] = []
        needed = number_of_images
        while needed > 0:
            if G >= needed:
                picked = self._pick_generators(needed)
                for aug in picked:
                    s = self._rng.randint(min_s, max_s)
                    result = aug(base_image, strength=s)
                    if isinstance(result, (list, tuple)):
                        result = result[0]
                    out_list.append(ensure_uint8(np.asarray(result)))
                needed = 0
            else:
                for aug in self._generators:
                    s = self._rng.randint(min_s, max_s)
                    result = aug(base_image, strength=s)
                    if isinstance(result, (list, tuple)):
                        result = result[0]
                    out_list.append(ensure_uint8(np.asarray(result)))
                needed -= G
        return np.stack(out_list, axis=0)

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Generic, Iterable, Optional, Sequence, TypeVar, Union

T = TypeVar("T")  # Frame type: e.g. np.ndarray, PIL.Image.Image, torch.Tensor


@dataclass(frozen=True)
class AugmentationResult(Generic[T]):
    """Return type for an augmentation call."""
    data: Union[T, list[T]]
    applied: bool
    name: str
    meta: dict[str, Any] = field(default_factory=dict)


class Augmentation(ABC, Generic[T]):
    """
    Base class/interface for SMARF augmentations.

    Design goals:
    - Keep it framework-agnostic (numpy/PIL/torch all work).
    - Support image/frame, batch, and clip (sequence of frames).
    - Provide reproducibility with a per-instance RNG.
    - Optional metadata for debugging/experiments.
    """

    def __init__(self, *, seed: Optional[int] = None) -> None:
        self._name = self.__class__.__name__

    @property
    def name(self) -> str:
        return self._name

    def fit(self, samples: Iterable[T]) -> "Augmentation[T]":
        """
        Optional hook for augmentations that need dataset stats.
        Default: no-op.
        """
        return self

    def __call__(
        self,
        x: Union[T, Sequence[T]],
        *,
        strength: int = 6,
        return_meta: bool = False,
    ) -> Union[Union[T, list[T]], AugmentationResult[T]]:
        """
        Apply augmentation to a single frame or to a sequence (batch/clip).
        strength (1–10) can be passed per call to control impact (default 6).
        At a given strength, output is deterministic (same input → same output).
        """
        meta: dict[str, Any] = {}

        if isinstance(x, (list, tuple)):
            out_list = [self.apply_one(frame, strength=strength) for frame in x]
            if return_meta:
                return AugmentationResult(
                    data=out_list,
                    applied=True,
                    name=self.name,
                    meta=meta,
                )
            return out_list

        out = self.apply_one(x, strength=strength)
        if return_meta:
            return AugmentationResult(
                data=out,
                applied=True,
                name=self.name,
                meta=meta,
            )
        return out

    @abstractmethod
    def apply_one(self, frame: T, *, strength: int = 6) -> T:
        """
        Implement the actual transform for a single frame.
        strength (1–10) is passed per call; all other parameters are computed from it (e.g. via _compute_parameters).
        Parameters should be deterministic from strength (e.g. midpoint of ranges).
        """
        raise NotImplementedError

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name})"

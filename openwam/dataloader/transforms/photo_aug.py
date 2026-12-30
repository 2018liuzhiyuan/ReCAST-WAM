"""Clip-consistent photometric RandAugment for ReCAST-WAM.

Applies timm's ``rand-m5-n2-p0.5`` policy over photometric operations
(AutoContrast, Equalize, SharpnessIncreasing, PosterizeIncreasing,
SolarizeIncreasing) with identical RNG draws replayed across all T frames of
each clip.
"""

from __future__ import annotations

import logging
import random

import numpy as np
from PIL import Image
import torch

from openwam.dataloader.transforms.base import ModalityTransform

logger = logging.getLogger(__name__)

PHOTO_POLICY = "rand-m5-n2-p0.5"
PHOTO_OPERATIONS = (
    "AutoContrast",
    "Equalize",
    "SharpnessIncreasing",
    "PosterizeIncreasing",
    "SolarizeIncreasing",
)
PINNED_TIMM_VERSION = "1.0.29"


def photo_augmentation_enabled(config) -> bool:
    """Whether a yaml ``photo_augmentation`` value enables RandAugment-Photo."""
    if not config:
        return False
    if hasattr(config, "get") and not config.get("enabled", True):
        return False
    return True


def _rng_state():
    return random.getstate(), np.random.get_state(), torch.get_rng_state()


def _set_rng(state):
    random.setstate(state[0])
    np.random.set_state(state[1])
    torch.set_rng_state(state[2])


class RandAugmentPhoto(ModalityTransform):
    """Apply clip-consistent photometric RandAugment after ClipAug."""

    def __init__(
        self,
        p: float = 1.0,
        policy: str = PHOTO_POLICY,
        operations: tuple[str, ...] = PHOTO_OPERATIONS,
    ):
        super().__init__(apply_to=["video"])
        if not 0.0 <= float(p) <= 1.0:
            raise ValueError(f"p must be in [0, 1], got {p}")
        self.p = float(p)
        self.policy = str(policy)
        self.operations = list(operations)

        from importlib.metadata import version
        from timm.data.auto_augment import rand_augment_transform

        installed = version("timm")
        if installed != PINNED_TIMM_VERSION:
            logger.warning(
                "RandAugmentPhoto was validated with timm==%s (installed: %s).",
                PINNED_TIMM_VERSION,
                installed,
            )
        self.operation = rand_augment_transform(self.policy, transforms=self.operations)

    @classmethod
    def from_config(cls, config) -> "RandAugmentPhoto":
        if not hasattr(config, "get"):
            return cls()
        return cls(
            p=float(config.get("p", 1.0)),
            policy=str(config.get("policy", PHOTO_POLICY)),
            operations=tuple(config.get("operations", PHOTO_OPERATIONS)),
        )

    def apply(self, data: dict) -> dict:
        if not self.training or not data.get("video"):
            return data
        frames = data["video"]
        if (
            any(not isinstance(frame, Image.Image) or frame.mode != "RGB" for frame in frames)
            or len({frame.size for frame in frames}) != 1
        ):
            raise ValueError("Expected equal-size PIL RGB clip frames")
        if random.random() >= self.p:
            return data
        # Replay Python/NumPy/Torch RNG so operation choices and magnitudes
        # match across all T frames of the clip.
        before = _rng_state()
        after = before
        augmented = []
        try:
            for index, frame in enumerate(frames):
                _set_rng(before)
                value = self.operation(frame)
                if index == 0:
                    after = _rng_state()
                if value.mode != "RGB" or value.size != frame.size:
                    raise ValueError("Photo augmentation changed RGB shape/layout")
                augmented.append(value)
        finally:
            # Consume randomness once per clip, independent of episode length.
            _set_rng(after)
        result = dict(data)
        result["video"] = augmented
        if "first_frame_image" in data:
            result["first_frame_image"] = [augmented[0]]
        return result

"""Transform pipeline for dataset preprocessing.

Provides composable, invertible transforms for actions, rotations, and video
that cleanly separate data loading from preprocessing logic.
"""

from openwam.dataloader.transforms.base import (
    ComposedTransform,
    InvertibleModalityTransform,
    ModalityTransform,
)
from openwam.dataloader.transforms.builder import build_transforms
from openwam.dataloader.transforms.normalize import Normalizer
from openwam.dataloader.transforms.pipeline import FirstFrameConditioningTransform
from openwam.dataloader.transforms.rotation import RotationTransform, RotationType
from openwam.dataloader.transforms.photo_aug import (
    RandAugmentPhoto,
    photo_augmentation_enabled,
)
from openwam.dataloader.transforms.video import (
    VideoClipAugmentation,
    VideoColorJitter,
    VideoHorizontalFlip,
    VideoRandomCrop,
    VideoResize,
    clip_augmentation_enabled,
    color_jitter_enabled,
)

__all__ = [
    "ModalityTransform",
    "InvertibleModalityTransform",
    "ComposedTransform",
    "Normalizer",
    "RotationTransform",
    "RotationType",
    "VideoResize",
    "VideoRandomCrop",
    "VideoColorJitter",
    "VideoClipAugmentation",
    "RandAugmentPhoto",
    "color_jitter_enabled",
    "clip_augmentation_enabled",
    "photo_augmentation_enabled",
    "VideoHorizontalFlip",
    "FirstFrameConditioningTransform",
    "build_transforms",
]

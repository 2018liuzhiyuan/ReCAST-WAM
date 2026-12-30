"""ReCAST-WAM clip-consistent RGB augmentation chain for FastWAM.

Applies the OpenWAM-aligned augmentation sequence on CPU FP32 RGB clips
``[C=3, T, H, W]`` in ``[-1, 1]``:
    Color Jitter (optional) -> ClipAug (optional) -> RandAugment-Photo (optional)

Random parameters are shared across all T frames of each clip so temporal
appearance consistency is preserved. Actions, proprioception, instructions,
and validity masks remain untouched.
"""

from __future__ import annotations

import logging
import random
from typing import Any, Optional, Sequence, Tuple

from einops import rearrange
import numpy as np
from PIL import Image, ImageEnhance, ImageOps, ImageStat
import torch
from torchvision.transforms import functional as vision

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


def _section_enabled(section) -> bool:
    if not section:
        return False
    if hasattr(section, "get") and not section.get("enabled", True):
        return False
    return True


def _rng_state():
    return random.getstate(), np.random.get_state(), torch.get_rng_state()


def _set_rng(state):
    random.setstate(state[0])
    np.random.set_state(state[1])
    torch.set_rng_state(state[2])


class VideoColorJitter:
    """Random color jitter applied consistently across all frames of a PIL clip."""

    def __init__(
        self,
        brightness: float = 0.2,
        contrast: float = 0.2,
        saturation: float = 0.2,
        hue: float = 0.0,
    ):
        self.training = True
        self.brightness = float(brightness)
        self.contrast = float(contrast)
        self.saturation = float(saturation)
        self.hue = float(hue)

    def apply(self, data: dict) -> dict:
        if not self.training or "video" not in data or not data["video"]:
            return data
        exclusion_masks = data.get("video_jitter_exclusion_masks")
        if exclusion_masks is not None and len(exclusion_masks) != len(data["video"]):
            raise ValueError(
                "video_jitter_exclusion_masks must have the same length as video: "
                f"{len(exclusion_masks)} != {len(data['video'])}"
            )
        b_factor = 1.0 + random.uniform(-self.brightness, self.brightness)
        c_factor = 1.0 + random.uniform(-self.contrast, self.contrast)
        s_factor = 1.0 + random.uniform(-self.saturation, self.saturation)

        augmented = []
        for index, frame in enumerate(data["video"]):
            original = frame
            exclusion_mask = exclusion_masks[index] if exclusion_masks is not None else None
            if exclusion_mask is not None and exclusion_mask.size != frame.size:
                raise ValueError(
                    f"video jitter exclusion mask must match its frame size: {exclusion_mask.size} != {frame.size}"
                )
            frame = ImageEnhance.Brightness(frame).enhance(b_factor)
            if exclusion_mask is None:
                frame = ImageEnhance.Contrast(frame).enhance(c_factor)
            else:
                valid_mask = ImageOps.invert(exclusion_mask.convert("L"))
                stats = ImageStat.Stat(frame.convert("L"), mask=valid_mask)
                if stats.count[0] > 0:
                    mean = int(stats.mean[0] + 0.5)
                    baseline = Image.new("L", frame.size, mean).convert(frame.mode)
                    frame = Image.blend(baseline, frame, c_factor)
            frame = ImageEnhance.Color(frame).enhance(s_factor)
            if exclusion_mask is not None:
                frame.paste(original, mask=exclusion_mask.convert("L"))
            augmented.append(frame)

        data["video"] = augmented
        return data


class VideoClipAugmentation:
    """Clip-consistent appearance and geometric augmentation shared across all frames."""

    _VALID_TYPES = ("corrupt_only", "color_only", "both")

    def __init__(
        self,
        p: float = 0.8,
        augment_types: Sequence[str] = ("corrupt_only", "color_only", "both"),
        brightness: float = 0.1,
        contrast: float = 0.1,
        saturation: float = 0.1,
        hue: float = 0.02,
        gamma_range: Optional[Tuple[float, float]] = (0.9, 1.1),
        exposure_ev_range: Optional[Tuple[float, float]] = (-0.1, 0.1),
        gaussian_noise_std: float = 0.01,
        crop_scale: Optional[Tuple[float, float]] = (0.95, 1.0),
        rotation_degrees: float = 3.0,
        rotation_fill: Any = 0.5,
    ):
        self.training = True
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"p must be in [0, 1], got {p}")
        types = tuple(augment_types) or ("both",)
        if not set(types) <= set(self._VALID_TYPES):
            raise ValueError(f"Unknown augmentation group in {types}; valid: {self._VALID_TYPES}")
        for interval, name in (
            (gamma_range, "gamma_range"),
            (exposure_ev_range, "exposure_ev_range"),
            (crop_scale, "crop_scale"),
        ):
            if interval is not None and float(interval[0]) > float(interval[1]):
                raise ValueError(f"{name} must be (low, high), got {interval}")
        if crop_scale is not None and not 0 < crop_scale[0] <= crop_scale[1] <= 1:
            raise ValueError(f"crop_scale must satisfy 0 < low <= high <= 1, got {crop_scale}")
        if gaussian_noise_std < 0:
            raise ValueError(f"gaussian_noise_std must be >= 0, got {gaussian_noise_std}")
        self.p = float(p)
        self.types = types
        self.brightness = float(brightness)
        self.contrast = float(contrast)
        self.saturation = float(saturation)
        self.hue = float(hue)
        self.gamma_range = None if gamma_range is None else (float(gamma_range[0]), float(gamma_range[1]))
        self.exposure_ev_range = (
            None if exposure_ev_range is None else (float(exposure_ev_range[0]), float(exposure_ev_range[1]))
        )
        self.gaussian_noise_std = float(gaussian_noise_std)
        self.crop_scale = None if crop_scale is None else (float(crop_scale[0]), float(crop_scale[1]))
        self.rotation_degrees = float(rotation_degrees)
        self.rotation_fill = rotation_fill

    @classmethod
    def from_config(cls, config) -> "VideoClipAugmentation":
        missing = object()

        def get(key, default):
            value = config.get(key, missing) if hasattr(config, "get") else getattr(config, key, missing)
            return default if value is missing else value

        return cls(
            p=float(get("p", 0.8)),
            augment_types=tuple(get("augment_types", ("corrupt_only", "color_only", "both"))),
            brightness=float(get("brightness", 0.1)),
            contrast=float(get("contrast", 0.1)),
            saturation=float(get("saturation", 0.1)),
            hue=float(get("hue", 0.02)),
            gamma_range=get("gamma_range", (0.9, 1.1)),
            exposure_ev_range=get("exposure_ev_range", (-0.1, 0.1)),
            gaussian_noise_std=float(get("gaussian_noise_std", 0.01)),
            crop_scale=get("crop_scale", (0.95, 1.0)),
            rotation_degrees=float(get("rotation_degrees", 3.0)),
            rotation_fill=get("rotation_fill", 0.5),
        )

    @staticmethod
    def _uniform(low: float, high: float) -> float:
        return float(torch.empty(()).uniform_(low, high))

    def _augment_clip(self, frames: torch.Tensor) -> torch.Tensor:
        group = self.types[int(torch.randint(len(self.types), ()))]
        if group in {"color_only", "both"}:
            operators = []
            for key, amount, function in (
                ("brightness", self.brightness, vision.adjust_brightness),
                ("contrast", self.contrast, vision.adjust_contrast),
                ("saturation", self.saturation, vision.adjust_saturation),
                ("hue", self.hue, vision.adjust_hue),
            ):
                if amount > 0:
                    low, high = (
                        (-min(amount, 0.5), min(amount, 0.5)) if key == "hue" else (max(0, 1 - amount), 1 + amount)
                    )
                    operators.append((function, self._uniform(low, high)))
            for index in torch.randperm(len(operators)).tolist():
                function, factor = operators[index]
                frames = function(frames, factor)
            if self.gamma_range is not None:
                frames = vision.adjust_gamma(frames.clamp(0, 1), self._uniform(*self.gamma_range))
            if self.exposure_ev_range is not None:
                frames = frames * 2 ** self._uniform(*self.exposure_ev_range)
        if group in {"corrupt_only", "both"} and self.gaussian_noise_std > 0:
            noise = torch.randn((1, *frames.shape[1:]), dtype=frames.dtype)
            frames = frames + noise * self.gaussian_noise_std
        if self.crop_scale is not None:
            height, width = frames.shape[-2:]
            fraction = self._uniform(*self.crop_scale)
            crop_h = max(1, min(height, round(height * fraction)))
            crop_w = max(1, min(width, round(width * fraction)))
            top = int(torch.randint(height - crop_h + 1, ()))
            left = int(torch.randint(width - crop_w + 1, ()))
            frames = vision.resized_crop(
                frames, top, left, crop_h, crop_w, [height, width], vision.InterpolationMode.BILINEAR, antialias=True
            )
        if self.rotation_degrees > 0:
            fill = float(frames.mean()) if self.rotation_fill == "mean" else float(self.rotation_fill)
            frames = vision.rotate(
                frames,
                self._uniform(-self.rotation_degrees, self.rotation_degrees),
                vision.InterpolationMode.BILINEAR,
                fill=fill,
            )
        return frames.clamp(0, 1)

    def apply(self, data: dict) -> dict:
        if not self.training:
            return data
        frames = data.get("video")
        if not frames:
            return data
        if float(torch.rand(())) >= self.p:
            return data
        clip = torch.from_numpy(np.stack([np.asarray(frame) for frame in frames]))
        if clip.ndim != 4 or clip.shape[-1] != 3:
            frames = [frame.convert("RGB") for frame in frames]
            clip = torch.from_numpy(np.stack([np.asarray(frame) for frame in frames]))
        clip = clip.permute(0, 3, 1, 2).contiguous().to(dtype=torch.float32) / 255.0
        clip = self._augment_clip(clip)
        out = (clip * 255.0).round_().clamp_(0, 255).to(dtype=torch.uint8)
        data["video"] = [Image.fromarray(frame, "RGB") for frame in out.permute(0, 2, 3, 1).contiguous().numpy()]
        return data


class RandAugmentPhoto:
    """Clip-consistent photometric RandAugment (timm rand-m5-n2-p0.5)."""

    def __init__(
        self,
        p: float = 1.0,
        policy: str = PHOTO_POLICY,
        operations: Sequence[str] = PHOTO_OPERATIONS,
    ):
        self.training = True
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
            _set_rng(after)
        result = dict(data)
        result["video"] = augmented
        return result


class ReCASTVideoAugmentation:
    """Dataset-worker CPU augmentation chain on normalized FastWAM video [C=3, T, H, W]."""

    def __init__(self, transforms_list):
        self.transforms = list(transforms_list)

    @classmethod
    def from_config(cls, config) -> Optional["ReCASTVideoAugmentation"]:
        if not _section_enabled(config):
            return None
        transforms_list = []
        cj_cfg = config.get("color_jitter") if hasattr(config, "get") else None
        if _section_enabled(cj_cfg):
            transforms_list.append(
                VideoColorJitter(
                    brightness=float(cj_cfg.get("brightness", 0.2)),
                    contrast=float(cj_cfg.get("contrast", 0.2)),
                    saturation=float(cj_cfg.get("saturation", 0.2)),
                    hue=float(cj_cfg.get("hue", 0.0)),
                )
            )
        clip_cfg = config.get("clip_augmentation") if hasattr(config, "get") else None
        if _section_enabled(clip_cfg):
            transforms_list.append(VideoClipAugmentation.from_config(clip_cfg))
        photo_cfg = config.get("photo_augmentation") if hasattr(config, "get") else None
        if _section_enabled(photo_cfg):
            transforms_list.append(RandAugmentPhoto.from_config(photo_cfg))
        if not transforms_list:
            return None
        return cls(transforms_list)

    @torch.no_grad()
    def __call__(self, sample: dict) -> dict:
        video = sample.get("video")  # [C=3, T, H, W], native normalized RGB in [-1, 1]
        if (
            not isinstance(video, torch.Tensor)
            or video.device.type != "cpu"
            or video.layout != torch.strided
            or video.dtype != torch.float32
            or video.ndim != 4
            or video.shape[0] != 3
            or min(video.shape) < 1
        ):
            raise ValueError("Expected native CPU fp32 video [C=3, T, H, W]")
        if not torch.isfinite(video).all() or bool((video.abs() > 1.0001).any()):
            raise ValueError("Expected finite native RGB in [-1, 1]")
        pixels = rearrange(video, "C T H W -> T H W C").contiguous()
        pixels = pixels.add(1).mul(127.5).round().clamp(0, 255).to(dtype=torch.uint8).numpy()
        data = {"video": [Image.fromarray(frame) for frame in pixels]}
        for transform in self.transforms:
            data = transform.apply(data)
        output = torch.from_numpy(np.stack([np.asarray(frame) for frame in data["video"]]))
        output = rearrange(output, "T H W C -> C T H W").contiguous().float().div(127.5).sub(1)
        return dict(sample, video=output)

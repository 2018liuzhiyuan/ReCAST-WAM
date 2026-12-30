"""Video augmentation transforms.

Operates on ``data["video"]`` which is ``List[PIL.Image]``.
All transforms apply the same random parameters across all frames
in a sample to maintain temporal consistency.
"""

import random
from typing import Any, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageOps, ImageStat
from torchvision.transforms import functional as vision

from openwam.dataloader.transforms.base import ModalityTransform


class VideoResize(ModalityTransform):
    """Resize all frames to a target resolution.

    Args:
        height: Target height.
        width: Target width.
        mode: Resize mode — "lanczos", "bilinear", or "nearest".
    """

    _RESAMPLE = {
        "lanczos": Image.LANCZOS,
        "bilinear": Image.BILINEAR,
        "nearest": Image.NEAREST,
    }

    def __init__(self, height: int = 384, width: int = 320, mode: str = "lanczos"):
        super().__init__(apply_to=["video"])
        self.height = height
        self.width = width
        self.resample = self._RESAMPLE.get(mode, Image.LANCZOS)

    def apply(self, data: dict) -> dict:
        if "video" in data and data["video"]:
            data["video"] = [frame.resize((self.width, self.height), self.resample) for frame in data["video"]]
        return data


class VideoRandomCrop(ModalityTransform):
    """Random crop (training) or center crop (evaluation).

    Crops a random region of the frame, then resizes to target size.
    The same crop region is used for all frames in a sample.

    Args:
        height: Target output height.
        width: Target output width.
        scale: Range of crop area relative to original area.
        ratio: Range of aspect ratio of crop.
    """

    def __init__(
        self,
        height: int = 384,
        width: int = 320,
        scale: Tuple[float, float] = (0.8, 1.0),
        ratio: Optional[Tuple[float, float]] = None,
    ):
        super().__init__(apply_to=["video"])
        self.height = height
        self.width = width
        self.scale = scale
        self.ratio = ratio

    def _get_crop_params(self, w: int, h: int) -> Tuple[int, int, int, int]:
        """Get (left, top, right, bottom) crop coordinates."""
        if not self.training:
            # Center crop with the smaller scale value
            s = self.scale[0]
            cw, ch = int(w * s), int(h * s)
            left = (w - cw) // 2
            top = (h - ch) // 2
            return left, top, left + cw, top + ch

        s = random.uniform(*self.scale)
        cw, ch = int(w * s), int(h * s)
        left = random.randint(0, max(0, w - cw))
        top = random.randint(0, max(0, h - ch))
        return left, top, left + cw, top + ch

    def apply(self, data: dict) -> dict:
        if "video" not in data or not data["video"]:
            return data

        frames = data["video"]
        w, h = frames[0].size
        crop = self._get_crop_params(w, h)

        data["video"] = [frame.crop(crop).resize((self.width, self.height), Image.LANCZOS) for frame in frames]
        return data


def color_jitter_enabled(color_jitter) -> bool:
    """Whether a yaml ``color_jitter`` value asks for jitter.

    ``None`` / ``False`` / ``{}`` → disabled. A dict may also disable itself
    explicitly with ``enabled: false`` while keeping its strength knobs.
    """
    if not color_jitter:
        return False
    if hasattr(color_jitter, "get") and not color_jitter.get("enabled", True):
        return False
    return True


def clip_augmentation_enabled(augmentation) -> bool:
    """Whether a yaml ``augmentation`` value enables clip-consistent augmentation.

    ``None`` / ``False`` / ``{}`` -> disabled. A dict may also disable itself
    explicitly with ``enabled: false`` while keeping its knobs.
    """
    if not augmentation:
        return False
    if hasattr(augmentation, "get") and not augmentation.get("enabled", True):
        return False
    return True


class VideoClipAugmentation(ModalityTransform):
    """Clip-consistent appearance and geometric augmentation shared across all frames.

    Samples one probability draw per clip, then replays every random parameter
    across all frames of the clip:
      color jitter (random op order) -> gamma -> exposure -> shared gaussian noise
      -> aspect-preserving random resized crop -> rotation -> clamp to [0, 1].

    Active during training only (``eval()`` is an identity).
    """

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
        super().__init__(apply_to=["video"])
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
        """Build from a yaml ``augmentation`` dict / DictConfig."""
        missing = object()

        def get(key, default):
            if hasattr(config, "get"):
                value = config.get(key, missing)
            else:
                value = getattr(config, key, missing)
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
        """Apply clip-consistent op chain on one float TCHW [0, 1] clip."""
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


class VideoColorJitter(ModalityTransform):
    """Random color jitter applied consistently across all frames.

    Only active during training. Callers may provide one PIL ``L`` mask per
    frame under ``video_jitter_exclusion_masks``; white regions are excluded
    from contrast statistics and restored after augmentation.

    Args:
        brightness: Max brightness change factor.
        contrast: Max contrast change factor.
        saturation: Max saturation change factor.
        hue: Max hue change (not applied in PIL-only mode).
    """

    def __init__(
        self,
        brightness: float = 0.2,
        contrast: float = 0.2,
        saturation: float = 0.2,
        hue: float = 0.0,
    ):
        super().__init__(apply_to=["video"])
        self.brightness = brightness
        self.contrast = contrast
        self.saturation = saturation
        self.hue = hue

    def apply(self, data: dict) -> dict:
        if not self.training:
            return data

        if "video" not in data or not data["video"]:
            return data

        exclusion_masks = data.get("video_jitter_exclusion_masks")
        if exclusion_masks is not None and len(exclusion_masks) != len(data["video"]):
            raise ValueError(
                "video_jitter_exclusion_masks must have the same length as video: "
                f"{len(exclusion_masks)} != {len(data['video'])}"
            )

        # Sample random factors (same for all frames)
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
                # PIL contrast blends against the image's grayscale mean. Compute
                # that mean from valid camera slots only, so structural black
                # padding neither changes nor biases the visible views.
                valid_mask = ImageOps.invert(exclusion_mask.convert("L"))
                stats = ImageStat.Stat(frame.convert("L"), mask=valid_mask)
                if stats.count[0] > 0:
                    mean = int(stats.mean[0] + 0.5)
                    baseline = Image.new("L", frame.size, mean).convert(frame.mode)
                    frame = Image.blend(baseline, frame, c_factor)
            frame = ImageEnhance.Color(frame).enhance(s_factor)
            if exclusion_mask is not None:
                # Restore excluded slots after all operations. Valid-view black
                # pixels are intentionally unmasked and still receive jitter.
                frame.paste(original, mask=exclusion_mask.convert("L"))
            augmented.append(frame)

        data["video"] = augmented
        return data


class VideoHorizontalFlip(ModalityTransform):
    """Random horizontal flip with probability ``p``.

    Only active during training. All frames in a sample are flipped together.

    Args:
        p: Probability of flipping.
    """

    def __init__(self, p: float = 0.5):
        super().__init__(apply_to=["video"])
        self.p = p

    def apply(self, data: dict) -> dict:
        if not self.training:
            return data

        if random.random() >= self.p:
            return data

        if "video" in data and data["video"]:
            data["video"] = [frame.transpose(Image.FLIP_LEFT_RIGHT) for frame in data["video"]]
        return data

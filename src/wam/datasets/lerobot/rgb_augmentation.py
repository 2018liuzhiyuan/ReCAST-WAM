"""ClipAug and photometric RandAugment adapted from local OpenWAM (MIT).

Pixel inputs are CPU RGB [0,1]. RNG replay shares parameters across episode
frames, views and the VLM branch, even when their resolutions differ.
"""
from contextlib import contextmanager
import random
from typing import Any, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
import torch
from torchvision.transforms import functional as vision


@contextmanager
def replay_seed(seed):
    python_state, numpy_state, torch_state = random.getstate(), np.random.get_state(), torch.get_rng_state()
    random.seed(seed)
    np.random.seed(seed)
    torch.random.default_generator.manual_seed(seed)
    try:
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.set_rng_state(torch_state)


class VideoClipAugmentation:
    """PatchWAM-recipe clip augmentation applied consistently across all frames.

    Port of the PatchWAM ``ClipAugment`` data-processing recipe (the transform
    wrapped by LiLa-WAM's ``AlignedImageAugmentation``): ONE probability draw
    per sample, then — with every random parameter shared across the whole
    clip — color jitter (random op order) → gamma → exposure → shared gaussian
    noise → aspect-preserving random resized crop → rotation → clamp to
    [0, 1]. See ``third_party/patchwam`` provenance in LiLa-WAM; the recipe's
    operation order, parameter names and draw semantics are preserved.

    Differences from the LiLa-WAM wrapper, required by this pipeline:
    frames stay PIL images in [0, 1] range — ImageNet normalization is NOT
    applied here (OpenWAM's video encoders own that step), and the "clip" is
    the decoded ``data["video"]`` list, whatever canvas it holds (a multiview
    mosaic is transformed uniformly as one view).

    Only active during training (``eval()`` is an identity). Does not support
    ``video_jitter_exclusion_masks`` (geometric ops cannot preserve them).

    Args mirror the LiLa-WAM ``ImageAugmentationConfig`` defaults:
        p: Sample-level augmentation probability.
        augment_types: Candidate groups, one drawn per sample
            (``corrupt_only`` = noise/crop/rotation, ``color_only`` =
            jitter/gamma/exposure, ``both``).
        brightness / contrast / saturation / hue: Color jitter strengths.
        gamma_range: Gamma factor range; None disables.
        exposure_ev_range: Exposure range in EV; None disables.
        gaussian_noise_std: Std of noise shared across time; 0 disables.
        crop_scale: Aspect-preserving crop area range; None disables.
        rotation_degrees: Max rotation in degrees; 0 disables.
        rotation_fill: Fill value for rotated corners (0..1), or ``"mean"``.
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
        self.training = True
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"p must be in [0, 1], got {p}")
        types = tuple(augment_types) or ("both",)
        if not set(types) <= set(self._VALID_TYPES):
            raise ValueError(f"Unknown augmentation group in {types}; valid: {self._VALID_TYPES}")
        for interval, name in ((gamma_range, "gamma_range"), (exposure_ev_range, "exposure_ev_range"), (crop_scale, "crop_scale")):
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
        self.exposure_ev_range = None if exposure_ev_range is None else (float(exposure_ev_range[0]), float(exposure_ev_range[1]))
        self.gaussian_noise_std = float(gaussian_noise_std)
        self.crop_scale = None if crop_scale is None else (float(crop_scale[0]), float(crop_scale[1]))
        self.rotation_degrees = float(rotation_degrees)
        self.rotation_fill = rotation_fill

    @classmethod
    def from_config(cls, config) -> "VideoClipAugmentation":
        """Build from a yaml ``augmentation`` dict / DictConfig.

        Absent keys fall back to the recipe defaults; an explicit ``null``
        value disables the individual op (``crop_scale: null`` etc.).
        """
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
        """ClipAugment's per-view op chain on one float TCHW [0, 1] clip."""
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
                    low, high = (-min(amount, 0.5), min(amount, 0.5)) if key == "hue" else (max(0, 1 - amount), 1 + amount)
                    operators.append((function, self._uniform(low, high)))
            for index in torch.randperm(len(operators)).tolist():
                function, factor = operators[index]
                frames = function(frames, factor)
            if self.gamma_range is not None:
                frames = vision.adjust_gamma(frames.clamp(0, 1), self._uniform(*self.gamma_range))
            if self.exposure_ev_range is not None:
                frames = frames * 2 ** self._uniform(*self.exposure_ev_range)
        if group in {"corrupt_only", "both"} and self.gaussian_noise_std > 0:
            noise_seed = int(torch.randint(2**31, ()))
            generator = torch.Generator(device=frames.device).manual_seed(noise_seed)
            noise = torch.randn((1, *frames.shape[1:]), dtype=frames.dtype,
                                device=frames.device, generator=generator)
            frames = frames + noise * self.gaussian_noise_std
        if self.crop_scale is not None:
            height, width = frames.shape[-2:]
            fraction = self._uniform(*self.crop_scale)
            crop_h = max(1, min(height, round(height * fraction)))
            crop_w = max(1, min(width, round(width * fraction)))
            # Shared normalized offsets preserve view/VLM geometry across resolutions.
            top = round(float(torch.rand(())) * (height - crop_h))
            left = round(float(torch.rand(())) * (width - crop_w))
            frames = vision.resized_crop(frames, top, left, crop_h, crop_w, [height, width], vision.InterpolationMode.BILINEAR, antialias=True)
        if self.rotation_degrees > 0:
            fill = float(frames.mean()) if self.rotation_fill == "mean" else float(self.rotation_fill)
            frames = vision.rotate(frames, self._uniform(-self.rotation_degrees, self.rotation_degrees), vision.InterpolationMode.BILINEAR, fill=fill)
        return frames.clamp(0, 1)

    def apply(self, data: dict) -> dict:
        if not self.training:
            return data
        frames = data.get("video")
        if not frames:
            return data
        if float(torch.rand(())) >= self.p:
            return data
        # Fast PIL <-> tensor round trip: numpy stack + one float conversion is
        # byte-identical to per-frame pil_to_tensor / to_pil_image and ~3x faster.
        clip = torch.from_numpy(np.stack([np.asarray(frame) for frame in frames]))
        if clip.ndim != 4 or clip.shape[-1] != 3:
            frames = [frame.convert("RGB") for frame in frames]
            clip = torch.from_numpy(np.stack([np.asarray(frame) for frame in frames]))
        clip = clip.permute(0, 3, 1, 2).contiguous().to(dtype=torch.float32) / 255.0
        clip = self._augment_clip(clip)
        out = (clip * 255.0).round_().clamp_(0, 255).to(dtype=torch.uint8)
        data["video"] = [Image.fromarray(frame) for frame in out.permute(0, 2, 3, 1).contiguous().numpy()]
        return data


class RGBClipPipeline:
    """Color jitter is applied by the dataset before this clip/photo pipeline."""

    def __init__(self, clip_config=None, photo_config=None):
        self.clip = (VideoClipAugmentation.from_config(clip_config)
                     if clip_config and clip_config.get("enabled", False) else None)
        self.photo = None
        if photo_config and photo_config.get("enabled", False):
            from importlib.metadata import version
            from timm.data.auto_augment import rand_augment_transform
            if version("timm") != "1.0.29":
                raise ValueError("PhotoAug requires timm==1.0.29 to match OpenWAM")
            self.photo = rand_augment_transform("rand-m5-n2-p0.5", transforms=[
                "AutoContrast", "Equalize", "SharpnessIncreasing",
                "PosterizeIncreasing", "SolarizeIncreasing",
            ])

    def apply(self, video, seed):
        # T=episode frames, C=3; replay each transform across T.
        if video.ndim != 4 or video.shape[1] != 3 or video.device.type != "cpu" or not video.is_floating_point():
            raise ValueError("RGB augmentation expects CPU float [T,3,H,W]")
        if video.layout != torch.strided or not torch.isfinite(video).all() or video.min() < 0 or video.max() > 1:
            raise ValueError("RGB augmentation expects finite strided RGB in [0,1]")
        pixels = video.mul(255).round().clamp(0,255).to(torch.uint8).permute(0,2,3,1).contiguous().numpy()
        frames = [Image.fromarray(frame) for frame in pixels]
        with replay_seed(seed):
            if self.clip is not None:
                frames = self.clip.apply({"video": frames})["video"]
        if self.photo is not None:
            with replay_seed(seed + 1):
                before = random.getstate(), np.random.get_state(), torch.get_rng_state()
                augmented = []
                for frame in frames:
                    random.setstate(before[0])
                    np.random.set_state(before[1])
                    torch.set_rng_state(before[2])
                    augmented.append(self.photo(frame))
                frames = augmented
        return torch.from_numpy(np.stack([np.asarray(f) for f in frames])).permute(0,3,1,2).contiguous().float().div(255)

    @staticmethod
    def _equalize_tensor(pixels):
        # PIL's per-frame, per-channel integer histogram/LUT, batched on device.
        shape = pixels.shape
        flat = pixels.reshape(-1, shape[-2] * shape[-1]).to(torch.int64)
        hist = torch.zeros((flat.shape[0], 256), device=pixels.device, dtype=torch.int64)
        hist.scatter_add_(1, flat, torch.ones_like(flat))
        bins = torch.arange(256, device=pixels.device)
        last = torch.where(hist > 0, bins, 0).amax(dim=1, keepdim=True)
        step = (hist.sum(dim=1, keepdim=True) - hist.gather(1, last)) // 255
        lut = ((hist.cumsum(dim=1) - hist + step // 2) // step.clamp_min(1)).clamp(0, 255)
        lut = torch.where(step > 0, lut, bins).to(torch.uint8)
        return lut.gather(1, flat).reshape(shape)

    def _photo_tensor(self, pixels, seed):
        with replay_seed(seed + 1):
            # Use the pinned timm sampler/level functions, without PIL execution.
            ops = np.random.choice(self.photo.ops, self.photo.num_layers,
                                   replace=self.photo.choice_weights is None,
                                   p=self.photo.choice_weights)
            for op in ops:
                if op.prob < 1 and random.random() > op.prob:
                    continue
                magnitude = op.magnitude
                if op.magnitude_std > 0:
                    magnitude = (random.uniform(0, magnitude) if op.magnitude_std == float('inf')
                                 else random.gauss(magnitude, op.magnitude_std))
                magnitude = max(0., min(magnitude, op.magnitude_max or 10))
                args = op.level_fn(magnitude, op.hparams) if op.level_fn else ()
                if op.name == 'AutoContrast':
                    pixels = vision.autocontrast(pixels)
                elif op.name == 'Equalize':
                    pixels = self._equalize_tensor(pixels)
                elif op.name == 'SharpnessIncreasing':
                    pixels = vision.adjust_sharpness(pixels, args[0])
                elif op.name == 'PosterizeIncreasing':
                    pixels = vision.posterize(pixels, args[0])
                elif op.name == 'SolarizeIncreasing':
                    pixels = vision.solarize(pixels, args[0])
                else:
                    raise ValueError(f'Unsupported pinned PhotoAug operation: {op.name}')
        return pixels

    @torch.no_grad()
    def apply_tensor(self, video, seed):
        """T,C,H,W float RGB -> tensor-only augmentation on CPU or CUDA.

        Clip/noise is constant over T. CUDA noise uses its device generator;
        seeds, distributions and temporal/view coupling match the CPU recipe.
        """
        if (video.ndim != 4 or video.shape[1] != 3 or not video.is_floating_point()
                or video.layout != torch.strided or video.device.type not in {'cpu', 'cuda'}):
            raise ValueError('Expected strided float RGB [T,3,H,W] on CPU/CUDA')
        pixels = video.mul(255).round().clamp(0, 255).to(torch.uint8)
        with replay_seed(seed):
            if self.clip is not None and float(torch.rand(())) < self.clip.p:
                value = self.clip._augment_clip(pixels.float().div(255))
                pixels = value.mul(255).round().clamp(0, 255).to(torch.uint8)
        if self.photo is not None:
            pixels = self._photo_tensor(pixels, seed)
        return pixels.float().div(255)

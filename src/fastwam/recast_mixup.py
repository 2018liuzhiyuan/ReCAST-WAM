"""ReCAST-WAM current-observation RGB mixing with separate condition encoding for FastWAM.

Full augmented clips are encoded first via ``FastWAM.build_inputs`` so future
video supervision targets (``input_latents``) remain strictly unmixed. Only the
current observation frame (t = 0) is convexly mixed with a cyclic in-batch
donor (``roll(1)``) using a per-sample coefficient ``alpha ~ U(alpha_min, alpha_max)``
(default ``[0.0, 0.4]``), then encoded independently through the same frozen
video VAE to replace ONLY ``first_frame_latents``.
"""

from __future__ import annotations

import hashlib
import math
import os
from typing import Any

import torch


def validate_recast_mixup_config(config: dict[str, Any] | None) -> tuple[bool, float, float, int]:
    if not config:
        return False, 0.0, 0.4, 42
    enabled = bool(config.get("enabled", False))
    alpha_min = float(config.get("alpha_min", 0.0))
    alpha_max = float(config.get("alpha_max", 0.4))
    seed = int(config.get("seed", 42))
    if not (math.isfinite(alpha_min) and math.isfinite(alpha_max) and 0.0 <= alpha_min <= alpha_max <= 1.0):
        raise ValueError(f"ReCAST RGB mixup requires 0 <= alpha_min <= alpha_max <= 1, got [{alpha_min}, {alpha_max}]")
    return enabled, alpha_min, alpha_max, seed


def recast_step_seed(base_seed: int, rank: int, micro_step: int) -> int:
    key = hashlib.blake2b(f"fastwam_obsmix:{int(base_seed)}:{int(rank)}:{int(micro_step)}".encode(), digest_size=8).digest()
    return int.from_bytes(key, "little")


def _extract_rgb_video(sample: dict) -> torch.Tensor:
    video = sample.get("video")
    if (
        not isinstance(video, torch.Tensor)
        or video.layout != torch.strided
        or video.device.type not in ("cpu", "cuda")
        or video.dtype not in (torch.float32, torch.float16, torch.bfloat16)
        or video.ndim != 5
        or video.shape[1] != 3
        or min(video.shape) < 1
    ):
        raise ValueError("Expected floating CPU/CUDA strided video [B, 3, T, H, W] in [-1, 1]")
    mode = os.environ.get("FASTWAM_AUG_DEVICE", "auto")
    if mode not in ("auto", "cpu", "cuda"):
        raise ValueError("FASTWAM_AUG_DEVICE must be auto, cpu, or cuda")
    if mode == "cpu":
        device = torch.device("cpu")
    elif mode == "cuda":
        device = video.device
    else:
        device = video.device
    video = video.detach().to(device=device, dtype=torch.float32).contiguous()
    if not torch.isfinite(video).all() or bool((video.abs() > 1.0001).any()):
        raise ValueError("Expected finite normalized RGB video values in [-1, 1]")
    return video


@torch.no_grad()
def mix_current_rgb(
    sample: dict,
    seed: int,
    *,
    alpha_min: float = 0.0,
    alpha_max: float = 0.4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mix current frame (t = 0) of [B, 3, T, H, W] in [-1, 1] with roll(1) donor."""
    video = _extract_rgb_video(sample)
    B, C, T, H, W = video.shape
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    alpha = torch.empty(B, dtype=torch.float32).uniform_(float(alpha_min), float(alpha_max), generator=generator)
    valid = torch.ones(B, dtype=torch.bool)
    padding = sample.get("image_is_pad")
    if padding is not None:
        if (
            not isinstance(padding, torch.Tensor)
            or padding.dtype != torch.bool
            or padding.shape != (B, T)
            or padding.layout != torch.strided
            or padding.device.type not in ("cpu", "cuda")
        ):
            raise ValueError("Expected CPU/CUDA bool image_is_pad [B, T]")
        valid = ~padding.detach().to(device="cpu")[:, 0]
    alpha.masked_fill_(~(valid & valid.roll(1)), 0.0)
    if B == 1:
        alpha.zero_()
    pixels = video[:, :, 0].float().add(1).mul(127.5).round().clamp(0, 255)
    weight = alpha.to(device=pixels.device)[:, None, None, None]
    mixed = ((1 - weight) * pixels + weight * pixels.roll(1, 0)).round().clamp(0, 255).div(127.5).sub(1)
    mixed = torch.where((alpha > 0).to(device=mixed.device)[:, None, None, None], mixed, video[:, :, 0])
    return mixed, alpha


@torch.no_grad()
def replace_first_frame_condition(
    model,
    inputs: dict,
    sample: dict,
    seed: int,
    *,
    tiled: bool = False,
    alpha_min: float = 0.0,
    alpha_max: float = 0.4,
) -> tuple[dict, dict]:
    """Separately encode mixed current frames and replace ONLY ``first_frame_latents``."""
    current, alpha = mix_current_rgb(sample, seed, alpha_min=alpha_min, alpha_max=alpha_max)
    reference = inputs.get("first_frame_latents")
    if reference is None or reference.ndim != 5 or reference.shape[:3] != (len(alpha), 48, 1):
        raise ValueError("Expected native TI2V condition [B, 48, 1, H_lat, W_lat]")

    metrics = {
        "recast_alpha_mean": float(alpha.mean().item()),
        "recast_active_fraction": float((alpha > 0).float().mean().item()),
    }
    if not bool((alpha > 0).any()):
        return inputs, metrics

    encoded = []
    for i in range(len(alpha)):
        if alpha[i] == 0:
            encoded.append(reference[i : i + 1])
            continue
        pixels = current[i].to(device=reference.device, dtype=reference.dtype)
        value = model._encode_input_image_latents_tensor(pixels, tiled=tiled)
        if (
            value.shape != reference[i : i + 1].shape
            or value.device != reference.device
            or not torch.isfinite(value.float()).all()
        ):
            raise ValueError("Mixed-current VAE output violates the native latent contract")
        encoded.append(value.to(dtype=reference.dtype))

    result = dict(inputs)
    result["first_frame_latents"] = torch.cat(encoded, dim=0)
    return result, metrics

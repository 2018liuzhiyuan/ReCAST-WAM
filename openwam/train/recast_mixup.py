"""ReCAST-WAM current-observation RGB mixing with separate condition encoding.

Given an already clip-augmented batch, the full clip is first encoded untouched
to produce clean future video supervision targets (``input_latents``). Only the
current observation frame (t = 0) is convexly mixed with a cyclic in-batch
donor (``roll(1)``) using a per-sample coefficient ``alpha ~ U(alpha_min, alpha_max)``
(default ``[0.0, 0.4]``), then encoded independently through the same frozen
video VAE to replace ONLY ``first_frame_latents``.

Actions, proprioception, instructions, future video targets, and validity masks
remain strictly anchored to the original sample.
"""

from __future__ import annotations

import hashlib
import math

import numpy as np
from PIL import Image
import torch


def first_frame_valid_mask(batch, *, device) -> torch.Tensor:
    """Return whether each raw sample has a valid current observation (frame 0)."""
    valid = []
    for sample in batch:
        mask = sample.get("video_mask")
        if mask is None:
            valid.append(True)
            continue
        mask_t = torch.as_tensor(mask, dtype=torch.bool)
        if mask_t.numel() < 1:
            raise ValueError("video_mask must contain the first-frame validity flag.")
        valid.append(bool(mask_t.reshape(-1)[0]))
    return torch.tensor(valid, device=device, dtype=torch.bool)


def validate_recast_mixup_config(alpha_min: float, alpha_max: float) -> tuple[float, float]:
    lo, hi = float(alpha_min), float(alpha_max)
    if not (math.isfinite(lo) and math.isfinite(hi) and 0.0 <= lo <= hi <= 1.0):
        raise ValueError(f"ReCAST RGB mixup requires 0 <= alpha_min <= alpha_max <= 1, got [{lo}, {hi}]")
    return lo, hi


def coefficient_batch(
    batch,
    *,
    seed: int,
    identity: tuple[int, ...],
    alpha_min: float = 0.0,
    alpha_max: float = 0.4,
) -> torch.Tensor:
    """Sample one CPU FP32 donor weight per sample using a deterministic local stream.

    Donor pairing is cyclic ``d(i) = (i - 1) mod B`` (``roll(1)``). Samples with
    invalid current frames, invalid donors, or microbatches of size ``B == 1``
    receive ``alpha = 0`` (identity).
    """
    lo, hi = validate_recast_mixup_config(alpha_min, alpha_max)
    if not batch:
        raise ValueError("Empty RGB mixup batch")
    payload = f"rgb_full_frame_v1:{int(seed)}:{tuple(identity)}".encode()
    generator = torch.Generator(device="cpu").manual_seed(
        int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "little")
    )
    weights = torch.empty(len(batch), dtype=torch.float32).uniform_(lo, hi, generator=generator)
    valid = first_frame_valid_mask(batch, device="cpu")
    weights.masked_fill_(~(valid & valid.roll(1)), 0.0)
    if len(batch) == 1:
        weights.zero_()
    return weights


def mix_rgb_images(frames, weights: torch.Tensor):
    """Mix PIL RGB or uint8 HWC current-frame mosaics with FP32 interpolation and uint8 rounding.

    A single scalar ``alpha_i`` covers all pixels and camera tiles in frame ``i``.
    Donors always come from the unmixed input batch.
    """
    if (
        weights.device.type != "cpu"
        or weights.dtype != torch.float32
        or weights.shape != (len(frames),)
        or not torch.isfinite(weights).all()
        or not bool(((weights >= 0) & (weights <= 1)).all())
    ):
        raise ValueError("Expected finite CPU fp32 alpha[B] in [0, 1]")
    tensor_frames = bool(frames) and all(
        isinstance(frame, torch.Tensor)
        and frame.dtype == torch.uint8
        and frame.ndim == 3
        and frame.shape[-1] == 3
        for frame in frames
    )
    if not frames or (
        not tensor_frames
        and any(not isinstance(frame, Image.Image) or frame.mode != "RGB" for frame in frames)
    ):
        raise ValueError("Expected PIL RGB or uint8 HWC current-frame mosaics")
    sizes = {tuple(frame.shape) if tensor_frames else frame.size for frame in frames}
    if len(sizes) != 1:
        raise ValueError("RGB mixing requires equal spatial shapes")
    if tensor_frames and frames[0].device.type != "cpu":
        if len({frame.device for frame in frames}) != 1:
            raise ValueError("RGB mixing requires frames on the same device")
        pixels = torch.stack(frames).float()
        alpha = weights.to(device=pixels.device)[:, None, None, None]
        mixed = ((1 - alpha) * pixels + alpha * pixels.roll(1, 0)).round().clamp(0, 255).to(torch.uint8)
        return [frame if weights[i] == 0 else mixed[i] for i, frame in enumerate(frames)]
    pixels = np.stack(
        [frame.numpy() if tensor_frames else np.asarray(frame, dtype=np.uint8) for frame in frames]
    ).astype(np.float32)
    alpha = weights.numpy()[:, None, None, None]
    mixed = np.rint((1 - alpha) * pixels + alpha * np.roll(pixels, 1, axis=0)).clip(0, 255).astype(np.uint8)
    return [
        frame
        if weights[i] == 0
        else (torch.from_numpy(mixed[i]) if tensor_frames else Image.fromarray(mixed[i]))
        for i, frame in enumerate(frames)
    ]


@torch.no_grad()
def replace_rgb_condition(architecture, inputs: dict, batch, weights: torch.Tensor) -> tuple[dict, dict]:
    """Separately encode mixed current frames [B, 3, 1, H, W] and replace only ``first_frame_latents``."""
    from openwam.model.video_backbone.wan import encode as wan_encode

    reference = inputs.get("first_frame_latents")
    if (
        not isinstance(reference, torch.Tensor)
        or reference.ndim != 5
        or reference.shape[:3] != (len(batch), 48, 1)
        or not reference.is_floating_point()
    ):
        raise ValueError("Expected original Wan TI2V condition [B, 48, 1, H_lat, W_lat]")

    metrics = {
        "recast_alpha_mean": weights.mean(),
        "recast_alpha_max": weights.max(),
        "recast_active_fraction": (weights > 0).float().mean(),
    }
    if not bool((weights > 0).any()):
        return inputs, metrics

    frames = [sample["video"][0] for sample in batch]
    mixed = mix_rgb_images(frames, weights)
    backbone = architecture.video_backbone
    if getattr(backbone, "video_encoder", None) is not None:
        raise ValueError("ReCAST-WAM requires the native pretrained Wan VAE")

    dtype, device = reference.dtype, reference.device
    if isinstance(mixed[0], torch.Tensor):
        pixel_batch = wan_encode.preprocess_video(
            [image.unsqueeze(0) for image in mixed], encoder=None, dtype=dtype, device=device
        )
    else:
        pixel_batch = torch.cat(
            [wan_encode.preprocess_video([image], encoder=None, dtype=dtype, device=device) for image in mixed],
            dim=0,
        )
    if (
        pixel_batch.ndim != 5
        or pixel_batch.shape[:3] != (len(batch), 3, 1)
        or pixel_batch.device != device
        or pixel_batch.dtype != dtype
        or not torch.isfinite(pixel_batch.float()).all()
    ):
        raise ValueError("Invalid mixed RGB VAE input [B, 3, 1, H, W]")

    condition = wan_encode.encode_video(pixel_batch, vae=backbone.vae, encoder=None)
    if (
        condition.shape != reference.shape
        or condition.device != device
        or not condition.is_floating_point()
        or not torch.isfinite(condition.float()).all()
    ):
        raise ValueError("Mixed RGB VAE output differs from the original latent contract")

    condition = condition.to(dtype=dtype)
    active = (weights > 0).to(device=device)[:, None, None, None, None]
    condition = torch.where(active, condition, reference)
    result = dict(inputs)
    result["first_frame_latents"] = condition
    metrics["recast_condition_rms"] = (condition.float() - reference.float()).square().mean().sqrt()
    return result, metrics

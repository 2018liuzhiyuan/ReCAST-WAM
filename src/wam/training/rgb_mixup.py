"""OpenWAM-style current-RGB mixup with a separate condition-only VAE encode."""
import math

import torch
from wam.model.modules.codecs.video_latent_codec import encode_video_latents


def validate_rgb_mixup(config):
    lo, hi = float(config.get("alpha_min", 0.0)), float(config.get("alpha_max", 0.4))
    if not math.isfinite(lo) or not math.isfinite(hi) or not 0 <= lo <= hi <= 1:
        raise ValueError("RGBMixup requires 0 <= alpha_min <= alpha_max <= 1")
    return lo, hi


@torch.no_grad()
def mix_current_rgb(model, inputs, sample, *, tiled=False):
    """Return [B,C_lat,1,H_lat,W_lat] condition and fp32 alpha[B].

    Original window latents, future delta targets, memory, VLM, actions and
    proprio remain unchanged. B=1 has no donor and returns the original slice.
    """
    target = inputs["input_latents"]
    condition = target[:, :, :1]
    B = int(target.shape[0])
    weights = torch.zeros(B, device=target.device, dtype=torch.float32)
    cfg = getattr(model, "rgb_mixup_cfg", {})
    # Trainer keeps the WAM container in eval mode to freeze encoders, while
    # explicitly training its MoT. Follow the actual trainable experts' mode.
    if not cfg.get("enabled", False) or not model.mot.training or B == 1:
        return condition, weights
    lo, hi = validate_rgb_mixup(cfg)
    video = inputs.get("input_video")
    if not isinstance(video, torch.Tensor) or video.ndim not in (5,6):
        raise ValueError("RGBMixup requires online pixels [B,3,T,H,W] or [B,V,3,T,H,W]")
    if not video.is_floating_point() or video.layout != torch.strided or video.device != target.device:
        raise ValueError("RGBMixup pixels must be floating strided tensors on the latent device")
    current = video.narrow(-3, 0, 1)
    if current.shape[-4] != 3 or not torch.isfinite(current).all() or current.min() < -1.001 or current.max() > 1.001:
        raise ValueError("RGBMixup expects normalized finite RGB in [-1,1]")
    valid = torch.ones(B, device=target.device, dtype=torch.bool)
    image_pad = sample.get("image_is_pad")
    if image_pad is not None:
        pad = torch.as_tensor(image_pad, device=target.device, dtype=torch.bool)
        if pad.ndim != 2 or pad.shape[0] != B:
            raise ValueError("RGBMixup image_is_pad must be [B,T]")
        valid &= ~pad[:,0]
    # A donor must share camera layout and validity; never mix absent slots.
    spatial = inputs.get("video_spatial_valid_mask")
    if spatial is not None:
        mask = spatial.to(device=target.device, dtype=torch.bool).flatten(1)
        valid &= (mask == mask.roll(1,0)).all(1)
    weights.uniform_(lo, hi).masked_fill_(~(valid & valid.roll(1,0)), 0)
    if not bool((weights > 0).any()):
        return condition, weights
    alpha = weights.reshape(B, *([1] * (current.ndim-1)))
    # Match OpenWAM's fp32 RGB interpolation and uint8 rounding before VAE.
    pixels = ((current.float()+1)*127.5).round().clamp(0,255)
    mixed = ((1-alpha)*pixels + alpha*pixels.roll(1,0)).round().clamp(0,255)
    mixed = mixed.div(127.5).sub(1).to(dtype=video.dtype)
    encoded = encode_video_latents(model, mixed, tiled=tiled,
        video_layout=sample.get("video_layout"), video_view_names=sample.get("video_view_names"))
    if encoded.shape != condition.shape or encoded.device != condition.device or encoded.dtype != condition.dtype:
        raise ValueError("Mixed condition latent shape/dtype/device differs from original")
    if not torch.isfinite(encoded).all():
        raise ValueError("Nonfinite RGBMixup condition latents")
    active = (weights > 0)[:,None,None,None,None]
    return torch.where(active, encoded, condition), weights

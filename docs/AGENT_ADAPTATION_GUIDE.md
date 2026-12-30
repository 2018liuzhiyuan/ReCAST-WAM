# ReCAST-WAM Agent Adaptation Guide

> **Purpose**: A concise, self-contained engineering specification enabling an AI coding agent (or human engineer) to integrate **ReCAST-WAM** ([arXiv:2612.46953](https://arxiv.org/abs/2612.46953)) cleanly into **any** World-Action Model (WAM) or video-conditioned robot policy backbone.

---

## 1. Before You Edit: 5-Question Architecture Audit

Read the target codebase to answer these five questions before writing any code:

1. **RGB Data Representation**: What is the shape, dtype, range, and layout of raw RGB clips in the training dataset?
   - PIL frame list `list[PIL.Image]` of length `T` (e.g., OpenWAM)
   - Tensor `[C=3, T, H, W]` in `[-1, 1]` (e.g., FastWAM)
   - Multi-view tensor `[V, T, 3, H, W]` in `[0, 1]` (e.g., InternW0-Delta)
2. **Condition vs. Target Encoding Point**: Where does the model encode RGB into latents (e.g., `prepare_inputs`, `build_inputs`, `frame_training_loss`)?
   - Identify the tensor holding **future video supervision targets** (e.g., `input_latents`) and the tensor/slice holding the **current visual condition** (e.g., `first_frame_latents` or `noisy_window[:, :, :1]`).
3. **Single-Frame Encoder Entrypoint**: How does the frozen video VAE (or visual encoder) encode a single frame `[B, 3, 1, H, W]` (or `[B, V, 3, 1, H, W]`)?
   - Reuse the **same frozen VAE weights**; do **not** instantiate a second VAE.
4. **Auxiliary Observation Streams & Masks**:
   - Does the backbone have a VLM / semantic encoder or memory frames (anchor/recent)? If so, apply the clip-consistent appearance chain (Color Jitter -> ClipAug -> Photo) synchronized with the video clip, and **do NOT apply RGB Mixup** to VLM or memory streams.
   - Which masks indicate frame-0 validity or camera validity (`video_mask`, `image_is_pad`, `video_spatial_valid_mask`)?
5. **Train vs. Eval Boundary**: Confirm how training, validation, and online inference are gated (`split == "train"`, `is_training_set`, `model.training` / `mot.training`, eval flag). **ReCAST-WAM must be a strict no-op outside training.**

---

## 2. Canonical Dataflow Contract

```text
Dataset Worker (TRAIN ONLY)
──────────────────────────────────────────────────────────
Raw RGB clip X_i (all views & frames)
  │
  ├── (optional) Color Jitter          [1 draw shared across T]
  ├── ClipAug                          [1 draw shared across T]
  └── RandAugment-Photo                [1 draw shared across T]
  │
  ▼
Augmented anchor clip X_bar_i  (actions U_i, proprio p_i, prompt l_i, masks m_i UNCHANGED)

Training Step (TRAIN ONLY, inside trainer / loss)
──────────────────────────────────────────────────────────
                X_bar_i (batch size B)
                  │
       ┌──────────┴───────────────────────────┐
       │                                      │
  [1] Native full-clip VAE encode        [2] Extract frame t=0 (X_bar_{i,0})
       │                                      │
  input_latents (clean Z_i^+)            Cyclic donor: d(i) = (i - 1) mod B [roll(1)]
  original condition c_i                 alpha_i ~ U(0.0, 0.4)  (0 if B==1 or invalid)
  actions, proprio, masks                x_tilde_{i,0} = round((1-alpha_i)*x_i + alpha_i*x_{d(i)})
       │                                      │
       │                                 [3] Separate single-frame VAE encode (SAME frozen VAE)
       │                                      │
       │                                 c_tilde_i = E_current(x_tilde_{i,0})
       │                                      │
       └──────────┬───────────────────────────┘
                  │  Replace ONLY current condition (where alpha_i > 0)
                  ▼
  Forward / flow-matching / diffusion loss with:
    - perturbed condition:  c_tilde_i
    - clean future targets: Z_i^+  (from untouched X_bar_i)
    - anchor labels:        U_i, p_i, l_i, m_i
```

---

## 3. Minimal Reference Implementation (Backbone-Agnostic)

### 3.1 Clip-Consistent Appearance Chain (Dataset Side)

Implement three composable, independently toggleable transforms executed in fixed order:

1. **Color Jitter** (`brightness=0.2, contrast=0.2, saturation=0.2, hue=0.0`): sample factors once per clip, apply identically to every frame `t in 0..T-1`.
2. **ClipAug** (`p=0.8`, group drawn from `("corrupt_only", "color_only", "both")`):
   - If `color_only` or `both`: random-order brightness (`0.1`), contrast (`0.1`), saturation (`0.1`), hue (`0.02`), then gamma (`[0.9, 1.1]`), then exposure (`[-0.1, 0.1]` EV).
   - If `corrupt_only` or `both`: additive Gaussian noise (`std=0.01`) sampled as `(1, C, H, W)` and broadcast across all `T` frames.
   - Always (when enabled): aspect-preserving resized crop (`crop_scale=[0.95, 1.0]`, bilinear + antialias) and rotation (`±3.0°`, bilinear, `fill=0.5`), using the same crop box and angle across all `T` frames.
   - Clamp to `[0, 1]`.
3. **RandAugment-Photo** (`p=1.0`, `timm` `rand-m5-n2-p0.5` restricted to `["AutoContrast", "Equalize", "SharpnessIncreasing", "PosterizeIncreasing", "SolarizeIncreasing"]`):
   - Save `(random, numpy, torch)` RNG state before frame 0; reset to the saved state before every frame `t = 0..T-1`; after the loop restore the post-frame-0 RNG state so randomness is consumed once per clip regardless of `T`.

> **Multi-resolution note (VLM + Video)**: If your backbone feeds different spatial resolutions to a VLM branch and a video branch (like InternW0-Delta), replay the same per-sample seed across branches, use a local generator for resolution-dependent Gaussian noise so noise draws do not shift downstream crop/rotation draws, and sample normalized crop offsets rounded per resolution.

### 3.2 Current-Frame RGB Mixup + Separate Condition Encode (Model/Trainer Side)

```python
@torch.no_grad()
def recast_mix_current_frame(
    current_rgb: torch.Tensor,   # [B, 3, H, W] (or [B, V, 3, H, W]) float in [-1, 1]
    valid_frame0: torch.Tensor,  # [B] bool (True if sample i has valid current frame)
    *,
    alpha_min: float = 0.0,
    alpha_max: float = 0.4,
    generator: torch.Generator | None = None,
    spatial_mask: torch.Tensor | None = None,  # optional [B, ...] bool camera-slot mask
) -> tuple[torch.Tensor, torch.Tensor]:
    B = current_rgb.shape[0]
    alpha = torch.empty(B, dtype=torch.float32).uniform_(alpha_min, alpha_max, generator=generator)
    pair_valid = valid_frame0.cpu() & valid_frame0.cpu().roll(1, dims=0)
    if spatial_mask is not None:
        flat = spatial_mask.cpu().bool().flatten(1)
        pair_valid &= (flat == flat.roll(1, dims=0)).all(dim=1)
    alpha.masked_fill_(~pair_valid, 0.0)
    if B == 1:
        alpha.zero_()

    # FP32 interpolation with uint8 rounding to match pixel-space quantization
    pixels = ((current_rgb.float() + 1.0) * 127.5).round().clamp(0, 255)
    donor = pixels.roll(1, dims=0)
    w = alpha.to(device=pixels.device).reshape(B, *([1] * (pixels.ndim - 1)))
    mixed = ((1.0 - w) * pixels + w * donor).round().clamp(0, 255)
    mixed = (mixed / 127.5 - 1.0).to(dtype=current_rgb.dtype)
    active = (alpha > 0).to(device=pixels.device).reshape(B, *([1] * (pixels.ndim - 1)))
    return torch.where(active, mixed, current_rgb), alpha
```

Then inside the training step:
```python
# 1. Encode the UNTOUCHED augmented clip first -> clean future targets Z_i^+
inputs = encode_full_clip(batch)
reference_cond = inputs["current_condition_latents"]  # e.g. first_frame_latents or input_latents[:, :, :1]

# 2. Mix current RGB only and separately encode with the SAME frozen VAE
mixed_x0, alpha = recast_mix_current_frame(current_rgb, valid_frame0, ...)
if bool((alpha > 0).any()):
    mixed_cond = encode_single_frame_with_same_vae(mixed_x0)
    active = (alpha > 0).to(device=reference_cond.device).view(B, 1, 1, 1, 1)
    inputs["current_condition_latents"] = torch.where(active, mixed_cond.to(reference_cond.dtype), reference_cond)
```

---

## 4. Eight Non-Negotiable Invariants (Common Bugs to Avoid)

| # | Invariant | Why It Matters |
| --- | --- | --- |
| 1 | **Encode full clip BEFORE mixing frame 0** | Mixing frame 0 before a causal 3D VAE leaks donor features into future latent targets $Z_i^+$. |
| 2 | **Never modify `input_latents[:, :, 1:]`, `actions`, `proprio`, `prompt`, or `masks`** | ReCAST-WAM retains the anchor trajectory as the sole supervision target. |
| 3 | **Keep VLM & memory frames unmixed** | For dual-stream WAMs (like InternW0-Delta), apply Color Jitter/ClipAug/Photo to VLM/memory, but keep donor RGB out of VLM and memory latents. |
| 4 | **`B == 1` must be identity (`alpha == 0`)** | `roll(1)` on a 1-sample batch pairs a sample with itself; short-circuit to identity so smoke tests and tiny batches stay clean. |
| 5 | **Check validity of BOTH anchor and donor** | `valid & valid.roll(1)` prevents mixing padded frames or mismatched camera layouts. |
| 6 | **Isolate RNG streams** | Use a local CPU `torch.Generator` seeded from `(seed, rank, epoch, step)` (or `fork_rng`) so ReCAST never perturbs diffusion noise or timestep sampling. |
| 7 | **Strict train-only gating** | Validation loss (`evaluate()`), rollout evaluation, and online deployment must never run ClipAug, PhotoAug, or RGB Mixup. |
| 8 | **Disable BF16 autocast during pixel ops** | Run image transforms and mixup interpolation in FP32 with `[0, 255]` `uint8` rounding before casting to the VAE's compute dtype. |

---

## 5. Reference Blueprints Across Three Backbones in This Repository

Use these three branches in this repository as concrete minimal templates:

| Branch | Backbone Style | Dataset Augmentation Hook | Separate-VAE Mixup Hook | Config Toggles |
| --- | --- | --- | --- | --- |
| **`main`** | **OpenWAM** (PIL frame list, Wan2.2 TI2V DualSystem) | `openwam/dataloader/transforms/{video,photo_aug}.py` -> `openwam/dataloader/robotwin.py` | `openwam/train/recast_mixup.py` called right after `architecture.prepare_inputs(batch)` in `openwam/train/openwam_trainer.py:compute_loss` | `dataloader.{color_jitter,augmentation,photo_augmentation}.enabled`, `training.recast_mixup.enabled` |
| **`FastWAM`** | **FastWAM** (FP32 `[C,T,H,W]` in `[-1,1]`, Wan2.2 MoT) | `src/fastwam/datasets/recast_augmentation.py` -> `RobotVideoDataset.__getitem__` | `src/fastwam/recast_mixup.py` called right after `self.build_inputs(sample)` in `FastWAM.training_loss`; guarded in `Wan22Trainer.evaluate` | `data.train.recast_augmentation.*`, `model.recast_mixup.enabled` |
| **`InternW0-Delta`** | **InternW0-Delta** (Multi-view `[V,T,3,H,W]` + VLM + Memory + Future-Delta) | `src/wam/datasets/lerobot/rgb_augmentation.py` (+ optional `gpu_rgb.py`) -> `OpenWAMAugmentedRobotVideoDataset` | `src/wam/training/rgb_mixup.py` called in `src/wam/training/losses.py:frame_training_loss`, replacing `noisy_window[:, :, :1]` only | `data.train.image_{color_jitter,clip_augmentation,photo_augmentation}.enabled`, `model.rgb_mixup.enabled` |

---

## 6. Mandatory CPU Verification Checklist for Agents

Before considering a new backbone adaptation complete, write and run a fast CPU-only pytest suite verifying all 6 properties:

1. **Temporal consistency**: On a constant-color or identical-frame clip `[T, 3, H, W]`, Color Jitter, ClipAug, and RandAugment-Photo produce identical pixel tensors across all `t = 0..T-1`.
2. **Future-target isolation**: With a deterministic stub VAE, `input_latents` (all future target frames) are **bit-for-bit identical** with `recast_mixup.enabled=true` vs `false`, while `first_frame_latents` (current condition) changes whenever `alpha > 0`.
3. **Label/state invariance**: `actions`, `proprio`, `prompt`/`context`, and all validity masks are unchanged by ReCAST-WAM.
4. **Edge cases**: `B == 1` returns `alpha == 0` and exact untouched condition; invalid frame 0 (`valid[i] == False`) sets both `alpha[i] == 0` and `alpha[(i + 1) % B] == 0`.
5. **Eval/inference invariance**: Calling the dataset on validation split or calling the model in `eval()` mode is a bit-for-bit no-op.
6. **Clean config & zero hardcoded paths**: No machine-specific absolute paths; all data/checkpoint/output paths default to relative paths or environment variables.


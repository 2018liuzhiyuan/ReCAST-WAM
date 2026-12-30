# ReCAST-WAM RGB Augmentation on InternW0-Delta

This branch integrates **ReCAST-WAM** (*Rethinking Conditioning and Supervision Targets for Robust World-Action Modeling*, [arXiv:2612.46953](https://arxiv.org/abs/2612.46953)) into InternW0-Delta.

## Data Path

Raw RGB frames arrive as `[V, T, 3, H, W]` float tensors in `[0, 1]`. During training, clip-consistent transforms run in fixed order:

`Color Jitter -> ClipAug -> RandAugment-Photo -> native domain/camera transforms`

Random parameters are shared across all episode frames (anchor, recent, current, future) and VLM current images for each sample.

After full-window VAE encoding computes clean future video targets, **current-observation RGB Mixup** (`src/wam/training/rgb_mixup.py`) pairs each sample in the local microbatch with cyclic donor `roll(1)`, draws one per-sample weight `alpha ~ U(0.0, 0.4)` shared across all views, performs FP32 pixel interpolation with uint8 rounding, and separately encodes the mixed current frame through the same frozen VAE. Only the video expert's current condition latent (`noisy_window[:, :, :1]`) is replaced; future video targets, future-delta targets, actions, proprioception, masks, memory frames, and VLM inputs remain anchored to the original sample.

## Switches

All ReCAST-WAM components can be toggled independently via Hydra CLI overrides:

```bash
bash run.sh robotwin data.train.image_color_jitter.enabled=false
bash run.sh robotwin data.train.image_clip_augmentation.enabled=false
bash run.sh robotwin data.train.image_photo_augmentation.enabled=false
bash run.sh robotwin model.rgb_mixup.enabled=false
```

Optional rank-side GPU RGB augmentation (`src/wam/training/gpu_rgb.py`) can be enabled via:

```bash
bash run.sh robotwin data.train.gpu_rgb_augmentation=true
```

Optional batched VAE encoding (accelerating both full-window and single-frame RGBMixup encoding) can be enabled via:

```bash
bash run.sh robotwin vae_encode_batch_size=8
```

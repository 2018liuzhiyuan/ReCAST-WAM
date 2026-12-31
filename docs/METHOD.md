# ReCAST-WAM: Method & Hyperparameters

> **ReCAST-WAM: Rethinking Conditioning and Supervision Targets for Robust World-Action Modeling**  
> Shubin Chen\*¹, Zhiyuan Liu\*¹, Zhihao Zhan¹, Jianhao Lai¹, Guangrun Wang†¹,²  
> ¹HCP Lab, Sun Yat-sen University &nbsp;·&nbsp; ²X-Era AI Lab  
> Paper: [arXiv:2612.46953](https://arxiv.org/abs/2612.46953)

---

## 1. Core Idea

World-Action Models (WAMs) jointly predict future visual trajectories and robot action chunks from a current visual observation. When adapted on clean demonstrations, WAM policies often degrade sharply under visual scene shifts (clutter, novel backgrounds, lighting, and height changes).

Applying standard online visual augmentation naively to a WAM with a **shared causal video tokenizer (3D VAE)** introduces two failure modes:

1. ❌ **Future-target contamination**: mixing a donor clip across all frames pollutes the future video supervision targets with unrelated scenes.
2. ❌ **Causal feature leakage**: replacing frame `t = 0` with a mixed image *before* encoding the full clip allows temporal convolutions in the causal VAE to leak donor features into future latent targets (up to **20.99%** shift under single-pass encoding vs. **0.00%** under separate encoding).

**ReCAST-WAM** decouples conditioning from supervision targets with **zero extra trainable parameters**, **zero auxiliary losses**, and **zero test-time overhead**:

1. **Clip-consistent anchor appearance transform**: sample one set of transform parameters per clip and replay it across all `T` frames of the anchor clip `x`, preserving temporal consistency for future video supervision.
2. **Anchor-dominant current-observation mixing**: mix *only* the current observation frame (`t = 0`) with the **preceding sample in the local micro-batch** (`d(i) = (i - 1) mod B`), sharing one scalar weight α across all pixels and camera views so the anchor retains at least 60% weight everywhere:

$$
\tilde{x}_{i,0} = (1 - \alpha_i)\,x_{i,0} + \alpha_i\,x_{d(i),0}, \qquad d(i) = (i - 1) \bmod B, \qquad \alpha_i \sim \mathcal{U}(0, 0.4)
$$

3. **Separate encoding of conditions and targets**: encode the untouched augmented anchor clip `x` (`0:T-1`) first to obtain clean future video supervision targets, then independently encode the single mixed current frame through the **same frozen VAE** to obtain the perturbed condition:

$$
Z_i = E_{\mathrm{VAE}}(x_{i,0:T-1}), \qquad Z_i^+ = Z_{i,\,1:}, \qquad \tilde{c}_i = E_{\mathrm{VAE}}(\tilde{x}_{i,0})
$$

Only the current condition latent (`latents[:, :, 0:1]`) is replaced by the perturbed condition. Future video targets, actions, proprioception, language instructions, and all validity masks remain strictly anchored to sample `i`.

---

## 2. Exact Augmentation Chain & Default Hyperparameters

All transforms run during **training only** and are disabled during validation and deployment.

### Execution Order

```text
Raw RGB clip
  -> [1] Color Jitter (optional, clip-consistent across T)
  -> [2] ClipAug (clip-consistent across T)
  -> [3] RandAugment-Photo (clip-consistent across T)
  -> Augmented anchor clip x_{i, 0:T-1}
        ├──> Full-clip VAE encode -> Z_i -> slice [1:] -> future video targets Z_i^+ (UNMIXED)
        └──> Mix frame t=0 with preceding micro-batch sample (alpha ~ U[0, 0.4])
               -> Separate single-frame VAE encode -> perturbed condition c_tilde_i
```

### Default Hyperparameters

| Stage | Parameter | Default Value |
| --- | --- | --- |
| **Color Jitter** | `brightness`, `contrast`, `saturation`, `hue` | `0.2`, `0.2`, `0.2`, `0.0` |
| **ClipAug** | `p` (clip probability) | `0.8` |
| | `augment_types` | `("corrupt_only", "color_only", "both")` |
| | `brightness`, `contrast`, `saturation`, `hue` | `0.1`, `0.1`, `0.1`, `0.02` |
| | `gamma_range` | `[0.9, 1.1]` |
| | `exposure_ev_range` | `[-0.1, 0.1]` |
| | `gaussian_noise_std` (shared across `T`) | `0.01` |
| | `crop_scale` (aspect-preserving, shared across `T`) | `[0.95, 1.0]` |
| | `rotation_degrees`, `rotation_fill` | `3.0`, `0.5` |
| **RandAugment-Photo** | `p`, `policy` | `1.0`, `"rand-m5-n2-p0.5"` (`timm==1.0.29`) |
| | `operations` | `AutoContrast`, `Equalize`, `SharpnessIncreasing`, `PosterizeIncreasing`, `SolarizeIncreasing` |
| **Current-Frame RGB Mixup** | `donor` | Preceding sample in local micro-batch (`d(i) = (i - 1) mod B`) |
| | `alpha_min`, `alpha_max` | `0.0`, `0.4` (`Uniform`) |
| | Arithmetic | FP32 interpolation + `uint8` rounding (`[0, 255]`) |
| | Edge cases | `B == 1` or invalid current/donor frame → `alpha = 0` (identity) |

---

## 3. Summary of Main Paper Results

### RoboTwin 2.0 (Trained on Clean-50 only, evaluated on 50 tasks Clean & Random)

| Backbone | Variant | Clean→Clean (%) | Clean→Random (%) | Average (%) |
| --- | --- | ---: | ---: | ---: |
| **Fast-WAM** (`FastWAM`) | Baseline (reproduced) | 71.84 | 4.20 | 38.02 |
| **Fast-WAM** (`FastWAM`) | **+ ReCAST-WAM (ours)** | 79.84 (+8.00) | **55.28** (+51.08) | 67.56 (+29.54) |
| **OpenWAM-α** (`main`) | Baseline (reproduced) | 88.44 | 48.78 | 68.61 |
| **OpenWAM-α** (`main`) | **+ ReCAST-WAM (ours)** | 86.08 (-2.36) | **71.90** (+23.12) | 78.99 (+10.38) |
| **InternW0-Δ** (`InternW0-Delta`) | Baseline (official ckpt) | 90.18 | 72.50 | 81.34 |
| **InternW0-Δ** (`InternW0-Delta`) | **+ ReCAST-WAM (ours)** | **92.14** (+1.96) | **80.88** (+8.38) | **86.51** (+5.17) |

> **Evaluation Environment Note**: All RoboTwin 2.0 simulation results reported in this paper are evaluated on the official [RoboTwin 2.0 Stable Release (`release`)](https://github.com/RoboTwin-Platform/RoboTwin/releases/tag/release), rather than the newer XPolicyLab evaluation version.

### Real-World Evaluation (Dual-Piper & Franka, 10 Rollouts / Setting)

| Platform & Metric | Method | Task 1 (Easy / Hard) | Task 2 (Easy / Hard) |
| --- | --- | :---: | :---: |
| **Dual-Piper** (Mouse / Trash; Process / Accuracy %) | OpenWAM | 100/100 · 50/50 | 92/80 · 64/20 |
| | π₀.₅ | 80/80 · 70/70 | 84/50 · 88/60 |
| | **ReCAST-WAM (ours)** | **100/100 · 90/90** | **96/80 · 90/60** |
| **Franka** (Pick daikon / Stack cube; Accuracy %) | OpenWAM | 80 · 60 | 20 · 0 |
| | π₀.₅ | 80 · **80** | 40 · 50 |
| | **ReCAST-WAM (ours)** | **90 · 80** | **60 · 70** |

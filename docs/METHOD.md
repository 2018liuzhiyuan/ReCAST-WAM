# ReCAST-WAM: Method & Hyperparameters

> **ReCAST-WAM: Rethinking Conditioning and Supervision Targets for Robust World-Action Modeling**
> Shubin Chen\*¹, Zhiyuan Liu\*¹, Zhihao Zhan¹, Jianhao Lai¹, Guangrun Wang†¹,²  
> ¹HCP Lab, Sun Yat-sen University &nbsp;·&nbsp; ²X-Era AI Lab
> Paper: [arXiv:2612.46953](https://arxiv.org/abs/2612.46953)

---

## 1. Core Idea

World-Action Models (WAMs) jointly predict future visual trajectories and robot action chunks from a current visual observation. When adapted on clean demonstrations, WAM policies often degrade sharply under visual scene shifts (clutter, novel backgrounds, lighting, and height changes).

Applying standard online visual augmentation naively to a WAM with a **shared causal video tokenizer (3D VAE)** introduces two failure modes:
1. **Future-target contamination**: mixing a donor clip across all frames pollutes the future video supervision targets with unrelated scenes.
2. **Causal feature leakage**: replacing frame $t=0$ with a mixed image *before* encoding the full clip allows temporal convolutions in the causal VAE to leak donor features into future latent targets $Z_i^+$ (up to `20.99%` shift under single-pass encoding vs. `0.00%` under separate encoding).

**ReCAST-WAM** decouples conditioning from supervision targets with zero extra trainable parameters, zero auxiliary losses, and zero inference overhead:

1. **Clip-consistent anchor appearance transform** ($\bar{X}_i = \mathcal{T}_{\omega_i}(X_i)$): sample one set of transform parameters $\omega_i$ per clip and replay it across all $T$ frames so temporal consistency is preserved. The transformed clip $\bar{X}_i$ provides the clean future supervision targets.
2. **Anchor-dominant current-observation mixing**: mix *only* the current observation frame ($t=0$) with a cyclic in-batch cross-scene donor $d(i) = (i - 1) \bmod B$:
   $$\alpha_i \sim \mathcal{U}(0, 0.4), \qquad \tilde{x}_{i,0} = (1 - \alpha_i)\,\bar{x}_{i,0} + \alpha_i\,\bar{x}_{d(i),0}.$$
   A single scalar $\alpha_i$ is shared across all pixels and camera views so the anchor retains at least 60% weight everywhere.
3. **Separate encoding of conditions and targets**: encode the untouched augmented clip $\bar{X}_i$ first to obtain future video supervision targets $Z_i^+$, then independently encode the single mixed current frame $\tilde{x}_{i,0}$ through the **same frozen VAE** to obtain the perturbed condition $\tilde{c}_i$:
   $$Z_i^+ = \mathcal{S}_+\!\left(E_{\mathrm{video}}(\bar{X}_i)\right), \qquad \tilde{c}_i = E_{\mathrm{current}}(\tilde{x}_{i,0}).$$
   Only the current condition latent is replaced. Actions $U_i$, proprioception $p_i$, language instructions $\ell_i$, future video targets $Z_i^+$, and all validity masks $m_i$ remain strictly anchored to sample $i$.

---

## 2. Exact Augmentation Chain & Default Hyperparameters

All transforms run during **training only** and are disabled during validation and deployment.

### Execution Order

```text
Raw RGB clip X_i
  -> [1] Color Jitter (optional, clip-consistent)
  -> [2] ClipAug (clip-consistent)
  -> [3] RandAugment-Photo (clip-consistent)
  -> Augmented anchor clip X_bar_i
        ├──> Full-clip VAE encode -> future video targets Z_i^+  (UNMIXED)
        └──> Frame-0 cyclic roll(1) RGB mixup (alpha ~ U[0, 0.4])
               -> Separate single-frame VAE encode -> condition c_tilde_i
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
| | `gaussian_noise_std` (shared across $T$) | `0.01` |
| | `crop_scale` (aspect-preserving, shared across $T$) | `[0.95, 1.0]` |
| | `rotation_degrees`, `rotation_fill` | `3.0`, `0.5` |
| **RandAugment-Photo** | `p`, `policy` | `1.0`, `"rand-m5-n2-p0.5"` (`timm==1.0.29`) |
| | `operations` | `AutoContrast`, `Equalize`, `SharpnessIncreasing`, `PosterizeIncreasing`, `SolarizeIncreasing` |
| **Current-Frame RGB Mixup** | `donor` | Cyclic microbatch shift `d(i) = (i - 1) mod B` (`roll(1)`) |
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
| **OpenWAM-$\alpha$** (`main`) | Baseline (reproduced) | 88.44 | 48.78 | 68.61 |
| **OpenWAM-$\alpha$** (`main`) | **+ ReCAST-WAM (ours)** | 86.08 (-2.36) | **71.90** (+23.12) | 78.99 (+10.38) |
| **InternW0-$\Delta$** (`InternW0-Delta`) | Baseline (official ckpt) | 90.18 | 72.50 | 81.34 |
| **InternW0-$\Delta$** (`InternW0-Delta`) | **+ ReCAST-WAM (ours)** | **92.14** (+1.96) | **80.88** (+8.38) | **86.51** (+5.17) |

### Real-World Evaluation (Dual-Piper & Franka, 10 Rollouts / Setting)

| Platform & Metric | Method | Task 1 (Easy / Hard) | Task 2 (Easy / Hard) |
| --- | --- | :---: | :---: |
| **Dual-Piper** (Mouse / Trash; Process / Accuracy %) | OpenWAM | 100/100 · 50/50 | 92/80 · 64/20 |
| | $\pi_{0.5}$ | 80/80 · 70/70 | 84/50 · 88/60 |
| | **ReCAST-WAM (ours)** | **100/100 · 90/90** | **96/80 · 90/60** |
| **Franka** (Pick daikon / Stack cube; Accuracy %) | OpenWAM | 80 · 60 | 20 · 0 |
| | $\pi_{0.5}$ | 80 · **80** | 40 · 50 |
| | **ReCAST-WAM (ours)** | **90 · 80** | **60 · 70** |

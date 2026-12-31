<div align="center">

<h1>ReCAST-WAM: Rethinking Conditioning and Supervision Targets<br>for Robust World-Action Modeling</h1>

<p><strong><em>Perturb the Present. Preserve the Future.</em></strong></p>

<p>
  <strong>English</strong> &nbsp;|&nbsp; <a href="README_zh.md">中文</a>
</p>

<p>
  <a href="https://arxiv.org/abs/2612.46953"><img src="https://img.shields.io/badge/arXiv-2612.46953-b31b1b?style=flat&logo=arxiv" alt="arXiv"></a>
  <a href="docs/METHOD.md"><img src="https://img.shields.io/badge/Docs-Method%20%26%20Recipe-2563eb?style=flat&logo=readthedocs&logoColor=white" alt="Method"></a>
  <a href="docs/AGENT_ADAPTATION_GUIDE.md"><img src="https://img.shields.io/badge/Agents-Adaptation%20Guide-16a34a?style=flat&logo=probot&logoColor=white" alt="Agent Guide"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MITNC--1.0-red?style=flat" alt="License"></a>
</p>

<p>
  <a href="mailto:chenshb26@mail2.sysu.edu.cn">Shubin Chen</a><sup>1,*</sup>,
  <a href="mailto:liuzhy273@mail2.sysu.edu.cn">Zhiyuan Liu</a><sup>1,*</sup>,
  Zhihao Zhan<sup>1</sup>,
  Jianhao Lai<sup>1</sup>,
  <a href="mailto:wanggrun@gmail.com">Guangrun Wang</a><sup>1,2,†</sup>
</p>

<p>
  <sup>1</sup><strong>HCP Lab, Sun Yat-sen University</strong> &nbsp;&nbsp;
  <sup>2</sup><strong>X-Era AI Lab</strong><br>
  <sub><sup>*</sup>Equal contribution &nbsp;·&nbsp; <sup>†</sup>Corresponding author</sub>
</p>

<p>
  <img src="assets/teaser.png" width="100%" alt="ReCAST-WAM: condition-only mixing, scene-shift robustness, real-world evaluation, and cross-backbone generalization">
</p>

</div>

> **TL;DR** — A **zero-parameter, zero-inference-cost** plug-and-play training recipe that makes World-Action Models (WAMs) resilient to severe visual clutter: **perturb only the current observation (t=0)** while keeping **future video and action targets strictly clean**.

On 50-task **RoboTwin 2.0** (`Clean→Random`, trained on Clean-50 only), ReCAST-WAM transfers out-of-the-box across three distinct WAM backbones:

| Backbone | Clean→Random (Base → ReCAST) | Gain | Highlights |
| :--- | :---: | :---: | :--- |
| **Fast-WAM** | `4.20%` → **`55.28%`** | **`+51.08%`** | Clean `79.84%` (+8.00%) |
| **OpenWAM-α** | `48.78%` → **`71.90%`** | **`+23.12%`** | Average `78.99%` (+10.38%) |
| **InternW0-Δ** | `72.50%` → **`80.88%`** | **`+8.38%`** | Clean `92.14%` · Avg `86.51%` |

---

## 🔥 News

- **[2026/12]** 🚀 Official clean codebase released for all three backbones ([`main`](../../tree/main) / [`FastWAM`](../../tree/FastWAM) / [`InternW0-Delta`](../../tree/InternW0-Delta)), plus an **[Agent Adaptation Guide](docs/AGENT_ADAPTATION_GUIDE.md)** for fast integration into any WAM/VLA backbone.
- **[2026/12]** 📄 Paper released on arXiv: [arXiv:2612.46953](https://arxiv.org/abs/2612.46953).

---

## 💡 Why ReCAST-WAM?

WAMs fine-tuned on clean demos often collapse when table clutter, backgrounds, or lighting change—yet naive online augmentation breaks under a **shared causal 3D video VAE**:

- ❌ **Mix the whole clip** → pollutes future video supervision targets with irrelevant donor clutter.
- ❌ **Mix frame t=0 before full-clip encoding** → causal temporal convolutions leak donor features into future latents (up to **20.99%** latent shift).
- ✅ **ReCAST-WAM** → replay clip-consistent appearance transforms across the anchor clip, encode it untouched for **donor-free future targets** (**0.00%** leakage), then mix *only* frame t=0 with the preceding sample in the local micro-batch (α ~ U(0, 0.4)) and encode it separately through the **same frozen VAE**.

### Core Formulation

Given a clip-consistent augmented anchor clip of `T` frames, ReCAST-WAM mixes **only the current frame** (`t = 0`) with the **preceding sample in the local micro-batch** and encodes the perturbed condition and clean future targets **separately** through the same frozen video VAE:

$$
\tilde{x}_{i,0} = (1 - \alpha_i)\,\bar{x}_{i,0} + \alpha_i\,\bar{x}_{d(i),0}, \qquad d(i) = (i - 1) \bmod B, \qquad \alpha_i \sim \mathcal{U}(0, 0.4)
$$

$$
Z_i^+ = \mathcal{S}_+\!\left(E_{\mathrm{video}}(\bar{X}_i)\right), \qquad \tilde{c}_i = E_{\mathrm{current}}(\tilde{x}_{i,0})
$$

The entire mechanism fits in ~10 lines of training-loop code—with **zero extra parameters**, **+4.75 dB PSNR** sharper robot-arm forecasting, and **zero test-time overhead**:

```python
# Dataset worker (train only): Color Jitter -> ClipAug -> RandAugment-Photo (shared across T)

# Training step (openwam/train/openwam_trainer.py):
# 1. Encode the UNTOUCHED augmented clip first -> strictly donor-free future targets Z_i^+
inputs = self.architecture.prepare_inputs(batch)

# 2. Mix ONLY current frame (t=0) with the preceding sample in the micro-batch, alpha ~ U(0.0, 0.4),
#    and separately encode with the SAME frozen VAE -> replaces ONLY first_frame_latents
weights = coefficient_batch(
    batch, seed=self._run_seed, identity=(self._rank, epoch, batch_idx), alpha_min=0.0, alpha_max=0.4
)
inputs, recast_metrics = replace_rgb_condition(self.architecture, inputs, batch, weights)
```

---

## 🌿 Backbone Branches

Each branch builds cleanly on top of its official upstream repo with only the main ReCAST-WAM recipe integrated:

| Branch | Backbone | Upstream Base | Key ReCAST-WAM Modules |
| --- | --- | --- | --- |
| [**`main`**](../../tree/main) *(default)* | **OpenWAM-α** | [OpenWAM-Official/OpenWAM](https://github.com/OpenWAM-Official/OpenWAM) (`1dcaeea`) | `openwam/dataloader/transforms/{video,photo_aug}.py`, `openwam/train/recast_mixup.py`, `configs/recast_robotwin.yaml` |
| [**`FastWAM`**](../../tree/FastWAM) | **Fast-WAM** | [yuantianyuan01/FastWAM](https://github.com/yuantianyuan01/FastWAM) (`7faa711`) | `src/fastwam/datasets/recast_augmentation.py`, `src/fastwam/recast_mixup.py`, `configs/task/robotwin_recast.yaml` |
| [**`InternW0-Delta`**](../../tree/InternW0-Delta) | **InternW0-Δ** | [InternRobotics/InternW0-Delta](https://github.com/InternRobotics/InternW0-Delta) (`90801ba`) | `src/wam/datasets/lerobot/rgb_augmentation.py`, `src/wam/training/{rgb_mixup,gpu_rgb}.py`, `configs/task/robotwin.yaml` |

```bash
# Switch between integrated WAM backbones:
git checkout main             # OpenWAM-alpha (+ docs/)
git checkout FastWAM          # Fast-WAM
git checkout InternW0-Delta   # InternW0-Delta
```

---

## 🤖 Adapt to Any Backbone (Humans & AI Agents)

We maintain two concise, standalone reference documents in [`docs/`](docs/):

- **[`docs/METHOD.md`](docs/METHOD.md)** — Mathematical formulation, exact transform sequence, default hyperparameters, and benchmark tables.
- **[`docs/AGENT_ADAPTATION_GUIDE.md`](docs/AGENT_ADAPTATION_GUIDE.md)** — Actionable SOP engineered for **AI coding agents** (Codex, Cursor, Antigravity, etc.) covering architecture discovery, tensor contracts, copy-ready pseudocode, **8 non-negotiable invariants**, cross-backbone file maps, and a CPU verification checklist.

> **Tip for AI coding agents**: point your agent directly at `docs/AGENT_ADAPTATION_GUIDE.md`:
> ```text
> Read docs/METHOD.md and docs/AGENT_ADAPTATION_GUIDE.md, then integrate ReCAST-WAM cleanly into <your-backbone> while preserving all 8 invariants and verifying temporal consistency and future-target isolation on CPU tensors.
> ```

---

## 🚀 Quick Start (`main` Branch — OpenWAM)

### 1. Installation

Requires Python ≥ 3.10 and PyTorch ≥ 2.7.1 (`timm==1.0.29` is recommended for exact RandAugment-Photo parity):

```bash
conda create -n recast-wam python=3.10 -y
conda activate recast-wam

# Install PyTorch matching your CUDA version (e.g., CUDA 12.8)
pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu128

# Install OpenWAM + ReCAST-WAM in editable mode
pip install -e .
pip install timm==1.0.29
```

### 2. Data & Environment Variables

All paths default to relative directories and can be overridden via environment variables or Hydra CLI arguments:

| Variable | Default | Description |
| --- | --- | --- |
| `RECAST_ROBOTWIN_DATA_DIR` | `./data/robotwin` | RoboTwin 2.0 dataset root (`{embodiment}_clean_50`) |
| `RECAST_OUTPUT_DIR` | `./outputs/recast_openwam_robotwin` | Output directory for checkpoints and logs |
| `NUM_GPUS` | `8` | GPUs per node for `torchrun` |

### 3. Training

**Full ReCAST-WAM recipe** (`Color Jitter → ClipAug → RandAugment-Photo → Current-Frame RGB Mixup`):

```bash
export RECAST_ROBOTWIN_DATA_DIR=/path/to/robotwin_dataset
export RECAST_OUTPUT_DIR=./outputs/recast_openwam_robotwin
export NUM_GPUS=8

bash scripts/train_recast_robotwin.sh
```

Or run `scripts/train.py` directly with explicit Hydra toggles:

```bash
torchrun --standalone --nproc_per_node=8 scripts/train.py \
  --config-name recast_robotwin \
  dataloader.dataset_dir=/path/to/robotwin_dataset \
  dataloader.color_jitter.enabled=true \
  dataloader.augmentation.enabled=true \
  dataloader.photo_augmentation.enabled=true \
  training.recast_mixup.enabled=true \
  training.recast_mixup.alpha_min=0.0 \
  training.recast_mixup.alpha_max=0.4
```

**Matched baseline** (disable ReCAST-WAM switches):

```bash
torchrun --standalone --nproc_per_node=8 scripts/train.py \
  --config-name recast_robotwin \
  dataloader.augmentation.enabled=false \
  dataloader.photo_augmentation.enabled=false \
  training.recast_mixup.enabled=false
```

### 4. Evaluation & Deployment

ReCAST-WAM is strictly **training-only** and introduces **zero inference changes**. Use OpenWAM's native evaluation and policy server (`benchmarks/robotwin/` and `scripts/deploy.sh`) directly on any trained checkpoint.

---

## 📊 Main Results

### RoboTwin 2.0 (50 Tasks, Clean-50 Adaptation Only)

| Backbone | Method | Clean→Clean (%) | Clean→Random (%) | Average (%) |
| --- | --- | ---: | ---: | ---: |
| **Fast-WAM** ([`FastWAM`](../../tree/FastWAM)) | Baseline (reproduced) | 71.84 | 4.20 | 38.02 |
| **Fast-WAM** ([`FastWAM`](../../tree/FastWAM)) | **+ ReCAST-WAM (ours)** | 79.84 *(+8.00)* | **55.28** *(+51.08)* | 67.56 *(+29.54)* |
| **OpenWAM-α** ([`main`](../../tree/main)) | Baseline (reproduced) | 88.44 | 48.78 | 68.61 |
| **OpenWAM-α** ([`main`](../../tree/main)) | **+ ReCAST-WAM (ours)** | 86.08 *(-2.36)* | **71.90** *(+23.12)* | 78.99 *(+10.38)* |
| **InternW0-Δ** ([`InternW0-Delta`](../../tree/InternW0-Delta)) | Baseline (official ckpt) | 90.18 | 72.50 | 81.34 |
| **InternW0-Δ** ([`InternW0-Delta`](../../tree/InternW0-Delta)) | **+ ReCAST-WAM (ours)** | **92.14** *(+1.96)* | **80.88** *(+8.38)* | **86.51** *(+5.17)* |

> **Evaluation Environment Note**: All RoboTwin 2.0 simulation results reported in this paper are evaluated on the official [RoboTwin 2.0 Stable Release (`release`)](https://github.com/RoboTwin-Platform/RoboTwin/releases/tag/release), rather than the newer XPolicyLab evaluation version.

<details>
<summary><b>Real-World Results (Dual-Piper & Franka, Easy / Hard Visual Clutter)</b></summary>

Each policy is evaluated over 10 rollouts per task and setting. Dual-Piper reports `stage progress / task completion (%)`; Franka reports `task completion (%)`.

| Platform | Method | Task 1 Easy | Task 1 Hard | Task 2 Easy | Task 2 Hard |
| --- | --- | :---: | :---: | :---: | :---: |
| **Dual-Piper** *(Mouse placement / Trash disposal)* | OpenWAM | **100/100** | 50/50 | 92/**80** | 64/20 |
| | π₀.₅ | 80/80 | 70/70 | 84/50 | 88/**60** |
| | **ReCAST-WAM (ours)** | **100/100** | **90/90** | **96/80** | **90/60** |
| **Franka** *(Pick daikon / Stack cube)* | OpenWAM | 80 | 60 | 20 | 0 |
| | π₀.₅ | 80 | **80** | 40 | 50 |
| | **ReCAST-WAM (ours)** | **90** | **80** | **60** | **70** |

</details>

<details>
<summary><b>Default ReCAST-WAM Hyperparameters</b></summary>

| Stage | Key Settings |
| --- | --- |
| **Color Jitter** | `brightness=0.2, contrast=0.2, saturation=0.2, hue=0.0` (shared across T) |
| **ClipAug** | `p=0.8`, groups `("corrupt_only", "color_only", "both")`, `brightness/contrast/saturation=0.1`, `hue=0.02`, `gamma=[0.9, 1.1]`, `exposure=[-0.1, 0.1]` EV, `noise_std=0.01`, `crop_scale=[0.95, 1.0]`, `rotation=±3.0°` |
| **RandAugment-Photo** | `p=1.0`, `timm==1.0.29`, `rand-m5-n2-p0.5` (`AutoContrast`, `Equalize`, `SharpnessIncreasing`, `PosterizeIncreasing`, `SolarizeIncreasing`) |
| **Current-Frame RGB Mixup** | Preceding sample in local micro-batch (`d(i) = (i - 1) mod B`), `alpha ~ Uniform(0.0, 0.4)`, FP32 interpolation + `uint8` rounding, separate frozen VAE encode (`B=1` / invalid mask → `alpha=0`) |

</details>

---

## 📝 Citation

If you find ReCAST-WAM useful in your research, please consider citing our paper:

```bibtex
@article{chen2026recastwam,
  title={ReCAST-WAM: Rethinking Conditioning and Supervision Targets for Robust World-Action Modeling},
  author={Chen, Shubin and Liu, Zhiyuan and Zhan, Zhihao and Lai, Jianhao and Wang, Guangrun},
  journal={arXiv preprint arXiv:2612.46953},
  year={2026},
  url={https://arxiv.org/abs/2612.46953}
}
```

## 🙏 Acknowledgements & License

This codebase builds upon three open-source World-Action Model repositories:
- [OpenWAM](https://github.com/OpenWAM-Official/OpenWAM) ([`main`](../../tree/main) branch)
- [FastWAM](https://github.com/yuantianyuan01/FastWAM) ([`FastWAM`](../../tree/FastWAM) branch)
- [InternW0-Delta](https://github.com/InternRobotics/InternW0-Delta) ([`InternW0-Delta`](../../tree/InternW0-Delta) branch)

All ReCAST-WAM code, modifications, documentation, and assets are owned by the ReCAST-WAM Authors (HCP Lab, Sun Yat-sen University) and released under the **[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE)** (`LicenseRef-MITNC-1.0`)—100% free for both **academic and commercial use** by all non-excluded parties (see [`LICENSE`](LICENSE) for the full terms and Section 2 exclusion). Unmodified upstream backbone code retains its original license under `LICENSES/`.

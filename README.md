<div align="center">

<h1>ReCAST-WAM: Rethinking Conditioning and Supervision Targets<br>for Robust World-Action Modeling</h1>

<p><strong><em>Perturb the Present. Preserve the Future.</em></strong></p>

<p>
  <strong>English</strong> &nbsp;|&nbsp; <a href="README_zh.md">中文</a>
</p>

<p>
  <a href="https://arxiv.org/abs/2612.46953"><img src="https://img.shields.io/badge/arXiv-2612.46953-b31b1b?style=flat&logo=arxiv" alt="arXiv"></a>
  <a href="docs/METHOD.md"><img src="https://img.shields.io/badge/Docs-Method%20%26%20Recipe-2563eb?style=flat&logo=readthedocs&logoColor=white" alt="Method"></a>
  <a href="docs/AGENT_ADAPTATION_GUIDE.md"><img src="https://img.shields.io/badge/Agents-Integration%20Guide-16a34a?style=flat&logo=probot&logoColor=white" alt="Agent Guide"></a>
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
  <strong>Up to +51.08% Random Success</strong> &nbsp;·&nbsp;
  <strong>3 WAM Backbones</strong> &nbsp;·&nbsp;
  <strong>0 Extra Parameters</strong> &nbsp;·&nbsp;
  <strong>0 Inference Overhead</strong>
</p>

<p>
  <img src="assets/teaser.png" width="100%" alt="ReCAST-WAM: condition-only mixing, scene-shift robustness, real-world evaluation, and cross-backbone generalization">
</p>

</div>

**ReCAST-WAM** is a plug-and-play data augmentation method for World-Action Models (WAMs). It mixes cross-scene observations *only* at the current timestep (`t = 0`) while keeping future video targets **donor-free** and action labels unchanged—requiring **zero extra parameters**, **no auxiliary losses**, and **zero inference overhead**.

Trained exclusively on clean demonstrations (50 RoboTwin 2.0 tasks, Clean-50), ReCAST-WAM improves randomized-scene success across three distinct WAM backbones:

| Backbone | Clean→Random (Base → ReCAST) | Gain | Highlights |
| :--- | :---: | :---: | :--- |
| **Fast-WAM** | `4.20%` → **`55.28%`** | **`+51.08%`** | Clean `79.84%` (+8.00%) |
| **OpenWAM-α** | `48.78%` → **`71.90%`** | **`+23.12%`** | Average `78.99%` (+10.38%) |
| **InternW0-Δ** | `72.50%` → **`80.88%`** | **`+8.38%`** | Clean `92.14%` · Avg `86.51%` |

---

## 🔥 News

- **[2026/12]** 🚀 Official implementation released across three WAM backbones ([`main`](../../tree/main) / [`FastWAM`](../../tree/FastWAM) / [`InternW0-Delta`](../../tree/InternW0-Delta)), together with our [Integration Guide](docs/AGENT_ADAPTATION_GUIDE.md).
- **[2026/12]** 📄 Paper released on arXiv: [arXiv:2612.46953](https://arxiv.org/abs/2612.46953).

---

## 💡 How It Works

WAMs fine-tuned on clean demos often degrade sharply under table clutter, novel backgrounds, or lighting changes—yet naive online augmentation breaks under a **shared causal 3D video VAE**:

- ❌ **Mix the whole clip** → injects irrelevant donor clutter into future video supervision targets.
- ❌ **Mix frame `t = 0` before full-clip encoding** → causal temporal convolutions leak donor features into future latents (up to **20.99%** latent shift).
- ✅ **ReCAST-WAM** → apply clip-consistent appearance transforms to the anchor clip, encode it untouched for **donor-free future targets** (**0.00%** leakage), then mix *only* frame `t = 0` with the preceding sample in the local micro-batch (`α ~ U(0, 0.4)`) and encode it separately through the **same frozen VAE**.

### Core Formulation

Given a clip-consistent augmented anchor clip of `T` frames, ReCAST-WAM mixes **only the current frame** (`t = 0`) with the **preceding sample in the local micro-batch** and encodes the perturbed condition and donor-free future targets **separately** through the same frozen video VAE:

$$
\tilde{x}_{i,0} = (1 - \alpha_i)\,x_{i,0} + \alpha_i\,x_{d(i),0}, \qquad d(i) = (i - 1) \bmod B, \qquad \alpha_i \sim \mathcal{U}(0, 0.4)
$$

$$
Z_i = E_{\mathrm{VAE}}(x_{i,0:T-1}), \qquad Z_i^+ = Z_{i,\,1:}, \qquad \tilde{c}_i = E_{\mathrm{VAE}}(\tilde{x}_{i,0})
$$

### Minimal Backbone-Agnostic Integration

```python
# video: [B, 3, T, H, W] float RGB after clip-consistent appearance transforms (ColorJitter -> ClipAug -> Photo)
with torch.no_grad():
    # 1. Encode untouched anchor clip -> donor-free future video targets Z_i^+
    full_latents = vae.encode(video)           # [B, C_z, T_z, H_z, W_z]
    future_targets = full_latents[:, :, 1:]    # strictly donor-free

    # 2. Mix ONLY current frame (t=0) with the preceding sample in the local micro-batch
    obs = video[:, :, 0]                       # [B, 3, H, W]
    donor = obs.roll(1, dims=0)
    alpha = torch.rand(len(obs), 1, 1, 1, device=obs.device) * 0.4  # 0 when B == 1 or invalid mask
    mixed_obs = (1.0 - alpha) * obs + alpha * donor

    # 3. Separately encode mixed current observation with the SAME frozen VAE
    condition = vae.encode(mixed_obs.unsqueeze(2))  # replaces latents[:, :, 0:1] only

# Original WAM training objective, actions, proprioception, instructions, and masks remain unchanged
loss = model.compute_loss(condition=condition, future_targets=future_targets, actions=actions)
```

---

## 🌿 Supported Backbones

Each branch builds cleanly on top of its official upstream repository with only the ReCAST-WAM recipe integrated:

| Branch | Backbone | Upstream Base | Key ReCAST-WAM Modules |
| --- | --- | --- | --- |
| [**`main`**](../../tree/main) *(default)* | **OpenWAM-α** | [OpenWAM-Official/OpenWAM](https://github.com/OpenWAM-Official/OpenWAM) (`1dcaeea`) | `openwam/dataloader/transforms/{video,photo_aug}.py`, `openwam/train/recast_mixup.py`, `configs/recast_robotwin.yaml` |
| [**`FastWAM`**](../../tree/FastWAM) | **Fast-WAM** | [yuantianyuan01/FastWAM](https://github.com/yuantianyuan01/FastWAM) (`7faa711`) | `src/fastwam/datasets/recast_augmentation.py`, `src/fastwam/recast_mixup.py`, `configs/task/robotwin_recast.yaml` |
| [**`InternW0-Delta`**](../../tree/InternW0-Delta) | **InternW0-Δ** | [InternRobotics/InternW0-Delta](https://github.com/InternRobotics/InternW0-Delta) (`90801ba`) | `src/wam/datasets/lerobot/rgb_augmentation.py`, `src/wam/training/{rgb_mixup,gpu_rgb}.py`, `configs/task/robotwin.yaml` |

```bash
git checkout main             # OpenWAM-α (+ docs/)
git checkout FastWAM          # Fast-WAM
git checkout InternW0-Delta   # InternW0-Δ
```

---

## 🚀 Quick Start (`main` Branch — OpenWAM)

### 1. Clone & Install

Requires Python ≥ 3.10 and PyTorch ≥ 2.7.1 (`timm==1.0.29` is recommended for exact RandAugment-Photo parity):

```bash
git clone https://github.com/2018liuzhiyuan/ReCAST-WAM.git
cd ReCAST-WAM

conda create -n recast-wam python=3.10 -y
conda activate recast-wam

# Install PyTorch matching your CUDA version (e.g., CUDA 12.8)
pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu128

pip install -e .
pip install timm==1.0.29
```

### 2. Download Pretrained Foundation Checkpoint & Prepare Data

Download the OpenWAM-α pretrained foundation checkpoint used for task adaptation in the paper:

```bash
python scripts/download_assets/download_openwam_checkpoints.py \
  --family alpha \
  --name OpenWAM-Alpha-Pretrain-Foundation-Model \
  --yes
```

Place your RoboTwin 2.0 Clean-50 dataset under `./data/robotwin` (e.g. `<RECAST_ROBOTWIN_DATA_DIR>/<task>/aloha-agilex_clean_50/data/episode*.hdf5`), or override via environment variables:

| Variable | Default | Description |
| --- | --- | --- |
| `RECAST_ROBOTWIN_DATA_DIR` | `./data/robotwin` | RoboTwin 2.0 dataset root (`aloha-agilex_clean_50`) |
| `RECAST_OUTPUT_DIR` | `./outputs/recast_openwam_robotwin` | Output directory for checkpoints and logs |
| `NUM_GPUS` | `8` | GPUs per node for `torchrun` |

### 3. Training

> **Note on batch size**: Current-frame RGB Mixup pairs each sample with the preceding sample in the **local per-GPU micro-batch**. Keep `training.batch_size >= 2` (default `4` per GPU × 8 GPUs × 8 grad accum = global batch 256); with `batch_size=1`, RGB Mixup safely degenerates to identity (`α = 0`).

**Full ReCAST-WAM recipe** (`Color Jitter → ClipAug → RandAugment-Photo → Current-Frame RGB Mixup`):

```bash
export RECAST_ROBOTWIN_DATA_DIR=/path/to/robotwin_dataset
export RECAST_OUTPUT_DIR=./outputs/recast_openwam_robotwin
export NUM_GPUS=8

bash scripts/train_recast_robotwin.sh \
  training.finetune_ckpt_path=/path/to/OpenWAM-Alpha-Pretrain-Foundation-Model
```

**Minimal recipe** (Condition-only RGB Mixup alone — achieves **80.8%** of the full Random gain with minimal changes):

```bash
bash scripts/train_recast_robotwin.sh \
  training.finetune_ckpt_path=/path/to/OpenWAM-Alpha-Pretrain-Foundation-Model \
  dataloader.augmentation.enabled=false \
  dataloader.photo_augmentation.enabled=false
```

**Matched baseline** (keeps OpenWAM's native Color Jitter; disables ClipAug, Photo, and RGB Mixup):

```bash
bash scripts/train_recast_robotwin.sh \
  training.finetune_ckpt_path=/path/to/OpenWAM-Alpha-Pretrain-Foundation-Model \
  dataloader.augmentation.enabled=false \
  dataloader.photo_augmentation.enabled=false \
  training.recast_mixup.enabled=false
```

### 4. Evaluation & Deployment

ReCAST-WAM is strictly **training-only** and introduces **zero inference overhead**. Following the paper evaluation protocol (10 denoising steps, 32 predicted actions, executing the first 24 steps):

```bash
NUM_GPUS=1 bash scripts/deploy.sh /path/to/checkpoint_dir \
  --denoise-steps 10 \
  --inference-horizon 24
```

Then run OpenWAM's native RoboTwin evaluation client under `benchmarks/robotwin/` (Clean and Randomized modes).

---

## 🤖 Integrate with Your Own Backbone

ReCAST-WAM can be integrated into any existing WAM training pipeline without modifying the model architecture or inference code:

- **Minimal recipe** — Condition-only RGB Mixup (separate frozen VAE encode): captures **~81%** of the full Random gain in ~15 lines of code.
- **Full recipe** — `Color Jitter → ClipAug → RandAugment-Photo → Condition-only RGB Mixup`: achieves the highest shifted-scene success rate.

Reference documentation in [`docs/`](docs/):
- **[`docs/METHOD.md`](docs/METHOD.md)** — Algorithm, default hyperparameters, and benchmark details.
- **[`docs/AGENT_ADAPTATION_GUIDE.md`](docs/AGENT_ADAPTATION_GUIDE.md)** — Step-by-step instructions and verification checklist for adapting ReCAST-WAM to custom codebases (human engineers or coding agents).

<details>
<summary><b>One-Line Prompt for Coding Agents (Codex, Cursor, Antigravity, etc.)</b></summary>

```text
Read docs/METHOD.md and docs/AGENT_ADAPTATION_GUIDE.md, then integrate ReCAST-WAM cleanly into <your-backbone> while preserving donor-free future targets, eval-mode invariance, and edge-case handling (B=1 / invalid masks), and verify on CPU tensors.
```

</details>

---

## 📊 Results

### 1. Main Cross-Backbone Comparison (RoboTwin 2.0, 50 Tasks, Clean-50 Only)

| Backbone | Method | Clean→Clean (%) | Clean→Random (%) | Average (%) |
| --- | --- | ---: | ---: | ---: |
| **Fast-WAM** ([`FastWAM`](../../tree/FastWAM)) | Baseline (reproduced) | 71.84 | 4.20 | 38.02 |
| **Fast-WAM** ([`FastWAM`](../../tree/FastWAM)) | **+ ReCAST-WAM (ours)** | 79.84 *(+8.00)* | **55.28** *(+51.08)* | 67.56 *(+29.54)* |
| **OpenWAM-α** ([`main`](../../tree/main)) | Baseline (reproduced) | 88.44 | 48.78 | 68.61 |
| **OpenWAM-α** ([`main`](../../tree/main)) | **+ ReCAST-WAM (ours)** | 86.08 *(-2.36)* | **71.90** *(+23.12)* | 78.99 *(+10.38)* |
| **InternW0-Δ** ([`InternW0-Delta`](../../tree/InternW0-Delta)) | Baseline (official ckpt) | 90.18 | 72.50 | 81.34 |
| **InternW0-Δ** ([`InternW0-Delta`](../../tree/InternW0-Delta)) | **+ ReCAST-WAM (ours)** | **92.14** *(+1.96)* | **80.88** *(+8.38)* | **86.51** *(+5.17)* |

> **Evaluation Environment Note**: All RoboTwin 2.0 simulation results reported in this paper are evaluated on the official [RoboTwin 2.0 Stable Release (`release`)](https://github.com/RoboTwin-Platform/RoboTwin/releases/tag/release), rather than the newer XPolicyLab evaluation version.

### 2. How Much Augmentation Do You Need? (OpenWAM-α, 50 Tasks)

| Variant | Clean (%) | Random (%) | Random Gain |
| --- | ---: | ---: | ---: |
| Baseline *(OpenWAM native Color Jitter)* | 88.44 | 48.78 | — |
| **+ Condition-only RGB Mixup** *(Minimal recipe)* | 87.64 | 67.46 | **+18.68%** *(80.8% of full gain)* |
| **+ ClipAug** | 87.62 | 68.74 | +19.96% |
| **+ RandAugment-Photo** *(Full recipe)* | 86.08 | **71.90** | **+23.12%** |

### 3. Training & Inference Overhead (OpenWAM-α, 8-GPU Controlled Run)

| Metric | Single-pass encoding | ReCAST separate encoding | Overhead |
| --- | ---: | ---: | ---: |
| **5-Epoch Training Time** | 18.82 h | 19.53–19.61 h | **+3.8%–4.2%** |
| **Peak VRAM** | 41.36 GiB | 41.36 GiB | **0 GiB** |
| **Extra Parameters** | 0 | 0 | **0** |
| **Inference Latency** | Native | Native | **0** |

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

<div align="center">

<h1>ReCAST-WAM: Rethinking Conditioning and Supervision Targets<br>for Robust World-Action Modeling</h1>

<p><strong><em>扰动当下，保全未来。（Perturb the Present. Preserve the Future.）</em></strong></p>

<p>
  <a href="README.md">English</a> &nbsp;|&nbsp; <strong>中文</strong>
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
  <sub><sup>*</sup>共同第一作者 &nbsp;·&nbsp; <sup>†</sup>通讯作者</sub>
</p>

<p>
  <img src="assets/teaser.png" width="100%" alt="ReCAST-WAM：仅扰动当前条件的混合策略、场景偏移鲁棒性、真机评测与跨底座泛化">
</p>

</div>

> **一句话总结（TL;DR）** — 一个**零额外参数、零推理开销**的即插即用训练配方，让世界-动作模型（WAM）在强视觉杂物与场景偏移下依然稳健：**仅扰动当前观测（t=0）**，同时保持**未来视频与动作监督目标严格干净**。

在 50 任务 **RoboTwin 2.0**（仅用 Clean-50 微调，评测 `Clean→Random`）上，ReCAST-WAM 无需改结构即可跨三套 WAM 底座直接迁移：

| 底座模型 | Clean→Random（基线 → ReCAST） | 提升 | 亮点 |
| :--- | :---: | :---: | :--- |
| **Fast-WAM** | `4.20%` → **`55.28%`** | **`+51.08%`** | Clean `79.84%` (+8.00%) |
| **OpenWAM-α** | `48.78%` → **`71.90%`** | **`+23.12%`** | Average `78.99%` (+10.38%) |
| **InternW0-Δ** | `72.50%` → **`80.88%`** | **`+8.38%`** | Clean `92.14%` · Avg `86.51%` |

---

## 🔥 最新动态

- **[2026/12]** 🚀 正式开源三套 WAM 底座的干净实现（[`main`](../../tree/main) / [`FastWAM`](../../tree/FastWAM) / [`InternW0-Delta`](../../tree/InternW0-Delta)），并附带面向 AI Coding Agents 的 **[通用底座快速适配指南](docs/AGENT_ADAPTATION_GUIDE.md)**。
- **[2026/12]** 📄 论文发布于 arXiv：[arXiv:2612.46953](https://arxiv.org/abs/2612.46953)。

---

## 💡 为什么需要 ReCAST-WAM？

在干净演示上微调的 WAM 策略遇到桌面杂物、背景或光照变化时往往断崖式掉点；但在**共享因果 3D 视频 VAE** 下，朴素的在线数据增强会直接失效：

- ❌ **整段视频混合（Full-clip mixing）** → 把无关杂物直接注入未来视频监督目标，污染世界预测。
- ❌ **全段编码前修改首帧（Single-pass edit）** → 因果时间卷积会将供体特征泄露到未来隐变量中（最高可达 **20.99%** 隐变量偏移）。
- ✅ **ReCAST-WAM** → 先对锚点片段施加时序一致的外观增强并完整编码，得到**严格无供体污染的未来目标**（**0.00%** 泄露）；再**仅对当前帧 t=0** 与同 batch 循环供体（`roll(1)`，α ~ U(0, 0.4)）做像素混合，并通过**同一个冻结 VAE 独立编码**，只替换当前条件隐变量。

### 核心公式

给定经过时序一致外观增强的锚点视频片段 $\bar{X}_i = (\bar{x}_{i,0}, \dots, \bar{x}_{i,T-1})$，ReCAST-WAM **仅对当前帧**（$t=0$）与同 batch 循环供体做像素混合，并通过同一个冻结视频 VAE **独立编码**当前条件与未来监督目标：

$$
\tilde{x}_{i,0} = (1 - \alpha_i)\,\bar{x}_{i,0} + \alpha_i\,\bar{x}_{d(i),0}, \qquad d(i) = (i - 1) \bmod B, \qquad \alpha_i \sim \mathcal{U}(0, 0.4)
$$

$$
Z_i^+ = \mathcal{S}_+\!\left(E_{\mathrm{video}}(\bar{X}_i)\right), \qquad \tilde{c}_i = E_{\mathrm{current}}(\tilde{x}_{i,0})
$$

整个机制仅需 ~10 行训练循环代码，带来 **+4.75 dB PSNR** 更锐利的机械臂动态预测，且**测试期零开销**：

```python
# DataLoader Worker（仅训练阶段）：Color Jitter -> ClipAug -> RandAugment-Photo（全片段 T 帧共享随机参数）

# 训练步（openwam/train/openwam_trainer.py）：
# 1. 先编码未混合的增强锚点整段视频 -> 严格干净的未来监督目标 Z_i^+
inputs = self.architecture.prepare_inputs(batch)

# 2. 仅混合当前帧 (t=0)（循环供体 roll(1)，alpha ~ U(0.0, 0.4)），
#    用同一个冻结 VAE 单独编码 -> 仅替换 first_frame_latents
weights = coefficient_batch(
    batch, seed=self._run_seed, identity=(self._rank, epoch, batch_idx), alpha_min=0.0, alpha_max=0.4
)
inputs, recast_metrics = replace_rgb_condition(self.architecture, inputs, batch, weights)
```

---

## 🌿 三套集成底座分支

每个分支均基于各自官方上游仓库干净构建，仅集成 ReCAST-WAM 主实验配方：

| 分支 | 底座模型 | 官方上游基线 | 核心 ReCAST-WAM 模块 |
| --- | --- | --- | --- |
| [**`main`**](../../tree/main) *（默认）* | **OpenWAM-α** | [OpenWAM-Official/OpenWAM](https://github.com/OpenWAM-Official/OpenWAM) (`1dcaeea`) | `openwam/dataloader/transforms/{video,photo_aug}.py`、`openwam/train/recast_mixup.py`、`configs/recast_robotwin.yaml` |
| [**`FastWAM`**](../../tree/FastWAM) | **Fast-WAM** | [yuantianyuan01/FastWAM](https://github.com/yuantianyuan01/FastWAM) (`7faa711`) | `src/fastwam/datasets/recast_augmentation.py`、`src/fastwam/recast_mixup.py`、`configs/task/robotwin_recast.yaml` |
| [**`InternW0-Delta`**](../../tree/InternW0-Delta) | **InternW0-Δ** | [InternRobotics/InternW0-Delta](https://github.com/InternRobotics/InternW0-Delta) (`90801ba`) | `src/wam/datasets/lerobot/rgb_augmentation.py`、`src/wam/training/{rgb_mixup,gpu_rgb}.py`、`configs/task/robotwin.yaml` |

```bash
# 切换不同底座分支：
git checkout main             # OpenWAM-alpha（含 docs/）
git checkout FastWAM          # Fast-WAM
git checkout InternW0-Delta   # InternW0-Delta
```

---

## 🤖 快速适配到任意底座（人类 & AI Agents）

我们在 [`docs/`](docs/) 中提供了两份精炼、独立的参考文档：

- **[`docs/METHOD.md`](docs/METHOD.md)** — 完整数学公式、增强顺序、默认超参表与主实验结果汇总。
- **[`docs/AGENT_ADAPTATION_GUIDE.md`](docs/AGENT_ADAPTATION_GUIDE.md)** — 专为 **AI Coding Agents**（Codex、Cursor、Antigravity 等）编写的端到端接入 SOP：包含 5 步架构探查清单、标准 Tensor 契约、伪代码、**8 条不可违背的不变量**、三套底座最小改动对照表与 CPU 验收清单。

> **给 AI Coding Agent 的一键提示词**：
> ```text
> Read docs/METHOD.md and docs/AGENT_ADAPTATION_GUIDE.md, then integrate ReCAST-WAM cleanly into <your-backbone> while preserving all 8 invariants and verifying temporal consistency and future-target isolation on CPU tensors.
> ```

---

## 🚀 快速开始（`main` 分支 — OpenWAM）

### 1. 环境安装

需要 Python ≥ 3.10、PyTorch ≥ 2.7.1（推荐 `timm==1.0.29` 以严格复现 RandAugment-Photo）：

```bash
conda create -n recast-wam python=3.10 -y
conda activate recast-wam

# 按你的 CUDA 版本安装 PyTorch（例如 CUDA 12.8）
pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu128

# 以可编辑模式安装 OpenWAM + ReCAST-WAM
pip install -e .
pip install timm==1.0.29
```

### 2. 数据与环境变量

所有路径默认使用相对目录，可通过环境变量或 Hydra 命令行参数覆盖：

| 环境变量 | 默认值 | 说明 |
| --- | --- | --- |
| `RECAST_ROBOTWIN_DATA_DIR` | `./data/robotwin` | RoboTwin 2.0 数据集根目录（`{embodiment}_clean_50`） |
| `RECAST_OUTPUT_DIR` | `./outputs/recast_openwam_robotwin` | Checkpoint 与日志输出目录 |
| `NUM_GPUS` | `8` | 单机 `torchrun` GPU 数 |

### 3. 启动训练

**完整 ReCAST-WAM 配方**（`Color Jitter → ClipAug → RandAugment-Photo → Current-Frame RGB Mixup`）：

```bash
export RECAST_ROBOTWIN_DATA_DIR=/path/to/robotwin_dataset
export RECAST_OUTPUT_DIR=./outputs/recast_openwam_robotwin
export NUM_GPUS=8

bash scripts/train_recast_robotwin.sh
```

也可以直接运行 `scripts/train.py` 并通过 Hydra 独立开关各个模块：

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

**对照基线**（关闭 ReCAST-WAM 开关）：

```bash
torchrun --standalone --nproc_per_node=8 scripts/train.py \
  --config-name recast_robotwin \
  dataloader.augmentation.enabled=false \
  dataloader.photo_augmentation.enabled=false \
  training.recast_mixup.enabled=false
```

### 4. 评测与部署

ReCAST-WAM 严格只在**训练阶段**生效，对推理与部署**零改动**。直接使用 OpenWAM 原生评测与部署入口（`benchmarks/robotwin/` 和 `scripts/deploy.sh`）加载任意训练好的权重即可。

---

## 📊 主要实验结果

### RoboTwin 2.0（50 任务，仅 Clean-50 微调）

| 底座 | 方法 | Clean→Clean (%) | Clean→Random (%) | Average (%) |
| --- | --- | ---: | ---: | ---: |
| **Fast-WAM**（[`FastWAM`](../../tree/FastWAM)） | Baseline（复现） | 71.84 | 4.20 | 38.02 |
| **Fast-WAM**（[`FastWAM`](../../tree/FastWAM)） | **+ ReCAST-WAM（ours）** | 79.84 *(+8.00)* | **55.28** *(+51.08)* | 67.56 *(+29.54)* |
| **OpenWAM-α**（[`main`](../../tree/main)） | Baseline（复现） | 88.44 | 48.78 | 68.61 |
| **OpenWAM-α**（[`main`](../../tree/main)） | **+ ReCAST-WAM（ours）** | 86.08 *(-2.36)* | **71.90** *(+23.12)* | 78.99 *(+10.38)* |
| **InternW0-Δ**（[`InternW0-Delta`](../../tree/InternW0-Delta)） | Baseline（官方权重） | 90.18 | 72.50 | 81.34 |
| **InternW0-Δ**（[`InternW0-Delta`](../../tree/InternW0-Delta)） | **+ ReCAST-WAM（ours）** | **92.14** *(+1.96)* | **80.88** *(+8.38)* | **86.51** *(+5.17)* |

> **评测环境说明**：本文所有 RoboTwin 2.0 仿真结果均基于官方 [RoboTwin 2.0 稳定发布版（`release`）](https://github.com/RoboTwin-Platform/RoboTwin/releases/tag/release) 评测，而非最新的 XPolicyLab 评测版本。

<details>
<summary><b>真机实验结果（Dual-Piper 双臂 & Franka 单臂，Easy / Hard 强杂物场景）</b></summary>

每个任务和难度评测 10 次 rollout。Dual-Piper 报告 `阶段进度 / 任务成功率 (%)`；Franka 报告 `任务成功率 (%)`。

| 平台 | 方法 | 任务 1 Easy | 任务 1 Hard | 任务 2 Easy | 任务 2 Hard |
| --- | --- | :---: | :---: | :---: | :---: |
| **Dual-Piper** *（放鼠标 / 扔垃圾）* | OpenWAM | **100/100** | 50/50 | 92/**80** | 64/20 |
| | π₀.₅ | 80/80 | 70/70 | 84/50 | 88/**60** |
| | **ReCAST-WAM（ours）** | **100/100** | **90/90** | **96/80** | **90/60** |
| **Franka** *（抓白萝卜 / 叠方块）* | OpenWAM | 80 | 60 | 20 | 0 |
| | π₀.₅ | 80 | **80** | 40 | 50 |
| | **ReCAST-WAM（ours）** | **90** | **80** | **60** | **70** |

</details>

<details>
<summary><b>ReCAST-WAM 默认超参数</b></summary>

| 阶段 | 关键参数 |
| --- | --- |
| **Color Jitter** | `brightness=0.2, contrast=0.2, saturation=0.2, hue=0.0`（全片段 T 共享） |
| **ClipAug** | `p=0.8`，组别 `("corrupt_only", "color_only", "both")`，`brightness/contrast/saturation=0.1`，`hue=0.02`，`gamma=[0.9, 1.1]`，`exposure=[-0.1, 0.1]` EV，`noise_std=0.01`，`crop_scale=[0.95, 1.0]`，`rotation=±3.0°` |
| **RandAugment-Photo** | `p=1.0`，`timm==1.0.29`，`rand-m5-n2-p0.5`（`AutoContrast`、`Equalize`、`SharpnessIncreasing`、`PosterizeIncreasing`、`SolarizeIncreasing`） |
| **当前帧 RGB Mixup** | 同卡 microbatch 循环供体 `roll(1)`，`alpha ~ Uniform(0.0, 0.4)`，FP32 插值 + `uint8` 舍入，冻结 VAE 独立单帧编码（`B=1` 或无效 mask 自动退化为 `alpha=0`） |

</details>

---

## 📝 引用

如果 ReCAST-WAM 对您的研究有所帮助，欢迎引用我们的论文：

```bibtex
@article{chen2026recastwam,
  title={ReCAST-WAM: Rethinking Conditioning and Supervision Targets for Robust World-Action Modeling},
  author={Chen, Shubin and Liu, Zhiyuan and Zhan, Zhihao and Lai, Jianhao and Wang, Guangrun},
  journal={arXiv preprint arXiv:2612.46953},
  year={2026},
  url={https://arxiv.org/abs/2612.46953}
}
```

## 🙏 致谢与许可证

本仓库基于以下三套优秀开源世界-动作模型代码库构建：
- [OpenWAM](https://github.com/OpenWAM-Official/OpenWAM)（[`main`](../../tree/main) 分支）
- [FastWAM](https://github.com/yuantianyuan01/FastWAM)（[`FastWAM`](../../tree/FastWAM) 分支）
- [InternW0-Delta](https://github.com/InternRobotics/InternW0-Delta)（[`InternW0-Delta`](../../tree/InternW0-Delta) 分支）

所有 ReCAST-WAM 新增代码、修改、文档与资产的版权归 **ReCAST-WAM Authors（HCP Lab, Sun Yat-sen University）** 所有，遵循 **[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE)**（`LicenseRef-MITNC-1.0`）发布——对所有非排除方 **100% 免费开放学术与商业使用**（完整条款与第 2 条排除范围见 [`LICENSE`](LICENSE)）。未修改的上游底座代码继续适用 `LICENSES/` 下的原始许可证。

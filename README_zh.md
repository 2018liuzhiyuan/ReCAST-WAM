<div align="center">

<h1>ReCAST-WAM: Rethinking Conditioning and Supervision Targets<br>for Robust World-Action Modeling</h1>

<p><strong><em>乱其所见，守其所行。（Perturb the Present. Preserve the Future.）</em></strong></p>

<p>
  <a href="README.md">English</a> &nbsp;|&nbsp; <strong>中文</strong>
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
  <sub><sup>*</sup>共同第一作者 &nbsp;·&nbsp; <sup>†</sup>通讯作者</sub>
</p>

<p>
  <strong>随机场景最高 +51.08%</strong> &nbsp;·&nbsp;
  <strong>3 套 WAM 底座</strong> &nbsp;·&nbsp;
  <strong>0 额外参数</strong> &nbsp;·&nbsp;
  <strong>0 推理开销</strong>
</p>

<p>
  <img src="assets/teaser.png" width="100%" alt="ReCAST-WAM：仅扰动当前条件的混合策略、场景偏移鲁棒性、真机评测与跨底座泛化">
</p>

</div>

**ReCAST-WAM** 是一种面向世界-动作模型（WAM）的即插即用数据增强方法：仅在当前时刻（`t = 0`）引入跨场景观测混合，同时保持未来视频监督目标**无供体污染（donor-free）**且动作标签不变——**无需改动网络结构、无额外损失函数、零推理开销**。

仅使用干净演示微调（RoboTwin 2.0 全部 50 任务 Clean-50），ReCAST-WAM 即可在三套 WAM 底座上大幅提升随机场景成功率：

| 底座模型 | Clean→Random（基线 → ReCAST） | 提升 | 亮点 |
| :--- | :---: | :---: | :--- |
| **Fast-WAM** | `4.20%` → **`55.28%`** | **`+51.08%`** | Clean `79.84%` (+8.00%) |
| **OpenWAM-α** | `48.78%` → **`71.90%`** | **`+23.12%`** | Average `78.99%` (+10.38%) |
| **InternW0-Δ** | `72.50%` → **`80.88%`** | **`+8.38%`** | Clean `92.14%` · Avg `86.51%` |

---

## 🔥 最新动态

- **[2026/12]** 🚀 正式开源三套 WAM 底座官方实现（[`main`](../../tree/main) / [`FastWAM`](../../tree/FastWAM) / [`InternW0-Delta`](../../tree/InternW0-Delta)），并附带 [底座集成指南](docs/AGENT_ADAPTATION_GUIDE.md)。
- **[2026/12]** 📄 论文发布于 arXiv：[arXiv:2612.46953](https://arxiv.org/abs/2612.46953)。

---

## 💡 核心原理

在干净演示上微调的 WAM 策略遇到桌面杂物、背景或光照变化时往往大幅掉点；但在**共享因果 3D 视频 VAE** 下，朴素的在线增强会直接失效：

- ❌ **整段视频混合（Full-clip mixing）** → 把无关供体杂物直接注入未来视频监督目标。
- ❌ **全段编码前修改首帧（Single-pass edit）** → 因果时间卷积会将供体特征泄露到未来隐变量中（最高可达 **20.99%** 隐变量偏移）。
- ✅ **ReCAST-WAM** → 先对锚点片段施加时序一致的外观增强并完整编码，得到**无供体污染的未来监督目标**（**0.00%** 泄露）；再**仅将当前帧 `t = 0`** 与当前 micro-batch 内的前一个样本（`α ~ U(0, 0.4)`）混合，并通过**同一个冻结 VAE 独立编码**，只替换当前条件隐变量。

### 核心公式

给定经过时序一致外观增强的 `T` 帧锚点视频片段，ReCAST-WAM **仅对当前帧**（`t = 0`）与**当前 micro-batch 内的前一个样本**做像素混合，并通过同一个冻结视频 VAE **独立编码**当前条件与无供体污染的未来监督目标：

$$
\tilde{x}_{i,0} = (1 - \alpha_i)\,x_{i,0} + \alpha_i\,x_{d(i),0}, \qquad d(i) = (i - 1) \bmod B, \qquad \alpha_i \sim \mathcal{U}(0, 0.4)
$$

$$
Z_i = E_{\mathrm{VAE}}(x_{i,0:T-1}), \qquad Z_i^+ = Z_{i,\,1:}, \qquad \tilde{c}_i = E_{\mathrm{VAE}}(\tilde{x}_{i,0})
$$

### 与底座无关的最小集成伪代码

```python
# video: [B, 3, T, H, W] 经过时序一致外观增强（ColorJitter -> ClipAug -> Photo）的浮点 RGB
with torch.no_grad():
    # 1. 先完整编码未混合的锚点片段 -> 无供体污染的未来视频目标 Z_i^+
    full_latents = vae.encode(video)           # [B, C_z, T_z, H_z, W_z]
    future_targets = full_latents[:, :, 1:]    # 严格无供体污染

    # 2. 仅将当前帧 (t=0) 与当前 micro-batch 内的前一个样本混合
    obs = video[:, :, 0]                       # [B, 3, H, W]
    donor = obs.roll(1, dims=0)
    alpha = torch.rand(len(obs), 1, 1, 1, device=obs.device) * 0.4  # B==1 或无效帧时置 0
    mixed_obs = (1.0 - alpha) * obs + alpha * donor

    # 3. 用同一个冻结 VAE 单独编码混合后的当前观测
    condition = vae.encode(mixed_obs.unsqueeze(2))  # 仅替换 latents[:, :, 0:1]

# 原有 WAM 损失函数、动作标签、本体状态、语言指令与所有 mask 均保持不变
loss = model.compute_loss(condition=condition, future_targets=future_targets, actions=actions)
```

---

## 🌿 支持的底座分支

每个分支均基于各自官方上游仓库干净构建，仅集成 ReCAST-WAM 配方：

| 分支 | 底座模型 | 官方上游基线 | 核心 ReCAST-WAM 模块 |
| --- | --- | --- | --- |
| [**`main`**](../../tree/main) *（默认）* | **OpenWAM-α** | [OpenWAM-Official/OpenWAM](https://github.com/OpenWAM-Official/OpenWAM) (`1dcaeea`) | `openwam/dataloader/transforms/{video,photo_aug}.py`、`openwam/train/recast_mixup.py`、`configs/recast_robotwin.yaml` |
| [**`FastWAM`**](../../tree/FastWAM) | **Fast-WAM** | [yuantianyuan01/FastWAM](https://github.com/yuantianyuan01/FastWAM) (`7faa711`) | `src/fastwam/datasets/recast_augmentation.py`、`src/fastwam/recast_mixup.py`、`configs/task/robotwin_recast.yaml` |
| [**`InternW0-Delta`**](../../tree/InternW0-Delta) | **InternW0-Δ** | [InternRobotics/InternW0-Delta](https://github.com/InternRobotics/InternW0-Delta) (`90801ba`) | `src/wam/datasets/lerobot/rgb_augmentation.py`、`src/wam/training/{rgb_mixup,gpu_rgb}.py`、`configs/task/robotwin.yaml` |

```bash
git checkout main             # OpenWAM-α（含 docs/）
git checkout FastWAM          # Fast-WAM
git checkout InternW0-Delta   # InternW0-Δ
```

---

## 🚀 快速开始（`main` 分支 — OpenWAM）

### 1. 克隆与安装

需要 Python ≥ 3.10、PyTorch ≥ 2.7.1（推荐 `timm==1.0.29` 以严格复现 RandAugment-Photo）：

```bash
git clone https://github.com/2018liuzhiyuan/ReCAST-WAM.git
cd ReCAST-WAM

conda create -n recast-wam python=3.10 -y
conda activate recast-wam

# 按你的 CUDA 版本安装 PyTorch（例如 CUDA 12.8）
pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu128

pip install -e .
pip install timm==1.0.29
```

### 2. 下载预训练基础权重与准备数据

下载论文微调所使用的 OpenWAM-α 预训练基础权重：

```bash
python scripts/download_assets/download_openwam_checkpoints.py \
  --family alpha \
  --name OpenWAM-Alpha-Pretrain-Foundation-Model \
  --yes
```

将 RoboTwin 2.0 Clean-50 数据放置于 `./data/robotwin`（目录示例：`<RECAST_ROBOTWIN_DATA_DIR>/<task>/aloha-agilex_clean_50/data/episode*.hdf5`），或通过环境变量指定：

| 环境变量 | 默认值 | 说明 |
| --- | --- | --- |
| `RECAST_ROBOTWIN_DATA_DIR` | `./data/robotwin` | RoboTwin 2.0 数据集根目录（`aloha-agilex_clean_50`） |
| `RECAST_OUTPUT_DIR` | `./outputs/recast_openwam_robotwin` | Checkpoint 与日志输出目录 |
| `NUM_GPUS` | `8` | 单机 `torchrun` GPU 数 |

### 3. 启动训练

> **关于 Batch Size**：当前帧 RGB Mixup 在**单卡本地 micro-batch 内**将样本与前一个样本配对，因此需保持 `training.batch_size >= 2`（默认单卡 `4` × 8 卡 × 梯度累积 `8` = 全局 batch 256）；当 `batch_size=1` 时自动安全退化为恒等映射（`α = 0`）。

**完整 ReCAST-WAM 配方**（`Color Jitter → ClipAug → RandAugment-Photo → Current-Frame RGB Mixup`）：

```bash
export RECAST_ROBOTWIN_DATA_DIR=/path/to/robotwin_dataset
export RECAST_OUTPUT_DIR=./outputs/recast_openwam_robotwin
export NUM_GPUS=8

bash scripts/train_recast_robotwin.sh \
  training.finetune_ckpt_path=/path/to/OpenWAM-Alpha-Pretrain-Foundation-Model
```

**极简配方**（仅开启 Condition-only RGB Mixup —— 改动最小，即可获得完整方法 **80.8%** 的随机场景增益）：

```bash
bash scripts/train_recast_robotwin.sh \
  training.finetune_ckpt_path=/path/to/OpenWAM-Alpha-Pretrain-Foundation-Model \
  dataloader.augmentation.enabled=false \
  dataloader.photo_augmentation.enabled=false
```

**对照基线**（保留 OpenWAM 原生 Color Jitter，关闭 ClipAug、Photo 与 RGB Mixup）：

```bash
bash scripts/train_recast_robotwin.sh \
  training.finetune_ckpt_path=/path/to/OpenWAM-Alpha-Pretrain-Foundation-Model \
  dataloader.augmentation.enabled=false \
  dataloader.photo_augmentation.enabled=false \
  training.recast_mixup.enabled=false
```

### 4. 评测与部署

ReCAST-WAM 严格只在**训练阶段**生效，**零推理开销**。按论文评测协议（10 步去噪、预测 32 步动作、执行前 24 步）启动服务：

```bash
NUM_GPUS=1 bash scripts/deploy.sh /path/to/checkpoint_dir \
  --denoise-steps 10 \
  --inference-horizon 24
```

随后直接使用 OpenWAM 原生 `benchmarks/robotwin/` 评测客户端运行 Clean 与 Randomized 场景评测即可。

---

## 🤖 集成到你自己的 WAM 底座

ReCAST-WAM 可直接接入现有 WAM 训练管线，无需修改模型结构或推理代码：

- **极简配方（Minimal recipe）** — 仅接入当前帧 RGB Mixup（冻结 VAE 独立编码），~15 行代码即可获得约 **81%** 的完整随机场景提升。
- **完整配方（Full recipe）** — `Color Jitter → ClipAug → RandAugment-Photo → 当前帧 RGB Mixup`，达到最高的随机场景成功率。

参考文档位于 [`docs/`](docs/)：
- **[`docs/METHOD.md`](docs/METHOD.md)** — 算法公式、默认超参表与实验细节。
- **[`docs/AGENT_ADAPTATION_GUIDE.md`](docs/AGENT_ADAPTATION_GUIDE.md)** — 面向工程师或 Coding Agent 的端到端适配步骤与 CPU 验证清单。

<details>
<summary><b>Coding Agent 一键集成提示词（Codex / Cursor / Antigravity 等）</b></summary>

```text
Read docs/METHOD.md and docs/AGENT_ADAPTATION_GUIDE.md, then integrate ReCAST-WAM cleanly into <your-backbone> while preserving donor-free future targets, eval-mode invariance, and edge-case handling (B=1 / invalid masks), and verify on CPU tensors.
```

</details>

---

## 📊 实验结果

### 1. 跨底座主实验（RoboTwin 2.0，50 任务，仅 Clean-50 微调）

| 底座 | 方法 | Clean→Clean (%) | Clean→Random (%) | Average (%) |
| --- | --- | ---: | ---: | ---: |
| **Fast-WAM**（[`FastWAM`](../../tree/FastWAM)） | Baseline（复现） | 71.84 | 4.20 | 38.02 |
| **Fast-WAM**（[`FastWAM`](../../tree/FastWAM)） | **+ ReCAST-WAM（ours）** | 79.84 *(+8.00)* | **55.28** *(+51.08)* | 67.56 *(+29.54)* |
| **OpenWAM-α**（[`main`](../../tree/main)） | Baseline（复现） | 88.44 | 48.78 | 68.61 |
| **OpenWAM-α**（[`main`](../../tree/main)） | **+ ReCAST-WAM（ours）** | 86.08 *(-2.36)* | **71.90** *(+23.12)* | 78.99 *(+10.38)* |
| **InternW0-Δ**（[`InternW0-Delta`](../../tree/InternW0-Delta)） | Baseline（官方权重） | 90.18 | 72.50 | 81.34 |
| **InternW0-Δ**（[`InternW0-Delta`](../../tree/InternW0-Delta)） | **+ ReCAST-WAM（ours）** | **92.14** *(+1.96)* | **80.88** *(+8.38)* | **86.51** *(+5.17)* |

> **评测环境说明**：本文所有 RoboTwin 2.0 仿真结果均基于官方 [RoboTwin 2.0 稳定发布版（`release`）](https://github.com/RoboTwin-Platform/RoboTwin/releases/tag/release) 评测，而非最新的 XPolicyLab 评测版本。

### 2. 需要加多少增强？（OpenWAM-α，50 任务消融）

| 变体 | Clean (%) | Random (%) | Random 提升 |
| --- | ---: | ---: | ---: |
| Baseline *（OpenWAM 原生 Color Jitter）* | 88.44 | 48.78 | — |
| **+ 当前帧 RGB Mixup** *（极简配方）* | 87.64 | 67.46 | **+18.68%** *（占总增益 80.8%）* |
| **+ ClipAug** | 87.62 | 68.74 | +19.96% |
| **+ RandAugment-Photo** *（完整配方）* | 86.08 | **71.90** | **+23.12%** |

### 3. 训练与推理开销（OpenWAM-α，8 卡对照实测）

| 指标 | 单次全段编码 | ReCAST 独立编码 | 额外开销 |
| --- | ---: | ---: | ---: |
| **5 Epoch 训练耗时** | 18.82 h | 19.53–19.61 h | **+3.8%–4.2%** |
| **峰值显存（Peak VRAM）** | 41.36 GiB | 41.36 GiB | **0 GiB** |
| **额外参数量** | 0 | 0 | **0** |
| **推理延迟** | 原生不变 | 原生不变 | **0** |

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
| **当前帧 RGB Mixup** | 当前 micro-batch 内的前一个样本（`d(i) = (i - 1) mod B`），`alpha ~ Uniform(0.0, 0.4)`，FP32 插值 + `uint8` 舍入，冻结 VAE 独立单帧编码（`B=1` 或无效 mask 自动退化为 `alpha=0`） |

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

本仓库基于以下三套开源世界-动作模型代码库构建：
- [OpenWAM](https://github.com/OpenWAM-Official/OpenWAM)（[`main`](../../tree/main) 分支）
- [FastWAM](https://github.com/yuantianyuan01/FastWAM)（[`FastWAM`](../../tree/FastWAM) 分支）
- [InternW0-Delta](https://github.com/InternRobotics/InternW0-Delta)（[`InternW0-Delta`](../../tree/InternW0-Delta) 分支）

所有 ReCAST-WAM 新增代码、修改、文档与资产的版权归 **ReCAST-WAM Authors（HCP Lab, Sun Yat-sen University）** 所有，遵循 **[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE)**（`LicenseRef-MITNC-1.0`）发布——对所有非排除方 **100% 免费开放学术与商业使用**（完整条款与第 2 条排除范围见 [`LICENSE`](LICENSE)）。未修改的上游底座代码继续适用 `LICENSES/` 下的原始许可证。

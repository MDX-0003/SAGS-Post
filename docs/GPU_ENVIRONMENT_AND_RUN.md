# SAGS 虚拟视角人体分割：环境与运行指南

## 目标

`scene.ply` → 受约束虚拟视角 → Grounding DINO 检测全部 `person` → SAM 实例掩码 → 深度一致的高斯多视图投票 → `human_only.ply`。

主命令：`scripts/segment_humans_sags.py`。

## 推荐环境

- Ubuntu 22.04 或 Windows + WSL2；建议使用 Ubuntu。
- NVIDIA GPU：至少 12 GB 显存；`vit_h` SAM 推荐 16 GB 以上。显存不足可改用 `vit_b`。
- Python 3.10 或 3.11。原始 SAGS / 3DGS CUDA 扩展不建议使用当前的 Python 3.12 CPU 环境。
- 与 NVIDIA 驱动匹配的 CUDA PyTorch（建议使用官方 PyTorch 安装器选择命令）。

## 安装步骤

```bash
conda create -n sags-human python=3.10 -y
conda activate sags-human
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install numpy scipy plyfile opencv-python pillow tqdm
```

进入 SAGS 目录并安装 CUDA 扩展：

```bash
cd SAGS-main/SAGS-main/gaussiansplatting/submodules
# 使用 SAGS README 中指定的 modified rasterizer。
git clone --recursive https://github.com/ashawkey/diff-gaussian-rasterization.git
pip install ./diff-gaussian-rasterization
pip install ./simple-knn
```

安装检测与分割模型：

```bash
cd ../../
mkdir -p dependencies
cd dependencies
git clone https://github.com/facebookresearch/segment-anything.git
pip install -e ./segment-anything
git clone https://github.com/IDEA-Research/GroundingDINO.git
pip install -e ./GroundingDINO
mkdir -p checkpoints
```

下载权重：

```bash
# SAM ViT-H
wget -O checkpoints/sam_vit_h_4b8939.pth \
  https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth
# Grounding DINO Swin-T OGC
wget -O checkpoints/groundingdino_swint_ogc.pth \
  https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth
```

Grounding DINO 配置文件位于克隆仓库的：

```text
SAGS-main/SAGS-main/gaussiansplatting/dependencies/GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py
```

## 安装验证

```bash
python -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
python -c "import diff_gaussian_rasterization, simple_knn, segment_anything, groundingdino; print('dependencies OK')"
```

在项目根目录运行预检查。该命令即使没有 GPU 也会生成相机与报告：

```bash
python scripts/segment_humans_sags.py 0805-140403.ply \
  --output-dir outputs/preflight \
  --sam-checkpoint SAGS-main/SAGS-main/gaussiansplatting/dependencies/checkpoints/sam_vit_h_4b8939.pth \
  --groundingdino-config SAGS-main/SAGS-main/gaussiansplatting/dependencies/GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py \
  --groundingdino-checkpoint SAGS-main/SAGS-main/gaussiansplatting/dependencies/checkpoints/groundingdino_swint_ogc.pth \
  --dry-run
```

检查 `outputs/preflight/report.json` 的 `missing_requirements` 必须为空。

## 正式运行

```bash
python scripts/segment_humans_sags.py 0805-140403.ply --output-dir outputs/scene_humans --sags-root SAGS-main/SAGS-main/gaussiansplatting  --sam-checkpoint  SAGS-main/SAGS-main/gaussiansplatting/dependencies/checkpoints/sam_vit_h_4b8939.pth   --groundingdino-config ../../GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py   --groundingdino-checkpoint SAGS-main/SAGS-main/gaussiansplatting/dependencies/checkpoints/groundingdino_swint_ogc.pth   --view-count 12   --azimuth-span-degrees 120   --min-visible-views 2   --min-vote-ratio 0.55
```

## 审计输出

- `human_only.ply`：最终人体高斯。
- `human_confidence.ply`：置信度可视化 PLY。
- `gaussian_votes.csv`：每个高斯的可见次数、正/负票、置信度和保留标签。
- `views/*_rgb.png`：虚拟视角渲染。
- `views/*_overlay.png`：DINO 人体框与 SAM 人体掩码。
- `views/*_depth.npy`、`views/*_alpha.npy`：深度和 alpha 审计数据。
- `views/*_detections.json`：检测框与置信度。
- `virtual_cameras.json`：可复现虚拟相机。
- `run_config.json`、`report.json`：参数、依赖状态和最终统计。

## 调参顺序

1. 先运行 `--dry-run`，确认相机轨迹范围。
2. 正式运行后先检查所有 `views/*_overlay.png`；如果演员不在画面中央，需调整虚拟相机生成策略。
3. 漏检：降低 `--box-threshold` 至 `0.20`–`0.25`；不要先降低投票阈值。
4. 背景人物被保留：减小 `--center-region-ratio`、减小 `--azimuth-span-degrees`，或提高 `--min-visible-views`。
5. 人体边缘丢失：将 `--min-vote-ratio` 从 `0.55` 下调至 `0.45`，并检查 `--depth-tolerance`。

## 重要限制

自动虚拟视角不是原始采集相机。若输入 PLY 的“前方”方向与自动 PCA/包围盒方向不一致，视图会不理想。正式验收必须检查 Overlay；后续可以将手动给定舞台中心、前向和相机弧线加入配置，提升稳定性。

## 使用真实 COLMAP 相机（推荐）

如果 PLY 对应重建时的 COLMAP sparse 模型可用，务必提供：

```text
--colmap-sparse sparse
```

此模式直接使用 `sparse/cameras.txt + sparse/images.txt` 或二进制 `cameras.bin + images.bin` 的真实重建相机，避免自动虚拟相机与 3DGS 坐标系不一致造成黑图。

推荐首轮命令：

```powershell
python scripts\segment_humans_sags.py 0805-140403.ply `
  --output-dir outputs\scene_humans_colmap `
  --sags-root SAGS-main\SAGS-main\gaussiansplatting `
  --colmap-sparse sparse `
  --sam-checkpoint SAGS-main\SAGS-main\gaussiansplatting\dependencies\checkpoints\sam_vit_h_4b8939.pth `
  --groundingdino-config F:\GroundingDINO\groundingdino\config\GroundingDINO_SwinT_OGC.py `
  --groundingdino-checkpoint SAGS-main\SAGS-main\gaussiansplatting\dependencies\checkpoints\groundingdino_swint_ogc.pth `
  --view-count 12 `
  --image-width 960 `
  --image-height 540 `
  --min-visible-views 2 `
  --min-vote-ratio 0.55
```

首轮调参：

- 演员边缘被去掉：`--min-vote-ratio 0.45`。
- 观众被错误保留：提高 `--min-visible-views 3` 或 `--min-vote-ratio 0.65`。
- 漏检演员：将 `--box-threshold` 降至 `0.22`，先检查 `views/*_overlay.png`。
- 仅在确实需要较小中心区域时调整 `--center-region-ratio`；不要再使用此前虚拟相机模式的黑图结果来调参。

## 完整演员优先（推荐）

默认策略已经改为召回优先：mask 外点不记负票，人体高置信种子会向局部高斯邻域扩张。它适合“允许保留少量舞台/道具高斯，但不能漏演员”的舞台场景。

建议先运行：

```powershell
python scripts\segment_humans_sags.py 0805-140403.ply `
  --output-dir outputs\scene_humans_complete `
  --sags-root SAGS-main\SAGS-main\gaussiansplatting `
  --colmap-sparse sparse `
  --sam-checkpoint SAGS-main\SAGS-main\gaussiansplatting\dependencies\checkpoints\sam_vit_h_4b8939.pth `
  --groundingdino-config F:\GroundingDINO\groundingdino\config\GroundingDINO_SwinT_OGC.py `
  --groundingdino-checkpoint SAGS-main\SAGS-main\gaussiansplatting\dependencies\checkpoints\groundingdino_swint_ogc.pth `
  --view-count 12 `
  --image-width 960 `
  --image-height 540 `
  --min-visible-views 1 `
  --min-vote-ratio 0.35 `
  --depth-tolerance 0.15 `
  --mask-outside-policy ignore `
  --seed-vote-ratio 0.35 `
  --spatial-expand-radius 0.14 `
  --spatial-expand-iterations 3 `
  --spatial-expand-min-neighbors 1
```

如果演员已完整但邻近舞台保留太多，按以下顺序收紧：

1. `--spatial-expand-radius 0.10`
2. `--spatial-expand-iterations 2`
3. `--seed-vote-ratio 0.45`

不要优先改回 `--mask-outside-policy negative`，否则遮挡演员或跪姿演员很容易再次丢失。

## 组件级扩张（背景更少）

默认扩张已改为按每名候选演员的高置信种子组件独立进行，减少从演员脚部通过舞台地面向背景蔓延。

### 平衡档（推荐先运行）

```powershell
--view-count 12 `
--min-visible-views 1 `
--min-vote-ratio 0.35 `
--depth-tolerance 0.15 `
--mask-outside-policy ignore `
--seed-vote-ratio 0.35 `
--spatial-expand-radius 0.10 `
--spatial-expand-iterations 2 `
--spatial-expand-min-neighbors 2 `
--spatial-component-gap 0.18
```

### 跪姿演员补全档

若平衡档中跪姿演员仍有肢体/衣物缺失，只修改局部扩张参数：

```powershell
--spatial-expand-radius 0.12 `
--spatial-expand-iterations 3 `
--spatial-expand-min-neighbors 2 `
--spatial-component-gap 0.18
```

### 背景更少档

若演员完整但地面仍混入：

```powershell
--spatial-expand-radius 0.08 `
--spatial-expand-iterations 1 `
--spatial-expand-min-neighbors 3 `
--spatial-component-gap 0.15
```

## 先审查软置信度（不依赖空间扩张）

以下命令用于确认两个演员在 `human_confidence.ply` 中均获得连续的黄/红软证据；其目的不是得到最终最干净的 `human_only.ply`：

```powershell
python scripts\segment_humans_sags.py 0805-140403.ply `
  --output-dir outputs\scene_humans_soft_confidence `
  --sags-root SAGS-main\SAGS-main\gaussiansplatting `
  --colmap-sparse sparse `
  --sam-checkpoint SAGS-main\SAGS-main\gaussiansplatting\dependencies\checkpoints\sam_vit_h_4b8939.pth `
  --groundingdino-config F:\GroundingDINO\groundingdino\config\GroundingDINO_SwinT_OGC.py `
  --groundingdino-checkpoint SAGS-main\SAGS-main\gaussiansplatting\dependencies\checkpoints\groundingdino_swint_ogc.pth `
  --view-count 12 `
  --image-width 960 `
  --image-height 540 `
  --depth-tolerance 0.15 `
  --mask-outside-policy ignore `
  --spatial-expand-radius 0 `
  --min-visible-views 1 `
  --min-vote-ratio 0.01
```

`human_confidence.ply` 为连续热力图：蓝=低，青=中低，黄=高，红=最高人体软证据。若跪姿演员/脚部仍偏蓝，再优先增加 `--view-count` 或调节软采样半径，不先增加空间扩张。

## 软深度 confidence 专用检查（推荐）

先运行下列命令，仅检查 `human_confidence.ply` 中两位演员的置信度，不使用空间扩张：

```powershell
python scripts\segment_humans_sags.py 0805-140403.ply `
  --output-dir outputs\scene_humans_soft_depth_confidence `
  --sags-root SAGS-main\SAGS-main\gaussiansplatting `
  --colmap-sparse sparse `
  --sam-checkpoint SAGS-main\SAGS-main\gaussiansplatting\dependencies\checkpoints\sam_vit_h_4b8939.pth `
  --groundingdino-config F:\GroundingDINO\groundingdino\config\GroundingDINO_SwinT_OGC.py `
  --groundingdino-checkpoint SAGS-main\SAGS-main\gaussiansplatting\dependencies\checkpoints\groundingdino_swint_ogc.pth `
  --view-count 12 `
  --image-width 960 `
  --image-height 540 `
  --depth-evidence-mode soft `
  --depth-soft-scale 0.35 `
  --mask-outside-policy ignore `
  --spatial-expand-radius 0 `
  --min-visible-views 1 `
  --min-vote-ratio 0.01
```

如果跪姿演员仍显著偏蓝，可只将：

```powershell
--depth-soft-scale 0.50
```

如果背景在 confidence 中变暖太多，则收紧为：

```powershell
--depth-soft-scale 0.25
```

待 confidence 中两位演员均有可靠青/黄/红证据后，再启用组件级局部扩张与最终阈值筛选。

## 低置信度增强色图

`human_confidence.ply` 的颜色已调整为增强低置信差异：近零为近黑蓝，随后蓝→青→绿→黄→红；红色在高置信度处饱和。每次运行同时输出 `confidence_summary.json`，用于查看真实置信度分位数。

以下为可直接复制的一行 PowerShell 命令（没有反引号换行）：

```powershell
python scripts\segment_humans_sags.py 0805-140403.ply --output-dir outputs\scene_humans_soft_depth_confidence --sags-root SAGS-main\SAGS-main\gaussiansplatting --colmap-sparse sparse --sam-checkpoint SAGS-main\SAGS-main\gaussiansplatting\dependencies\checkpoints\sam_vit_h_4b8939.pth --groundingdino-config F:\GroundingDINO\groundingdino\config\GroundingDINO_SwinT_OGC.py --groundingdino-checkpoint SAGS-main\SAGS-main\gaussiansplatting\dependencies\checkpoints\groundingdino_swint_ogc.pth --view-count 12 --image-width 960 --image-height 540 --depth-evidence-mode soft --depth-soft-scale 0.50 --mask-outside-policy ignore --spatial-expand-radius 0 --min-visible-views 1 --min-vote-ratio 0.01
```

运行后优先检查：

```text
outputs\scene_humans_soft_depth_confidence\human_confidence.ply
outputs\scene_humans_soft_depth_confidence\confidence_summary.json
```

## 实例级双演员模式（最新推荐）

该模式不再合并所有 person mask，而是构建两条独立 actor track。先检查：

```text
outputs\scene_humans_instance\actor_00_confidence.ply
outputs\scene_humans_instance\actor_01_confidence.ply
outputs\scene_humans_instance\instances.json
```

可直接复制的一行 PowerShell 命令：

```powershell
python scripts\segment_humans_sags.py 0805-140403.ply --output-dir outputs\scene_humans_instance --sags-root SAGS-main\SAGS-main\gaussiansplatting --colmap-sparse sparse --sam-checkpoint SAGS-main\SAGS-main\gaussiansplatting\dependencies\checkpoints\sam_vit_h_4b8939.pth --groundingdino-config F:\GroundingDINO\groundingdino\config\GroundingDINO_SwinT_OGC.py --groundingdino-checkpoint SAGS-main\SAGS-main\gaussiansplatting\dependencies\checkpoints\groundingdino_swint_ogc.pth --view-count 12 --image-width 960 --image-height 540 --depth-evidence-mode soft --depth-soft-scale 0.35 --mask-outside-policy ignore --instance-min-coverage 0.05 --max-actors 2 --min-actor-instances 2 --spatial-expand-radius 0 --min-visible-views 1 --min-vote-ratio 0.01
```

先不要启用空间扩张。确认 `actor_00/01_confidence.ply` 分别对应两位演员后，再对每个 actor 设计受限的局部补全和最终 `human_only.ply` 阈值。

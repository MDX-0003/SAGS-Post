# 舞台演员 3DGS 自动提取：环境配置与使用指南

## 1. 功能概述

本项目用于从一个 3D Gaussian Splatting（3DGS）PLY 模型中自动提取舞台中央表演者。

输入：

- 一个 3DGS 重建后的 PLY，例如 `0805-140403.ply`；
- 对应重建工程的 COLMAP 稀疏相机数据，例如 `sparse\cameras.txt`、`sparse\images.txt`。

输出：

- 仅保留演员 Gaussian 的 PLY；
- 人体置信度、每位演员置信度、SAM 提示图、多视图投票和运行耗时等诊断结果。

核心流程：

```text
3DGS PLY + COLMAP cameras
→ 真实相机渲染
→ GroundingDINO person 检测
→ SAM 人体实例分割
→ 参考视图 3D Gaussian actor seeds
→ 跨视图 SAM 正/负点提示
→ 多视图投票、肢体补全、远处背景清理
→ 最终 human_only.ply
```

当前默认策略针对舞台场景优化：**优先保留完整演员；允许少量邻近舞台 Gaussian；尽量删除远处观众、标牌和灯光。**

---

## 2. 标准目录结构

推荐工作目录：`F:\Projects\seg`

```text
F:\Projects\seg
├─ 0805-140403.ply
├─ sparse
│  ├─ cameras.txt
│  └─ images.txt
├─ SAGS-main\SAGS-main\gaussiansplatting
│  └─ dependencies\checkpoints
│     ├─ sam_vit_h_4b8939.pth
│     └─ groundingdino_swint_ogc.pth
├─ scripts\segment_humans_sags.py
├─ stage_human_seg
└─ outputs
```

默认还会使用 GroundingDINO 配置文件：

```text
F:\GroundingDINO\groundingdino\config\GroundingDINO_SwinT_OGC.py
```

若你的文件不在上述位置，可通过高级参数覆盖路径，见“高级参数”章节。

---

## 3. 环境配置

### 3.1 已验证环境

当前工程已验证的环境为：

| 项目 | 已验证版本 |
|---|---|
| Windows | Windows 10 / Windows 11 |
| Conda 环境名 | `sags-human` |
| Python | `3.10` |
| PyTorch | `2.6.0+cu124` |
| CUDA Toolkit / PyTorch CUDA | CUDA `12.4` |
| GPU | NVIDIA GPU，且 `torch.cuda.is_available()` 为 `True` |

### 3.2 激活环境

打开 PowerShell：

```powershell
cd F:\Projects\seg
conda activate sags-human
```

确认 GPU 可用：

```powershell
python -c "import torch; print('torch=', torch.__version__); print('cuda_available=', torch.cuda.is_available()); print('cuda=', torch.version.cuda)"
```

期望关键输出：

```text
cuda_available= True
```

### 3.3 Python 依赖

基础 Python 包：

```powershell
python -m pip install numpy scipy plyfile
```

此外必须已安装并可导入：

- CUDA 版本 PyTorch；
- `segment-anything`；
- 编译成功的 `GroundingDINO`（包含 `_C` 扩展）；
- SAGS / 3D Gaussian Splatting 的 `diff_gaussian_rasterization` CUDA 扩展。

请勿在 CPU-only PyTorch 环境下运行正式推理。

### 3.4 首次环境自检

以下命令不会执行 GPU 推理，只检查 PLY、COLMAP、模型路径和依赖：

```powershell
python scripts\segment_humans_sags.py 0805-140403.ply --output-dir outputs\preflight --dry-run
```

检查：

```text
outputs\preflight\report.json
```

其中应包含：

```json
"status": "dry_run",
"missing_requirements": []
```

若 `missing_requirements` 非空，请先按其提示修复环境或路径。

---

## 4. 最简正式运行

在 `F:\Projects\seg`，且已激活 `sags-human` 后运行：

```powershell
python scripts\segment_humans_sags.py 0805-140403.ply --output-dir outputs\final_humans
```

默认值：

- 使用 `24` 个均匀抽样的真实 COLMAP 相机；
- 最多提取 `2` 位演员；
- 参考视图为 `colmap_000001`；
- 速度档位为 `balanced`；
- 人体完整、背景清理和肢体补全均为 `0.5` 平衡值。

---

## 5. 常用命令行参数

| 参数 | 默认值 | 说明 |
|---|---:|---|
| `input_ply` | 必填 | 输入 3DGS PLY。 |
| `--output-dir` | `outputs\human_seg` | 输出目录。建议每次使用不同名称，便于比较。 |
| `--view-count` | `24` | 使用多少个真实 COLMAP 视图。最终结果建议 `24`；快速检查建议 `12`。 |
| `--max-actors` | `2` | 最大演员数。单人场景用 `1`。 |
| `--actor-reference-view` | `colmap_000001` | 初始锚定演员的视图。默认视图已针对当前案例验证；默认不合适时可填 `auto`。 |
| `--speed` | `balanced` | `fast`：快速预览；`balanced`：推荐；`quality`：至少 24 视图、完整分辨率。 |
| `--completeness` | `0.5` | `0.0–1.0`。越高越优先人体完整，保留更多腿、脚、衣摆和附近低置信 Gaussian。 |
| `--background-cleanup` | `0.5` | `0.0–1.0`。越高越强力清理远离演员的观众、标牌、灯光和其他背景。 |
| `--limb-expansion` | `0.5` | `0.0–1.0`。越高越积极补全与人体主体相连的低置信腿部、脚部和衣摆。 |
| `--dry-run` | 关闭 | 仅检查环境和路径，不进行推理。 |

### 5.1 三个高斯选择参数的方向

```text
completeness:       低 → 背景少、人物可能不完整；高 → 人物更完整、近处背景可能略多
background-cleanup: 低 → 少裁剪；高 → 更强清除远处背景
limb-expansion:     低 → 只保留人体主体；高 → 更积极补回腿、脚、衣摆
```

`0.5` 是已验证的平衡默认值。

---

## 6. 推荐参数组合

### 6.1 当前舞台场景：人物完整与背景平衡（推荐）

```powershell
python scripts\segment_humans_sags.py 0805-140403.ply --output-dir outputs\final_humans --completeness 0.6 --background-cleanup 0.7 --limb-expansion 0.6
```

### 6.2 跪姿演员腿部、脚部或衣摆不完整

```powershell
python scripts\segment_humans_sags.py 0805-140403.ply --output-dir outputs\more_complete --completeness 0.8 --background-cleanup 0.5 --limb-expansion 0.8
```

说明：人物会更完整，但允许少量靠近演员的舞台 Gaussian。

### 6.3 远处观众、标牌、灯光等背景仍偏多

```powershell
python scripts\segment_humans_sags.py 0805-140403.ply --output-dir outputs\cleaner --completeness 0.4 --background-cleanup 0.8 --limb-expansion 0.4
```

若演员边缘或脚部因此减少，优先将 `--background-cleanup` 从 `0.8` 降到 `0.6`。

### 6.4 快速预览

```powershell
python scripts\segment_humans_sags.py 0805-140403.ply --output-dir outputs\preview --speed fast
```

`fast` 使用最多 12 个视图和较小分辨率，只适合检查流程、检测框和 prompt overlay；正式结果请使用默认 `balanced`。

### 6.5 单人场景

```powershell
python scripts\segment_humans_sags.py scene.ply --output-dir outputs\one_actor --max-actors 1
```

---

## 7. 输出产物说明

所有输出都位于 `--output-dir` 指定的目录中。

### 7.1 最终 PLY

| 文件 | 说明 | 建议 |
|---|---|---|
| `human_only.ply` | **推荐最终文件**。演员 Gaussian + 远处背景清理。 | 优先使用。 |
| `human_only_clean.ply` | 与 `human_only.ply` 相同。 | 用于强调已做远处背景清理。 |
| `human_only_adaptive.ply` | 人物召回优先，不执行最后的远处背景空间包络裁剪。 | 当最终模型少脚、少腿时用来对照。 |
| `human_only_fixed.ply` | 保守多视图正证据版本。 | 背景一般更少，但人体可能不完整。 |

### 7.2 置信度与 actor 可视化

| 文件 | 说明 |
|---|---|
| `human_confidence.ply` | 所有 Gaussian 的人体置信度热力图。用于分析，不是最终二值提取结果。 |
| `actor_00_confidence.ply` | 第一位演员的互斥置信度可视化。 |
| `actor_01_confidence.ply` | 第二位演员的互斥置信度可视化。 |
| `actor_ambiguity_confidence.ply` | 两位演员之间或背景上的不确定区域。 |

### 7.3 诊断与审计文件

| 文件 / 目录 | 说明 |
|---|---|
| `views\*_actor_XX_prompt_overlay.png` | **最重要的诊断图**。检查每个视图中 SAM mask 和 3D seed 正点是否落在正确演员上。 |
| `views\*_rgb.png` | 3DGS 渲染图。 |
| `views\*_overlay.png` | GroundingDINO 检测框与初始 SAM 人体 mask。 |
| `actor_seeds.json` | 参考视图、演员框、3D Gaussian seeds 的索引和坐标。 |
| `confidence_summary.json` | 每位 actor 的投票、mask 面积、最终保留数量等统计。 |
| `gaussian_votes.csv` | 每个 Gaussian 的投票和最终保留标记，可用于离线分析。 |
| `report.json` | 运行状态、每个视图统计、最终保留 Gaussian 数量。 |
| `runtime.json` | 总运行时间与分阶段耗时，单位为秒。 |
| `run_config.json` | 本次实际使用的完整内部配置。 |

---

## 8. 运行时间与加速

程序结束时终端会打印：

```text
Total runtime: 123.4 seconds
Stage runtime (seconds): load_models=..., render_detect_initial_masks=..., actor_prompt_voting=..., postprocess_and_write=...
```

相同信息会写入：

```text
outputs\...\runtime.json
```

主要耗时阶段：

1. `load_models`：加载 SAGS、GroundingDINO 和 SAM；
2. `render_detect_initial_masks`：每个 COLMAP 视图的 3DGS 渲染、DINO 检测、初始 SAM 实例分割；
3. `actor_prompt_voting`：每位演员的 3D seeds 跨视图投影和 SAM 点提示；
4. `postprocess_and_write`：多视图投票、背景清理和 PLY 写出。

已采用且不改变算法结果的加速措施：

- 只使用真实 COLMAP 相机，避免无效虚拟相机；
- 均匀抽样相机视图；
- 缓存每个视图的渲染、DINO 检测和初始 SAM mask，避免重复渲染和重复检测；
- `fast` 档位用于快速预览。

速度选择建议：

| 目标 | 建议 |
|---|---|
| 首次检查环境 / 查看 prompt overlay | `--speed fast` |
| 正式提取 | 默认 `--speed balanced` |
| 对结果做最终对比 | `--speed quality` |

---

## 9. 常见问题

### 9.1 `human_only.ply` 人物太少，但 `human_confidence.ply` 人体看起来正确

提高人物完整和肢体补全：

```powershell
--completeness 0.8 --limb-expansion 0.8
```

并检查 `human_only_adaptive.ply` 是否包含缺失肢体。

### 9.2 远处背景仍然明显

提高远处背景清理：

```powershell
--background-cleanup 0.8
```

若仍不够，可同时把：

```powershell
--completeness 0.4 --limb-expansion 0.4
```

### 9.3 两位演员没有分开或 actor 文件混入对方

优先检查：

```text
views\*_actor_00_prompt_overlay.png
views\*_actor_01_prompt_overlay.png
actor_seeds.json
```

若默认参考视图没有清楚看到两位演员，改为：

```powershell
--actor-reference-view auto
```

### 9.4 路径或模型文件不在标准位置

查看高级参数：

```powershell
python scripts\segment_humans_sags.py --advanced --help
```

最常用高级路径参数：

```text
--sags-root
--colmap-sparse
--sam-checkpoint
--groundingdino-config
--groundingdino-checkpoint
```

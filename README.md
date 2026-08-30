# SAGS-Post — 3DGS 舞台演员自动分割（SAGS 后处理管线）

> 基于 `SAGS: Segment Anything in 3D Gaussians`(https://arxiv.org/abs/2401.17857) 的落地实现：**输入一个已训练好的 3DGS `scene.ply` + COLMAP 稀疏相机，自动提取舞台中央表演者，输出只含演员高斯的 `human_only.ply`**。

## 项目定位

本仓库**不是训练算法**，而是训练完成之后的**语义分割/编辑阶段**：

| 阶段 | 工具 | 输入 → 输出 |
|---|---|---|
| 训练/重建 | LiteGSWin（LiteGS + COLMAP） | 图片 → 每帧 `*.ply` + `sparse/` |
| **演员分割（本仓库）** | SAGS-Post | `*.ply` + `sparse/0` → `human_only.ply` |
| 融合/渲染 | supersplat tills（fuse_server） | 多帧 PLY → 合并场景 → 视频 |

与上游 SAGS 的区别（针对舞台场景的工程化改造）：
- **全自动**：GroundingDINO 文本检测 `person` 替代人工点击，SAM 逐框实例分割；
- **真实 COLMAP 相机渲染**（复用训练位姿），避免虚拟相机坐标系不一致导致黑图；
- **实例级 actor 轨迹**：跨视图关联每位演员（`--max-actors`），不合并 person mask，支持双演员/跪姿演员；
- **高斯软证据投票**：9 点足迹采样 + 软深度一致权重，改善脚部/衣摆/大尺度高斯召回；
- **组件级空间补全 + 背景包络清理**：保留完整演员，抑制舞台地面泄漏；
- **直接消费 LiteGS 产物**：标准 62 属性 3DGS PLY（`f_dc_*/f_rest_*/opacity/scale_*/rot_*`），零转换。

## 目录结构

```text
SAGS-Post/
├─ .venv/                          # uv 虚拟环境（Python 3.10，不入库）
├─ setup_sags.ps1                  # 一键部署脚本（uv + 本地 wheel + ninja + 全部补丁）
├─ requirements.txt                # 基础依赖
├─ scripts/segment_humans_sags.py  # 分割入口
├─ stage_human_seg/                # 主实现（renderer/pipeline/voting/instance_voting/colmap_cameras/...）
├─ tests/                          # 单元测试（13 项）
├─ sparse/                         # 0805 示例 COLMAP 相机（文本格式，演示用）
├─ SAGS-main/SAGS-main/gaussiansplatting/
│  ├─ submodules/                  # diff-gaussian-rasterization（ashawkey 修改版，已打补丁源码）
│  │                               # + simple-knn
│  └─ dependencies/
│     ├─ segment-anything/         # SAM（editable 安装）
│     ├─ GroundingDINO/            # 已打 torch 2.x 补丁（ms_deform_attn_cuda.cu）
│     └─ checkpoints/              # 权重目录（不入库，见下）
├─ docs/
│  ├─ UV_ENVIRONMENT_AND_FIELD_DEPLOYMENT.md   # 环境部署 + 现场替换指南（重要）
│  ├─ GPU_ENVIRONMENT_AND_RUN.md              # GPU 环境与运行说明
│  ├─ USAGE.md                                 # 参数与调参指南
│  ├─ SOLUTION_DESIGN.md                       # 技术方案
│  └─ DEVELOPMENT_LOG.md                       # 开发日志
└─ outputs/                         # 运行输出（不入库）
```

## 环境部署（uv 一键）

前置依赖（每台机器手动安装一次）：uv、NVIDIA 驱动、CUDA Toolkit 12.8、VS2022 + Desktop Development with C++、CMake 3.20+。

```powershell
cd <SAGS-Post 根目录>
.\setup_sags.ps1
```

脚本 6 步：前置检查 → Python 3.10 + venv → torch 2.7.0+cu128（**优先本地 wheel**）→ 基础依赖 → CUDA 扩展（ninja + sm_120）→ 分割模型 + 验证。断点续跑：`-SkipTo N`。

**已验证环境**（测试机 RTX 5080 / CUDA 12.8 / Windows）：torch 2.7.0+cu128、diff-gaussian-rasterization + simple-knn（sm_120 编译通过）、segment-anything、GroundingDINO `_C`（已打补丁）、transformers 4.44.2。Python 当前为 **3.10**（2026-08-30 自 3.11 切换：复用本地 cp310 torch wheel，与本机 LiteGSwin 完全同栈；测试机原始验证于 3.11）。

> 完整手动步骤、版本钉死理由与现场替换清单见 `docs/UV_ENVIRONMENT_AND_FIELD_DEPLOYMENT.md`。

## 权重准备（不入库，需手动放置）

以下文件放入 `SAGS-main/SAGS-main/gaussiansplatting/dependencies/checkpoints/`：

| 文件 | 大小 | 下载地址 | 用途 | 能否入 git |
|---|---|---|---|---|
| `sam_vit_h_4b8939.pth` | 2.4 GB | https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth | SAM ViT-H 分割 | ❌ >100MB，超 GitHub 单文件上限 |
| `groundingdino_swint_ogc.pth` | 662 MB | https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth | DINO 检测 | ❌ >100MB |

**bert-base-uncased（本地仓库相对路径，约 420 MB）**：`transformers` 相关文件已随仓库提交（`config.json`/`tokenizer.json`/`vocab.txt` 等），`model.safetensors`（约 420 MB）不入库（>100MB）。目录：`SAGS-main/SAGS-main/gaussiansplatting/dependencies/checkpoints/bert-base-uncased/`。配置 `text_encoder_type` 已指向该相对路径，`get_tokenlizer.py` 会自动锚定仓库根解析；目录缺失时回退 HuggingFace 下载。现场填充方式二选一：
```powershell
# 方式 A：setup 脚本自动下载填充（走 hf-mirror.com 镜像；检测到 model.safetensors 已存在时自动跳过）
.\setup_sags.ps1
# 或手动：
$env:HF_ENDPOINT = "https://hf-mirror.com"
.venv\Scripts\python.exe -c "import os; from transformers import AutoTokenizer, BertModel; d=r'SAGS-main/SAGS-main/gaussiansplatting/dependencies/checkpoints/bert-base-uncased'; os.makedirs(d, exist_ok=True); AutoTokenizer.from_pretrained('bert-base-uncased').save_pretrained(d); BertModel.from_pretrained('bert-base-uncased').save_pretrained(d)"
```
方式 B：从已配置好的机器整体拷贝 `checkpoints/bert-base-uncased/` 目录到现场（推荐离线环境）。

## 快速使用

```powershell
# 1. 环境自检（不执行 GPU 推理）
.venv\Scripts\python.exe scripts\segment_humans_sags.py 0805-140403.ply --output-dir outputs\preflight --dry-run

# 2. 单元测试
.venv\Scripts\python.exe -m unittest discover -s tests -v

# 3. 正式运行（最小参数：sags-root/checkpoints/view-count/分辨率/output-dir 均有默认值）
.venv\Scripts\python.exe scripts\segment_humans_sags.py 0805-140403.ply
#   → 输出到 result/0805/0805-140403/0805-140403-sags.ply（每帧独立目录，由 PLY 名推导）
#   真实数据：额外传 --colmap-sparse {frame}\sparse\0

# 默认值（仓库相对，任何机器部署路径下均可用）：
#   --sags-root            SAGS-main/SAGS-main/gaussiansplatting
#   --sam-checkpoint       .../checkpoints/sam_vit_h_4b8939.pth
#   --groundingdino-config .../GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py
#   --groundingdino-checkpoint .../checkpoints/groundingdino_swint_ogc.pth
#   --view-count 12   --image-width 960   --image-height 540
# 只需按需覆盖：--view-count 24（最终质量）、--completeness/--background-cleanup/--limb-expansion 等
```

### 常用参数

| 参数 | 默认 | 说明 |
|---|---:|---|
| `input_ply` | 必填 | 输入 3DGS PLY（标准 62 属性格式） |
| `--colmap-sparse` | `sparse/` | COLMAP 相机目录（文本或二进制，`sparse/0` 均可） |
| `--view-count` | 24 | 均匀抽样视图数；正式 24，快速 12 |
| `--max-actors` | 2 | 最大演员数 |
| `--speed` | balanced | fast/balanced/quality |
| `--completeness` | 0.5 | 人物完整度（越高保留更多肢体/邻近点） |
| `--background-cleanup` | 0.5 | 远处背景清理强度 |
| `--limb-expansion` | 0.5 | 肢体补全强度 |
| `--sags-root` | 仓库内路径 | gaussiansplatting 包目录或其父目录 |
| `--sam-checkpoint` / `--groundingdino-*` | 仓库内路径 | 权重与 DINO 配置 |

### 输出产物

| 文件 | 说明 |
|---|---|
| `{原名称}-sags.ply`（如 `0805-140403-sags.ply`） | **最终推荐**：演员高斯（已做背景清理）。默认输出目录 `result/<MMDD>/<帧名>/` 由输入 PLY 名推导（`{MMDD}-{HHMMSS}` 命名约定，**每帧独立目录**，同日期多帧互不覆盖；重跑自动清理可再生中间产物，保留 `-sags.ply` 与 `*_timing.json`），`run_config.json` 记录 `input_date/input_time` |
| `human_only.ply` | 与 `-sags.ply` 同内容（旧名称别名） |
| `human_only_clean.ply` / `_adaptive.ply` / `_fixed.ply` | 不同保留策略的对照版本 |
| `actor_XX_confidence.ply` | 每位演员的独立置信度热力图 |
| `human_confidence.ply` / `actor_ambiguity_confidence.ply` | 联合/模糊区域可视化 |
| `gaussian_votes.csv` | 逐高斯投票与保留标记 |
| `views/*_overlay.png` / `*_prompt_overlay.png` | **验收首看**：DINO 框 / SAM mask / actor prompt 叠加图 |
| `report.json` / `run_config.json` | 状态、配置 |
| `runtime.json` | 最新一次运行的计时（LiteGS 风格字段） |
| `<HHMMSS>_timing.json` | **每次运行新建**的计时记录（run_id 取自运行起始时间，历史不覆盖，可对比调参前后耗时） |

## 与现有流程的集成约定（LiteGSWin + supersplat tills）

前端触发 SSH 时按命名约定推导路径并传入，SAGS 无需改代码：

```text
PLY  : 前端从 CameraData\<日期>\ 选择，直接传绝对路径
位姿 : CameraData\{日期}\{完整日期}.ply  →  {litegs_path}\data\{日期}\{完整日期}\sparse\0
       （该 sparse 为 point_triangulator/undistorter 产物，含 cameras.bin + images.bin，SAGS 原生支持二进制）
环境级常量 : --sags-root / --sam-checkpoint / --groundingdino-config / --groundingdino-checkpoint
```

## 已知坑速查

| 现象 | 解法 |
|---|---|
| 编译时 cl 处理 .cu | `uv pip install ninja`（脚本已内置） |
| simple-knn `-e` 报 could not create pyd | 非 editable：`uv pip install . --no-build-isolation`（脚本已内置） |
| `BertModel has no get_head_mask` | 钉 `transformers==4.44.2`（脚本已内置） |
| 连不上 huggingface.co | bert 权重就位后完全离线（脚本检测到即跳过下载）；缺失时走 `HF_ENDPOINT=https://hf-mirror.com` 或从已配置机器整体拷贝目录（脚本已内置） |
| `uv trampoline ... entity not found` | uv 基础解释器 junction 在部分训练机上创建即损坏（疑似杀软干扰）；重跑 setup_sags.ps1 自动重建（已内置），手动：`rmdir` + `mklink /J` 指向 `cpython-3.10.20-...` |
| 导入 gaussiansplatting 失败 | `--sags-root` 传包目录或其父目录均可 |
| 虚拟相机黑图 | 必须用真实 COLMAP sparse（`--colmap-sparse`） |

## 验证状态（2026-08-14）

- 单元测试 **13/13** 通过；dry-run `missing_requirements: []`；
- **12 视图真实端到端探针 `status=ok`（90.7s）**：`human_only.ply` 保留 77,336/295,680 高斯（26.2%），双 actor 轨迹正常，审计产物齐全。

## 参考

- 论文：Hu et al., *Semantic Anything in 3D Gaussians*, arXiv:2401.17857
- 上游代码：https://github.com/XuHu0529/SAGS
- 渲染扩展：https://github.com/ashawkey/diff-gaussian-rasterization
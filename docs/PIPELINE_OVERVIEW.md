# SAGS-Post 算法流程 · 产物说明 · 调参指南

> 面向「快速理解」的入门文档。想了解环境部署/现场替换见 `docs/UV_ENVIRONMENT_AND_FIELD_DEPLOYMENT.md`；完整参数与调参历史见 `docs/USAGE.md` 和 `docs/DEVELOPMENT_LOG.md`。

## 1. 一句话理解

输入**一个训练好的 3DGS 场景 PLY** + **拍摄该场景的相机**（COLMAP sparse），自动把人从场景里抠出来：先在若干渲染视图里用 GroundingDINO 认出「人」、SAM 生成精确人体轮廓，再把 2D 轮廓「投票」回 3D 高斯，最后补全肢体、清理观众和背景，输出**只含演员的高斯 PLY**。

```text
scene.ply + COLMAP 相机
   │
   ▼
[1] 读取并过滤高斯 ──────────────► 剔除低不透明度/异常尺度/离群点
   │
   ▼
[2] 按视图渲染 (SAGS rasterizer) ─► 每个视图得到 RGB + 深度 + alpha
   │
   ▼
[3] DINO 检出 person → SAM 实例掩码 ─► 每个视图的 2D 人体证据
   │
   ▼
[4] 参考视图锚定演员 3D 种子 ─────► 每个演员挑一组高置信高斯
   │
   ▼
[5] 跨视图投票 ─────────────────► 3D 种子投影到各视图 → SAM 点提示 →
   │                              高斯足迹落在人轮廓内的软证据累计
   ▼
[6] 后处理 ──────────────────────► 多视图支持 + 肢体补全 + 背景包络清理
   │
   ▼
[7] 写出结果 ────────────────────► {名称}-sags.ply + 审计产物
```

## 2. 分阶段说明（与计时文件的 stage_seconds 键一一对应）

| 阶段（计时键） | 做什么 | 关键细节 |
|---|---|---|
| `load_input` | 读 PLY，过滤无效高斯 | 剔除低不透明度（sigmoid < 0.01）、尺度异常大、坐标离群的高斯 |
| `dependency_check` | 环境自检 | CUDA/rasterizer/SAM/DINO/权重/配置文件是否齐全 |
| `load_models` | 加载分割模型 | SAM ViT-H（约 2.4GB）+ GroundingDINO，加载到 GPU |
| `render_detect_initial_masks` | 逐视图渲染 + 2D 检测 | 每视图：渲染 RGB/深度/alpha → DINO 检出全部 person → SAM 对每个框生成实例掩码；视图质量不达标（可见高斯过少等）会被拒投 |
| `select_actor_seeds` | 锚定演员 | 在参考视图里选评分最高的 `--max-actors` 个主实例，投影为 3D 高斯种子（`--actor-seed-count` 个/演员） |
| `actor_prompt_voting` | 跨视图投票 | 每演员的 3D 种子投影到每个视图 → 用种子点做 SAM 点提示 → 得到该视图的演员掩码 → 统计每颗高斯的足迹覆盖率（中心+8 邻点采样，落在人掩码且深度一致才算正证据）→ 跨视图累计 |
| `postprocess_and_write` | 后处理 + 写出 | 多视图支持门槛 → 高置信种子 → 肢体补全（连接到核心的低置信区域）→ 背景包络清理 → 写出 PLY/CSV/JSON |

## 3. result 目录产物说明

输出目录默认 `result/<MMDD>/<帧名>/`（由输入 PLY 名 `{MMDD}-{HHMMSS}` 推导；每帧一个独立目录，同日期多帧互不覆盖，重跑自动清理可再生中间产物、保留 `-sags.ply` 与 `*_timing.json` 历史）。

### 3.1 最终结果 PLY（进 viewer / 前端直接使用）

| 文件 | 含义 | 建议 |
|---|---|---|
| `{原名称}-sags.ply`（如 `0805-140403-sags.ply`） | **最终演员 PLY**：默认 `adaptive_actor` 保留策略 + 背景清理后的结果 | **优先使用** |
| `human_only.ply` | 与 `-sags.ply` 内容完全相同 | 旧名称别名 |
| `human_only_clean.ply` | 与 `human_only.ply` 相同（强调已做背景清理） | 对照用 |
| `human_only_adaptive.ply` | 召回优先版：**不做**最后的背景空间包络裁剪 | 当最终模型缺腿少脚时对照 |
| `human_only_fixed.ply` | 保守版：仅多视图正票证据门槛 | 背景最少，但人物可能不完整 |

### 3.2 置信度可视化 PLY（分析用，不是二值结果）

| 文件 | 含义 |
|---|---|
| `human_confidence.ply` | 所有高斯的人体置信度热力图（蓝→青→黄→红 = 低→高） |
| `actor_00_confidence.ply` / `actor_01_confidence.ply` | 每位演员的**互斥**置信度（点已按演员划分） |
| `actor_ambiguity_confidence.ply` | 两位演员之间/与背景的模糊区域 |

### 3.3 审计与诊断文件

| 文件 | 含义 |
|---|---|
| `gaussian_votes.csv` | 逐高斯明细：可见视图数、正票、负票、正票覆盖率、是否保留 |
| `actor_seeds.json` | 每演员：参考视图、检测框、3D 种子高斯索引与坐标 |
| `confidence_summary.json` | 各保留策略的数量统计 + 每视图每演员的投票审计（prompt 点数、掩码占比、接受与否） |
| `report.json` | 运行状态、每视图质量统计、最终保留数 |
| `run_config.json` | 本次完整配置（含 `input_date`/`input_time`） |
| `runtime.json` | 最新一次运行的计时 |
| `<HHMMSS>_timing.json` | **每次运行新建**的计时记录（历史保留，可对比调参前后耗时） |
| `virtual_cameras.json` | 实际使用的相机（source 为 colmap 或 virtual） |

### 3.4 views/ 目录（每视图的中间产物，验收第一优先）

| 文件 | 含义 |
|---|---|
| `*_rgb.png` | 该视图的 3DGS 渲染图 |
| `*_overlay.png` | GroundingDINO 检测框 + SAM 人体掩码叠加 |
| `*_actor_XX_prompt_overlay.png` | **最重要**：该演员的 SAM 点提示掩码 + 3D 种子投影点叠加——先看它确认识别是否正确落在演员身上 |
| `*_depth.npy` / `*_alpha.npy` | 渲染深度 / alpha（审计） |
| `*_detections.json` | DINO 检测框与置信度 |
| `*_person_mask.npy` / `*_instance_XX_mask.npy` / `*_actor_XX_prompt_mask.npy` | 各类掩码原始数据 |

## 4. 影响效果的参数

### 4.1 效果参数（调这些影响分割质量）

| 参数 | 默认 | 作用 | 什么情况下调 |
|---|---:|---|---|
| `--view-count` | 12 | 使用的真实视图数 | 结果不稳定/演员多遮挡 → 24（耗时约翻倍） |
| `--max-actors` | 2 | 最多保留几位演员 | 场景超过 2 人 → 增大 |
| `--completeness` | 0.5 | 人物完整度：越高越优先保留肢体、脚部、衣摆及邻近点 | 缺腿缺脚 → 0.8 |
| `--background-cleanup` | 0.5 | 远处背景清理强度：越高清得越狠 | 观众/标牌残留 → 0.8；演员边缘被切 → 0.4 |
| `--limb-expansion` | 0.5 | 肢体补全：越低置信区域补得越积极 | 跪姿演员/脚部缺失 → 0.8 |
| `--speed` | balanced | 档位：fast(768×432,≤12 视图) / balanced(960×540) / quality(≥24 视图) | 预览用 fast，正式用 balanced/quality |
| `--actor-reference-view` | colmap_000001 | 锚定演员的初始视图 | 默认视图看不到演员 → `auto` 自动选 |
| `--box-threshold`（隐藏） | 0.28 | DINO 检出灵敏度 | 漏检人（框没框到）→ 0.22~0.25 |
| `--text-threshold`（隐藏） | 0.22 | 文本匹配阈值 | 一般不调 |
| `--actor-seed-count`（隐藏） | 40 | 每演员 3D 种子数 | 种子太少 → 增大 |
| `--final-actor-min-positive-views`（隐藏） | 3 | 高置信证据所需最小视图数 | 演员多被遮挡 → 降到 2 |
| `--final-actor-core-envelope-margin`（隐藏） | 0.45 | 背景包络余量（`--background-cleanup` 映射到此） | 一般不直接调 |

### 4.2 环境/路径参数（不影响效果，只决定跑不跑得起来）

| 参数 | 默认 | 说明 |
|---|---:|---|
| `input_ply` | 必填 | 输入 PLY（标准 62 属性 3DGS 格式） |
| `--colmap-sparse` | 仓库示例 sparse | 相机目录（文本或二进制 `sparse/0` 均可），**真实数据必须传** |
| `--output-dir` | `result/<MMDD>/<帧名>/` | 输出目录（由 PLY 名推导，每帧独立） |
| `--sags-root` / `--sam-checkpoint` / `--groundingdino-config` / `--groundingdino-checkpoint` | 仓库相对路径 | 环境级，一般不用传 |
| `--image-width` / `--image-height` | 960 / 540 | 渲染分辨率 |
| `--device` | cuda | 推理设备 |
| `--dry-run` | 关 | 只做环境自检不推理 |

### 4.3 内置策略（代码内固定，不暴露 CLI）

这几个默认策略决定了结果为什么是这样，调不动但需要知道：

| 策略 | 含义 | 为什么这样设计 |
|---|---|---|
| `mask_outside_policy = ignore` | 2D 人体掩码**外**的高斯**不记负票** | 同一演员在其他视图被遮挡时不会被误杀（召回优先） |
| `depth_evidence_mode = soft` | 高斯中心与渲染表面深度**不严格一致**时仍给软证据 | 脚部/衣物/大尺度高斯深度常有偏差，硬阈值会清零证据 |
| `spatial_expand_radius 0.10 / 2 轮 / 2 邻居` | 高置信种子按**组件**局部扩张补全 | 全局扩张会沿地面漏到背景，组件级扩张兼顾补全与干净 |
| `final_retention_mode = adaptive_actor` | 按每位演员**相对**阈值保留 + 背景包络 | 兼顾演员完整与背景排除 |
| `actor_prompt_mode = seed_transfer` | 3D 种子 → 跨视图 SAM 点提示 | 比纯 mask 投票更抗姿态/遮挡变化 |

## 5. 调参决策路径（结果不理想时按这个顺序走）

```text
结果不理想？
  │
  ▼ 第 1 步（永远先做）：
  看 views/*_actor_XX_prompt_overlay.png 和 actor_XX_confidence.ply
  │
  ├─ 掩码/种子没落在演员身上（2D 就错了）↓
  │     --actor-reference-view auto · --box-threshold 0.25 · 检查 sparse 相机
  │
  └─ 掩码正确但 3D 结果差 ↓
        ├─ 演员缺腿/缺脚/衣摆 → --completeness 0.8 --limb-expansion 0.8
        ├─ 观众/背景残留      → --background-cleanup 0.8（或 --completeness 0.4）
        ├─ 两位演员没分开     → --actor-reference-view auto · --max-actors 2
        ├─ 整体不稳定/时好时坏 → --view-count 24
        └─ 仍不行            → 调 --final-actor-min-positive-views 2 等隐藏参数
```

## 6. 快速上手

```powershell
cd E:\work\26.7_SKNJ\SAGS

# 环境自检
.venv\Scripts\python.exe scripts\segment_humans_sags.py 0805-140403.ply --dry-run

# 完整运行（输出到 result/0805/0805-140403/0805-140403-sags.ply）
.venv\Scripts\python.exe scripts\segment_humans_sags.py 0805-140403.ply

# 真实数据（传相机）
.venv\Scripts\python.exe scripts\segment_humans_sags.py E:\work\26.7_SKNJ\LiteGSWin\results\0720\0720-002801.ply --colmap-sparse E:\work\26.7_SKNJ\LiteGSWin\data\0720\130-2026-07-20-002801\sparse\0
```

## 7. 常见疑问

| 问 | 答 |
|---|---|
| `-sags.ply` 和 `human_only.ply` 有什么区别 | 内容相同，只是新命名约定 |
| `human_only_adaptive.ply` 为什么有时候更好 | 它不做最后背景裁剪，人物更完整；代价是背景可能略多 |
| 计时文件里 stage_seconds 怎么看 | 对应第 2 节表格的阶段；想加速主要看 `render_detect_initial_masks` 和 `actor_prompt_voting`（与视图数成正比） |
| 为什么需要真实相机 sparse | 虚拟相机坐标系与训练不一致会导致黑图/错位；真实 sparse 是位姿复用的关键 |
| 输出目录怎么控制 | 默认 `result/<MMDD>/<帧名>/` 由 PLY 名推导（每帧独立目录）；也可显式传 `--output-dir` |
| 权重在哪 | 见 README「权重准备」：SAM/DINO 放 `checkpoints/`，bert-base-uncased 在 `checkpoints/bert-base-uncased/` |

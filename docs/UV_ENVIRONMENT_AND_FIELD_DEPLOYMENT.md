# SAGS uv 环境部署与现场替换指南

> 状态：本文档对应 `setup_sags.ps1` 一键部署方案，目标硬件为 RTX 5080 (sm_120) / CUDA 12.8 / Python 3.10 / torch 2.7.0+cu128（cp310 wheel），与 LiteGSWin 完全同栈（本机 LiteGSWin 的 3.10 venv 即运行同款 torch/torchvision/torchaudio）。

## 1. 部署总览

```text
SAGS/
├─ .venv/                          # uv 创建的 Python 3.10 虚拟环境（不进版本库）
├─ setup_sags.ps1                  # 一键部署脚本（镜像 LiteGSWin/setup.ps1 模式）
├─ scripts/segment_humans_sags.py  # 分割入口
├─ stage_human_seg/                # 主实现（renderer/pipeline/voting/instance_voting/colmap_cameras...）
├─ sparse/                         # 0805 示例 COLMAP 文本 sparse（仅示例，勿用于真实数据）
├─ SAGS-main/SAGS-main/gaussiansplatting/
│  ├─ submodules/diff-gaussian-rasterization/   # ashawkey 修改版 rasterizer（+depth/alpha），需编译
│  ├─ submodules/simple-knn/                     # 需编译
│  └─ dependencies/
│     ├─ segment-anything/          # 纯 Python，editable 安装
│     ├─ GroundingDINO/             # 需编译 _C（MSDeformAttn）
│     └─ checkpoints/               # 权重目录（已就位，无需下载）
│        ├─ sam_vit_h_4b8939.pth        (2.56 GB)
│        └─ groundingdino_swint_ogc.pth (694 MB)
└─ outputs/                         # 运行输出
```

## 2. 前置依赖（每台机器手动安装一次）

| 工具 | 说明 | 验证 |
|---|---|---|
| uv | 包管理器 | uv --version |
| NVIDIA 驱动 | 最新 | nvidia-smi |
| CUDA Toolkit 12.8 | 编译扩展用 | nvcc --version |
| VS 2022 + Desktop Development with C++ | MSVC cl.exe | cl 可运行 |
| CMake 3.20+ | 扩展构建 | cmake --version |

> 注意：setup_sags.ps1 步骤 0 会自动探测上述工具并检查 MSVC 路径，缺失会给出红色报错。

## 3. 一键部署（测试机已验证流程）

```powershell
cd E:\work\26.7_SKNJ\SAGS
.\setup_sags.ps1
```

脚本分 6 步：0 前置检查 → 1 Python 3.10 + .venv → 2 torch 2.7.0+cu128 → 3 pip 依赖 → 4 CUDA 扩展编译（diff-gaussian-rasterization + simple-knn，耗时数分钟）→ 5 segment-anything + GroundingDINO(_C) + 验证。

断点续跑：-SkipTo N 从第 N 步开始（如 -SkipTo 4 只重编 CUDA 扩展，-SkipTo 5 只跑验证）。

> **torch 安装加速/断点**：脚本第 2 步优先使用本地 wheel `torch-2.7.0+cu128-cp310-cp310-win_amd64.whl`（与 LiteGSWin/setup.ps1 的本地 .whl 模式一致）。查找顺序：`-TorchWheel` 参数 → 仓库根目录 → 仓库父目录。该 wheel **安装后保留不删**，现场可直接拷贝复用，绕开 CDN 慢速/断流问题。若需手动下载：
>
> ```powershell
> # 支持断点续传，中断后重跑即可继续
> curl.exe -L -C - -o torch-2.7.0+cu128-cp310-cp310-win_amd64.whl https://download.pytorch.org/whl/cu128/torch-2.7.0%2Bcu128-cp310-cp310-win_amd64.whl
> ```

## 4. 手动步骤（等价命令，便于排查）

```powershell
cd E:\work\26.7_SKNJ\SAGS
uv python install 3.10
uv venv --python 3.10 .venv
# 方式 A（推荐）：本地 wheel 安装 —— 把 $TORCH_WHEEL 指向你持有的 .whl 路径即可
$TORCH_WHEEL = "D:\downloads\torch-2.7.0+cu128-cp310-cp310-win_amd64.whl"   # ← 改成你的实际路径（含空格请加引号）
uv pip install $TORCH_WHEEL torchvision==0.22.0 torchaudio==2.7.0 --index-url https://download.pytorch.org/whl/cu128
#   - torch 本体来自本地 wheel（不联网、安装后原文件保留）；torchvision/torchaudio 仍需 cu128 index（各约 5-8MB）
#   - wheel 文件名中的 cp310 必须与 venv 的 Python 版本一致（本方案为 3.10）；cp311/cp312 不通用
#   - 之后任何 uv pip install 不会再动 torch（版本已满足），也不要把 $TORCH_WHEEL 删掉——现场机器可直接拷贝复用
#   - 等价 pip 写法（非 uv venv 时）：pip install "D:\downloads\torch-2.7.0+cu128-cp310-cp310-win_amd64.whl" torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128

# 方式 B（无本地 wheel）：在线安装（慢，可能断流；失败重跑 uv pip install 即可）
uv pip install torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install numpy scipy plyfile opencv-python pillow tqdm setuptools wheel

# CUDA 扩展（RTX 5080 为 sm_120；其它显卡按实际架构设置 CUDA_ARCHITECTURES）
$env:CUDA_ARCHITECTURES = 120

# 必须先装 ninja：torch 2.7 默认走 ninja 后端，无 ninja 时慢速 MSVC 顺序构建会把 .cu 误交给 cl 编译
uv pip install ninja

cd SAGS-main\SAGS-main\gaussiansplatting\submodules\diff-gaussian-rasterization
uv pip install -e . --no-build-isolation

# simple-knn 必须用非 editable（-e 会在打包阶段报 could not create pyd）
cd ..\simple-knn
uv pip install . --no-build-isolation

# 分割模型
cd ..\..\..\..\..\..\..
uv pip install -e SAGS-main\SAGS-main\gaussiansplatting\dependencies\segment-anything --no-build-isolation
uv pip install -e SAGS-main\SAGS-main\gaussiansplatting\dependencies\GroundingDINO --no-build-isolation

# 先钉 transformers==4.44.2 再装 GroundingDINO（避免其依赖拉到 5.x；5.x 移除了 BertModel.get_head_mask）
uv pip install "transformers==4.44.2"

# bert-base-uncased 权重（tokenizer + model.safetensors，约 420MB）落入 dependencies/checkpoints/bert-base-uncased/
# setup 脚本已内置：检测到 model.safetensors 即跳过下载；缺失时走 hf-mirror.com 镜像下载（失败仅警告，不中断）
# 手动等价命令（仅在权重缺失时需要执行）：
$env:HF_ENDPOINT = "https://hf-mirror.com"
.venv\Scripts\python.exe -c "import os; from transformers import AutoTokenizer, BertModel; d=r'SAGS-main/SAGS-main/gaussiansplatting/dependencies/checkpoints/bert-base-uncased'; os.makedirs(d, exist_ok=True); AutoTokenizer.from_pretrained('bert-base-uncased').save_pretrained(d); BertModel.from_pretrained('bert-base-uncased').save_pretrained(d)"
```

## 5. 验证

```powershell
# 依赖自检（dry-run，不执行 GPU 推理）
.venv\Scripts\python.exe scripts\segment_humans_sags.py 0805-140403.ply --output-dir outputs\preflight --dry-run

# 检查 outputs\preflight\report.json 中 missing_requirements 必须为 []
```

```powershell
# 单元测试（13 项）
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## 6. 正式运行（示例，0805 数据）

```powershell
.venv\Scripts\python.exe scripts\segment_humans_sags.py 0805-140403.ply --output-dir outputs\final_humans --sags-root SAGS-main\SAGS-main\gaussiansplatting --colmap-sparse sparse --sam-checkpoint SAGS-main\SAGS-main\gaussiansplatting\dependencies\checkpoints\sam_vit_h_4b8939.pth --groundingdino-config SAGS-main\SAGS-main\gaussiansplatting\dependencies\GroundingDINO\groundingdino\config\GroundingDINO_SwinT_OGC.py --groundingdino-checkpoint SAGS-main\SAGS-main\gaussiansplatting\dependencies\checkpoints\groundingdino_swint_ogc.pth --view-count 12 --image-width 960 --image-height 540
```

> 说明：`--groundingdino-config` 必须显式传入（代码默认值是另一台机器的绝对路径）。

## 7. 现场替换清单（测试机 → 现场硬件）

现场不需要改动 SAGS 代码，只需替换以下内容：

### 7.1 硬件/环境替换

| 项 | 测试机（已验证） | 现场 | 动作 |
|---|---|---|---|
| GPU | RTX 5080, sm_120, 16GB | 现场显卡 | setup_sags.ps1 自动探测架构；如非 sm_120，脚本按 torch.cuda.get_device_capability() 自动设置 CUDA_ARCHITECTURES |
| CUDA Toolkit | 12.8 | 同版本或更高 | 与 torch cu128 wheel 匹配即可 |
| Python | 3.10 | 同 | uv 自动管理（须与 torch wheel 的 cp310 标签一致） |
| 驱动 | 577.00 | 现场 | 安装最新驱动 |
| 显存 | 16GB | 建议 ≥12GB | SAM ViT-H + DINO 约需 10-14GB；不足时改 SAM vit_b |

### 7.2 路径替换（数据约定，前端已对齐）

```text
PLY 输入 : 由前端从 CameraData\<日期>\ 下选择并传入（SSH 触发时直接传绝对路径）
位姿复用 : 前端由 PLY 名推导 sparse 路径并显式传入 --colmap-sparse
           CameraData\{日期}\{完整日期}.ply  →  {litegs_path}\data\{日期}\{完整日期}\sparse\0
           （该 sparse 为点三角化/undistorter 产物，含 cameras.bin + images.bin，SAGS 原生支持二进制读取）
checkpoints : 环境级固定路径（随仓库部署，不需要按项目改）
bert-base-uncased : 仓库相对路径 SAGS-main\SAGS-main\gaussiansplatting\dependencies\checkpoints\bert-base-uncased\（config text_encoder_type 已指向；现场拷贝完整目录（含 model.safetensors）或由 setup_sags.ps1 自动填充——脚本检测到权重已存在即跳过下载，手动拷贝的目录被原样采用；model.safetensors 约 420MB 不入库）
sags-root   : 环境级固定路径（SAGS-main\SAGS-main\gaussiansplatting）
groundingdino-config : 环境级固定路径（GroundingDINO 仓库内 config）
```

### 7.3 现场部署步骤（冷启动）

1. 拷贝整个 SAGS/ 目录（不含 .venv、outputs）到现场机器，保持相对布局不变（colmap_cameras.py 依赖相对路径定位 SAGS-main/SAGS-main）。
2. 安装前置依赖（第 2 节）。
3. 运行 setup_sags.ps1（会自动重建 .venv 并编译）。
4. 运行 dry-run 验证 missing_requirements 为 []。
5. 用一帧真实数据做 12 视图探针（见第 8 节），检查 views/*_overlay.png。

## 8. 真实数据探针（推荐首跑）

```powershell
.venv\Scripts\python.exe scripts\segment_humans_sags.py <ply> --output-dir outputs\probe --sags-root SAGS-main\SAGS-main\gaussiansplatting --colmap-sparse <frame>\sparse\0 --sam-checkpoint SAGS-main\SAGS-main\gaussiansplatting\dependencies\checkpoints\sam_vit_h_4b8939.pth --groundingdino-config SAGS-main\SAGS-main\gaussiansplatting\dependencies\GroundingDINO\groundingdino\config\GroundingDINO_SwinT_OGC.py --groundingdino-checkpoint SAGS-main\SAGS-main\gaussiansplatting\dependencies\checkpoints\groundingdino_swint_ogc.pth --view-count 12 --image-width 960 --image-height 540 --depth-evidence-mode soft --mask-outside-policy ignore --min-visible-views 1 --min-vote-ratio 0.01
```

先检查 outputs\probe\views\*_actor_XX_prompt_overlay.png 和 actor_XX_confidence.ply，再验收 human_only.ply。

## 9. 已知坑（开发日志沉淀）

| 现象 | 解法 |
|---|---|
| GroundingDINO RandomResize 报 cannot unpack non-iterable int | 已修复于 semantic_models.py（强制 PIL Image 输入） |
| _C is not defined | GroundingDINO 未编译成功；检查 groundingdino/_C.cp310-win_amd64.pyd 存在且可导入；失败时重跑 uv pip install -e ...GroundingDINO --no-build-isolation |
| 虚拟相机黑图/每视图仅数个高斯可见 | 必须使用真实 COLMAP sparse（--colmap-sparse），不要用虚拟相机 |
| 导入 gaussiansplatting 失败 | --sags-root 传包目录或其父目录均可（renderer.py 自动解析） |
| DLL load failed 导入 _C | 多为 venv 中 torch 版本与 pyd 编译时不一致；在目标 venv 中重建 GroundingDINO |
| simple-knn `uv pip install -e` 报 could not create pyd | 该包无包结构，editable 打包失败；改用非 editable：`uv pip install . --no-build-isolation` |
| AttributeError: BertModel has no get_head_mask | transformers 装成了 5.x；钉回 4.x：`uv pip install "transformers<5"` |
| uv trampoline failed to spawn Python child process / entity not found | uv 的无版本号基础解释器 junction（`...\uv\python\cpython-3.10-windows-x86_64-none` → `cpython-3.10.20-...`）在部分训练机上**创建即损坏**（疑似杀软/过滤驱动干扰；uv 0.11.28/0.11.29 均可复现，主机从未复现）：穿越为空目录，所有 venv 跳板（`.venv\Scripts\python.exe`）报 `entity not found (os error 2)`，LiteGSWin venv 同样受害。重跑 setup_sags.ps1 会自动检测并重建（Step 1 新增自愈）；手动修复：`rmdir` 该 junction 后 `mklink /J` 指向 `cpython-3.10.20-windows-x86_64-none` |
| OSError: couldn't connect to huggingface.co | 国内网络被墙；bert 权重已就位时完全离线可用（setup 脚本检测到 model.safetensors 即跳过下载）；缺失时设 `HF_ENDPOINT=https://hf-mirror.com` 下载，或从已配置机器整体拷贝 bert-base-uncased 目录 |
| 无 ninja 时编译报 cl 处理 .cu | `uv pip install ninja` 后重编（torch 2.7 默认 ninja 后端） |

## 10. 版本记录

| 日期 | 内容 |
|---|---|
| 2026-08-14 | uv 方案首次部署完成（测试机 RTX 5080/CUDA 12.8）：Python 3.11.15 + torch 2.7.0+cu128（本地 wheel，3,338,323,327 字节，保留于仓库根目录）+ ninja + diff-gaussian-rasterization/simple-knn（sm_120）编译成功 + segment-anything + GroundingDINO(_C，已打 torch 2.x 补丁) + transformers 4.44.2 + bert-base-uncased tokenizer（hf-mirror 预下载）。验证：单元测试 13/13 通过；dry-run missing_requirements=[]；12 视图真实端到端探针 status=ok，90.7s，human_only.ply 保留 77,336/295,680 高斯（26.2%），actor_00/01 双轨迹正常 |
| 2026-08-30 | Python 3.11 → 3.10：复用本地 cp310 wheel（`C:\code\torch-2.7.0+cu128-cp310-cp310-win_amd64.whl`），与本机 LiteGSwin 同栈；wheel 查找顺序改为 `-TorchWheel` 参数 → 仓库根目录 → 仓库父目录。setup_sags.ps1 修复：① bert 权重已存在时跳过下载（现场手动拷贝的完整目录被原样采用）；② 移除 python 调用的 `2>$null` 重定向（PS 5.1 下与 `$ErrorActionPreference=Stop` 叠加会把 traceback 变成终止性错误，曾导致脚本在第 5 步中断、验证被跳过）；③ GPU 架构检测同样去雷；④ venv 存活检测改为校验实际 Python 版本。bert `model.safetensors` 已就位于 dependencies/checkpoints 并通过离线加载验证（transformers 4.44.2 + huggingface_hub 0.36.2） |
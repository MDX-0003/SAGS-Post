<#
.SYNOPSIS
    SAGS (Stage performer extraction) - One-click Windows setup script (PowerShell)

.DESCRIPTION
    Sets up the complete SAGS environment on a Windows machine with an NVIDIA GPU.
    Verified: RTX 5080 (sm_120) / CUDA 12.8 / Python 3.11 / torch 2.7.0+cu128.
    Run this from the repository root (the directory containing this script).

.PREREQUISITES
    Before running this script, install manually:
      1. uv (Python package manager)  -> https://docs.astral.sh/uv/
         powershell -c "irm https://astral.sh/uv/install.ps1 | iex"
      2. NVIDIA GPU Driver (latest)
      3. CUDA Toolkit 12.8  -> https://developer.nvidia.com/cuda-12-8-0-download-archive
      4. Visual Studio 2022 + "Desktop Development with C++"  (MSVC cl.exe)
      5. CMake 3.20+  -> https://cmake.org/download/

.EXAMPLE
    .\setup_sags.ps1
    .\setup_sags.ps1 -SkipTo 4                 (skip to CUDA extensions build)
    .\setup_sags.ps1 -SkipTo 5                 (skip to verification only)
#>

param(
    [string]$CudaPath = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8",
    [string]$VsMsbcPath = "",
    [switch]$SkipCudaExtensions = $false,
    [ValidateSet(0, 1, 2, 3, 4, 5)]
    [int]$SkipTo = 0
)

$ErrorActionPreference = "Stop"
$RootDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $RootDir

# uv progress bars go to stderr and can trip PowerShell error handling
$env:UV_NO_PROGRESS = "1"

# ---- repo-relative constants (SAGS-main checkout layout) ----
$GaussRoot  = "SAGS-main\SAGS-main\gaussiansplatting"
$Submodules = "$GaussRoot\submodules"
$Deps       = "$GaussRoot\dependencies"

Write-Host "==============================================" -ForegroundColor Cyan
Write-Host "  SAGS Environment Setup (uv + torch 2.7.0+cu128)" -ForegroundColor Cyan
if ($SkipTo -gt 0) { Write-Host "  (Skipping to step $SkipTo)" -ForegroundColor Yellow }
Write-Host "==============================================" -ForegroundColor Cyan
Write-Host ""

function Should-Run($step) { return $step -ge $SkipTo }

# ---- Step 0: Verify prerequisites ----
if (Should-Run 0) {
Write-Host "[0/6] Verifying prerequisites..." -ForegroundColor Yellow

$tools = @{
    "uv"    = "uv (Python package manager) - https://docs.astral.sh/uv/"
    "nvcc"  = "CUDA Toolkit 12.8 - https://developer.nvidia.com/cuda-downloads"
    "cmake" = "CMake 3.20+ - https://cmake.org/download/"
}
foreach ($tool in $tools.Keys) {
    if (-not (Get-Command $tool -ErrorAction SilentlyContinue)) {
        Write-Host "  ERROR: $tool not found on PATH. $($tools[$tool])" -ForegroundColor Red
        exit 1
    }
    Write-Host "  [OK] $tool"
}

$cudaVer = & nvcc --version 2>&1 | Select-String "release (\d+\.\d+)" | ForEach-Object { $_.Matches.Groups[1].Value }
if ($cudaVer -ne "12.8") {
    Write-Host "  WARNING: nvcc reports CUDA $cudaVer, expected 12.8 (torch wheels are cu128)" -ForegroundColor Yellow
}

$gpuCheck = & nvidia-smi --query-gpu=name --format=csv,noheader 2>$null
if ($gpuCheck) {
    Write-Host "  [OK] GPU: $($gpuCheck.Trim())"
} else {
    Write-Host "  WARNING: Could not detect GPU via nvidia-smi (extensions need GPU to run)" -ForegroundColor Yellow
}

# MSVC cl.exe detection (needed for CUDA extension compilation)
if ($VsMsbcPath) {
    $clPath = Join-Path $VsMsbcPath "cl.exe"
} else {
    $vsBase = "${env:ProgramFiles}\Microsoft Visual Studio\2022"
    if (Test-Path $vsBase) {
        $installPath = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -property installationPath 2>$null
        if (-not $installPath) { $installPath = $vsBase }
    } else {
        $installPath = $vsBase
    }
    $msvcDirs = Get-ChildItem (Join-Path $installPath "VC\Tools\MSVC") -Directory -ErrorAction SilentlyContinue | Sort-Object Name -Descending
    if ($msvcDirs) {
        $clPath = Join-Path $msvcDirs[0].FullName "bin\Hostx64\x64\cl.exe"
    }
}
if ($clPath -and (Test-Path $clPath)) {
    Write-Host "  [OK] MSVC: $clPath"
    $env:PATH = "$(Split-Path $clPath -Parent);$env:PATH"
} else {
    Write-Host "  WARNING: MSVC cl.exe not auto-detected. CUDA extension compilation will fail." -ForegroundColor Yellow
    Write-Host "           Install VS 2022 with 'Desktop Development with C++' or use -VsMsbcPath" -ForegroundColor Yellow
}
Write-Host ""
}

# ---- Step 1: Python 3.11 + venv ----
if (Should-Run 1) {
Write-Host "[1/6] Setting up Python 3.11 virtual environment..." -ForegroundColor Yellow

uv python install 3.11
if ($LASTEXITCODE -ne 0) {
    Write-Host "  WARNING: uv python install returned exit code $LASTEXITCODE" -ForegroundColor Yellow
}

$needRecreate = $true
if (Test-Path ".venv\pyvenv.cfg") {
    $cfg = Get-Content ".venv\pyvenv.cfg" -Raw
    if ($cfg -match 'home\s*=\s*(.+)$') {
        $homePath = $Matches[1].Trim()
        if (Test-Path (Join-Path $homePath "python.exe")) {
            Write-Host "  [SKIP] .venv already exists (home: $homePath)"
            $needRecreate = $false
        }
    }
}
if ($needRecreate) {
    if (Test-Path ".venv") { Remove-Item -Recurse -Force .venv }
    uv venv --python 3.11 .venv
    if ($LASTEXITCODE -ne 0) {
        Write-Host "  ERROR: Failed to create virtual environment." -ForegroundColor Red
        exit 1
    }
    Write-Host "  [OK] Virtual environment created"
}
Write-Host ""
}

# ---- Step 2: PyTorch ----
if (Should-Run 2) {
Write-Host "[2/6] Installing PyTorch 2.7.0 with CUDA 12.8..." -ForegroundColor Yellow
Write-Host "  Preferring local wheel if present (kept on disk, never deleted)..." -ForegroundColor Cyan
$localTorchWhl = Get-ChildItem -Path $RootDir -Filter "torch-2.7.0+cu128-cp311*.whl" -ErrorAction SilentlyContinue |
                  Sort-Object LastWriteTime -Descending | Select-Object -First 1

if ($localTorchWhl) {
    Write-Host "  Found local wheel: $($localTorchWhl.Name) ($([math]::Round($localTorchWhl.Length/1GB,2)) GB) - installing from it"
    uv pip install $localTorchWhl.FullName torchvision==0.22.0 torchaudio==2.7.0 --index-url https://download.pytorch.org/whl/cu128
} else {
    Write-Host "  No local wheel found, downloading from PyTorch CDN (slow, may stall; use -SkipTo 2 to retry)"
    uv pip install torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 --index-url https://download.pytorch.org/whl/cu128
}
if ($LASTEXITCODE -ne 0) {
    Write-Host "  ERROR: PyTorch install failed. If download stalls, manually download the wheel once and re-run:" -ForegroundColor Red
    Write-Host "    curl.exe -L -C - -o torch-2.7.0+cu128-cp311-cp311-win_amd64.whl https://download.pytorch.org/whl/cu128/torch-2.7.0%2Bcu128-cp311-cp311-win_amd64.whl" -ForegroundColor Red
    exit 1
}
Write-Host "  [OK] PyTorch 2.7.0+cu128 installed (local wheel kept at $($localTorchWhl.FullName))"
Write-Host ""
}

# ---- Step 3: Pip dependencies ----
if (Should-Run 3) {
Write-Host "[3/6] Installing pip dependencies..." -ForegroundColor Yellow
uv pip install numpy scipy plyfile opencv-python pillow tqdm setuptools wheel
if ($LASTEXITCODE -ne 0) {
    Write-Host "  ERROR: Dependency install failed." -ForegroundColor Red
    exit 1
}
Write-Host "  [OK] Dependencies installed"
Write-Host ""
}

# ---- Step 4: CUDA extensions ----
if (Should-Run 4) {
if (-not $SkipCudaExtensions) {
    Write-Host "[4/6] Compiling CUDA extensions (several minutes)..." -ForegroundColor Yellow

    # Detect GPU architecture (RTX 5080 -> sm_120)
    $arch = $null
    try {
        $archStr = .venv\Scripts\python.exe -c "import torch; cc=torch.cuda.get_device_capability(); print(f'{cc[0]}{cc[1]}')" 2>$null
        if ($archStr -match '^\d+$') { $arch = $archStr.Trim() }
    } catch { }
    if (-not $arch) {
        Write-Host "  GPU detection failed, defaulting to sm_120" -ForegroundColor Yellow
        $arch = "120"
    }
    $env:CUDA_ARCHITECTURES = $arch
    Write-Host "  GPU architecture: sm_$arch"

    # ninja is required: torch 2.7 defaults to ninja backend; without it,
    # the slow MSVC sequential path can mis-handle .cu files on this machine.
    Write-Host "  Installing ninja (torch build backend)..."
    uv pip install ninja
    if ($LASTEXITCODE -ne 0) { Write-Host "  WARNING: ninja install failed - CUDA extension builds may fail." -ForegroundColor Yellow }

    # 1) modified diff-gaussian-rasterization (ashawkey fork, +depth/alpha)
    Push-Location "$Submodules\diff-gaussian-rasterization"
    Write-Host "  Building diff-gaussian-rasterization..."
    uv pip install -e . --no-build-isolation
    if ($LASTEXITCODE -ne 0) {
        Write-Host "  ERROR: diff-gaussian-rasterization build failed." -ForegroundColor Red
        exit 1
    }
    Pop-Location

    # 2) simple-knn
    Push-Location "$Submodules\simple-knn"
    Write-Host "  Building simple-knn (non-editable; -e breaks on this package layout)..."
    uv pip install . --no-build-isolation
    if ($LASTEXITCODE -ne 0) {
        Write-Host "  ERROR: simple-knn build failed." -ForegroundColor Red
        exit 1
    }
    Pop-Location

    Write-Host ""
}
}

# ---- Step 5: segmentation models + verification ----
if (Should-Run 5) {
Write-Host "[5/6] Installing segmentation models + verifying..." -ForegroundColor Yellow

# segment-anything (pure python, torch)
Write-Host "  Installing segment-anything..."
uv pip install -e "$Deps\segment-anything" --no-build-isolation
if ($LASTEXITCODE -ne 0) { Write-Host "  WARNING: segment-anything install failed." -ForegroundColor Yellow }

# Pin transformers BEFORE installing GroundingDINO (its dep would otherwise pull latest 5.x).
# Must be ==4.44.2 (verified): transformers 5.x removed BertModel.get_head_mask, and later 4.x is unverified.
Write-Host "  Pinning transformers==4.44.2 (GroundingDINO needs get_head_mask)..."
uv pip install "transformers==4.44.2"
if ($LASTEXITCODE -ne 0) { Write-Host "  ERROR: transformers pin failed." -ForegroundColor Red; exit 1 }

# GroundingDINO (compiles MSDeformAttn _C; may need torch-2.x patches)
Write-Host "  Installing GroundingDINO (compiles _C) ..."
uv pip install -e "$Deps\GroundingDINO" --no-build-isolation
if ($LASTEXITCODE -ne 0) { Write-Host "  WARNING: GroundingDINO install failed - see docs/UV_ENVIRONMENT_AND_FIELD_DEPLOYMENT.md." -ForegroundColor Yellow }


# Pre-download bert-base-uncased INTO the repo-relative dir (model.safetensors ~420MB; gitignored).
# GroundingDINO loads from this local dir (config text_encoder_type points there); no HF access needed afterwards.
# Field machines can also copy the dir manually instead of downloading here.
Write-Host "  Pre-downloading bert-base-uncased into checkpoints/bert-base-uncased (HF mirror fallback)..."
$env:HF_ENDPOINT = "https://hf-mirror.com"
.venv\Scripts\python.exe -c "import os; from transformers import AutoTokenizer, BertModel; d=r'SAGS-main/SAGS-main/gaussiansplatting/dependencies/checkpoints/bert-base-uncased'; os.makedirs(d, exist_ok=True); t=AutoTokenizer.from_pretrained('bert-base-uncased'); t.save_pretrained(d); m=BertModel.from_pretrained('bert-base-uncased'); m.save_pretrained(d); print('saved to', d)" 2>$null
if ($LASTEXITCODE -ne 0) { Write-Host "  WARNING: bert pre-download failed (needs network once; you can copy the dir manually afterwards)." -ForegroundColor Yellow }

# Verification
$verifyScript = Join-Path $env:TEMP "sags_verify.py"
@"
import torch
print(f"PyTorch: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"Arch: sm_{''.join(map(str, torch.cuda.get_device_capability()))}")
try:
    import diff_gaussian_rasterization
    print("diff_gaussian_rasterization: OK")
except Exception as e:
    print("diff_gaussian_rasterization: FAIL", e)
try:
    import simple_knn
    print("simple_knn: OK")
except Exception as e:
    print("simple_knn: FAIL", e)
try:
    import segment_anything
    print("segment_anything: OK")
except Exception as e:
    print("segment_anything: FAIL", e)
try:
    import groundingdino
    from groundingdino.models import GroundingDINO
    import groundingdino._C
    print("groundingdino + _C: OK")
except Exception as e:
    print("groundingdino: FAIL", e)
"@ | Out-File -Encoding utf8 -FilePath $verifyScript

.venv\Scripts\python.exe $verifyScript
Remove-Item $verifyScript -ErrorAction SilentlyContinue
Write-Host ""
}

Write-Host "[6/6] Setup complete!" -ForegroundColor Green
Write-Host ""
Write-Host "  Next:  .venv\Scripts\python.exe scripts\segment_humans_sags.py 0805-140403.ply --output-dir outputs\preflight --dry-run"
Write-Host "  Full usage: docs/UV_ENVIRONMENT_AND_FIELD_DEPLOYMENT.md"
Write-Host "=============================================="
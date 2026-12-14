<#
.SYNOPSIS
Bootstrap the Gemini Render Studio local GPU workspace on Windows (zero API keys).

.PARAMETER StudioRoot
Directory on a high-capacity drive for model caches, virtualenvs, and renders.
Default: D:\ai-render-studio

.PARAMETER Skip3D
Skip installing the Hunyuan3D-2 Image-to-3D virtual environment.

.PARAMETER SkipVideo
Skip installing the Wan 2.2 / LTX-Video Image-to-Video virtual environment.
#>
param(
    [string]$StudioRoot = "D:\ai-render-studio",
    [switch]$Skip3D,
    [switch]$SkipVideo
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path

Write-Host "=== Gemini Render Studio Setup ===" -ForegroundColor Cyan
Write-Host "Studio root: $StudioRoot"

foreach ($sub in @("assets", "models", "renders\previews", "renders\frames", "renders\final")) {
    New-Item -ItemType Directory -Force -Path (Join-Path $StudioRoot $sub) | Out-Null
}

# 1. Install Blender and FFmpeg via winget if missing
if (-not (Get-Command blender -ErrorAction SilentlyContinue)) {
    Write-Host "[1/3] Installing Blender via winget..."
    winget install --id BlenderFoundation.Blender --accept-package-agreements --accept-source-agreements
}
if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
    Write-Host "[1/3] Installing FFmpeg via winget..."
    winget install --id Gyan.FFmpeg --accept-package-agreements --accept-source-agreements
}

# 2. Local AI Image-to-Video venv (Wan 2.2 TI2V-5B / LTX-Video via Diffusers)
if (-not $SkipVideo) {
    $videoVenv = Join-Path $StudioRoot ".venv-video"
    if (-not (Test-Path $videoVenv)) {
        Write-Host "[2/3] Creating AI Video venv at $videoVenv..."
        python -m venv $videoVenv
    }
    $vPip = Join-Path $videoVenv "Scripts\pip.exe"
    & $vPip install --upgrade pip
    & $vPip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
    & $vPip install "diffusers>=0.35.0" "transformers>=4.49.0" accelerate sentencepiece protobuf ftfy pillow imageio imageio-ffmpeg huggingface_hub safetensors spandrel
}

# 3. Local Image-to-3D venv (Hunyuan3D-2 + prebuilt custom_rasterizer + pure-Python mesh_processor)
if (-not $Skip3D) {
    $repoDir = Join-Path $StudioRoot "Hunyuan3D-2"
    if (-not (Test-Path $repoDir)) {
        Write-Host "[3/3] Cloning Tencent-Hunyuan/Hunyuan3D-2..."
        git clone https://github.com/Tencent-Hunyuan/Hunyuan3D-2.git $repoDir
    }
    # Copy pure-NumPy/SciPy mesh_processor.py so no C++ compiler is required
    $mpDest = Join-Path $repoDir "hy3dgen\texgen\differentiable_renderer\mesh_processor.py"
    Copy-Item -Force (Join-Path $ScriptDir "mesh_processor.py") $mpDest

    $venv3d = Join-Path $StudioRoot ".venv"
    if (-not (Test-Path $venv3d)) {
        Write-Host "[3/3] Creating 3D venv at $venv3d..."
        python -m venv $venv3d
    }
    $pip3d = Join-Path $venv3d "Scripts\pip.exe"
    & $pip3d install --upgrade pip
    & $pip3d install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
    # Pin transformers/diffusers versions compatible with Hunyuan3D-2 DINOv2 checkpoints
    & $pip3d install transformers==4.49.0 diffusers==0.32.2 huggingface_hub==0.29.3 tokenizers==0.21.1 `
        trimesh pymeshlab pygltflib xatlas rembg scipy pillow einops omegaconf opencv-python-headless accelerate
    Write-Host "NOTE: Install the prebuilt custom_rasterizer wheel matching Python 3.12 + Torch 2.7.0 + CUDA 12.8 from kijai/ComfyUI-Hunyuan3DWrapper releases into $venv3d." -ForegroundColor Yellow
}

Write-Host "Setup complete! Set GEMINI_STUDIO_ROOT=$StudioRoot if using a custom path." -ForegroundColor Green

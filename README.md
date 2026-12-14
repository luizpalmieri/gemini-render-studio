# Gemini Render Studio

A zero-API-key Antigravity / Gemini plugin that turns your local CPU and GPU into an AI-directed 3D and video render studio.

Gemini acts as **Director, Coder, and Visual Reviewer** directly from your existing Gemini plan (no external API keys inside scripts), while your local GPU runs **Wan 2.2 / LTX-Video**, **Hunyuan3D-2**, **Blender Cycles OptiX**, and **FFmpeg NVENC**.

## How It Works

```text
User Prompt / Image
        │
        ▼
  Gemini (Director) ──► Pitches a 3-Beat Action Storyboard
        │
        ├──► Engine A: Local AI Image-to-Video (Wan 2.2 TI2V-5B / LTX-Video)
        │              Fluid character acting, blinks, gestures, smoke, camera moves
        │
        ├──► Engine B: Local Image-to-3D (Hunyuan3D-2) + Blender Cycles OptiX
        │              Textured .glb mesh, multi-shot action rig, studio lighting
        │
        ▼
  Gemini (Visual QA) ──► Inspects contact sheets & preview PNGs, iterates
        │
        ▼
  FFmpeg NVENC Compositor ──► 1080p Lanczos upscale + kinetic animated captions + audio
```

## Features

- **Zero API Keys in Scripts:** All local generation and rendering run on open-weights models and local tools on your hardware.
- **Action-First Directing:** Ships with rules and skills that pitch concrete multi-beat action choreography instead of defaulting to static turntables.
- **Dual Local GPU Engines:**
  - **AI Image-to-Video & First+Last Frame (`scripts/generate_video_i2v.py` + `scripts/upscale_frames.py`):** Runs `Wan-AI/Wan2.2-TI2V-5B-Diffusers` (Apache 2.0) or `Lightricks/LTX-Video-0.9.5` on consumer 12–16 GB NVIDIA GPUs with optional `--last-image` **First+Last Frame anchoring** (eliminates late-clip prop drift), exports **lossless PNG frames**, and runs GPU **RealESRGAN 2× neural super-resolution** (`spandrel`) before final encoding.
  - **Image-to-3D + Blender (`scripts/generate_3d.py`, `scripts/render_blender_action.py`):** Runs `Tencent-Hunyuan/Hunyuan3D-2` on Windows without Visual Studio C++ Build Tools (via our pure-NumPy/SciPy `scripts/mesh_processor.py` drop-in) and renders in Blender Cycles OptiX/CUDA.
- **Kinetic Compositor (`scripts/compose_video.py`):** Hardware-accelerated `h264_nvenc` encoding (with `libx264` fallback), 1080p Lanczos upscaling, timed punch-in captions with outer glow, and optional audio muxing.

## Installation (Antigravity / Gemini)

Clone this repository into your global Gemini plugins directory:

```powershell
git clone https://github.com/luizpalmieri/gemini-render-studio.git "$env:USERPROFILE\.gemini\config\plugins\gemini-render-studio"
```

Or on macOS / Linux:

```bash
git clone https://github.com/luizpalmieri/gemini-render-studio.git ~/.gemini/config/plugins/gemini-render-studio
```

Restart or start a new turn in Antigravity and the **Gemini Render Studio** plugin (`local-render-studio` skill + studio rules) loads automatically.

## Local GPU Setup (Windows)

Run the included bootstrap script to install Blender, FFmpeg, and isolated Python virtual environments on a spacious drive (default `D:\ai-render-studio`):

```powershell
.\scripts\setup_studio.ps1 -StudioRoot D:\ai-render-studio
```

- Pass `-Skip3D` if you only need the AI Image-to-Video + FFmpeg pipeline.
- Pass `-SkipVideo` if you only need the Hunyuan3D-2 + Blender pipeline.

### Recommended Hardware

- **GPU:** NVIDIA RTX 12–16 GB+ VRAM (tested on RTX 4080 SUPER 16 GB)
- **RAM:** 32 GB system RAM recommended for Wan 2.2 CPU offloading
- **Storage:** ~40 GB free on `StudioRoot` drive for cached model weights

## Repository Layout

```text
gemini-render-studio/
├── plugin.json                        # Antigravity plugin manifest
├── LICENSE                            # MIT License
├── assets/logo.svg                    # Plugin icon
├── rules/AGENTS.md                    # Always-on directing & QA guidelines
├── skills/local-render-studio/
│   └── SKILL.md                       # Multi-engine production runbook
└── scripts/
    ├── setup_studio.ps1               # Windows GPU studio bootstrapper
    ├── generate_video_i2v.py          # Wan 2.2 / LTX-Video local I2V engine (lossless PNG handoff)
    ├── upscale_frames.py              # GPU RealESRGAN 2x neural super-resolution (spandrel)
    ├── generate_3d.py                 # Hunyuan3D-2 local Image-to-3D engine
    ├── mesh_processor.py              # Pure-NumPy/SciPy replacement for C++ mesh_processor
    ├── render_blender_action.py       # Blender Cycles OptiX action & turntable renderer
    └── compose_video.py               # FFmpeg NVENC upscaler & kinetic caption compositor
```

## License

MIT License — see [LICENSE](./LICENSE).

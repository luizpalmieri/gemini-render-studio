---
name: local-render-studio
description: Zero-API-key local GPU rendering studio for Gemini. Orchestrates character remastering, action choreography, local AI Image-to-Video (Wan 2.2 / LTX-Video), local Image-to-3D (Hunyuan3D-2) + Blender Cycles OptiX action scenes, visual QA, and FFmpeg NVENC compositing with kinetic captions. Use whenever the user wants to turn an image, meme, concept, or prompt into a rendered 3D model or animated video using their local CPU/GPU.
---

# Local Render Studio (Zero-API-Key GPU Workflow)

Gemini acts as **Director, Coder, and Visual Reviewer** directly from the user's Gemini plan—no API keys are required inside scripts. The user's local GPU executes all 3D reconstruction, video diffusion, raytracing, and video encoding.

Bundled helper scripts live alongside this plugin in `../../scripts/` (relative to this `SKILL.md`).

---

## Step 1: Hardware & Workspace Preflight

Before running heavy workloads:
1. Check GPU/VRAM (`nvidia-smi`), disk free space, and whether `GEMINI_STUDIO_ROOT` (default `D:\ai-render-studio`) already has `.venv` (3D) or `.venv-video` (AI Video), Blender, and FFmpeg installed.
2. If not initialized yet, bootstrap using `scripts/setup_studio.ps1` (keep large model caches on a spacious drive, never on a crowded `C:\` or inside an unrelated git repo).

---

## Step 2: Action Director (Pitch Before Rendering)

**Never default to a frozen turntable unless the user specifically asks for a turnaround.**

Before rendering, propose a concrete **3-Beat Action Treatment** tailored to the subject:
- **Beat 1 (Setup / Close-up):** Character intent, facial expression, prop interaction, camera angle.
- **Beat 2 (Core Action / Transition):** Main movement, exhale/impact/turn/gesture, camera move (whip pullback, push-in, tracking shot).
- **Beat 3 (Payoff / Tagline):** Final pose, secondary VFX (smoke, sparks, lighting pulse), and kinetic caption timing.

Then pick the best local GPU engine (or combine them):

| Goal | Engine | Script |
| :--- | :--- | :--- |
| **Fluid character acting** (blinks, hand gestures, smoke exhales, cinematic motion from a hero frame) | **Local AI Image-to-Video** (`Wan2.2-TI2V-5B` or `LTX-Video`) | `scripts/generate_video_i2v.py` |
| **True 3D asset + deterministic 3D lighting/camera** (reusable `.glb`, multi-shot studio cuts, exact shadows/pedestal) | **Hunyuan3D-2 + Blender Cycles OptiX** | `scripts/generate_3d.py` -> `scripts/render_blender_action.py` |
| **Best Quality Hybrid** | Generate clean 3D CGI hero frame (via `image-generator` or Blender `.glb` still) -> animate organically via **Wan 2.2 I2V** -> upscale & composite kinetic captions via **FFmpeg NVENC** | `generate_3d.py` / `render_blender_action.py` -> `generate_video_i2v.py` -> `compose_video.py` |

---

## Step 3: Asset Preparation (Hero Keyframe)

If the user provides a low-res image, meme with baked text, or noisy screenshot:
- Use the `image-generator` subagent to remaster a clean, high-resolution, text-free 3D CGI reference image.
- Inspect the result with `read_file` to verify character fidelity before passing it to the 3D or AI Video engine.

---

## Step 4A: Local AI Image-to-Video Engine (Wan 2.2 / LTX-Video)

Run inside the isolated video venv (`D:\ai-render-studio\.venv-video\Scripts\python.exe`):

```powershell
D:\ai-render-studio\.venv-video\Scripts\python.exe scripts/generate_video_i2v.py `
  --image <hero_frame.png> `
  --prompt "<detailed 3-beat action & camera prompt>" `
  --output <raw_action.mp4> `
  --engine wan22 `
  --width 704 --height 704 --frames 121 --fps 24 --steps 40 --offload model
```

**VRAM Guidance (Windows + CUDA):**
- **16 GB VRAM (RTX 4080 / 4080 SUPER / 4060 Ti 16GB):** Use `--engine wan22 --offload model` (or `--offload group` if VRAM spikes above 15 GB). Resolution `704x704` or `1280x704` (must be divisible by 32).
- **8–12 GB VRAM:** Use `--engine wan22 --offload sequential --width 512 --height 512` or `--engine ltx --width 512 --height 512` for rapid iteration.
- **Prompt Craft:** Describe continuous physical action chronologically (subject motion, facial expression changes, secondary physics like curling smoke or swaying hair, and camera motion). Avoid static words like "pose" or "statue".

Always inspect the automatically exported `<stem>_contact_sheet.png` via `read_file` before compositing. If motion is weak or morphs, refine the prompt or seed and re-run.

---

## Step 4B: Local Image-to-3D + Blender Cycles OptiX Engine

1. **Generate Textured `.glb` (Hunyuan3D-2):**
   ```powershell
   D:\ai-render-studio\.venv\Scripts\python.exe scripts/generate_3d.py `
     --input <clean_ref.jpg> `
     --output <model.glb>
   ```
   - Uses pinned `transformers==4.49.0`, `diffusers==0.32.2`, `huggingface_hub==0.29.3`, prebuilt `custom_rasterizer`, and pure-NumPy/SciPy `scripts/mesh_processor.py` (no Visual Studio C++ Build Tools needed).
   - Disables HuggingFace symlinks on Windows to prevent `WinError 1314`.

2. **Render Blender Preview & Visual QA:**
   ```powershell
   blender -b --python scripts/render_blender_action.py -- `
     --glb <model.glb> --out-dir <previews_dir> --mode preview --motion action --samples 32 --res 720
   ```
   - Inspect `preview_f001.png`..`preview_f150.png` via `read_file`. Check framing, lighting, materials, and sharpness:
     - **Sharpness Checklist (avoid blurry 3D renders):** keep camera DoF disabled (`use_dof = False`), zero out `Subsurface Weight` and `Coat Weight` on single-atlas AI meshes (SSS blurs across UV edges), keep compositor glare threshold `>= 4.5` (so only emissive lights bloom, not the character), use `filter_width = 1.05`, add subtle micro-bump (`0.035`), and render finals at `96+` samples so OpenImageDenoise does not smear texture detail.
   - Once verified, run `--mode render --samples 96 --res 1080`.

---

## Step 5: Kinetic Captions, Upscale & NVENC Encoding

Deliver both a clean 1080p master and a kinetic-captioned MP4 using hardware NVENC (`h264_nvenc`, automatic `libx264` fallback):

```powershell
D:\ai-render-studio\.venv-video\Scripts\python.exe scripts/compose_video.py `
  --video <raw_action.mp4> `
  --out-dir <final_dir> `
  --name <output_stem> `
  --width 1080 --height 1080 `
  --top-text "TOP CAPTION" --top-start 0.25 `
  --bottom-text "BOTTOM CAPTION" --bottom-start 3.0 `
  --caption-style punch
```

Verify the exported `<name>_check_start.png`, `<name>_check_mid.png`, and `<name>_check_end.png` via `read_file` before presenting the final MP4 files to the user.

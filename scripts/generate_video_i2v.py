"""Local GPU Image-to-Video action generator (zero API keys, lossless frame output).

Supports:
  - wan22 (default): Wan-AI/Wan2.2-TI2V-5B-Diffusers (Apache 2.0, 24fps, high-fidelity
    character acting, facial expressions, volumetric smoke, and camera motion).
  - ltx: Lightricks/LTX-Video-0.9.5 (fast iteration engine on 12-16 GB GPUs).

Always exports lossless PNG frames (avoiding low-bitrate export_to_video compression),
encodes a high-bitrate archival MP4 via FFmpeg (CQ 14 / CRF 14), and builds a visual
QA contact sheet so Gemini can verify motion and sharpness before compositing.
"""

import argparse
import os
import shutil
import subprocess
import time


def _configure_env(studio_root):
    models_root = os.path.join(studio_root, "models")
    os.environ.setdefault("HF_HOME", os.path.join(models_root, "hf_cache"))
    os.environ.setdefault("TORCH_HOME", os.path.join(models_root, "torch_cache"))


def _fit_dimensions(img, target_w, target_h, multiple=32):
    """Resize and center-crop an image cleanly to a multiple-of-N resolution."""
    from PIL import Image, ImageOps

    w = max(multiple, (target_w // multiple) * multiple)
    h = max(multiple, (target_h // multiple) * multiple)
    return ImageOps.fit(img.convert("RGB"), (w, h), method=Image.Resampling.LANCZOS)


def _to_pil(frame):
    import numpy as np
    from PIL import Image

    if isinstance(frame, Image.Image):
        return frame.convert("RGB")
    arr = np.asarray(frame)
    if arr.dtype != np.uint8:
        arr = (arr.clip(0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    return Image.fromarray(arr).convert("RGB")


def _find_ffmpeg():
    ff = shutil.which("ffmpeg")
    if ff:
        return ff
    winget_root = os.path.expandvars(r"%LOCALAPPDATA%\Microsoft\WinGet\Packages")
    if os.path.isdir(winget_root):
        for root, _, files in os.walk(winget_root):
            if "ffmpeg.exe" in files:
                return os.path.join(root, "ffmpeg.exe")
    return None


def _save_lossless_frames_and_mp4(frames, frames_dir, out_mp4, fps):
    """Write every frame as lossless PNG and encode a high-bitrate archival MP4."""
    os.makedirs(frames_dir, exist_ok=True)
    pil_frames = []
    for idx, fr in enumerate(frames, start=1):
        im = _to_pil(fr)
        im.save(os.path.join(frames_dir, f"frame_{idx:04d}.png"), compress_level=3)
        pil_frames.append(im)
    print(f"[FRAMES] Saved {len(pil_frames)} lossless PNGs to {frames_dir}", flush=True)

    ffmpeg = _find_ffmpeg()
    pattern = os.path.join(frames_dir, "frame_%04d.png")
    if ffmpeg:
        nvenc_cmd = [
            ffmpeg, "-y", "-framerate", str(fps), "-i", pattern,
            "-c:v", "h264_nvenc", "-preset", "p7", "-rc", "vbr", "-cq", "14",
            "-b:v", "0", "-spatial-aq", "1", "-temporal-aq", "1",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", out_mp4,
        ]
        res = subprocess.run(nvenc_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if res.returncode != 0:
            x264_cmd = [
                ffmpeg, "-y", "-framerate", str(fps), "-i", pattern,
                "-c:v", "libx264", "-crf", "14", "-preset", "slow",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", out_mp4,
            ]
            subprocess.run(x264_cmd, check=True)
    else:
        from diffusers.utils import export_to_video

        export_to_video(pil_frames, out_mp4, fps=fps)

    return pil_frames


def _save_qa_strip(pil_frames, out_dir, stem):
    """Save 6 evenly spaced QA frames + a 3x2 contact sheet for visual verification."""
    from PIL import Image

    if pil_frames is None or len(pil_frames) == 0:
        return []

    n = len(pil_frames)
    indices = sorted(set([0, n // 5, (2 * n) // 5, (3 * n) // 5, (4 * n) // 5, n - 1]))
    picked = []
    saved = []
    for idx in indices:
        im = pil_frames[idx]
        p = os.path.join(out_dir, f"{stem}_qa_f{idx + 1:03d}.png")
        im.save(p)
        picked.append(im)
        saved.append(p)

    cols = 3
    rows = (len(picked) + cols - 1) // cols
    thumb_w = 384
    thumb_h = int(thumb_w * picked[0].height / picked[0].width)
    sheet = Image.new("RGB", (thumb_w * cols, thumb_h * rows))
    for i, im in enumerate(picked):
        r, c = divmod(i, cols)
        sheet.paste(im.resize((thumb_w, thumb_h), Image.Resampling.LANCZOS), (c * thumb_w, r * thumb_h))
    sheet_path = os.path.join(out_dir, f"{stem}_contact_sheet.png")
    sheet.save(sheet_path)
    print(f"[QA] Contact sheet: {sheet_path}", flush=True)
    return saved


def run_wan22(args, img):
    import torch
    from diffusers import AutoencoderKLWan, WanImageToVideoPipeline

    model_id = args.model or "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
    print(f"[WAN2.2] Loading {model_id} (offload={args.offload})...", flush=True)

    vae = AutoencoderKLWan.from_pretrained(model_id, subfolder="vae", torch_dtype=torch.float32)
    pipe = WanImageToVideoPipeline.from_pretrained(
        model_id,
        vae=vae,
        torch_dtype=torch.bfloat16,
    )

    if args.offload == "sequential":
        pipe.enable_sequential_cpu_offload()
    elif args.offload == "group":
        pipe.enable_group_offload(
            onload_device=torch.device("cuda"),
            offload_device=torch.device("cpu"),
            offload_type="leaf_level",
            use_stream=True,
        )
    else:
        pipe.enable_model_cpu_offload()

    if hasattr(pipe.vae, "enable_tiling"):
        pipe.vae.enable_tiling()
    if hasattr(pipe.vae, "enable_slicing"):
        pipe.vae.enable_slicing()

    # Wan2.2-TI2V-5B requires width/height divisible by 32 and num_frames = 4*k + 1
    img_fit = _fit_dimensions(img, args.width, args.height, multiple=32)
    num_frames = ((args.frames - 1) // 4) * 4 + 1
    print(
        f"[WAN2.2] Generating {num_frames} frames @ {img_fit.width}x{img_fit.height}, "
        f"{args.steps} steps, cfg={args.guidance}, seed={args.seed}",
        flush=True,
    )

    gen = torch.Generator(device="cuda").manual_seed(args.seed)
    out = pipe(
        image=img_fit,
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        height=img_fit.height,
        width=img_fit.width,
        num_frames=num_frames,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance,
        generator=gen,
    ).frames[0]
    return out


def run_ltx(args, img):
    import torch
    from diffusers import LTXImageToVideoPipeline

    model_id = args.model or "Lightricks/LTX-Video-0.9.5"
    print(f"[LTX] Loading {model_id}...", flush=True)

    pipe = LTXImageToVideoPipeline.from_pretrained(model_id, torch_dtype=torch.bfloat16)
    if args.offload == "sequential":
        pipe.enable_sequential_cpu_offload()
    else:
        pipe.enable_model_cpu_offload()
    if hasattr(pipe.vae, "enable_tiling"):
        pipe.vae.enable_tiling()

    img_fit = _fit_dimensions(img, args.width, args.height, multiple=32)
    num_frames = ((args.frames - 1) // 8) * 8 + 1
    print(
        f"[LTX] Generating {num_frames} frames @ {img_fit.width}x{img_fit.height}, "
        f"{args.steps} steps, cfg={args.guidance}, seed={args.seed}",
        flush=True,
    )

    gen = torch.Generator(device="cuda").manual_seed(args.seed)
    out = pipe(
        image=img_fit,
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        width=img_fit.width,
        height=img_fit.height,
        num_frames=num_frames,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance,
        generator=gen,
    ).frames[0]
    return out


def main():
    parser = argparse.ArgumentParser(description="Local GPU Image-to-Video action generator (lossless PNG handoff).")
    parser.add_argument("--image", required=True, help="Sharp starting hero keyframe image")
    parser.add_argument("--prompt", required=True, help="Focused physical action & camera prompt")
    parser.add_argument(
        "--negative-prompt",
        default=(
            "blurry, out of focus, low resolution, compression artifacts, macroblocking, "
            "static statue, frozen pose, deformed hands, extra fingers, morphing cigarette, "
            "melting objects, distorted face, jittery flicker, text watermark, subtitles"
        ),
    )
    parser.add_argument("--output", required=True, help="Output high-bitrate MP4 path")
    parser.add_argument("--frames-out-dir", default=None, help="Directory for lossless PNG frames")
    parser.add_argument("--engine", choices=["wan22", "ltx"], default="wan22")
    parser.add_argument("--model", default=None, help="Optional custom HuggingFace model ID")
    parser.add_argument("--width", type=int, default=896, help="Video width (multiple of 32)")
    parser.add_argument("--height", type=int, default=896, help="Video height (multiple of 32)")
    parser.add_argument("--frames", type=int, default=97, help="Frame count (97 @ 24fps = 4.0s; 121 = 5.0s)")
    parser.add_argument("--fps", type=int, default=24, help="Output FPS")
    parser.add_argument("--steps", type=int, default=45, help="Denoising steps")
    parser.add_argument("--guidance", type=float, default=5.0, help="CFG guidance scale")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--offload",
        choices=["model", "group", "sequential"],
        default="model",
        help="VRAM offload mode (model=fast 16GB+, group=12-16GB, sequential=8-12GB)",
    )
    parser.add_argument(
        "--studio-root",
        default=os.environ.get("GEMINI_STUDIO_ROOT", r"D:\ai-render-studio"),
        help="Studio root for HuggingFace cache",
    )
    args = parser.parse_args()

    _configure_env(args.studio_root)

    import huggingface_hub.file_download as _hf_dl
    from PIL import Image

    _hf_dl.are_symlinks_supported = lambda cache_dir=None: False

    t0 = time.time()
    out_dir = os.path.dirname(os.path.abspath(args.output))
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(args.output))[0]
    frames_dir = args.frames_out_dir or os.path.join(out_dir, f"{stem}_frames")

    img = Image.open(args.image).convert("RGB")
    raw_frames = run_wan22(args, img) if args.engine == "wan22" else run_ltx(args, img)

    pil_frames = _save_lossless_frames_and_mp4(raw_frames, frames_dir, args.output, args.fps)
    _save_qa_strip(pil_frames, out_dir, stem)
    print(f"[DONE] Saved {args.output} ({len(pil_frames)} lossless frames) in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

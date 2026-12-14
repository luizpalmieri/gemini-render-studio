"""Local GPU Image-to-Video action generator (zero API keys).

Supports:
  - wan22 (default): Wan-AI/Wan2.2-TI2V-5B-Diffusers (Apache 2.0, 24fps, high-fidelity
    character acting, facial expressions, volumetric smoke, and camera motion).
  - ltx: Lightricks/LTX-Video-0.9.5 (fast iteration engine on 12-16 GB GPUs).

Exports both an MP4 video and evenly spaced keyframe PNGs so Gemini can visually
inspect motion progression and quality before final compositing.
"""

import argparse
import os
import time


def _configure_env(studio_root):
    models_root = os.path.join(studio_root, "models")
    os.environ.setdefault("HF_HOME", os.path.join(models_root, "hf_cache"))
    os.environ.setdefault("TORCH_HOME", os.path.join(models_root, "torch_cache"))
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def _fit_dimensions(img, target_w, target_h, multiple=32):
    """Resize and center-crop an image cleanly to a multiple-of-N resolution."""
    from PIL import Image, ImageOps

    w = max(multiple, (target_w // multiple) * multiple)
    h = max(multiple, (target_h // multiple) * multiple)
    return ImageOps.fit(img.convert("RGB"), (w, h), method=Image.Resampling.LANCZOS)


def _save_qa_strip(frames, out_dir, stem):
    """Save 5 evenly spaced frames + a horizontal contact strip for quick visual QA."""
    from PIL import Image

    if frames is None or len(frames) == 0:
        return []

    n = len(frames)
    indices = sorted(set([0, n // 4, n // 2, (3 * n) // 4, n - 1]))
    saved = []
    pil_frames = []
    for idx in indices:
        fr = frames[idx]
        if not isinstance(fr, Image.Image):
            import numpy as np

            arr = np.asarray(fr)
            if arr.dtype != np.uint8:
                arr = (arr.clip(0, 1) * 255).astype(np.uint8)
            fr = Image.fromarray(arr)
        pil_frames.append(fr)
        p = os.path.join(out_dir, f"{stem}_qa_f{idx + 1:03d}.png")
        fr.save(p)
        saved.append(p)

    # Also build a single 5-panel contact sheet for instant visual review
    thumb_w = 320
    thumb_h = int(thumb_w * pil_frames[0].height / pil_frames[0].width)
    sheet = Image.new("RGB", (thumb_w * len(pil_frames), thumb_h))
    for i, fr in enumerate(pil_frames):
        sheet.paste(fr.resize((thumb_w, thumb_h), Image.Resampling.LANCZOS), (i * thumb_w, 0))
    sheet_path = os.path.join(out_dir, f"{stem}_contact_sheet.png")
    sheet.save(sheet_path)
    print(f"[QA] Contact sheet: {sheet_path}", flush=True)
    return saved


def run_wan22(args, img):
    import torch
    from diffusers import AutoencoderKLWan, WanImageToVideoPipeline
    from diffusers.utils import export_to_video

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

    export_to_video(out, args.output, fps=args.fps)
    return out


def run_ltx(args, img):
    import torch
    from diffusers import LTXImageToVideoPipeline
    from diffusers.utils import export_to_video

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

    export_to_video(out, args.output, fps=args.fps)
    return out


def main():
    parser = argparse.ArgumentParser(description="Local GPU Image-to-Video action generator.")
    parser.add_argument("--image", required=True, help="Starting hero keyframe image")
    parser.add_argument("--prompt", required=True, help="Detailed action & camera choreography prompt")
    parser.add_argument(
        "--negative-prompt",
        default=(
            "static statue, frozen pose, blurry, low quality, deformed hands, extra fingers, "
            "jittery flicker, distorted face, text watermark, subtitles, morphing artifacts"
        ),
    )
    parser.add_argument("--output", required=True, help="Output MP4 path")
    parser.add_argument("--engine", choices=["wan22", "ltx"], default="wan22")
    parser.add_argument("--model", default=None, help="Optional custom HuggingFace model ID")
    parser.add_argument("--width", type=int, default=704, help="Video width (multiple of 32)")
    parser.add_argument("--height", type=int, default=704, help="Video height (multiple of 32)")
    parser.add_argument("--frames", type=int, default=121, help="Number of frames (121 @ 24fps = 5.0s)")
    parser.add_argument("--fps", type=int, default=24, help="Output FPS")
    parser.add_argument("--steps", type=int, default=40, help="Denoising steps")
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

    img = Image.open(args.image).convert("RGB")
    if args.engine == "wan22":
        frames = run_wan22(args, img)
    else:
        frames = run_ltx(args, img)

    _save_qa_strip(frames, out_dir, stem)
    print(f"[DONE] Saved {args.output} ({len(frames)} frames) in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

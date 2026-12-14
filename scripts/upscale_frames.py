"""Local GPU Neural 2x Super-Resolution for PNG frame sequences via Spandrel + RealESRGAN.

Eliminates diffusion softness by running RealESRGAN_x2plus on CUDA FP16 across
every lossless PNG frame (~0.08s/frame on RTX 4080 SUPER) before final supersampled
1080p/1440p FFmpeg NVENC encoding.
"""

import argparse
import glob
import os
import time
import urllib.request

WEIGHT_URLS = {
    "x2plus": (
        "RealESRGAN_x2plus.pth",
        "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth",
    ),
    "x4anime": (
        "RealESRGAN_x4plus_anime_6B.pth",
        "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth",
    ),
}


def ensure_weights(model_key, studio_root):
    filename, url = WEIGHT_URLS[model_key]
    cache_dir = os.path.join(studio_root, "models", "upscalers")
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, filename)
    if not os.path.exists(path):
        print(f"[SR] Downloading {filename} -> {path} ...", flush=True)
        urllib.request.urlretrieve(url, path)
    return path


def main():
    parser = argparse.ArgumentParser(description="Neural GPU super-resolution for lossless PNG frame sequences.")
    parser.add_argument("--in-dir", required=True, help="Directory with input frame_*.png")
    parser.add_argument("--out-dir", required=True, help="Directory for upscaled frame_*.png")
    parser.add_argument("--model", choices=list(WEIGHT_URLS.keys()), default="x2plus")
    parser.add_argument("--target-size", type=int, default=None, help="Optional final square supersampled downscale (e.g. 1080 or 1440)")
    parser.add_argument(
        "--studio-root",
        default=os.environ.get("GEMINI_STUDIO_ROOT", r"D:\ai-render-studio"),
    )
    args = parser.parse_args()

    import numpy as np
    import spandrel
    import torch
    from PIL import Image

    weights_path = ensure_weights(args.model, args.studio_root)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"[SR] Loading {args.model} via Spandrel on {device}...", flush=True)
    model_desc = spandrel.ModelLoader(device=device).load_from_file(weights_path)
    model = model_desc.model.eval().to(device)
    use_half = device.type == "cuda"
    if use_half:
        model = model.half()

    files = sorted(glob.glob(os.path.join(args.in_dir, "frame_*.png")))
    if not files:
        raise FileNotFoundError(f"No frame_*.png files found in {args.in_dir}")

    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()

    with torch.inference_mode():
        for i, fp in enumerate(files, start=1):
            im = Image.open(fp).convert("RGB")
            arr = np.asarray(im, dtype=np.float32) / 255.0
            tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)
            if use_half:
                tensor = tensor.half()

            out_t = model(tensor).clamp(0.0, 1.0).float().squeeze(0).permute(1, 2, 0).cpu().numpy()
            out_im = Image.fromarray((out_t * 255.0 + 0.5).astype(np.uint8))

            if args.target_size:
                out_im = out_im.resize((args.target_size, args.target_size), Image.Resampling.LANCZOS)

            out_im.save(os.path.join(args.out_dir, os.path.basename(fp)), compress_level=3)
            if i == 1 or i % 25 == 0 or i == len(files):
                print(f"[SR] {i}/{len(files)} ({out_im.width}x{out_im.height}) elapsed={time.time() - t0:.1f}s", flush=True)

    print(f"[SR] Done upscaling {len(files)} frames in {time.time() - t0:.1f}s -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()

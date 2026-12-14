"""Generate a textured 3D GLB model locally from a single image via Hunyuan3D-2.

Requires zero API keys. Stores all model caches under STUDIO_ROOT/models so the
system drive stays clean, and disables HuggingFace symlinks on Windows to avoid
WinError 1314 privilege issues.
"""

import argparse
import gc
import os
import sys
import time


def _configure_env(studio_root):
    models_root = os.path.join(studio_root, "models")
    os.environ.setdefault("HF_HOME", os.path.join(models_root, "hf_cache"))
    os.environ.setdefault("HY3DGEN_MODELS", os.path.join(models_root, "hy3dgen"))
    os.environ.setdefault("U2NET_HOME", os.path.join(models_root, "u2net"))
    os.environ.setdefault("TORCH_HOME", os.path.join(models_root, "torch_cache"))

    repo_dir = os.environ.get("HUNYUAN3D_REPO", os.path.join(studio_root, "Hunyuan3D-2"))
    if repo_dir not in sys.path:
        sys.path.insert(0, repo_dir)


def main():
    parser = argparse.ArgumentParser(
        description="Generate a textured 3D GLB model from a single image using Hunyuan3D-2."
    )
    parser.add_argument("--input", required=True, help="Path to input reference image")
    parser.add_argument("--output", required=True, help="Path to output textured .glb")
    parser.add_argument(
        "--studio-root",
        default=os.environ.get("GEMINI_STUDIO_ROOT", r"D:\ai-render-studio"),
        help="Studio root holding Hunyuan3D-2 and models/ cache",
    )
    parser.add_argument("--steps", type=int, default=50, help="Shape diffusion steps")
    parser.add_argument("--octree", type=int, default=420, help="Octree resolution")
    parser.add_argument("--faces", type=int, default=80000, help="Target face count after reduction")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--shape-mesh", default=None, help="Existing untextured shape .glb to skip shape stage")
    parser.add_argument("--nobg-image", default=None, help="Existing RGBA cutout .png to skip rembg")
    args = parser.parse_args()

    _configure_env(args.studio_root)

    import huggingface_hub.file_download as _hf_dl
    import torch
    import trimesh
    from PIL import Image

    # Prevent Windows WinError 1314 when Developer Mode is disabled
    _hf_dl.are_symlinks_supported = lambda cache_dir=None: False

    from hy3dgen.rembg import BackgroundRemover
    from hy3dgen.shapegen import (
        DegenerateFaceRemover,
        FaceReducer,
        FloaterRemover,
        Hunyuan3DDiTFlowMatchingPipeline,
    )
    from hy3dgen.texgen import Hunyuan3DPaintPipeline

    t0 = time.time()
    out_dir = os.path.dirname(os.path.abspath(args.output))
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(args.output))[0]

    if args.nobg_image and os.path.exists(args.nobg_image):
        print(f"[1/4] Reusing cutout image: {args.nobg_image}", flush=True)
        img_rgba = Image.open(args.nobg_image).convert("RGBA")
    else:
        print(f"[1/4] Removing background: {args.input}", flush=True)
        img = Image.open(args.input).convert("RGB")
        rembg = BackgroundRemover()
        img_rgba = rembg(img)
        nobg_path = os.path.join(out_dir, f"{stem}_nobg.png")
        img_rgba.save(nobg_path)
        print(f"      Saved cutout: {nobg_path} ({time.time() - t0:.1f}s)", flush=True)

    if args.shape_mesh and os.path.exists(args.shape_mesh):
        print(f"[2/4 & 3/4] Reusing existing shape mesh: {args.shape_mesh}", flush=True)
        mesh = trimesh.load(args.shape_mesh, force="mesh")
        print(f"      Loaded mesh: {mesh.vertices.shape[0]} verts, {mesh.faces.shape[0]} faces", flush=True)
    else:
        print("[2/4] Loading Hunyuan3D-2 shape pipeline...", flush=True)
        t1 = time.time()
        pipe_shape = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained("tencent/Hunyuan3D-2")
        generator = torch.Generator(device="cuda").manual_seed(args.seed)
        mesh = pipe_shape(
            image=img_rgba,
            num_inference_steps=args.steps,
            guidance_scale=5.5,
            generator=generator,
            octree_resolution=args.octree,
            num_chunks=200000,
        )[0]
        print(f"      Raw mesh: {mesh.vertices.shape[0]} verts, {mesh.faces.shape[0]} faces ({time.time() - t1:.1f}s)", flush=True)

        del pipe_shape
        gc.collect()
        torch.cuda.empty_cache()

        print(f"[3/4] Cleaning mesh and reducing to <= {args.faces} faces...", flush=True)
        t2 = time.time()
        mesh = FloaterRemover()(mesh)
        mesh = DegenerateFaceRemover()(mesh)
        mesh = FaceReducer()(mesh, max_facenum=args.faces)
        shape_path = os.path.join(out_dir, f"{stem}_shape.glb")
        mesh.export(shape_path)
        print(f"      Clean mesh: {mesh.vertices.shape[0]} verts, {mesh.faces.shape[0]} faces -> {shape_path} ({time.time() - t2:.1f}s)", flush=True)

    print("[4/4] Loading Hunyuan3D-2 texture painting pipeline...", flush=True)
    t3 = time.time()
    pipe_tex = Hunyuan3DPaintPipeline.from_pretrained("tencent/Hunyuan3D-2")
    textured_mesh = pipe_tex(mesh, image=img_rgba)

    # Gently sharpen the 512px-projected albedo atlas to recover crisp detail
    from PIL import ImageFilter

    mat = getattr(getattr(textured_mesh, "visual", None), "material", None)
    if mat is not None and getattr(mat, "image", None) is not None:
        mat.image = mat.image.filter(ImageFilter.UnsharpMask(radius=1.8, percent=135, threshold=2))

    textured_mesh.export(args.output, include_normals=True)
    print(f"      Saved textured GLB: {args.output} ({time.time() - t3:.1f}s)", flush=True)
    print(f"DONE in {time.time() - t0:.1f}s total!", flush=True)


if __name__ == "__main__":
    main()

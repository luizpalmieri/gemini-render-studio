"""Composite, upscale, add kinetic animated captions, and encode via FFmpeg NVENC.

Accepts either an input MP4 (--video) or a PNG frame sequence (--frames-dir).
Outputs both a clean 1080p master and an optional captioned version with animated
punch-in / fade typography, plus verification PNGs at key timestamps.
"""

import argparse
import os
import shutil
import subprocess
import sys

from PIL import Image, ImageDraw, ImageFilter, ImageFont


def find_bold_font(size):
    candidates = [
        r"C:\Windows\Fonts\ariblk.ttf",
        r"C:\Windows\Fonts\arialbd.ttf",
        r"C:\Windows\Fonts\segoeuib.ttf",
        r"C:\Windows\Fonts\impact.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Black.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def render_caption_png(
    width,
    height,
    text,
    position,
    out_png,
    fill_rgb=(245, 250, 255),
    stroke_rgb=(28, 62, 168),
    glow_rgb=(45, 105, 255),
):
    """Render a single transparent RGBA caption PNG (top or bottom) with glow + shadow."""
    canvas = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    if not text.strip():
        canvas.save(out_png)
        return

    font_size = int(width * 0.088)
    font = find_bold_font(font_size)
    probe = ImageDraw.Draw(canvas)
    while font_size > 28:
        bb = probe.textbbox((0, 0), text, font=font, stroke_width=8)
        if (bb[2] - bb[0]) <= width * 0.90:
            break
        font_size -= 2
        font = find_bold_font(font_size)

    stroke_w = max(6, int(width * 0.009))
    margin_y = int(height * 0.038)
    bb = probe.textbbox((0, 0), text, font=font, stroke_width=stroke_w)
    text_h = bb[3] - bb[1]
    y_pos = margin_y if position == "top" else (height - margin_y - text_h)

    def draw_centered(draw_obj, y, fill, stroke_fill, sw):
        b = draw_obj.textbbox((0, 0), text, font=font, stroke_width=sw)
        tw = b[2] - b[0]
        x = (width - tw) // 2 - b[0]
        draw_obj.text((x, y - b[1]), text, font=font, fill=fill, stroke_width=sw, stroke_fill=stroke_fill)

    glow = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw_centered(ImageDraw.Draw(glow), y_pos, (*glow_rgb, 255), (*glow_rgb, 255), stroke_w + 8)
    glow = glow.filter(ImageFilter.GaussianBlur(radius=max(8, width // 110)))

    shadow = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw_centered(ImageDraw.Draw(shadow), y_pos + 4, (0, 0, 0, 185), (0, 0, 0, 185), stroke_w + 2)
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=4))

    fg = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw_centered(ImageDraw.Draw(fg), y_pos, (*fill_rgb, 255), (*stroke_rgb, 255), stroke_w)

    canvas = Image.alpha_composite(canvas, glow)
    canvas = Image.alpha_composite(canvas, shadow)
    canvas = Image.alpha_composite(canvas, fg)
    canvas.save(out_png)


def find_ffmpeg():
    ff = shutil.which("ffmpeg")
    if ff:
        return ff
    winget_root = os.path.expandvars(r"%LOCALAPPDATA%\Microsoft\WinGet\Packages")
    if os.path.isdir(winget_root):
        for root, _, files in os.walk(winget_root):
            if "ffmpeg.exe" in files:
                return os.path.join(root, "ffmpeg.exe")
    raise RuntimeError("ffmpeg not found on PATH or WinGet Packages")


def run_ffmpeg(cmd):
    print("[FFMPEG]", " ".join(cmd), flush=True)
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0:
        print(res.stderr, file=sys.stderr)
        raise RuntimeError(f"FFmpeg failed (code {res.returncode})")


def encode_with_fallback(ffmpeg, base_args, out_path):
    nvenc_args = [
        "-c:v", "h264_nvenc",
        "-preset", "p7",
        "-rc", "vbr",
        "-cq", "14",
        "-b:v", "0",
        "-spatial-aq", "1",
        "-temporal-aq", "1",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        out_path,
    ]
    x264_args = [
        "-c:v", "libx264",
        "-crf", "14",
        "-preset", "slow",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        out_path,
    ]
    try:
        run_ffmpeg([ffmpeg, "-y", *base_args, *nvenc_args])
    except Exception:
        print("[FFMPEG] h264_nvenc unavailable, falling back to libx264", flush=True)
        run_ffmpeg([ffmpeg, "-y", *base_args, *x264_args])


def main():
    parser = argparse.ArgumentParser(description="Upscale, add kinetic captions, and encode MP4 via FFmpeg NVENC.")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--video", help="Input MP4 video")
    src.add_argument("--frames-dir", help="Input directory containing frame_0001.png ...")
    parser.add_argument("--out-dir", required=True, help="Output directory")
    parser.add_argument("--name", default="final_action", help="Output filename stem")
    parser.add_argument("--fps", type=int, default=30, help="Input FPS (used for --frames-dir) / output FPS")
    parser.add_argument("--width", type=int, default=1080, help="Target output width")
    parser.add_argument("--height", type=int, default=1080, help="Target output height")
    parser.add_argument("--top-text", default="", help="Top kinetic caption")
    parser.add_argument("--bottom-text", default="", help="Bottom kinetic caption")
    parser.add_argument("--top-start", type=float, default=0.25, help="Seconds when top caption punches in")
    parser.add_argument("--bottom-start", type=float, default=2.8, help="Seconds when bottom caption punches in")
    parser.add_argument("--caption-style", choices=["punch", "static"], default="punch")
    parser.add_argument("--audio", default=None, help="Optional audio track (.mp3/.wav)")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    ffmpeg = find_ffmpeg()

    if args.frames_dir:
        input_args = ["-framerate", str(args.fps), "-i", os.path.join(args.frames_dir, "frame_%04d.png")]
    else:
        input_args = ["-i", args.video]

    audio_args = []
    if args.audio and os.path.exists(args.audio):
        audio_args = ["-i", args.audio]

    # High-quality Lanczos resize (subtle sharpen only if upscaling; skip over-sharpening supersampled input)
    scale_vf = f"scale={args.width}:{args.height}:flags=lanczos"

    clean_mp4 = os.path.join(args.out_dir, f"{args.name}_clean.mp4")
    clean_cmd = [*input_args, *audio_args, "-vf", scale_vf]
    if audio_args:
        clean_cmd += ["-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac", "-b:a", "192k", "-shortest"]
    encode_with_fallback(ffmpeg, clean_cmd, clean_mp4)
    print(f"[OUT] Clean video: {clean_mp4}", flush=True)

    if args.top_text or args.bottom_text:
        top_png = os.path.join(args.out_dir, f"{args.name}_top.png")
        bot_png = os.path.join(args.out_dir, f"{args.name}_bottom.png")
        render_caption_png(args.width, args.height, args.top_text, "top", top_png)
        render_caption_png(args.width, args.height, args.bottom_text, "bottom", bot_png)

        cap_inputs = [*input_args, "-loop", "1", "-i", top_png, "-loop", "1", "-i", bot_png]
        audio_idx = 3
        if audio_args:
            cap_inputs += audio_args

        if args.caption_style == "punch":
            # Smooth springy drop-in for top text, punch-up for bottom text (0.28s ease-out)
            ts = args.top_start
            bs = args.bottom_start
            y_top = f"if(lt(t,{ts}),-H,if(lt(t,{ts}+0.28),-70*pow(1-(t-{ts})/0.28,3),0))"
            y_bot = f"if(lt(t,{bs}),H,if(lt(t,{bs}+0.28),70*pow(1-(t-{bs})/0.28,3),0))"
            fc = (
                f"[0:v]{scale_vf}[base];"
                f"[1:v]format=rgba,fade=t=in:st={ts}:d=0.18:alpha=1[top];"
                f"[2:v]format=rgba,fade=t=in:st={bs}:d=0.18:alpha=1[bot];"
                f"[base][top]overlay=x=0:y='{y_top}':shortest=1:format=auto[v1];"
                f"[v1][bot]overlay=x=0:y='{y_bot}':shortest=1:format=auto[vout]"
            )
        else:
            fc = (
                f"[0:v]{scale_vf}[base];"
                f"[base][1:v]overlay=0:0:shortest=1:format=auto[v1];"
                f"[v1][2:v]overlay=0:0:shortest=1:format=auto[vout]"
            )

        cap_mp4 = os.path.join(args.out_dir, f"{args.name}_captioned.mp4")
        cap_cmd = [*cap_inputs, "-filter_complex", fc, "-map", "[vout]"]
        if audio_args:
            cap_cmd += ["-map", f"{audio_idx}:a:0", "-c:a", "aac", "-b:a", "192k", "-shortest"]
        encode_with_fallback(ffmpeg, cap_cmd, cap_mp4)
        print(f"[OUT] Captioned video: {cap_mp4}", flush=True)

        # Export 3 verification PNGs at key timestamps for visual QA
        for label, ts_sec in [("start", args.top_start + 0.5), ("mid", 2.2), ("end", args.bottom_start + 0.8)]:
            check_png = os.path.join(args.out_dir, f"{args.name}_check_{label}.png")
            subprocess.run(
                [ffmpeg, "-y", "-ss", str(ts_sec), "-i", cap_mp4, "-frames:v", "1", check_png],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )


if __name__ == "__main__":
    main()

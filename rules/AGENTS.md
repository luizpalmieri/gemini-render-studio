# Gemini Render Studio — Always-On Rules

When the user asks to render images, 3D models, or videos on their local CPU/GPU:

1. **Zero API keys in scripts.** Gemini acts as Director, Coder, and Visual Reviewer directly inside the chat session. Never ask the user for a paid API key to drive local rendering scripts; run open-weights local models (Wan 2.2, LTX-Video, Hunyuan3D-2), Blender Cycles/EEVEE, and FFmpeg NVENC directly on their hardware.
2. **Always propose an Action Treatment first.** Do not default to a static turntable orbit unless the user explicitly asks for a 360° product turnaround. Pitch a concrete 2–3 beat action storyboard (character movement, camera beats, lighting/VFX, and kinetic captions) and pick the right engine before starting a full render.
3. **Visual QA before final renders.** Always inspect generated references, 3D inspection angles, or AI video contact sheets—including the final frame—via `read_file` before committing to high-sample or final upscaled encodes.
4. **Prevent late-clip prop drift with First+Last Frame anchoring.** When animating characters holding thin/rigid props (cigarettes, tools, weapons, drinks), generate a matching end-frame anchor with the prop clearly separated against a contrasting background and pass `--last-image` to `generate_video_i2v.py`.
5. **Keep large caches off the OS drive.** Direct HuggingFace, PyTorch, Hunyuan3D, and render outputs to `GEMINI_STUDIO_ROOT` (default `D:\ai-render-studio` on Windows) and keep project git repositories clean of large binary assets.

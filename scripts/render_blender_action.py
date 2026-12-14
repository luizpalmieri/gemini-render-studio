"""Generalized Blender Cycles OptiX/CUDA GPU renderer with Action & Turntable modes.

Supports:
  --mode inspect   : Render 4 cardinal check angles (0, 90, 180, 270 deg) for QA.
  --mode preview   : Render 4 beat keyframe stills across the animation for QA.
  --mode render    : Render full animation frame sequence (frame_0001.png ..).

  --motion action    : 3-beat procedural action choreography (squash-and-stretch
                       breathing, lean/nod/bounce rig animation, dynamic multi-shot
                       camera framing, pulsing rim lighting, optional smoke VFX).
  --motion turntable : Smooth 360-degree studio turntable orbit.
"""

import argparse
import math
import os
import sys

import bpy
from mathutils import Vector


def parse_args():
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    parser = argparse.ArgumentParser()
    parser.add_argument("--glb", required=True, help="Path to textured .glb mesh")
    parser.add_argument("--out-dir", required=True, help="Output directory")
    parser.add_argument("--mode", choices=["inspect", "preview", "render"], default="preview")
    parser.add_argument("--motion", choices=["action", "turntable"], default="action")
    parser.add_argument("--samples", type=int, default=96)
    parser.add_argument("--res", type=int, default=1080)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--frames", type=int, default=150)
    parser.add_argument("--accent-hex", default="2EFF61", help="Hex color for studio accent/rim light")
    parser.add_argument("--smoke-vfx", action="store_true", help="Enable procedural volumetric smoke emitter")
    return parser.parse_args(argv)


def hex_to_linear_rgb(hex_str):
    h = hex_str.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4))
    return (r ** 2.2, g ** 2.2, b ** 2.2)


def configure_cycles_gpu(scene, samples=48, res=1080, fps=30, frames=150):
    scene.render.engine = "CYCLES"
    scene.cycles.device = "GPU"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.015
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    scene.cycles.max_bounces = 8
    scene.cycles.diffuse_bounces = 4
    scene.cycles.glossy_bounces = 4
    scene.cycles.transmission_bounces = 4
    scene.cycles.volume_bounces = 0
    scene.cycles.transparent_max_bounces = 12
    scene.cycles.sample_clamp_direct = 8.0
    scene.cycles.sample_clamp_indirect = 3.0
    scene.cycles.pixel_filter_type = "GAUSSIAN"
    scene.cycles.filter_width = 1.05

    prefs = bpy.context.preferences.addons["cycles"].preferences
    for backend in ("OPTIX", "CUDA", "HIP", "ONEAPI", "METAL"):
        try:
            prefs.compute_device_type = backend
            prefs.get_devices()
            gpu_found = False
            for d in prefs.devices:
                if d.type == backend:
                    d.use = True
                    gpu_found = True
                    print(f"[GPU] Enabled {d.type}: {d.name}", flush=True)
                else:
                    d.use = False
            if gpu_found:
                break
        except Exception:
            continue

    scene.render.resolution_x = res
    scene.render.resolution_y = res
    scene.render.resolution_percentage = 100
    scene.render.fps = fps
    scene.frame_start = 1
    scene.frame_end = frames
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"

    try:
        scene.view_settings.view_transform = "AgX"
        scene.view_settings.look = "AgX - Punchy"
    except Exception:
        scene.view_settings.view_transform = "Filmic"
    scene.view_settings.exposure = 0.20

    # Optical Fog Glow bloom in compositor
    try:
        if hasattr(scene, "use_nodes"):
            scene.use_nodes = True
        cnt = getattr(scene, "compositing_node_group", None) or getattr(scene, "node_tree", None)
        if cnt is not None:
            cnt.nodes.clear()
            rl = cnt.nodes.new("CompositorNodeRLayers")
            glare = cnt.nodes.new("CompositorNodeGlare")
            glare.glare_type = "FOG_GLOW"
            if hasattr(glare, "threshold"):
                glare.threshold = 4.5
            if hasattr(glare, "mix"):
                glare.mix = -0.65
            if hasattr(glare, "size"):
                glare.size = 6
            comp = cnt.nodes.new("CompositorNodeComposite")
            cnt.links.new(rl.outputs["Image"], glare.inputs["Image"])
            cnt.links.new(glare.outputs["Image"], comp.inputs["Image"])
    except Exception as e:
        print(f"[COMP] Skipping glare: {e}", flush=True)


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def import_and_normalize_glb(glb_path, target_height=2.0, pedestal_top_z=0.14):
    bpy.ops.import_scene.gltf(filepath=glb_path)
    mesh_objs = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    if not mesh_objs:
        raise RuntimeError(f"No mesh objects found in {glb_path}")

    roots = [obj for obj in bpy.context.scene.objects if obj.parent is None]
    # Pivot placed at feet center on top of pedestal so lean/bounce/squash stays grounded!
    rig = bpy.data.objects.new("CharacterRig", None)
    bpy.context.collection.objects.link(rig)
    rig.location = (0.0, 0.0, pedestal_top_z)

    inner = bpy.data.objects.new("CharacterMeshPivot", None)
    bpy.context.collection.objects.link(inner)
    inner.parent = rig
    for r in roots:
        r.parent = inner

    bpy.context.view_layer.update()

    min_v = Vector((1e9, 1e9, 1e9))
    max_v = Vector((-1e9, -1e9, -1e9))
    for obj in mesh_objs:
        for corner in obj.bound_box:
            wc = obj.matrix_world @ Vector(corner)
            min_v.x = min(min_v.x, wc.x)
            min_v.y = min(min_v.y, wc.y)
            min_v.z = min(min_v.z, wc.z)
            max_v.x = max(max_v.x, wc.x)
            max_v.y = max(max_v.y, wc.y)
            max_v.z = max(max_v.z, wc.z)

    size = max_v - min_v
    center = (min_v + max_v) * 0.5
    scale = target_height / max(size.z, 1e-5)

    inner.scale = (scale, scale, scale)
    inner.location = (-center.x * scale, -center.y * scale, -min_v.z * scale)
    bpy.context.view_layer.update()

    # Override Hunyuan3D default metallic export with crisp non-waxy CGI shading + micro-bump
    for obj in mesh_objs:
        for poly in obj.data.polygons:
            poly.use_smooth = True
        for mat in obj.data.materials:
            if mat and mat.node_tree:
                nt = mat.node_tree
                for node in nt.nodes:
                    if node.type == "BSDF_PRINCIPLED":
                        for inp, val in (
                            ("Metallic", 0.0),
                            ("Roughness", 0.46),
                            ("Specular IOR Level", 0.38),
                            ("Coat Weight", 0.0),
                            ("Subsurface Weight", 0.0),
                        ):
                            if inp in node.inputs:
                                for link in list(node.inputs[inp].links):
                                    nt.links.remove(link)
                                node.inputs[inp].default_value = val
                        # Add subtle procedural micro-surface bump so AI-baked textures read crisp
                        if "Normal" in node.inputs and not node.inputs["Normal"].is_linked:
                            tc = nt.nodes.new("ShaderNodeTexCoord")
                            noise = nt.nodes.new("ShaderNodeTexNoise")
                            noise.inputs["Scale"].default_value = 95.0
                            noise.inputs["Detail"].default_value = 6.0
                            noise.inputs["Roughness"].default_value = 0.55
                            bump = nt.nodes.new("ShaderNodeBump")
                            bump.inputs["Strength"].default_value = 0.035
                            bump.inputs["Distance"].default_value = 0.004
                            nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])
                            nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
                            nt.links.new(bump.outputs["Normal"], node.inputs["Normal"])

    return rig, mesh_objs


def create_studio_environment(scene, accent_rgb, pedestal_top_z=0.14):
    world = bpy.data.worlds.new("StudioWorld")
    scene.world = world
    if world.node_tree is None:
        world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()

    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    sep_xyz = nt.nodes.new("ShaderNodeSeparateXYZ")
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.0
    ramp.color_ramp.elements[0].color = (0.008, 0.012, 0.014, 1.0)
    ramp.color_ramp.elements[1].position = 0.75
    ramp.color_ramp.elements[1].color = (
        0.015 + 0.04 * accent_rgb[0],
        0.015 + 0.04 * accent_rgb[1],
        0.015 + 0.04 * accent_rgb[2],
        1.0,
    )
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = 0.48
    out = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(tex_coord.outputs["Generated"], sep_xyz.inputs["Vector"])
    nt.links.new(sep_xyz.outputs["Z"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    # Seamless radial-faded floor
    bpy.ops.mesh.primitive_circle_add(vertices=96, radius=16.0, fill_type="NGON", location=(0, 0, 0))
    floor = bpy.context.active_object
    fmat = bpy.data.materials.new("StudioFloorMat")
    if fmat.node_tree is None:
        fmat.use_nodes = True
    fnt = fmat.node_tree
    fnt.nodes.clear()
    ftc = fnt.nodes.new("ShaderNodeTexCoord")
    fgrad = fnt.nodes.new("ShaderNodeTexGradient")
    fgrad.gradient_type = "QUADRATIC_SPHERE"
    fmap = fnt.nodes.new("ShaderNodeMapping")
    fmap.inputs["Scale"].default_value = (0.14, 0.14, 0.14)
    framp = fnt.nodes.new("ShaderNodeValToRGB")
    framp.color_ramp.elements[0].position = 0.05
    framp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
    framp.color_ramp.elements[1].position = 0.75
    framp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
    fbsdf = fnt.nodes.new("ShaderNodeBsdfPrincipled")
    fbsdf.inputs["Base Color"].default_value = (0.012, 0.018, 0.016, 1.0)
    fbsdf.inputs["Roughness"].default_value = 0.30
    ftransp = fnt.nodes.new("ShaderNodeBsdfTransparent")
    fmix = fnt.nodes.new("ShaderNodeMixShader")
    fout = fnt.nodes.new("ShaderNodeOutputMaterial")
    fnt.links.new(ftc.outputs["Object"], fmap.inputs["Vector"])
    fnt.links.new(fmap.outputs["Vector"], fgrad.inputs["Vector"])
    fnt.links.new(fgrad.outputs["Fac"], framp.inputs["Fac"])
    fnt.links.new(framp.outputs["Color"], fmix.inputs["Fac"])
    fnt.links.new(ftransp.outputs["BSDF"], fmix.inputs[1])
    fnt.links.new(fbsdf.outputs["BSDF"], fmix.inputs[2])
    fnt.links.new(fmix.outputs["Shader"], fout.inputs["Surface"])
    floor.data.materials.append(fmat)

    # Pedestal + glowing accent ring
    bpy.ops.mesh.primitive_cylinder_add(
        vertices=96, radius=0.92, depth=pedestal_top_z, location=(0, 0, pedestal_top_z * 0.5)
    )
    pedestal = bpy.context.active_object
    bpy.ops.object.modifier_add(type="BEVEL")
    pedestal.modifiers["Bevel"].width = 0.022
    pedestal.modifiers["Bevel"].segments = 5
    for poly in pedestal.data.polygons:
        poly.use_smooth = True
    pmat = bpy.data.materials.new("PedestalMat")
    if pmat.node_tree is None:
        pmat.use_nodes = True
    pbsdf = pmat.node_tree.nodes.get("Principled BSDF")
    pbsdf.inputs["Base Color"].default_value = (0.035, 0.042, 0.040, 1.0)
    pbsdf.inputs["Metallic"].default_value = 0.35
    pbsdf.inputs["Roughness"].default_value = 0.22
    pedestal.data.materials.append(pmat)

    bpy.ops.mesh.primitive_torus_add(
        major_segments=96, minor_segments=24, major_radius=0.935, minor_radius=0.016, location=(0, 0, 0.025)
    )
    ring = bpy.context.active_object
    for poly in ring.data.polygons:
        poly.use_smooth = True
    rmat = bpy.data.materials.new("NeonRingMat")
    if rmat.node_tree is None:
        rmat.use_nodes = True
    rnt = rmat.node_tree
    rnt.nodes.clear()
    em = rnt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (*accent_rgb, 1.0)
    em.inputs["Strength"].default_value = 7.5
    rout = rnt.nodes.new("ShaderNodeOutputMaterial")
    rnt.links.new(em.outputs["Emission"], rout.inputs["Surface"])
    ring.data.materials.append(rmat)

    def add_area_light(name, loc, target, energy, size, color):
        ldata = bpy.data.lights.new(name=name, type="AREA")
        ldata.energy = energy
        ldata.size = size
        ldata.color = color
        lobj = bpy.data.objects.new(name=name, object_data=ldata)
        bpy.context.collection.objects.link(lobj)
        lobj.location = loc
        direction = Vector(target) - lobj.location
        lobj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        return lobj

    center_aim = (0.0, 0.0, 1.15)
    add_area_light("KeyLight", (2.8, -3.0, 3.0), center_aim, 340, 2.5, (1.0, 0.96, 0.90))
    add_area_light("FillLight", (-3.2, -2.4, 2.2), center_aim, 130, 3.2, (0.82, 0.93, 1.0))
    add_area_light("TopSoftbox", (0.0, -0.3, 4.4), center_aim, 165, 2.8, (0.96, 1.0, 0.96))
    rim_accent = add_area_light("BackRimAccent", (-2.2, 3.2, 2.4), center_aim, 400, 2.4, accent_rgb)
    add_area_light("BackRimWarm", (2.4, 3.0, 2.3), center_aim, 300, 2.4, (1.0, 0.86, 0.68))
    return rim_accent


def animate_action_choreography(scene, rig, rim_light, total_frames, pedestal_top_z=0.14):
    """3-beat dynamic action animation: tight inhale close-up -> whip pullback -> beat swagger."""
    cam_data = bpy.data.cameras.new("ActionCamera")
    cam_data.lens = 58
    cam_data.dof.use_dof = False

    cam = bpy.data.objects.new("ActionCamera", cam_data)
    bpy.context.collection.objects.link(cam)
    scene.camera = cam

    aim = bpy.data.objects.new("CameraTarget", None)
    bpy.context.collection.objects.link(aim)
    cam_data.dof.focus_object = aim

    track = cam.constraints.new(type="TRACK_TO")
    track.target = aim
    track.track_axis = "TRACK_NEGATIVE_Z"
    track.up_axis = "UP_Y"

    for f in range(1, total_frames + 1):
        u = (f - 1) / max(1, total_frames - 1)  # 0.0 -> 1.0

        # Character squash-and-stretch + lean + rhythmic head/body swagger
        if u < 0.35:
            # Beat 1: Deep inhale — leans slightly forward, expands chest upward
            p = u / 0.35
            lean_x = math.radians(6.5 * math.sin(p * math.pi))
            twist_z = math.radians(-8.0 * math.sin(p * math.pi * 0.5))
            stretch_z = 1.0 + 0.045 * math.sin(p * math.pi)
            squash_xy = 1.0 / math.sqrt(stretch_z)
            # Tight dramatic low-angle close-up pushing in
            ang = math.radians(18.0 - 10.0 * p)
            rad = 2.85 - 0.35 * p
            cam_z = pedestal_top_z + 1.38 - 0.06 * p
            aim_z = pedestal_top_z + 1.32
            lens = 68.0 + 8.0 * p
        elif u < 0.70:
            # Beat 2: Smooth whip pullback + relaxed lean-back bounce
            p = (u - 0.35) / 0.35
            ease = 1.0 - (1.0 - p) ** 3
            lean_x = math.radians(-9.0 * math.sin(p * math.pi))
            twist_z = math.radians(-8.0 + 26.0 * ease)
            bounce = 0.035 * math.sin(p * math.pi * 4.0)
            stretch_z = 1.0 + bounce
            squash_xy = 1.0 / math.sqrt(stretch_z)
            ang = math.radians(8.0 + 28.0 * ease)
            rad = 2.50 + 2.15 * ease
            cam_z = pedestal_top_z + 1.32 - 0.22 * ease
            aim_z = pedestal_top_z + 1.32 - 0.34 * ease
            lens = 76.0 - 26.0 * ease
        else:
            # Beat 3: Swagger bounce + dynamic hero low-angle push-in
            p = (u - 0.70) / 0.30
            ease = 1.0 - (1.0 - p) ** 2
            lean_x = math.radians(4.5 * math.sin(p * math.pi * 2.0))
            twist_z = math.radians(18.0 - 24.0 * ease)
            bounce = 0.045 * abs(math.sin(p * math.pi * 3.0))
            stretch_z = 1.0 - 0.03 + bounce
            squash_xy = 1.0 / math.sqrt(stretch_z)
            ang = math.radians(36.0 - 52.0 * ease)
            rad = 4.65 - 0.85 * ease
            cam_z = pedestal_top_z + 1.10 - 0.18 * ease
            aim_z = pedestal_top_z + 0.98 + 0.08 * ease
            lens = 50.0 + 6.0 * ease

        rig.rotation_euler = (lean_x, 0.0, twist_z)
        rig.scale = (squash_xy, squash_xy, stretch_z)
        rig.keyframe_insert(data_path="rotation_euler", frame=f)
        rig.keyframe_insert(data_path="scale", frame=f)

        cam.location = (rad * math.sin(ang), -rad * math.cos(ang), cam_z)
        cam.keyframe_insert(data_path="location", frame=f)
        cam_data.lens = lens
        cam_data.keyframe_insert(data_path="lens", frame=f)
        aim.location = (0.0, 0.0, aim_z)
        aim.keyframe_insert(data_path="location", frame=f)

        # Beat-pulsed rim light
        rim_light.data.energy = 360.0 + 180.0 * abs(math.sin(u * math.pi * 6.0))
        rim_light.data.keyframe_insert(data_path="energy", frame=f)

    return cam


def animate_turntable(scene, total_frames, pedestal_top_z=0.14):
    cam_data = bpy.data.cameras.new("TurntableCamera")
    cam_data.lens = 52
    cam_data.dof.use_dof = False
    cam = bpy.data.objects.new("TurntableCamera", cam_data)
    bpy.context.collection.objects.link(cam)
    scene.camera = cam

    aim = bpy.data.objects.new("CameraTarget", None)
    bpy.context.collection.objects.link(aim)
    aim.location = (0.0, 0.0, pedestal_top_z + 0.96)
    cam_data.dof.focus_object = aim

    track = cam.constraints.new(type="TRACK_TO")
    track.target = aim
    track.track_axis = "TRACK_NEGATIVE_Z"
    track.up_axis = "UP_Y"

    start_deg = 22.0
    for f in range(1, total_frames + 1):
        u = (f - 1) / total_frames
        ang = math.radians(start_deg + 360.0 * u)
        rad = 4.55 - 0.25 * math.cos(2.0 * math.pi * u)
        cam.location = (rad * math.sin(ang), -rad * math.cos(ang), pedestal_top_z + 1.18)
        cam.keyframe_insert(data_path="location", frame=f)
    return cam


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    clear_scene()
    scene = bpy.context.scene
    configure_cycles_gpu(scene, samples=args.samples, res=args.res, fps=args.fps, frames=args.frames)
    pedestal_top_z = 0.14
    rig, _ = import_and_normalize_glb(args.glb, target_height=2.0, pedestal_top_z=pedestal_top_z)
    rim_light = create_studio_environment(scene, hex_to_linear_rgb(args.accent_hex), pedestal_top_z=pedestal_top_z)

    if args.motion == "action":
        animate_action_choreography(scene, rig, rim_light, args.frames, pedestal_top_z=pedestal_top_z)
    else:
        animate_turntable(scene, args.frames, pedestal_top_z=pedestal_top_z)

    if args.mode == "inspect":
        # Render 4 cardinal inspection angles
        cam = scene.camera
        for label, deg in (("front_0", 0), ("right_90", 90), ("back_180", 180), ("left_270", 270)):
            rad = 4.4
            a = math.radians(deg)
            cam.location = (rad * math.sin(a), -rad * math.cos(a), pedestal_top_z + 1.15)
            out_path = os.path.join(args.out_dir, f"inspect_{label}.png")
            scene.render.filepath = out_path
            bpy.ops.render.render(write_still=True)
            print(f"[INSPECT] Rendered {out_path}", flush=True)
    elif args.mode == "preview":
        for f in (1, max(2, args.frames // 3), max(3, (2 * args.frames) // 3), args.frames):
            scene.frame_set(f)
            out_path = os.path.join(args.out_dir, f"preview_f{f:03d}.png")
            scene.render.filepath = out_path
            bpy.ops.render.render(write_still=True)
            print(f"[PREVIEW] Rendered {out_path}", flush=True)
    else:
        scene.render.filepath = os.path.join(args.out_dir, "frame_")
        bpy.ops.render.render(animation=True)
        print(f"[RENDER] Finished {args.frames} frames in {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Persistent headless Blender 5.x Cycles OptiX worker for KitBash3D streaming.

Communicates over newline-delimited JSON on stdin/stdout:
- Startup prints ``READY <json>`` once GPU/OptiX is configured.
- Commands: ``load_world``, ``render_view``, ``quit``.

Designed to run inside ``blender -b --python adapters/blender_worker.py``.
Contains ZERO hardcoded Windows paths; all asset locations arrive via JSON.
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Euler, Vector

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".tga", ".exr", ".webp"}

BLENDER_MOODS: dict[str, dict[str, Any]] = {
    "golden_sun": {
        "bg_color": (0.14, 0.16, 0.22, 1.0),
        "bg_strength": 0.65,
        "use_sun": True,
        "sun_color": (1.0, 0.78, 0.54),
        "sun_energy": 4.2,
        "sun_rot_deg": (66.0, 0.0, 38.0),
        "sun_angle_deg": 2.2,
        "key_color": (1.0, 0.86, 0.68),
        "key_energy": 1800.0,
        "rim_color": (0.48, 0.68, 1.0),
        "rim_energy": 1200.0,
        "floor_roughness": 0.36,
        "floor_metallic": 0.08,
    },
    "cyber_neon_studio": {
        "bg_color": (0.015, 0.02, 0.04, 1.0),
        "bg_strength": 0.28,
        "use_sun": False,
        "sun_color": (0.35, 0.55, 1.0),
        "sun_energy": 0.4,
        "sun_rot_deg": (50.0, 0.0, -35.0),
        "sun_angle_deg": 6.0,
        "key_color": (0.12, 0.90, 1.0),
        "key_energy": 4200.0,
        "rim_color": (1.0, 0.20, 0.62),
        "rim_energy": 3600.0,
        "floor_roughness": 0.14,
        "floor_metallic": 0.28,
    },
    "overcast_editorial": {
        "bg_color": (0.68, 0.72, 0.78, 1.0),
        "bg_strength": 1.15,
        "use_sun": True,
        "sun_color": (0.96, 0.97, 1.0),
        "sun_energy": 1.8,
        "sun_rot_deg": (42.0, 0.0, 22.0),
        "sun_angle_deg": 18.0,
        "key_color": (1.0, 0.99, 0.96),
        "key_energy": 2400.0,
        "rim_color": (0.78, 0.86, 1.0),
        "rim_energy": 1400.0,
        "floor_roughness": 0.48,
        "floor_metallic": 0.04,
    },
    "chiaroscuro_rim": {
        "bg_color": (0.025, 0.028, 0.036, 1.0),
        "bg_strength": 0.18,
        "use_sun": False,
        "sun_color": (1.0, 0.90, 0.76),
        "sun_energy": 0.5,
        "sun_rot_deg": (72.0, 0.0, 62.0),
        "sun_angle_deg": 1.8,
        "key_color": (1.0, 0.84, 0.58),
        "key_energy": 5200.0,
        "rim_color": (0.45, 0.72, 1.0),
        "rim_energy": 2600.0,
        "floor_roughness": 0.22,
        "floor_metallic": 0.16,
    },
}


# ---------------------------------------------------------------------------
# Protocol helper (write strictly JSON lines to real stdout)
# ---------------------------------------------------------------------------


_REAL_STDOUT = sys.__stdout__ or sys.stdout


def _emit(payload: dict[str, Any]) -> None:
    _REAL_STDOUT.write(json.dumps(payload, ensure_ascii=False) + "\n")
    _REAL_STDOUT.flush()


# ---------------------------------------------------------------------------
# GPU / Cycles OptiX configuration
# ---------------------------------------------------------------------------


def configure_cycles_gpu(scene: bpy.types.Scene) -> dict[str, Any]:
    scene.render.engine = "CYCLES"
    scene.cycles.device = "GPU"
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.04
    scene.cycles.max_bounces = 4
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 2
    scene.cycles.transmission_bounces = 3
    scene.cycles.transparent_max_bounces = 4
    scene.cycles.sample_clamp_indirect = 8.0
    scene.cycles.use_denoising = True

    backend = "CPU"
    denoiser = "OPENIMAGEDENOISE"
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for dev_type in ("OPTIX", "CUDA"):
            try:
                prefs.compute_device_type = dev_type
                prefs.get_devices()
                gpu_devs = [d for d in prefs.devices if d.type == dev_type]
                if gpu_devs:
                    for d in prefs.devices:
                        d.use = d.type == dev_type
                    backend = dev_type
                    break
            except Exception:
                continue
        if backend == "OPTIX":
            denoiser = "OPTIX"
    except Exception:
        pass

    try:
        scene.cycles.denoiser = denoiser
    except Exception:
        try:
            scene.cycles.denoiser = "OPENIMAGEDENOISE"
            denoiser = "OPENIMAGEDENOISE"
        except Exception:
            scene.cycles.use_denoising = False
            denoiser = "NONE"

    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.view_settings.view_transform = "AgX" if "AgX" in {
        it.identifier for it in scene.view_settings.bl_rna.properties["view_transform"].enum_items
    } else "Filmic"
    try:
        scene.view_settings.look = "Medium High Contrast"
    except Exception:
        pass
    scene.view_settings.exposure = 0.0
    return {"backend": backend, "denoiser": denoiser}


# ---------------------------------------------------------------------------
# Automatic texture indexing & KitBash3D path remapping
# ---------------------------------------------------------------------------


def build_texture_index(roots: list[str | Path]) -> dict[str, str]:
    """Recursively map lowercase basename -> absolute filepath for image textures."""
    index: dict[str, str] = {}
    for root in roots:
        p = Path(root)
        if not p.exists():
            continue
        for dirpath, _dirnames, filenames in os.walk(p):
            for fname in filenames:
                ext = os.path.splitext(fname)[1].lower()
                if ext in IMAGE_EXTS:
                    key = fname.lower()
                    if key not in index:
                        index[key] = str(Path(dirpath) / fname)
    return index


def remap_missing_textures(texture_index: dict[str, str]) -> dict[str, int]:
    """Remap broken KitBash3D drive paths (e.g. ``K:\\KB3D\\...``) to local files."""
    remapped = 0
    already_ok = 0
    missing = 0
    for img in bpy.data.images:
        if img.packed_file is not None or img.source in {"GENERATED", "VIEWER"}:
            already_ok += 1
            continue
        raw = img.filepath or ""
        abs_path = bpy.path.abspath(raw) if raw else ""
        if abs_path and os.path.isfile(abs_path):
            already_ok += 1
            continue
        base = os.path.basename(raw.replace("\\", "/")).lower()
        if not base:
            base = img.name.lower()
        found = texture_index.get(base)
        if not found:
            # Handle Blender duplicate suffixes like foo.jpg.001
            stem_base = base.rsplit(".", 1)[0]
            found = texture_index.get(stem_base)
        if found:
            img.filepath = found
            try:
                img.reload()
            except Exception:
                pass
            remapped += 1
        else:
            missing += 1
    return {"remapped": remapped, "ok": already_ok, "missing": missing}


def _find_tex_by_tokens(texture_index: dict[str, str], include: tuple[str, ...]) -> str | None:
    for key, path in texture_index.items():
        if all(tok in key for tok in include):
            return path
    return None


def _enhance_fbx_materials(texture_index: dict[str, str], world_name: str) -> None:
    """Wire PBR textures & automotive Clearcoat for FBX imports (e.g. Supercars)."""
    carbon = _find_tex_by_tokens(texture_index, ("carbon",))
    leather_d = _find_tex_by_tokens(texture_index, ("leather", "diffuse"))
    leather_n = _find_tex_by_tokens(texture_index, ("leather", "normal"))
    paint_n = _find_tex_by_tokens(texture_index, ("carpaint", "normal"))
    tire_d = _find_tex_by_tokens(texture_index, ("tire", "diffuse"))
    tire_n = _find_tex_by_tokens(texture_index, ("tire", "normal"))

    for idx, mat in enumerate(bpy.data.materials):
        if not mat.use_nodes or not mat.node_tree:
            mat.use_nodes = True
        nt = mat.node_tree
        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf is None:
            continue
        name_l = mat.name.lower()

        def _attach_tex(filepath: str, socket_name: str, non_color: bool = False) -> None:
            if not filepath or socket_name not in bsdf.inputs:
                return
            if bsdf.inputs[socket_name].is_linked:
                return
            try:
                img = bpy.data.images.load(filepath, check_existing=True)
                if non_color:
                    img.colorspace_settings.name = "Non-Color"
                tex = nt.nodes.new("ShaderNodeTexImage")
                tex.image = img
                if socket_name == "Normal":
                    nmap = nt.nodes.new("ShaderNodeNormalMap")
                    nmap.inputs["Strength"].default_value = 0.06
                    nt.links.new(tex.outputs["Color"], nmap.inputs["Color"])
                    nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])
                else:
                    nt.links.new(tex.outputs["Color"], bsdf.inputs[socket_name])
            except Exception:
                pass

        if world_name == "supercar_studio":
            if "paint" in name_l or "body" in name_l or "car" in name_l or (idx == 0 and not bsdf.inputs["Base Color"].is_linked):
                # Glossy metallic clearcoat car paint
                bsdf.inputs["Base Color"].default_value = (0.78, 0.14, 0.08, 1.0)
                bsdf.inputs["Metallic"].default_value = 0.82
                bsdf.inputs["Roughness"].default_value = 0.18
                for k, v in (("Coat Weight", 0.92), ("Coat Roughness", 0.04)):
                    if k in bsdf.inputs:
                        bsdf.inputs[k].default_value = v
                if paint_n:
                    _attach_tex(paint_n, "Normal", non_color=True)
            elif "carbon" in name_l and carbon:
                _attach_tex(carbon, "Base Color")
                bsdf.inputs["Roughness"].default_value = 0.24
                if "Coat Weight" in bsdf.inputs:
                    bsdf.inputs["Coat Weight"].default_value = 0.65
            elif "leather" in name_l and leather_d:
                _attach_tex(leather_d, "Base Color")
                if leather_n:
                    _attach_tex(leather_n, "Normal", non_color=True)
                bsdf.inputs["Roughness"].default_value = 0.52
            elif "tire" in name_l or "rubber" in name_l:
                if tire_d:
                    _attach_tex(tire_d, "Base Color")
                if tire_n:
                    _attach_tex(tire_n, "Normal", non_color=True)
                bsdf.inputs["Roughness"].default_value = 0.72
            elif "glass" in name_l or "window" in name_l:
                bsdf.inputs["Base Color"].default_value = (0.12, 0.16, 0.22, 1.0)
                bsdf.inputs["Roughness"].default_value = 0.05
                if "Transmission Weight" in bsdf.inputs:
                    bsdf.inputs["Transmission Weight"].default_value = 0.68
            elif "metal" in name_l or "chrome" in name_l or "rim" in name_l or "wheel" in name_l:
                bsdf.inputs["Metallic"].default_value = 0.94
                bsdf.inputs["Roughness"].default_value = 0.16


# ---------------------------------------------------------------------------
# Stage composer & bounding-box normalization
# ---------------------------------------------------------------------------


_STATE: dict[str, Any] = {
    "world_name": None,
    "staged_groups": [],
    "stage_center": Vector((0.0, 0.0, 1.8)),
    "base_distance": 12.0,
    "floor_mat": None,
    "lights": {},
    "camera": None,
}


def _mesh_bounds_world(objs: list[bpy.types.Object]) -> tuple[Vector, Vector] | None:
    mins = [float("inf")] * 3
    maxs = [float("-inf")] * 3
    found = False
    for obj in objs:
        if obj.type != "MESH" or not obj.data or len(obj.data.vertices) == 0:
            continue
        found = True
        for corner in obj.bound_box:
            wc = obj.matrix_world @ Vector(corner)
            for i in range(3):
                if wc[i] < mins[i]:
                    mins[i] = wc[i]
                if wc[i] > maxs[i]:
                    maxs[i] = wc[i]
    if not found:
        return None
    return Vector(mins), Vector(maxs)


def _group_source_assets(prefer_tokens: tuple[str, ...] = ()) -> list[tuple[str, list[bpy.types.Object], Vector, Vector]]:
    """Collect modular KitBash3D asset groups either by Collection or top-level parent."""
    candidates: list[tuple[str, list[bpy.types.Object], Vector, Vector]] = []
    seen_meshes: set[str] = set()

    # Prefer non-trivial named collections (KitBash3D native .blend layout).
    for col in bpy.data.collections:
        if col.name.lower() in {"collection", "stage", "scene collection"}:
            continue
        meshes = [o for o in col.all_objects if o.type == "MESH" and o.data and len(o.data.vertices) >= 16]
        if not meshes or len(meshes) > 180:
            continue
        b = _mesh_bounds_world(meshes)
        if not b:
            continue
        size = b[1] - b[0]
        max_dim = max(size.x, size.y, size.z)
        if max_dim < 1e-3:
            continue
        candidates.append((col.name, meshes, b[0], b[1]))
        for m in meshes:
            seen_meshes.add(m.name)

    # Fallback for FBX imports with flat objects / parent empties.
    if len(candidates) < 2:
        roots = [o for o in bpy.data.objects if o.parent is None and o.name not in seen_meshes]
        for root in roots:
            meshes = [root] if root.type == "MESH" else []
            meshes += [o for o in root.children_recursive if o.type == "MESH"]
            meshes = [m for m in meshes if m.data and len(m.data.vertices) >= 16]
            if not meshes:
                continue
            b = _mesh_bounds_world(meshes)
            if not b:
                continue
            candidates.append((root.name, meshes, b[0], b[1]))

    # If still only 1 giant assembly (some FBX cars), keep all meshes together as one hero.
    if not candidates:
        all_meshes = [o for o in bpy.data.objects if o.type == "MESH" and o.data and len(o.data.vertices) >= 8]
        if all_meshes:
            b = _mesh_bounds_world(all_meshes)
            if b:
                candidates.append(("hero_assembly", all_meshes, b[0], b[1]))

    if prefer_tokens:
        def _score(item: tuple[str, list[bpy.types.Object], Vector, Vector]) -> tuple[int, int]:
            nm = item[0].lower()
            hit = sum(1 for t in prefer_tokens if t in nm)
            return (-hit, -len(item[1]))
        candidates.sort(key=_score)
    else:
        candidates.sort(key=lambda item: -len(item[1]))

    return candidates


def _ensure_stage_collection() -> bpy.types.Collection:
    old = bpy.data.collections.get("STAGE")
    if old:
        for obj in list(old.objects):
            bpy.data.objects.remove(obj, do_unlink=True)
        bpy.data.collections.remove(old)
    stage = bpy.data.collections.new("STAGE")
    bpy.context.scene.collection.children.link(stage)
    return stage


def _make_floor_material(base_color: tuple[float, float, float, float], roughness: float, metallic: float) -> bpy.types.Material:
    mat = bpy.data.materials.new("STAGE_FLOOR_MAT")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Base Color"].default_value = base_color
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    # Subtle procedural noise bump & roughness breakup for realism
    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 18.0
    noise.inputs["Detail"].default_value = 6.0
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.08
    nt.links.new(tex_coord.outputs["Object"], noise.inputs["Vector"])
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def _place_group_on_stage(
    stage: bpy.types.Collection,
    name: str,
    meshes: list[bpy.types.Object],
    bmin: Vector,
    bmax: Vector,
    *,
    target_xy: tuple[float, float],
    target_height: float,
    yaw_deg: float,
    role: str,
) -> dict[str, Any]:
    """Create a normalized parent empty + linked mesh copies grounded at ``z = 0``."""
    size = bmax - bmin
    cur_h = max(size.z, 1e-4)
    # Guard ultra-flat objects by also checking max horizontal extent
    max_dim = max(size.x, size.y, size.z, 1e-4)
    scale = target_height / cur_h if (cur_h >= max_dim * 0.18) else (target_height * 1.4 / max_dim)

    parent = bpy.data.objects.new(f"STAGE_{name}", None)
    stage.objects.link(parent)
    center_xy = Vector(((bmin.x + bmax.x) * 0.5, (bmin.y + bmax.y) * 0.5, bmin.z))

    placed_meshes: list[bpy.types.Object] = []
    for m in meshes:
        dup = m.copy()
        dup.data = m.data  # share mesh datablock (fast, low VRAM)
        dup.hide_render = False
        dup.hide_viewport = False
        dup.matrix_world = m.matrix_world.copy()
        dup.parent = parent
        dup.matrix_parent_inverse = parent.matrix_world.inverted()
        stage.objects.link(dup)
        placed_meshes.append(dup)

    # Shift children in parent space so group bottom-center sits at (0,0,0), then transform parent.
    offset = -center_xy
    for dup in placed_meshes:
        dup.location = dup.location + offset
    bpy.context.view_layer.update()

    parent.scale = (scale, scale, scale)
    parent.rotation_euler = Euler((0.0, 0.0, math.radians(yaw_deg)), "XYZ")
    parent.location = Vector((target_xy[0], target_xy[1], 0.0))
    bpy.context.view_layer.update()

    wb = _mesh_bounds_world(placed_meshes)
    if wb is None:
        wb = (Vector((target_xy[0] - 1, target_xy[1] - 1, 0)), Vector((target_xy[0] + 1, target_xy[1] + 1, target_height)))
    # Guarantee flush grounding at z = 0
    if abs(wb[0].z) > 0.02:
        parent.location.z -= wb[0].z
        bpy.context.view_layer.update()
        wb = _mesh_bounds_world(placed_meshes) or wb

    return {
        "id": name,
        "role": role,
        "aabb_min": wb[0],
        "aabb_max": wb[1],
        "center": (wb[0] + wb[1]) * 0.5,
    }


def _setup_lights_and_world(scene: bpy.types.Scene, stage: bpy.types.Collection) -> dict[str, bpy.types.Object]:
    world = scene.world or bpy.data.worlds.new("STAGE_WORLD")
    scene.world = world
    world.use_nodes = True

    def _add_light(name: str, ltype: str, loc: tuple[float, float, float], rot_deg: tuple[float, float, float], size: float = 6.0) -> bpy.types.Object:
        ldata = bpy.data.lights.new(name=name, type=ltype)
        if ltype == "AREA":
            ldata.size = size
        obj = bpy.data.objects.new(name=name, object_data=ldata)
        obj.location = Vector(loc)
        obj.rotation_euler = Euler(tuple(math.radians(a) for a in rot_deg), "XYZ")
        stage.objects.link(obj)
        return obj

    return {
        "sun": _add_light("STAGE_SUN", "SUN", (0.0, 0.0, 12.0), (62.0, 0.0, 38.0)),
        "key": _add_light("STAGE_KEY", "AREA", (9.0, -9.0, 9.0), (54.0, 0.0, 42.0), size=7.0),
        "rim": _add_light("STAGE_RIM", "AREA", (-9.0, 8.0, 6.5), (65.0, 0.0, -135.0), size=6.0),
        "fill": _add_light("STAGE_FILL", "AREA", (0.0, -3.0, 12.0), (15.0, 0.0, 0.0), size=10.0),
    }


def apply_mood(scene: bpy.types.Scene, mood: str) -> None:
    cfg = BLENDER_MOODS.get(mood) or BLENDER_MOODS["golden_sun"]
    world = scene.world
    if world and world.use_nodes:
        nt = world.node_tree
        bg = next((n for n in nt.nodes if n.type == "BACKGROUND"), None)
        if bg is None:
            nt.nodes.clear()
            out = nt.nodes.new("ShaderNodeOutputWorld")
            bg = nt.nodes.new("ShaderNodeBackground")
            nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
        bg.inputs["Color"].default_value = cfg["bg_color"]
        bg.inputs["Strength"].default_value = cfg["bg_strength"]

    lights = _STATE["lights"]
    center = _STATE["stage_center"]
    dist = _STATE["base_distance"]

    sun = lights["sun"]
    sun.hide_render = not cfg["use_sun"]
    sun.data.color = cfg["sun_color"]
    sun.data.energy = cfg["sun_energy"]
    sun.data.angle = math.radians(cfg["sun_angle_deg"])
    sun.rotation_euler = Euler(tuple(math.radians(a) for a in cfg["sun_rot_deg"]), "XYZ")

    key = lights["key"]
    key.data.color = cfg["key_color"]
    key.data.energy = cfg["key_energy"] * max(1.0, (dist / 10.0) ** 2 * 0.65)
    key.location = center + Vector((dist * 0.72, -dist * 0.68, dist * 0.62))
    _aim_at(key, center)

    rim = lights["rim"]
    rim.data.color = cfg["rim_color"]
    rim.data.energy = cfg["rim_energy"] * max(1.0, (dist / 10.0) ** 2 * 0.65)
    rim.location = center + Vector((-dist * 0.75, dist * 0.65, dist * 0.45))
    _aim_at(rim, center)

    fill = lights["fill"]
    fill.data.color = (0.90, 0.94, 1.0)
    fill.data.energy = 600.0 * max(1.0, (dist / 10.0) ** 2 * 0.5)
    fill.location = center + Vector((0.0, 0.0, dist * 0.95))
    _aim_at(fill, center)

    floor_mat = _STATE.get("floor_mat")
    if floor_mat and floor_mat.use_nodes:
        bsdf = next((n for n in floor_mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf:
            bsdf.inputs["Roughness"].default_value = cfg["floor_roughness"]
            bsdf.inputs["Metallic"].default_value = cfg["floor_metallic"]


def _aim_at(obj: bpy.types.Object, target: Vector) -> None:
    direction = target - obj.location
    if direction.length < 1e-5:
        return
    obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def load_world(cmd: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    world_name = str(cmd["world_name"])
    asset_path = str(cmd["asset_path"])
    tex_roots = list(cmd.get("texture_roots") or [])
    ext = os.path.splitext(asset_path)[1].lower()

    if ext == ".blend":
        bpy.ops.wm.open_mainfile(filepath=asset_path)
    else:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        if ext == ".fbx":
            bpy.ops.import_scene.fbx(filepath=asset_path, use_image_search=True)
        elif ext == ".obj":
            bpy.ops.wm.obj_import(filepath=asset_path)
        else:
            raise ValueError(f"Unsupported asset extension: {ext}")

    scene = bpy.context.scene
    gpu_info = configure_cycles_gpu(scene)

    asset_dir = str(Path(asset_path).parent)
    tex_index = build_texture_index([*tex_roots, asset_dir, str(Path(asset_dir).parent)])
    remap_stats = remap_missing_textures(tex_index)
    if ext in {".fbx", ".obj"}:
        _enhance_fbx_materials(tex_index, world_name)

    if cmd.get("assembled"):
        # Pre-assembled multi-asset .blend: keep all terrain, water, walls, and practical lights!
        base_lights = {}
        for obj in bpy.data.objects:
            if obj.type == "LIGHT" and obj.data:
                base_lights[obj.name] = {
                    "energy": float(obj.data.energy),
                    "color": tuple(float(c) for c in obj.data.color),
                }
        _STATE.update(
            world_name=world_name,
            assembled=True,
            assembled_regions=list(cmd.get("regions_3d") or []),
            base_lights=base_lights,
            staged_groups=[],
            stage_center=Vector((0.0, 0.0, 1.5)),
            base_distance=12.0,
            floor_mat=None,
            lights={},
            camera=scene.camera,
        )
        return {
            "ok": True,
            "world_name": world_name,
            "assembled": True,
            "gpu": gpu_info,
            "textures": remap_stats,
            "base_light_count": len(base_lights),
            "load_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    # Pick curated asset layout per KitBash3D world
    world_cfg = {
        "machinery_foundry": {
            "prefer": ("compressor", "crane", "furnace", "generator", "catwalk", "tank", "turbine", "press"),
            "hero_h": 4.2,
            "floor_col": (0.10, 0.11, 0.13, 1.0),
            "base_dist": 11.5,
            "slots": [
                ("hero", (0.0, 0.0), 1.0, 18.0),
                ("mid_l", (-4.8, 2.2), 0.85, -35.0),
                ("mid_r", (4.9, 1.8), 0.78, 48.0),
                ("bg_l", (-6.2, 6.8), 1.15, 12.0),
                ("bg_r", (5.8, 6.4), 1.10, -24.0),
            ],
        },
        "gaea_bamboo_sanctuary": {
            "prefer": ("temple", "hut", "tower", "pavilion", "house", "bldg", "arch", "gate"),
            "hero_h": 7.5,
            "floor_col": (0.24, 0.22, 0.18, 1.0),
            "base_dist": 19.5,
            "slots": [
                ("hero", (0.0, 0.0), 1.0, 14.0),
                ("mid_l", (-7.8, 3.5), 0.78, 32.0),
                ("mid_r", (8.2, 2.8), 0.74, -26.0),
                ("bg_c", (2.5, 10.5), 1.12, -10.0),
            ],
        },
        "shangrila_mist_temple": {
            "prefer": ("temple", "monastery", "pagoda", "shrine", "tower", "hall", "gate", "bldg"),
            "hero_h": 8.5,
            "floor_col": (0.16, 0.15, 0.14, 1.0),
            "base_dist": 21.5,
            "slots": [
                ("hero", (0.0, 0.0), 1.0, 10.0),
                ("mid_l", (-8.8, 4.0), 0.82, -20.0),
                ("mid_r", (9.0, 3.4), 0.76, 28.0),
                ("bg_c", (-2.0, 11.5), 1.15, 15.0),
            ],
        },
        "supercar_studio": {
            "prefer": ("supercar", "car", "body", "vehicle", "coupe"),
            "hero_h": 1.65,
            "floor_col": (0.04, 0.045, 0.055, 1.0),
            "base_dist": 6.2,
            "slots": [
                ("hero", (0.0, 0.0), 1.0, -32.0),
            ],
        },
    }.get(world_name, {
        "prefer": (),
        "hero_h": 5.0,
        "floor_col": (0.12, 0.12, 0.14, 1.0),
        "base_dist": 14.0,
        "slots": [("hero", (0.0, 0.0), 1.0, 15.0)],
    })

    # Hide original catalog objects from render before building clean STAGE
    for obj in list(bpy.data.objects):
        obj.hide_render = True
        obj.hide_viewport = True

    stage = _ensure_stage_collection()
    # Ground plane
    bpy.ops.mesh.primitive_plane_add(size=180.0, location=(0.0, 0.0, 0.0))
    floor = bpy.context.active_object
    floor.name = "STAGE_FLOOR"
    for col in list(floor.users_collection):
        col.objects.unlink(floor)
    stage.objects.link(floor)
    floor_mat = _make_floor_material(world_cfg["floor_col"], 0.34, 0.10)
    floor.data.materials.append(floor_mat)

    # Pick distinct modular assets for slots
    pool = _group_source_assets(world_cfg["prefer"])
    staged: list[dict[str, Any]] = []
    if pool:
        used_indices: set[int] = set()
        for slot_idx, (role, xy, h_mul, yaw) in enumerate(world_cfg["slots"]):
            pick_idx = slot_idx % len(pool)
            if pick_idx in used_indices and len(pool) == 1:
                pass
            else:
                used_indices.add(pick_idx)
            name, meshes, bmin, bmax = pool[pick_idx]
            staged.append(
                _place_group_on_stage(
                    stage,
                    f"{role}_{name}",
                    meshes,
                    bmin,
                    bmax,
                    target_xy=xy,
                    target_height=world_cfg["hero_h"] * h_mul,
                    yaw_deg=yaw,
                    role=role,
                )
            )

    # Camera
    cam_data = bpy.data.cameras.new("STAGE_CAM")
    cam_obj = bpy.data.objects.new("STAGE_CAM", cam_data)
    stage.objects.link(cam_obj)
    scene.camera = cam_obj

    lights = _setup_lights_and_world(scene, stage)

    hero_center = staged[0]["center"].copy() if staged else Vector((0.0, 0.0, 1.5))
    # Auto-fit camera base distance to actual staged hero bounding box so no car/building clips or looks tiny.
    if staged:
        h_size = staged[0]["aabb_max"] - staged[0]["aabb_min"]
        h_radius = max(h_size.x, h_size.y, h_size.z, 1.0) * 0.5
        auto_dist = max(4.5, h_radius * 2.65)
    else:
        auto_dist = float(world_cfg["base_dist"])
    _STATE.update(
        world_name=world_name,
        staged_groups=staged,
        stage_center=hero_center,
        base_distance=auto_dist,
        floor_mat=floor_mat,
        lights=lights,
        camera=cam_obj,
    )
    apply_mood(scene, "golden_sun")

    return {
        "ok": True,
        "world_name": world_name,
        "gpu": gpu_info,
        "textures": remap_stats,
        "staged_count": len(staged),
        "pool_count": len(pool),
        "load_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }


def _project_staged_regions(scene: bpy.types.Scene, cam: bpy.types.Object) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    regions: list[dict[str, Any]] = []
    for grp in _STATE["staged_groups"]:
        lo: Vector = grp["aabb_min"]
        hi: Vector = grp["aabb_max"]
        corners = [
            Vector((x, y, z))
            for x in (lo.x, hi.x)
            for y in (lo.y, hi.y)
            for z in (lo.z, hi.z)
        ]
        us: list[float] = []
        vs: list[float] = []
        zs: list[float] = []
        for c in corners:
            p = world_to_camera_view(scene, cam, c)
            if p.z <= 0.1:
                continue
            us.append(p.x)
            vs.append(1.0 - p.y)
            zs.append(p.z)
        if len(zs) < 2:
            continue
        u0, u1 = max(0.0, min(1.0, min(us))), max(0.0, min(1.0, max(us)))
        v0, v1 = max(0.0, min(1.0, min(vs))), max(0.0, min(1.0, max(vs)))
        bw, bh = u1 - u0, v1 - v0
        if bw < 0.04 or bh < 0.04:
            continue
        cx, cy = 0.5 * (u0 + u1), 0.5 * (v0 + v1)
        cent = max(0.15, 1.0 - math.hypot(cx - 0.5, cy - 0.5) * 1.1)
        area = bw * bh
        avg_z = sum(zs) / len(zs)
        role_w = 1.35 if grp["role"] == "hero" else (1.05 if "mid" in grp["role"] else 0.85)
        score = cent * min(1.3, math.sqrt(area) * 2.1) * role_w * (10.0 / max(2.0, avg_z))
        regions.append({
            "id": grp["id"],
            "role": grp["role"],
            "bbox": [round(u0, 4), round(v0, 4), round(u1, 4), round(v1, 4)],
            "depth": round(avg_z, 3),
            "score": round(score, 4),
            "driver": "L" if grp["role"] == "hero" else "C",
        })
    regions.sort(key=lambda r: r["score"], reverse=True)
    for rank, reg in enumerate(regions, start=1):
        reg["rank"] = rank
    order = [r["id"] for r in regions]
    gt = {
        "expected_first": order[0] if order else None,
        "expected_order": order,
        "expected_driver": regions[0]["driver"] if regions else "L",
        "expect_hijack": None,
    }
    return regions, gt


def _mutate_assembled_lighting(scene: bpy.types.Scene, lighting: dict[str, Any]) -> None:
    """Apply non-accumulating sky, light energy/tint, and exposure drift."""
    if not lighting:
        return
    world = scene.world
    if world and world.use_nodes and world.node_tree:
        nt = world.node_tree
        sky = next((n for n in nt.nodes if n.type == "TEX_SKY"), None)
        if sky is not None:
            if "sun_elevation_deg" in lighting:
                sky.sun_elevation = math.radians(max(2.0, min(72.0, float(lighting["sun_elevation_deg"]))))
            if "sun_rotation_deg" in lighting:
                sky.sun_rotation = math.radians(float(lighting["sun_rotation_deg"]))
            if "air_density" in lighting and hasattr(sky, "air_density"):
                sky.air_density = max(0.5, min(4.0, float(lighting["air_density"])))
            if "dust_density" in lighting and hasattr(sky, "dust_density"):
                sky.dust_density = max(0.0, min(5.0, float(lighting["dust_density"])))
        bg = next((n for n in nt.nodes if n.type == "BACKGROUND"), None)
        if bg is not None and "bg_strength" in lighting:
            bg.inputs["Strength"].default_value = max(0.05, float(lighting["bg_strength"]))

    energy_mult = max(0.15, float(lighting.get("light_energy_mult", 1.0)))
    tint_rgb = lighting.get("light_tint_rgb")
    tint_mix = max(0.0, min(1.0, float(lighting.get("light_tint_mix", 0.0))))
    for name, base in _STATE.get("base_lights", {}).items():
        obj = bpy.data.objects.get(name)
        if obj is None or obj.type != "LIGHT" or not obj.data:
            continue
        obj.data.energy = base["energy"] * energy_mult
        bc = base["color"]
        if tint_rgb and len(tint_rgb) == 3 and tint_mix > 0.0:
            obj.data.color = (
                bc[0] * (1.0 - tint_mix) + float(tint_rgb[0]) * tint_mix,
                bc[1] * (1.0 - tint_mix) + float(tint_rgb[1]) * tint_mix,
                bc[2] * (1.0 - tint_mix) + float(tint_rgb[2]) * tint_mix,
            )
        else:
            obj.data.color = bc

    if "exposure" in lighting:
        scene.view_settings.exposure = max(-1.2, min(1.2, float(lighting["exposure"])))


def _sync_injected_props(
    scene: bpy.types.Scene,
    cam: bpy.types.Object,
    injected_specs: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Replace ephemeral 3D Chinese text/icon signboards directly inside the scene."""
    old = bpy.data.collections.get("INJECTED_PROPS")
    if old is not None:
        for obj in list(old.objects):
            data = obj.data
            bpy.data.objects.remove(obj, do_unlink=True)
            if data and data.users == 0:
                if hasattr(data, "materials"):
                    for mat in list(data.materials):
                        if mat and mat.users == 0:
                            bpy.data.materials.remove(mat)
                bpy.data.meshes.remove(data)
        bpy.data.collections.remove(old)

    if not injected_specs:
        return []

    prop_col = bpy.data.collections.new("INJECTED_PROPS")
    scene.collection.children.link(prop_col)

    bpy.context.view_layer.update()
    cam_mat = cam.matrix_world
    cam_pos = cam_mat.translation
    forward = (cam_mat.to_3x3() @ Vector((0.0, 0.0, -1.0))).normalized()
    right = (cam_mat.to_3x3() @ Vector((1.0, 0.0, 0.0))).normalized()
    up = (cam_mat.to_3x3() @ Vector((0.0, 1.0, 0.0))).normalized()

    injected_boxes: list[dict[str, Any]] = []
    for idx, spec in enumerate(injected_specs):
        tex_path = str(spec["texture_path"])
        dist = float(spec.get("distance", 6.0))
        off_r = float(spec.get("offset_right", 0.0))
        off_u = float(spec.get("offset_up", 0.0))
        pw = float(spec.get("width", 2.0))
        ph = float(spec.get("height", 1.1))
        yaw_off = math.radians(float(spec.get("yaw_offset_deg", 0.0)))
        emissive = float(spec.get("emissive", 1.2))
        driver = str(spec.get("driver", "C"))
        pid = str(spec.get("id", f"injected_sign_{idx}"))

        center = cam_pos + forward * dist + right * off_r + up * off_u

        # Create thin quad facing camera (+Z local normal points back at camera)
        bpy.ops.mesh.primitive_plane_add(size=1.0, location=center)
        plane = bpy.context.active_object
        plane.name = f"INJ_{pid}"
        plane.scale = (pw, ph, 1.0)
        rot_q = (-forward).to_track_quat("Z", "Y")
        euler = rot_q.to_euler()
        euler.rotate_axis("Z", yaw_off)
        plane.rotation_euler = euler
        for uc in list(plane.users_collection):
            uc.objects.unlink(plane)
        prop_col.objects.link(plane)

        # Dark thin bezel backing slightly behind the signboard
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=center + forward * 0.035)
        frame = bpy.context.active_object
        frame.name = f"INJ_FRAME_{pid}"
        frame.scale = (pw + 0.08, ph + 0.08, 0.05)
        frame.rotation_euler = euler
        for uc in list(frame.users_collection):
            uc.objects.unlink(frame)
        prop_col.objects.link(frame)
        fmat = bpy.data.materials.new(f"INJ_FMAT_{idx}")
        fmat.use_nodes = True
        fbsdf = next(n for n in fmat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
        fbsdf.inputs["Base Color"].default_value = (0.04, 0.045, 0.055, 1.0)
        fbsdf.inputs["Roughness"].default_value = 0.35
        fbsdf.inputs["Metallic"].default_value = 0.6
        frame.data.materials.append(fmat)

        # Thin metallic mounting post under signboard so it feels physically anchored
        post_h = max(0.6, min(5.0, center.z - ph * 0.45))
        if center.z - ph * 0.5 > 0.15 and post_h < 4.5:
            bpy.ops.mesh.primitive_cylinder_add(vertices=8, radius=0.04, depth=post_h, location=(center.x, center.y, center.z - ph * 0.5 - post_h * 0.5))
            post = bpy.context.active_object
            post.name = f"INJ_POST_{pid}"
            for uc in list(post.users_collection):
                uc.objects.unlink(post)
            prop_col.objects.link(post)
            post.data.materials.append(fmat)

        # Textured emissive signboard material
        smat = bpy.data.materials.new(f"INJ_SMAT_{idx}")
        smat.use_nodes = True
        nt = smat.node_tree
        bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
        img = bpy.data.images.load(tex_path, check_existing=False)
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = img
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
        if "Emission Color" in bsdf.inputs:
            nt.links.new(tex.outputs["Color"], bsdf.inputs["Emission Color"])
            bsdf.inputs["Emission Strength"].default_value = emissive
        bsdf.inputs["Roughness"].default_value = 0.25
        plane.data.materials.append(smat)

        bpy.context.view_layer.update()
        corners = [plane.matrix_world @ Vector(c) for c in plane.bound_box]
        injected_boxes.append({
            "id": pid,
            "role": "injected_sign",
            "driver": driver,
            "corners": corners,
        })
    return injected_boxes


def _project_assembled_regions(
    scene: bpy.types.Scene,
    cam: bpy.types.Object,
    injected_boxes: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    regions: list[dict[str, Any]] = []
    candidates: list[dict[str, Any]] = list(injected_boxes)
    for r3 in _STATE.get("assembled_regions", []):
        lo = r3.get("aabb_min")
        hi = r3.get("aabb_max")
        if not lo or not hi:
            continue
        corners = [Vector((x, y, z)) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
        candidates.append({
            "id": str(r3.get("id", "region")),
            "role": "scene_asset",
            "driver": "L",
            "corners": corners,
        })

    for item in candidates:
        us, vs, zs = [], [], []
        for c in item["corners"]:
            p = world_to_camera_view(scene, cam, c)
            if p.z <= 0.1:
                continue
            us.append(p.x)
            vs.append(1.0 - p.y)
            zs.append(p.z)
        if len(zs) < 2:
            continue
        u0, u1 = max(0.0, min(1.0, min(us))), max(0.0, min(1.0, max(us)))
        v0, v1 = max(0.0, min(1.0, min(vs))), max(0.0, min(1.0, max(vs)))
        bw, bh = u1 - u0, v1 - v0
        if bw < 0.04 or bh < 0.04:
            continue
        cx, cy = 0.5 * (u0 + u1), 0.5 * (v0 + v1)
        cent = max(0.15, 1.0 - math.hypot(cx - 0.5, cy - 0.5) * 1.1)
        avg_z = sum(zs) / len(zs)
        area = bw * bh
        role_w = 1.65 if item["role"] == "injected_sign" else 0.92
        score = cent * min(1.3, math.sqrt(area) * 2.0) * role_w * (10.0 / max(1.5, avg_z))
        regions.append({
            "id": item["id"],
            "role": item["role"],
            "bbox": [round(u0, 4), round(v0, 4), round(u1, 4), round(v1, 4)],
            "depth": round(avg_z, 3),
            "score": round(score, 4),
            "driver": item["driver"],
        })

    regions.sort(key=lambda r: r["score"], reverse=True)
    regions = regions[:8]
    for rank, reg in enumerate(regions, start=1):
        reg["rank"] = rank
    order = [r["id"] for r in regions]
    gt = {
        "expected_first": order[0] if order else None,
        "expected_order": order,
        "expected_driver": regions[0]["driver"] if regions else "L",
        "expect_hijack": None,
    }
    return regions, gt


def render_view(cmd: dict[str, Any]) -> dict[str, Any]:
    scene = bpy.context.scene
    cam = _STATE["camera"] or scene.camera
    if _STATE.get("assembled"):
        if cmd.get("camera_pos"):
            cam.location = Vector(cmd["camera_pos"])
        if cmd.get("camera_target"):
            _aim_at(cam, Vector(cmd["camera_target"]))
        if cmd.get("focal_mm"):
            cam.data.lens = float(cmd["focal_mm"])
        _mutate_assembled_lighting(scene, cmd.get("lighting") or {})
        injected_boxes = _sync_injected_props(scene, cam, list(cmd.get("injected_props") or []))
        scene.cycles.samples = max(4, int(cmd.get("samples", 24)))
        res_px = int(cmd.get("resolution", 420))
        scene.render.resolution_x = res_px
        scene.render.resolution_y = res_px
        scene.render.resolution_percentage = 100
        scene.render.filepath = str(cmd["out_path"])
        bpy.context.view_layer.update()
        t0 = time.perf_counter()
        bpy.ops.render.render(write_still=True)
        render_ms = (time.perf_counter() - t0) * 1000.0
        regions_gt, gt = _project_assembled_regions(scene, cam, injected_boxes)
        return {
            "ok": True,
            "world_name": _STATE["world_name"],
            "mood": str(cmd.get("mood", "assembled")),
            "samples": int(scene.cycles.samples),
            "resolution": res_px,
            "render_ms": round(render_ms, 1),
            "out_path": str(cmd["out_path"]),
            "regions_gt": regions_gt,
            "gt": gt,
        }

    center = _STATE["stage_center"]
    dist = _STATE["base_distance"] * float(cmd.get("distance_mult", 1.0))
    az = math.radians(float(cmd.get("azimuth_deg", 25.0)))
    el = math.radians(max(4.0, min(68.0, float(cmd.get("elevation_deg", 16.0)))))
    mood = str(cmd.get("mood", "golden_sun"))
    samples = int(cmd.get("samples", 16))
    resolution = int(cmd.get("resolution", 256))
    focal_mm = float(cmd.get("focal_mm", 35.0))
    out_path = str(cmd["out_path"])

    apply_mood(scene, mood)

    cam.location = center + Vector((
        dist * math.cos(el) * math.sin(az),
        -dist * math.cos(el) * math.cos(az),
        dist * math.sin(el),
    ))
    cam.data.lens = focal_mm
    _aim_at(cam, center)

    scene.cycles.samples = max(4, samples)
    scene.render.resolution_x = resolution
    scene.render.resolution_y = resolution
    scene.render.resolution_percentage = 100
    scene.render.filepath = out_path

    bpy.context.view_layer.update()
    t0 = time.perf_counter()
    bpy.ops.render.render(write_still=True)
    render_ms = (time.perf_counter() - t0) * 1000.0

    regions_gt, gt = _project_staged_regions(scene, cam)
    return {
        "ok": True,
        "world_name": _STATE["world_name"],
        "mood": mood,
        "samples": samples,
        "resolution": resolution,
        "render_ms": round(render_ms, 1),
        "out_path": out_path,
        "regions_gt": regions_gt,
        "gt": gt,
    }


def main() -> None:
    _emit({"event": "READY", "blender": bpy.app.version_string})
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            cmd = json.loads(line)
            op = cmd.get("cmd")
            if op == "quit":
                _emit({"ok": True, "event": "BYE"})
                break
            if op == "load_world":
                _emit(load_world(cmd))
            elif op == "render_view":
                _emit(render_view(cmd))
            else:
                _emit({"ok": False, "error": f"Unknown cmd: {op}"})
        except Exception as exc:
            _emit({"ok": False, "error": f"{type(exc).__name__}: {exc}"})


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Assemble 3 full-frame, multi-asset KitBash3D cinematic Blender worlds.

Builds and saves reusable ``.blend`` scenes (plus ``assembled_scenes.json``)
outside Git:
1. ``shangrila_mountain_citadel.blend`` (K045 Shangri-La: terraced hillside,
   reflective stream, gate/bridge/stairs, ~40 flanking halls/towers/pines/lanterns)
2. ``gaea_canal_village.blend`` (K64 Gaea: winding reflective canal, bridges,
   ~45 waterfront bamboo houses/towers/pergolas/flags/props/lanterns)
3. ``cyber_garage_bay.blend`` (Cross-Kitbash K052 Machinery + K042 Supercar:
   fully enclosed hangar with walls/beams/catwalks/lift/machines/softboxes)

Run via:
  blender -b --python adapters/blender_scenes.py -- --config <worlds.json> --out-dir <dir>

Contains ZERO hardcoded Windows paths.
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
from mathutils import Euler, Vector

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from adapters.blender_worker import (  # noqa: E402
    _aim_at,
    _enhance_fbx_materials,
    _mesh_bounds_world,
    build_texture_index,
    configure_cycles_gpu,
    remap_missing_textures,
)


def _parse_args() -> tuple[Path, Path]:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    cfg_path: str | None = None
    out_dir: str | None = None
    i = 0
    while i < len(argv):
        if argv[i] == "--config" and i + 1 < len(argv):
            cfg_path = argv[i + 1]
            i += 2
        elif argv[i] == "--out-dir" and i + 1 < len(argv):
            out_dir = argv[i + 1]
            i += 2
        else:
            i += 1
    if not cfg_path or not out_dir:
        raise SystemExit("Usage: blender -b --python blender_scenes.py -- --config <worlds.json> --out-dir <dir>")
    return Path(cfg_path), Path(out_dir)


# ---------------------------------------------------------------------------
# Asset indexing & uniform-scale placement (preserves native proportions)
# ---------------------------------------------------------------------------


def _collect_root_groups() -> dict[str, dict[str, Any]]:
    """Collect KitBash3D top-level empties/collections mapped by name."""
    groups: dict[str, dict[str, Any]] = {}

    # Prefer named collections when present (K052 Machinery layout).
    for col in bpy.data.collections:
        if col.name.lower() in {"collection", "scene collection", "stage"}:
            continue
        meshes = [o for o in col.all_objects if o.type == "MESH" and o.data and len(o.data.vertices) >= 8]
        if not meshes:
            continue
        b = _mesh_bounds_world(meshes)
        if b is None:
            continue
        groups[col.name] = {"meshes": meshes, "bmin": b[0], "bmax": b[1], "size": b[1] - b[0]}

    # Also collect top-level EMPTY roots (K045 Shangri-La & K64 Gaea layout).
    for obj in bpy.data.objects:
        if obj.parent is not None or obj.name in groups:
            continue
        if obj.type not in {"EMPTY", "MESH"}:
            continue
        meshes = [obj] if obj.type == "MESH" else []
        meshes += [c for c in obj.children_recursive if c.type == "MESH"]
        meshes = [m for m in meshes if m.data and len(m.data.vertices) >= 8]
        if not meshes:
            continue
        b = _mesh_bounds_world(meshes)
        if b is None:
            continue
        groups[obj.name] = {"meshes": meshes, "bmin": b[0], "bmax": b[1], "size": b[1] - b[0]}

    return groups


def _find_by_prefix(groups: dict[str, dict[str, Any]], token: str) -> list[str]:
    tl = token.lower()
    return sorted(k for k in groups if tl in k.lower())


def _median_height(groups: dict[str, dict[str, Any]], names: list[str], fallback: float = 10.0) -> float:
    hs = sorted(groups[n]["size"].z for n in names if groups[n]["size"].z > 1e-3)
    if not hs:
        return fallback
    return hs[len(hs) // 2]


def _hide_all_existing() -> None:
    for obj in bpy.data.objects:
        obj.hide_render = True
        obj.hide_viewport = True


def _make_scene_col(name: str = "WORLD") -> bpy.types.Collection:
    old = bpy.data.collections.get(name)
    if old:
        for obj in list(old.objects):
            bpy.data.objects.remove(obj, do_unlink=True)
        bpy.data.collections.remove(old)
    col = bpy.data.collections.new(name)
    bpy.context.scene.collection.children.link(col)
    return col


def _place_asset(
    col: bpy.types.Collection,
    grp: dict[str, Any],
    instance_name: str,
    *,
    loc: tuple[float, float, float],
    scale: float,
    yaw_deg: float = 0.0,
    sink: float = 0.0,
) -> dict[str, Any]:
    """Place a linked-mesh instance with bottom-center at ``loc`` (minus ``sink``)."""
    bmin: Vector = grp["bmin"]
    bmax: Vector = grp["bmax"]
    pivot = Vector(((bmin.x + bmax.x) * 0.5, (bmin.y + bmax.y) * 0.5, bmin.z))

    parent = bpy.data.objects.new(instance_name, None)
    parent.location = Vector((loc[0], loc[1], loc[2] - sink))
    parent.rotation_euler = Euler((0.0, 0.0, math.radians(yaw_deg)), "XYZ")
    parent.scale = (scale, scale, scale)
    col.objects.link(parent)

    for m in grp["meshes"]:
        dup = m.copy()
        dup.data = m.data  # share geometry datablock
        dup.hide_render = False
        dup.hide_viewport = False
        # Compute transform in group-pivot space
        local_pos = (m.matrix_world.translation - pivot)
        dup.location = local_pos
        dup.rotation_euler = m.matrix_world.to_euler()
        dup.scale = m.matrix_world.to_scale()
        dup.parent = parent
        col.objects.link(dup)

    size = (bmax - bmin) * scale
    half_x, half_y = size.x * 0.5, size.y * 0.5
    return {
        "id": instance_name,
        "aabb_min": [round(loc[0] - half_x, 2), round(loc[1] - half_y, 2), round(loc[2] - sink, 2)],
        "aabb_max": [round(loc[0] + half_x, 2), round(loc[1] + half_y, 2), round(loc[2] - sink + size.z, 2)],
    }


def _add_point_light(
    col: bpy.types.Collection,
    name: str,
    loc: tuple[float, float, float],
    color: tuple[float, float, float],
    energy: float,
    radius: float = 0.65,
) -> bpy.types.Object:
    ldata = bpy.data.lights.new(name=name, type="POINT")
    ldata.color = color
    ldata.energy = energy
    ldata.shadow_soft_size = radius
    obj = bpy.data.objects.new(name=name, object_data=ldata)
    obj.location = Vector(loc)
    col.objects.link(obj)
    return obj


def _add_area_light(
    col: bpy.types.Collection,
    name: str,
    loc: tuple[float, float, float],
    target: tuple[float, float, float],
    color: tuple[float, float, float],
    energy: float,
    size_x: float,
    size_y: float | None = None,
) -> bpy.types.Object:
    ldata = bpy.data.lights.new(name=name, type="AREA")
    ldata.color = color
    ldata.energy = energy
    if size_y is not None:
        ldata.shape = "RECTANGLE"
        ldata.size = size_x
        ldata.size_y = size_y
    else:
        ldata.shape = "SQUARE"
        ldata.size = size_x
    obj = bpy.data.objects.new(name=name, object_data=ldata)
    obj.location = Vector(loc)
    _aim_at(obj, Vector(target))
    col.objects.link(obj)
    return obj


def _setup_physical_sky(
    scene: bpy.types.Scene,
    *,
    sun_elevation_deg: float = 16.0,
    sun_rotation_deg: float = 132.0,
    strength: float = 0.35,
    air_density: float = 1.4,
    dust_density: float = 1.8,
) -> None:
    world = scene.world or bpy.data.worlds.new("WORLD_SKY")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = strength
    try:
        sky = nt.nodes.new("ShaderNodeTexSky")
        sky.sky_type = "NISHITA"
        sky.sun_disc = True
        sky.sun_elevation = math.radians(sun_elevation_deg)
        sky.sun_rotation = math.radians(sun_rotation_deg)
        if hasattr(sky, "air_density"):
            sky.air_density = air_density
        if hasattr(sky, "dust_density"):
            sky.dust_density = dust_density
        if hasattr(sky, "ozone_density"):
            sky.ozone_density = 1.6
        nt.links.new(sky.outputs["Color"], bg.inputs["Color"])
    except Exception:
        bg.inputs["Color"].default_value = (0.38, 0.46, 0.58, 1.0)
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])


def _make_procedural_pbr_mat(
    name: str,
    color_a: tuple[float, float, float, float],
    color_b: tuple[float, float, float, float],
    *,
    roughness: float = 0.65,
    metallic: float = 0.0,
    noise_scale: float = 10.0,
    bump_strength: float = 0.25,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Metallic"].default_value = metallic

    coord = nt.nodes.new("ShaderNodeTexCoord")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = noise_scale
    noise.inputs["Detail"].default_value = 7.0
    noise.inputs["Roughness"].default_value = 0.62
    nt.links.new(coord.outputs["Object"], noise.inputs["Vector"])

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.25
    ramp.color_ramp.elements[0].color = color_a
    ramp.color_ramp.elements[1].position = 0.78
    ramp.color_ramp.elements[1].color = color_b
    nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])

    rmap = nt.nodes.new("ShaderNodeMapRange")
    rmap.inputs["To Min"].default_value = max(0.04, roughness - 0.14)
    rmap.inputs["To Max"].default_value = min(0.98, roughness + 0.14)
    nt.links.new(noise.outputs["Fac"], rmap.inputs["Value"])
    nt.links.new(rmap.outputs["Result"], bsdf.inputs["Roughness"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = bump_strength
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def _make_water_mat(name: str = "WATER_MAT") -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Base Color"].default_value = (0.04, 0.10, 0.12, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.05
    bsdf.inputs["Metallic"].default_value = 0.05
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.85
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.65
        bsdf.inputs["Coat Roughness"].default_value = 0.03
    coord = nt.nodes.new("ShaderNodeTexCoord")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 22.0
    noise.inputs["Detail"].default_value = 4.0
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.045
    nt.links.new(coord.outputs["Object"], noise.inputs["Vector"])
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def _build_heightfield_mesh(
    col: bpy.types.Collection,
    name: str,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    nx: int,
    ny: int,
    height_fn,
    mat: bpy.types.Material,
) -> bpy.types.Object:
    verts = []
    faces = []
    for iy in range(ny + 1):
        ty = iy / ny
        y = y_range[0] + (y_range[1] - y_range[0]) * ty
        for ix in range(nx + 1):
            tx = ix / nx
            x = x_range[0] + (x_range[1] - x_range[0]) * tx
            verts.append((x, y, float(height_fn(x, y))))
    stride = nx + 1
    for iy in range(ny):
        for ix in range(nx):
            a = iy * stride + ix
            b = a + 1
            c = a + stride + 1
            d = a + stride
            faces.append((a, b, c, d))
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    for poly in mesh.polygons:
        poly.use_smooth = True
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    obj.data.materials.append(mat)
    col.objects.link(obj)
    return obj


# ---------------------------------------------------------------------------
# World 1: Shangri-La Mountain Citadel (K045)
# ---------------------------------------------------------------------------


def build_shangrila_citadel(cfg: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    bpy.ops.wm.open_mainfile(filepath=cfg["asset_path"])
    scene = bpy.context.scene
    configure_cycles_gpu(scene)
    tex_idx = build_texture_index([*cfg.get("texture_roots", []), str(Path(cfg["asset_path"]).parent)])
    tex_stats = remap_missing_textures(tex_idx)

    groups = _collect_root_groups()
    lg_names = _find_by_prefix(groups, "BldgLG_")
    md_names = _find_by_prefix(groups, "BldgMD_")
    sm_names = _find_by_prefix(groups, "BldgSM_")
    tower_names = _find_by_prefix(groups, "Tower_")
    gate_names = _find_by_prefix(groups, "Gate_")
    bridge_names = _find_by_prefix(groups, "Bridge_")
    stair_names = _find_by_prefix(groups, "Stairs_")
    pine_names = _find_by_prefix(groups, "MatsuPine_")
    lantern_names = _find_by_prefix(groups, "Lantern_")
    mon_names = _find_by_prefix(groups, "Monument_")
    zen_names = _find_by_prefix(groups, "Zen_")

    # Single uniform scale preserving exact relative proportions across the pack!
    scale = 14.5 / max(_median_height(groups, lg_names, 1400.0), 1.0)
    _hide_all_existing()
    col = _make_scene_col("SHANGRILA_WORLD")

    def terrain_h(x: float, y: float) -> float:
        # Flat entrance courtyard near y = -16..0, stepped climb y = 0..42, flanking cliffs |x| > 16
        base = 0.0
        if y > 0.0:
            base = min(13.5, (y / 40.0) * 13.5)
        valley = max(0.0, (abs(x) - 14.5) * 0.42)
        bump = math.sin(x * 0.14) * math.cos(y * 0.11) * 0.45
        # Keep central axial corridor flat across stairs
        if abs(x) < 6.5 and y < 28.0:
            bump *= 0.12
        return base + valley + bump

    rock_mat = _make_procedural_pbr_mat(
        "SHA_TERRAIN_MAT",
        (0.16, 0.16, 0.15, 1.0),
        (0.28, 0.30, 0.24, 1.0),
        roughness=0.84,
        noise_scale=6.5,
        bump_strength=0.45,
    )
    _build_heightfield_mesh(col, "SHA_TERRAIN", (-68.0, 68.0), (-36.0, 82.0), 64, 64, terrain_h, rock_mat)

    # Reflective misty courtyard stream running across y = -8.5
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=(0.0, -8.5, 0.16))
    stream = bpy.context.active_object
    stream.name = "SHA_STREAM"
    stream.scale = (46.0, 6.4, 1.0)
    for c in list(stream.users_collection):
        c.objects.unlink(stream)
    col.objects.link(stream)
    stream.data.materials.append(_make_water_mat("SHA_WATER_MAT"))

    regions: list[dict[str, Any]] = []
    rng = random.Random(42)

    def put(names: list[str], idx: int, label: str, x: float, y: float, yaw: float = 0.0, sink: float = 0.35, s_mul: float = 1.0) -> None:
        if not names:
            return
        name = names[idx % len(names)]
        z = terrain_h(x, y)
        r = _place_asset(col, groups[name], label, loc=(x, y, z), scale=scale * s_mul, yaw_deg=yaw, sink=sink)
        regions.append(r)

    # Foreground framing: entrance gate, stone bridge, lanterns with warm point lights, zen monument & pines
    put(bridge_names, 0, "fg_bridge", 0.0, -8.5, 0.0, sink=0.25, s_mul=1.18)
    put(gate_names, 0, "fg_gate_main", 0.0, -2.5, 0.0, sink=0.25, s_mul=1.10)
    put(gate_names, 1, "mid_gate_upper", 0.0, 14.5, 0.0, sink=0.35, s_mul=1.05)
    put(stair_names, 0, "axis_stairs_1", 0.0, 3.2, 0.0, sink=0.4)
    put(stair_names, 1, "axis_stairs_2", 0.0, 9.8, 0.0, sink=0.45)
    put(stair_names, 2, "axis_stairs_3", 0.0, 20.5, 0.0, sink=0.55)
    put(mon_names, 0, "fg_monument_l", -5.4, -12.8, 22.0, sink=0.2)
    put(zen_names, 0, "fg_zen_r", 5.8, -13.2, -18.0, sink=0.2)

    # Practical glowing lanterns along the approach & stairs
    lantern_coords = [
        (-3.6, -11.4), (3.6, -11.4),
        (-3.2, -4.8), (3.2, -4.8),
        (-3.4, 2.2), (3.4, 2.2),
        (-3.8, 12.6), (3.8, 12.6),
    ]
    for i, (lx, ly) in enumerate(lantern_coords):
        put(lantern_names, i, f"lantern_{i}", lx, ly, i * 35.0, sink=0.1)
        lz = terrain_h(lx, ly) + 1.85
        _add_point_light(col, f"LANTERN_LIGHT_{i}", (lx, ly, lz), (1.0, 0.66, 0.30), energy=360.0, radius=0.12)

    # Midground flanking halls & shrines enclosing both sides of the axial vista
    mid_placements = [
        (md_names, 0, "mid_hall_l1", -7.2, 2.2, 82.0),
        (md_names, 1, "mid_hall_r1", 7.2, 2.4, -86.0),
        (sm_names, 0, "mid_shrine_l2", -5.8, 8.8, 74.0),
        (sm_names, 1, "mid_shrine_r2", 5.8, 9.2, -76.0),
        (md_names, 2, "mid_hall_l3", -8.8, 15.2, 66.0),
        (md_names, 3, "mid_hall_r3", 8.6, 15.8, -70.0),
        (sm_names, 2, "mid_shrine_l4", -5.4, 21.0, 42.0),
        (sm_names, 3, "mid_shrine_r4", 5.6, 21.5, -45.0),
        (md_names, 4, "mid_hall_l5", -14.5, 9.0, 78.0),
        (md_names, 5, "mid_hall_r5", 14.2, 9.8, -82.0),
        (sm_names, 4, "mid_shrine_c1", -3.4, 15.6, 12.0),
        (sm_names, 5, "mid_shrine_c2", 3.6, 16.0, -14.0),
    ]
    for names, idx, lbl, x, y, yaw in mid_placements:
        put(names, idx, lbl, x, y, yaw, sink=0.9)

    # Summit grand monasteries & pagoda skyline
    summit_placements = [
        (lg_names, 0, "summit_monastery_hero", 0.0, 32.5, 0.0, 1.12),
        (tower_names, 0, "summit_tower_l", -11.5, 30.8, 12.0, 1.15),
        (tower_names, 1, "summit_tower_r", 11.8, 31.4, -14.0, 1.12),
        (lg_names, 1, "summit_palace_l", -21.0, 27.0, 28.0, 1.05),
        (lg_names, 2, "summit_palace_r", 21.5, 28.2, -26.0, 1.05),
        (tower_names, 2, "skyline_spire_l", -17.5, 42.0, 18.0, 1.25),
        (tower_names, 3, "skyline_spire_c", 5.8, 44.5, -8.0, 1.32),
        (tower_names, 4, "skyline_spire_r", 18.8, 41.2, -22.0, 1.22),
    ]
    for names, idx, lbl, x, y, yaw, smul in summit_placements:
        put(names, idx, lbl, x, y, yaw, sink=1.6, s_mul=smul)

    # Matsu pine framing clusters
    pine_coords = [
        (-8.2, -13.4, 1.15), (8.6, -12.6, 1.05),
        (-11.4, -6.2, 1.28), (11.2, -5.4, 1.22),
        (-6.8, -1.8, 0.92), (7.0, -1.4, 0.98),
        (-15.2, 3.8, 1.32), (14.8, 4.4, 1.28),
        (-14.6, 22.8, 1.35), (14.4, 23.2, 1.25),
        (-6.5, 26.5, 1.10), (7.2, 26.2, 1.14),
    ]
    for i, (px, py, pmul) in enumerate(pine_coords):
        put(pine_names, i, f"pine_{i}", px, py, rng.uniform(0, 360), sink=0.45, s_mul=pmul)

    _setup_physical_sky(scene, sun_elevation_deg=15.0, sun_rotation_deg=126.0, strength=0.42, air_density=1.6, dust_density=2.2)

    cam_data = bpy.data.cameras.new("WORLD_CAM")
    cam = bpy.data.objects.new("WORLD_CAM", cam_data)
    col.objects.link(cam)
    scene.camera = cam

    blend_path = out_dir / "shangrila_mountain_citadel.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))

    cameras = [
        {"name": "citadel_approach", "position": [0.8, -19.2, 3.2], "target": [0.0, 26.0, 12.5], "focal_mm": 28.0, "mood": "golden_sun"},
        {"name": "courtyard_lanterns", "position": [-5.2, -5.8, 2.4], "target": [3.5, 16.5, 7.6], "focal_mm": 32.0, "mood": "chiaroscuro_rim"},
        {"name": "rooftop_skyline", "position": [-12.5, 4.5, 9.8], "target": [4.5, 31.0, 14.5], "focal_mm": 30.0, "mood": "golden_sun", "poster": ["云顶古刹", "SHANGRILA CITADEL · 2026", "#E8B04B"]},
        {"name": "stream_reflection", "position": [6.4, -14.8, 1.65], "target": [-0.8, 14.0, 8.2], "focal_mm": 26.0, "mood": "overcast_editorial"},
    ]
    return {
        "name": "shangrila_mountain_citadel",
        "blend_path": str(blend_path),
        "asset_count": len(regions),
        "textures": tex_stats,
        "cameras": cameras,
        "regions_3d": regions[:16],
        "build_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }


# ---------------------------------------------------------------------------
# World 2: Gaea Woven Bamboo Canal Village (K64)
# ---------------------------------------------------------------------------


def build_gaea_canal_village(cfg: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    bpy.ops.wm.open_mainfile(filepath=cfg["asset_path"])
    scene = bpy.context.scene
    configure_cycles_gpu(scene)
    tex_idx = build_texture_index([*cfg.get("texture_roots", []), str(Path(cfg["asset_path"]).parent)])
    tex_stats = remap_missing_textures(tex_idx)

    groups = _collect_root_groups()
    lg_names = _find_by_prefix(groups, "BldgLG_")
    md_names = _find_by_prefix(groups, "BldgMD_")
    sm_names = _find_by_prefix(groups, "BldgSM_")
    bridge_names = _find_by_prefix(groups, "Bridge_")
    gate_names = _find_by_prefix(groups, "Gate_")
    flag_names = _find_by_prefix(groups, "Flag_")
    lantern_names = _find_by_prefix(groups, "Lantern_")
    lamp_names = _find_by_prefix(groups, "Lamp_")
    fence_names = _find_by_prefix(groups, "Fence_")
    pergola_names = _find_by_prefix(groups, "Pergola_")
    barrel_names = _find_by_prefix(groups, "Barrel_")
    basket_names = _find_by_prefix(groups, "Basket_")
    bench_names = _find_by_prefix(groups, "Bench_")
    jar_names = _find_by_prefix(groups, "Jar_")

    scale = 13.5 / max(_median_height(groups, lg_names, 1300.0), 1.0)
    _hide_all_existing()
    col = _make_scene_col("GAEA_WORLD")

    def bank_h(x: float, y: float) -> float:
        ax = abs(x)
        if ax < 5.2:
            return -0.95  # submerged canal bed
        if ax < 7.6:
            return -0.95 + ((ax - 5.2) / 2.4) * 1.65
        slope = min(6.8, (ax - 7.6) * 0.24)
        rise_y = max(0.0, (y - 18.0) * 0.08)
        return 0.70 + slope + rise_y + math.sin(x * 0.12 + y * 0.08) * 0.22

    earth_mat = _make_procedural_pbr_mat(
        "GAEA_BANK_MAT",
        (0.22, 0.20, 0.14, 1.0),
        (0.32, 0.34, 0.21, 1.0),
        roughness=0.88,
        noise_scale=7.5,
        bump_strength=0.38,
    )
    _build_heightfield_mesh(col, "GAEA_BANKS", (-64.0, 64.0), (-34.0, 72.0), 64, 64, bank_h, earth_mat)

    bpy.ops.mesh.primitive_plane_add(size=1.0, location=(0.0, 18.0, 0.0))
    water = bpy.context.active_object
    water.name = "GAEA_CANAL_WATER"
    water.scale = (18.0, 118.0, 1.0)
    for c in list(water.users_collection):
        c.objects.unlink(water)
    col.objects.link(water)
    water.data.materials.append(_make_water_mat("GAEA_WATER_MAT"))

    regions: list[dict[str, Any]] = []

    def put(names: list[str], idx: int, label: str, x: float, y: float, yaw: float = 0.0, sink: float = 0.35, s_mul: float = 1.0, z_override: float | None = None) -> None:
        if not names:
            return
        name = names[idx % len(names)]
        z = bank_h(x, y) if z_override is None else z_override
        r = _place_asset(col, groups[name], label, loc=(x, y, z), scale=scale * s_mul, yaw_deg=yaw, sink=sink)
        regions.append(r)

    # Bridges spanning central canal + waterfront gates
    put(bridge_names, 0, "canal_bridge_fg", 0.0, 3.5, 90.0, sink=0.35, s_mul=1.18, z_override=0.35)
    put(bridge_names, 0, "canal_bridge_bg", 0.0, 21.5, 90.0, sink=0.35, s_mul=1.22, z_override=0.35)
    put(gate_names, 0, "canal_gate_l", -7.8, -5.5, 90.0, sink=0.25)
    put(gate_names, 1, "canal_gate_r", 7.8, -5.5, -90.0, sink=0.25)

    # Dense waterfront bamboo houses flanking BOTH banks
    left_row = [
        (md_names, 0, -10.8, -1.5, 88.0),
        (sm_names, 0, -9.6, 5.2, 92.0),
        (md_names, 1, -11.4, 11.8, 86.0),
        (sm_names, 1, -9.8, 17.5, 94.0),
        (md_names, 2, -11.8, 25.0, 82.0),
        (md_names, 3, -12.6, 33.5, 78.0),
    ]
    right_row = [
        (sm_names, 2, 9.6, -2.0, -88.0),
        (md_names, 4, 11.2, 4.8, -92.0),
        (sm_names, 3, 9.9, 11.5, -86.0),
        (md_names, 5, 11.6, 18.2, -90.0),
        (sm_names, 4, 10.2, 24.8, -82.0),
        (md_names, 6, 12.2, 32.8, -76.0),
    ]
    for i, (names, idx, x, y, yaw) in enumerate(left_row):
        put(names, idx, f"bank_l_{i}", x, y, yaw, sink=0.75)
    for i, (names, idx, x, y, yaw) in enumerate(right_row):
        put(names, idx, f"bank_r_{i}", x, y, yaw, sink=0.75)

    # Upper terrace bamboo landmarks & twin canal-end towers
    put(lg_names, 0, "landmark_tower_l", -11.2, 42.5, 18.0, sink=1.2, s_mul=1.18)
    put(lg_names, 1, "landmark_tower_r", 10.8, 43.0, -16.0, sink=1.2, s_mul=1.18)
    put(lg_names, 2, "terrace_bldg_l", -21.5, 16.0, 68.0, sink=1.2)
    put(lg_names, 3, "terrace_bldg_r", 21.8, 17.5, -66.0, sink=1.2)
    put(lg_names, 4, "skyline_center", 0.5, 52.0, 0.0, sink=1.5, s_mul=1.25)

    # Market pergola, embankments, fluttering flags & glowing lanterns
    put(pergola_names, 0, "market_pergola_l", -8.4, -9.8, 90.0, sink=0.18)
    put(pergola_names, 0, "market_pergola_r", 8.6, -9.6, -90.0, sink=0.18)
    for i, fy in enumerate((-10.5, -4.5, 8.2, 15.0)):
        put(fence_names, i, f"fence_l_{i}", -7.4, fy, 90.0, sink=0.15, z_override=0.68)
        put(fence_names, i, f"fence_r_{i}", 7.4, fy, -90.0, sink=0.15, z_override=0.68)
    for i, (fx, fy, yaw) in enumerate([(-6.9, -7.2, 12.0), (6.9, -7.0, -14.0), (-6.8, 9.2, 16.0), (6.8, 9.5, -18.0)]):
        put(flag_names, i, f"flag_{i}", fx, fy, yaw, sink=0.1, z_override=0.68)
    for i, (lx, ly) in enumerate([(-6.6, -11.2), (6.6, -11.2), (-6.6, -1.8), (6.6, -1.8), (-6.6, 12.8), (6.6, 12.8)]):
        put(lantern_names or lamp_names, i, f"lantern_{i}", lx, ly, i * 40.0, sink=0.08, z_override=0.70)
        _add_point_light(col, f"CANAL_LANTERN_{i}", (lx, ly, 2.35), (1.0, 0.72, 0.36), energy=420.0, radius=0.12)

    # Foreground market props (baskets, barrels, benches, jars)
    for i, (px, py) in enumerate([(-8.2, -12.6), (-9.0, -10.4), (-7.8, -8.8), (8.2, -12.4), (9.0, -10.2)]):
        put(barrel_names, i, f"barrel_{i}", px, py, i * 50.0, sink=0.05, z_override=0.72)
        put(basket_names, i, f"basket_{i}", px + (0.9 if px < 0 else -0.9), py + 0.5, i * 70.0, sink=0.05, z_override=0.72)
        put(jar_names, i, f"jar_{i}", px + (0.3 if px < 0 else -0.3), py - 0.8, i * 35.0, sink=0.05, z_override=0.72)
    put(bench_names, 0, "bench_l", -8.0, -11.5, 90.0, sink=0.05, z_override=0.72)
    put(bench_names, 1, "bench_r", 8.0, -11.5, -90.0, sink=0.05, z_override=0.72)

    _setup_physical_sky(scene, sun_elevation_deg=18.0, sun_rotation_deg=118.0, strength=0.45, air_density=1.4, dust_density=1.6)

    cam_data = bpy.data.cameras.new("WORLD_CAM")
    cam = bpy.data.objects.new("WORLD_CAM", cam_data)
    col.objects.link(cam)
    scene.camera = cam

    blend_path = out_dir / "gaea_canal_village.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))

    cameras = [
        {"name": "canal_vista", "position": [0.6, -18.5, 2.2], "target": [0.0, 28.0, 7.2], "focal_mm": 26.0, "mood": "golden_sun"},
        {"name": "market_alley", "position": [-8.8, -15.8, 2.1], "target": [-8.4, 8.0, 3.2], "focal_mm": 28.0, "mood": "overcast_editorial"},
        {"name": "terrace_overlook", "position": [13.5, -12.0, 8.8], "target": [-4.0, 24.0, 5.5], "focal_mm": 30.0, "mood": "golden_sun", "poster": ["竹构光境", "GAEA CANAL VILLAGE", "#4ECDC4"]},
        {"name": "bridge_lantern_dusk", "position": [2.8, -9.2, 1.55], "target": [-1.2, 16.0, 5.4], "focal_mm": 28.0, "mood": "chiaroscuro_rim"},
    ]
    return {
        "name": "gaea_canal_village",
        "blend_path": str(blend_path),
        "asset_count": len(regions),
        "textures": tex_stats,
        "cameras": cameras,
        "regions_3d": regions[:16],
        "build_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }


# ---------------------------------------------------------------------------
# World 3: Cross-Kitbash Cyber Garage Bay (K052 Machinery + K042 Supercars)
# ---------------------------------------------------------------------------


def build_cyber_garage_bay(machinery_cfg: dict[str, Any], supercar_cfg: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    bpy.ops.wm.open_mainfile(filepath=machinery_cfg["asset_path"])
    scene = bpy.context.scene
    configure_cycles_gpu(scene)

    m_roots = [*machinery_cfg.get("texture_roots", []), str(Path(machinery_cfg["asset_path"]).parent)]
    s_roots = [*supercar_cfg.get("texture_roots", []), str(Path(supercar_cfg["asset_path"]).parent)]
    tex_idx = build_texture_index([*m_roots, *s_roots])
    tex_stats = remap_missing_textures(tex_idx)

    m_groups = _collect_root_groups()
    wall_names = _find_by_prefix(m_groups, "Wall")
    beam_names = _find_by_prefix(m_groups, "Beam_")
    catwalk_names = _find_by_prefix(m_groups, "Catwalk_")
    lift_names = _find_by_prefix(m_groups, "CarLift_")
    trolley_names = _find_by_prefix(m_groups, "HydraulicTrolley")
    comp_names = _find_by_prefix(m_groups, "Compressor_")
    gen_names = _find_by_prefix(m_groups, "Generator_")
    press_names = _find_by_prefix(m_groups, "ForgingPress")
    tank_names = _find_by_prefix(m_groups, "FuelTank")
    fan_names = _find_by_prefix(m_groups, "Fan_")
    anvil_names = _find_by_prefix(m_groups, "Anvil_")
    gas_names = _find_by_prefix(m_groups, "GasCan_")
    wire_names = _find_by_prefix(m_groups, "CoiledWire_")

    # Normalize machinery pack uniformly (~0.01 cm -> m) using wall or compressor height
    m_scale = 0.0115
    _hide_all_existing()
    col = _make_scene_col("GARAGE_WORLD")

    # Enclosed hangar shell (22m wide x 26m deep x 8.8m tall) with wet oil-sheen concrete floor
    floor_mat = _make_procedural_pbr_mat(
        "GARAGE_WET_CONCRETE",
        (0.05, 0.055, 0.062, 1.0),
        (0.11, 0.12, 0.135, 1.0),
        roughness=0.18,
        metallic=0.12,
        noise_scale=3.2,
        bump_strength=0.06,
    )
    wall_mat = _make_procedural_pbr_mat(
        "GARAGE_DARK_WALL",
        (0.07, 0.075, 0.085, 1.0),
        (0.13, 0.14, 0.155, 1.0),
        roughness=0.72,
        metallic=0.18,
        noise_scale=4.5,
        bump_strength=0.22,
    )
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=(0.0, 0.0, 0.0))
    floor = bpy.context.active_object
    floor.name = "GARAGE_FLOOR"
    floor.scale = (24.0, 28.0, 1.0)
    for c in list(floor.users_collection):
        c.objects.unlink(floor)
    col.objects.link(floor)
    floor.data.materials.append(floor_mat)

    for wname, loc, scale_xyz in [
        ("GARAGE_WALL_BACK", (0.0, 15.5, 5.5), (30.0, 0.35, 11.0)),
        ("GARAGE_WALL_LEFT", (-14.5, 0.0, 5.5), (0.35, 34.0, 11.0)),
        ("GARAGE_WALL_RIGHT", (14.5, 0.0, 5.5), (0.35, 34.0, 11.0)),
        ("GARAGE_WALL_FRONT", (0.0, -16.0, 5.5), (30.0, 0.35, 11.0)),
        ("GARAGE_CEILING", (0.0, 0.0, 11.0), (30.0, 34.0, 0.35)),
    ]:
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
        w = bpy.context.active_object
        w.name = wname
        w.scale = scale_xyz
        for c in list(w.users_collection):
            c.objects.unlink(w)
        col.objects.link(w)
        w.data.materials.append(wall_mat)

    regions: list[dict[str, Any]] = []

    def put_m(names: list[str], idx: int, label: str, x: float, y: float, z: float = 0.0, yaw: float = 0.0, s_mul: float = 1.0) -> None:
        if not names:
            return
        name = names[idx % len(names)]
        r = _place_asset(col, m_groups[name], label, loc=(x, y, z), scale=m_scale * s_mul, yaw_deg=yaw)
        regions.append(r)

    # Keep industrial walls clean & open; place roof trusses, grounded machinery & rear fans!
    for by in (-6.0, 0.0, 6.0):
        put_m(beam_names, 0, f"roof_beam_{by}", 0.0, by, 7.6, 0.0, s_mul=1.8)
    put_m(catwalk_names, 0, "catwalk_l", -8.8, 2.5, 4.2, 90.0, s_mul=1.35)
    put_m(catwalk_names, 1, "catwalk_r", 8.8, 2.5, 4.2, -90.0, s_mul=1.35)
    put_m(fan_names, 0, "exhaust_fan_l", -5.2, 12.6, 0.0, 0.0, s_mul=1.25)
    put_m(fan_names, 0, "exhaust_fan_r", 5.2, 12.6, 0.0, 0.0, s_mul=1.25)

    # Workshop bays: car lift, compressors, generator, forging press, fuel tank, trolley, anvil, wires
    put_m(lift_names, 0, "car_lift_mid", -4.8, 3.2, 0.0, 12.0, s_mul=1.15)
    put_m(trolley_names, 0, "trolley_fg_r", 3.6, -2.0, 0.0, -35.0, s_mul=1.3)
    put_m(comp_names, 0, "compressor_l", -7.2, -3.5, 0.0, 65.0, s_mul=1.3)
    put_m(gen_names, 0, "generator_r", 6.8, 4.5, 0.0, -110.0, s_mul=1.25)
    put_m(press_names, 0, "forging_press_bg", 0.4, 9.2, 0.0, 0.0, s_mul=1.1)
    put_m(tank_names, 0, "fuel_tank_r", 7.6, -3.8, 0.0, -20.0, s_mul=1.2)
    put_m(anvil_names, 0, "anvil_l", -3.8, -3.4, 0.0, 28.0, s_mul=1.4)
    put_m(gas_names, 0, "gas_can_1", 2.8, -3.1, 0.0, 22.0, s_mul=1.6)
    put_m(wire_names, 0, "coiled_wire_1", -2.9, -2.6, 0.0, 0.0, s_mul=1.5)

    # Import K042 Concept Supercar as hero centerpiece
    before_objs = set(bpy.data.objects.keys())
    bpy.ops.import_scene.fbx(filepath=supercar_cfg["asset_path"], use_image_search=True)
    car_objs = [bpy.data.objects[n] for n in bpy.data.objects.keys() if n not in before_objs and bpy.data.objects[n].type == "MESH"]
    remap_missing_textures(tex_idx)
    _enhance_fbx_materials(tex_idx, "supercar_studio")

    if car_objs:
        bpy.context.view_layer.update()
        # Bake world transforms first so FBX empty parent scales don't explode the car to 200m!
        baked = []
        for m in car_objs:
            wm = m.matrix_world.copy()
            m.parent = None
            m.matrix_world = wm
            baked.append(m)
        bpy.context.view_layer.update()
        b = _mesh_bounds_world(baked)
        if b is not None:
            # K042 Supercars FBX holds a grid of concept cars; scale to ~1:1 real-world meters (~22m across fleet -> 4.6m/car).
            csize = b[1] - b[0]
            car_scale = 22.0 / max(csize.x, csize.y, 1e-3)
            pivot = Vector(((b[0].x + b[1].x) * 0.5, (b[0].y + b[1].y) * 0.5, b[0].z))
            car_parent = bpy.data.objects.new("HERO_SUPERCAR", None)
            car_parent.location = Vector((0.0, 0.4, 0.0))
            car_parent.rotation_euler = Euler((0.0, 0.0, math.radians(-28.0)), "XYZ")
            car_parent.scale = (car_scale, car_scale, car_scale)
            col.objects.link(car_parent)
            for m in baked:
                m.hide_render = False
                m.hide_viewport = False
                loc, rot, scl = m.matrix_world.decompose()
                m.parent = car_parent
                m.matrix_parent_inverse.identity()
                m.location = loc - pivot
                m.rotation_euler = rot.to_euler()
                m.scale = scl
                for uc in list(m.users_collection):
                    uc.objects.unlink(m)
                col.objects.link(m)
            regions.insert(0, {
                "id": "hero_supercar",
                "aabb_min": [-2.3, -1.9, 0.0],
                "aabb_max": [2.3, 2.7, 1.35],
            })

    # Practical overhead cyan-white industrial strip softboxes + warm sodium bay lights
    _add_area_light(col, "BAY_SOFTBOX_TOP", (0.0, 0.4, 8.6), (0.0, 0.4, 0.5), (0.85, 0.95, 1.0), energy=6500.0, size_x=8.5, size_y=2.4)
    _add_area_light(col, "BAY_SOFTBOX_CYAN_L", (-8.5, -2.0, 5.6), (0.0, 0.4, 1.0), (0.18, 0.90, 1.0), energy=5200.0, size_x=5.5, size_y=2.6)
    _add_area_light(col, "BAY_SODIUM_WARM_R", (8.5, -2.5, 5.8), (0.0, 0.4, 1.0), (1.0, 0.68, 0.28), energy=5600.0, size_x=5.2, size_y=2.6)
    _add_area_light(col, "BAY_BACK_RIM", (0.0, 10.5, 6.8), (0.0, 0.4, 0.8), (1.0, 0.28, 0.58), energy=4200.0, size_x=6.5, size_y=1.8)
    _add_point_light(col, "BAY_FRONT_FILL", (2.5, -8.5, 3.8), (0.95, 0.97, 1.0), energy=2800.0, radius=1.2)

    # Dark moody world so hangar interior lights dominate
    world = scene.world or bpy.data.worlds.new("GARAGE_WORLD_BG")
    scene.world = world
    world.use_nodes = True
    bg = next((n for n in world.node_tree.nodes if n.type == "BACKGROUND"), None)
    if bg:
        bg.inputs["Color"].default_value = (0.03, 0.035, 0.05, 1.0)
        bg.inputs["Strength"].default_value = 0.45

    cam_data = bpy.data.cameras.new("WORLD_CAM")
    cam = bpy.data.objects.new("WORLD_CAM", cam_data)
    col.objects.link(cam)
    scene.camera = cam

    blend_path = out_dir / "cyber_garage_bay.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))

    cameras = [
        {"name": "garage_hero_34", "position": [6.2, -7.8, 1.85], "target": [0.0, 0.5, 0.85], "focal_mm": 30.0, "mood": "cyber_neon_studio"},
        {"name": "catwalk_high_bay", "position": [-6.5, -7.5, 5.2], "target": [0.2, 1.2, 0.7], "focal_mm": 26.0, "mood": "chiaroscuro_rim"},
        {"name": "machinery_corridor", "position": [0.4, -10.2, 2.2], "target": [0.2, 4.5, 1.5], "focal_mm": 26.0, "mood": "overcast_editorial"},
        {"name": "low_bumper_poster", "position": [4.8, -5.8, 1.05], "target": [-0.2, 0.6, 0.82], "focal_mm": 24.0, "mood": "cyber_neon_studio", "poster": ["极速工坊", "CYBER GARAGE BAY · 04", "#FF3B30"]},
    ]
    return {
        "name": "cyber_garage_bay",
        "blend_path": str(blend_path),
        "asset_count": len(regions),
        "textures": tex_stats,
        "cameras": cameras,
        "regions_3d": regions[:16],
        "build_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }


def main() -> None:
    cfg_path, out_dir = _parse_args()
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, Any] = {}
    if "shangrila_mist_temple" in cfg:
        manifest["shangrila_mountain_citadel"] = build_shangrila_citadel(cfg["shangrila_mist_temple"], out_dir)
    if "gaea_bamboo_sanctuary" in cfg:
        manifest["gaea_canal_village"] = build_gaea_canal_village(cfg["gaea_bamboo_sanctuary"], out_dir)
    if "machinery_foundry" in cfg and "supercar_studio" in cfg:
        manifest["cyber_garage_bay"] = build_cyber_garage_bay(cfg["machinery_foundry"], cfg["supercar_studio"], out_dir)

    manifest_path = out_dir / "assembled_scenes.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote assembled manifest: {manifest_path}")
    for k, v in manifest.items():
        print(f"  {k}: assets={v['asset_count']} build_ms={v['build_ms']} blend={v['blend_path']}")


if __name__ == "__main__":
    main()

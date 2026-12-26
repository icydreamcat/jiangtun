#!/usr/bin/env python3
"""Assemble 2 ultra-complex cross-kitbash stacked Mega-Worlds for Jiangtun v4.

1. ``neo_shanghai_megacity.blend`` (K032 Neo Shanghai + K052 Machinery):
   Rain-slicked reflective avenue canyon flanked by dense Chinese-signage
   skyscrapers, overhead industrial steel gantries/trusses, neon cyan/magenta/
   amber lights, and atmospheric haze (~55-75 placed structures).
2. ``secret_lab_brutalist_bunker.blend`` (K002 Secret Labs + K052 Machinery +
   K64 Gaea warm organic botanical sanctuary centerpiece):
   Enclosed high-bay underground research atrium with glowing lab bays,
   robotic arms, airlocks, barriers, steel catwalks/fans, surrounding a
   warm-lit woven bamboo sanctuary core (~55-75 placed structures).

Run via:
  blender -b --python adapters/blender_megascenes.py -- --config <megaconfig.json> --out-dir <dir>

Contains ZERO hardcoded Windows paths.
"""

from __future__ import annotations

import json
import math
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

from adapters.blender_scenes import (  # noqa: E402
    _add_area_light,
    _add_point_light,
    _collect_root_groups,
    _find_by_prefix,
    _hide_all_existing,
    _make_procedural_pbr_mat,
    _make_scene_col,
    _median_height,
    _place_asset,
)
from adapters.blender_worker import (  # noqa: E402
    _aim_at,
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
        raise SystemExit("Usage: blender -b --python blender_megascenes.py -- --config <json> --out-dir <dir>")
    return Path(cfg_path), Path(out_dir)


# ---------------------------------------------------------------------------
# Automatic multi-channel FBX PBR material wiring + emissive signage boost
# ---------------------------------------------------------------------------


def _match_texture(tex_index: dict[str, str], mat_tokens: list[str], channel_tokens: tuple[str, ...]) -> str | None:
    best_key = None
    best_score = 0
    for key in tex_index:
        if not any(ch in key for ch in channel_tokens):
            continue
        score = sum(1 for tok in mat_tokens if tok in key)
        if score > best_score:
            best_score = score
            best_key = key
    if best_key and best_score >= 1:
        return tex_index[best_key]
    return None


def auto_wire_fbx_pbr(materials: list[bpy.types.Material], tex_index: dict[str, str], emissive_boost: float = 2.6) -> int:
    """Wire multi-channel Principled BSDF textures and glow on emissive/sign mats."""
    wired = 0
    for mat in materials:
        if not mat.use_nodes:
            mat.use_nodes = True
        nt = mat.node_tree
        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf is None:
            continue
        name_l = mat.name.lower()
        # Split into meaningful match tokens (ignore short generic noise)
        cleaned = name_l.replace("-", "_").replace(".", "_")
        tokens = [t for t in cleaned.split("_") if len(t) >= 3 and t not in {"kb3d", "lab", "mat", "grp"}]
        if not tokens:
            tokens = [cleaned]

        def _attach(filepath: str, socket_name: str, non_color: bool = False, invert: bool = False) -> None:
            if not filepath or socket_name not in bsdf.inputs or bsdf.inputs[socket_name].is_linked:
                return
            try:
                img = bpy.data.images.load(filepath, check_existing=True)
                if non_color:
                    img.colorspace_settings.name = "Non-Color"
                tex = nt.nodes.new("ShaderNodeTexImage")
                tex.image = img
                if socket_name == "Normal":
                    nmap = nt.nodes.new("ShaderNodeNormalMap")
                    nmap.inputs["Strength"].default_value = 0.75
                    nt.links.new(tex.outputs["Color"], nmap.inputs["Color"])
                    nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])
                elif invert:
                    inv = nt.nodes.new("ShaderNodeInvert")
                    nt.links.new(tex.outputs["Color"], inv.inputs["Color"])
                    nt.links.new(inv.outputs["Color"], bsdf.inputs[socket_name])
                else:
                    nt.links.new(tex.outputs["Color"], bsdf.inputs[socket_name])
            except Exception:
                pass

        diff = _match_texture(tex_index, tokens, ("basecolor", "diffuse", "albedo"))
        norm = _match_texture(tex_index, tokens, ("_normal", "normal."))
        rough = _match_texture(tex_index, tokens, ("roughness",))
        gloss = _match_texture(tex_index, tokens, ("glossiness",))
        metal = _match_texture(tex_index, tokens, ("metallic",))
        emis = _match_texture(tex_index, tokens, ("emissive", "emission"))

        if diff and not bsdf.inputs["Base Color"].is_linked:
            _attach(diff, "Base Color")
            wired += 1
        if norm:
            _attach(norm, "Normal", non_color=True)
        if rough:
            _attach(rough, "Roughness", non_color=True)
        elif gloss:
            _attach(gloss, "Roughness", non_color=True, invert=True)
        if metal:
            _attach(metal, "Metallic", non_color=True)

        # Boost native Chinese signage / banners / sci-fi emissive panels!
        if any(k in name_l for k in ("sign", "banner", "character", "light", "emis")):
            if emis and "Emission Color" in bsdf.inputs:
                _attach(emis, "Emission Color")
                bsdf.inputs["Emission Strength"].default_value = emissive_boost * 1.4
            elif "Emission Color" in bsdf.inputs:
                if bsdf.inputs["Base Color"].is_linked:
                    src_sock = bsdf.inputs["Base Color"].links[0].from_socket
                    nt.links.new(src_sock, bsdf.inputs["Emission Color"])
                elif "blue" in name_l:
                    bsdf.inputs["Emission Color"].default_value = (0.12, 0.78, 1.0, 1.0)
                elif "green" in name_l:
                    bsdf.inputs["Emission Color"].default_value = (0.18, 1.0, 0.56, 1.0)
                elif "red" in name_l:
                    bsdf.inputs["Emission Color"].default_value = (1.0, 0.18, 0.24, 1.0)
                elif "yellow" in name_l or "halogen" in name_l:
                    bsdf.inputs["Emission Color"].default_value = (1.0, 0.78, 0.36, 1.0)
                else:
                    bsdf.inputs["Emission Color"].default_value = (0.88, 0.65, 1.0, 1.0)
                bsdf.inputs["Emission Strength"].default_value = emissive_boost
        elif "glass" in name_l:
            bsdf.inputs["Roughness"].default_value = 0.08
            bsdf.inputs["Metallic"].default_value = 0.15
            if "black" not in name_l and "Transmission Weight" in bsdf.inputs:
                bsdf.inputs["Transmission Weight"].default_value = 0.55
        elif any(k in name_l for k in ("chrome", "steel", "aluminium", "metal", "copper")):
            if not bsdf.inputs["Metallic"].is_linked:
                bsdf.inputs["Metallic"].default_value = 0.85
            if not bsdf.inputs["Roughness"].is_linked:
                bsdf.inputs["Roughness"].default_value = 0.26
    return wired


def _setup_moody_world(
    scene: bpy.types.Scene,
    bg_color: tuple[float, float, float, float],
    bg_strength: float,
    volume_density: float = 0.0,
) -> None:
    world = scene.world or bpy.data.worlds.new("MEGA_WORLD_BG")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = bg_color
    bg.inputs["Strength"].default_value = bg_strength
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
    if volume_density > 0.0:
        try:
            vol = nt.nodes.new("ShaderNodeVolumeScatter")
            vol.inputs["Color"].default_value = (0.65, 0.78, 0.96, 1.0)
            vol.inputs["Density"].default_value = volume_density
            vol.inputs["Anisotropy"].default_value = 0.45
            nt.links.new(vol.outputs["Volume"], out.inputs["Volume"])
        except Exception:
            pass


def _append_blend_groups(blend_path: str, token_prefixes: list[str]) -> dict[str, dict[str, Any]]:
    """Append matching collections from another KitBash3D ``.blend`` file.

    Returns a ``groups`` dict compatible with ``_place_asset``. Source objects
    are parked inside a hidden ``APPEND_SRC`` collection so world matrices stay
    valid while originals never appear at the scene origin.
    """
    appended: dict[str, dict[str, Any]] = {}
    tokens_l = [t.lower() for t in token_prefixes]
    with bpy.data.libraries.load(blend_path, link=False) as (src, dst):
        dst.collections = [c for c in src.collections if any(t in c.lower() for t in tokens_l)]

    scratch = _make_scene_col("APPEND_SRC")
    scratch.hide_render = True
    scratch.hide_viewport = True

    picked_cols = [c for c in dst.collections if c is not None]
    for c_obj in picked_cols:
        scratch.children.link(c_obj)
        for o in c_obj.all_objects:
            if o is None:
                continue
            o.hide_render = True
            o.hide_viewport = True

    bpy.context.view_layer.update()

    for c_obj in picked_cols:
        meshes = [o for o in c_obj.all_objects if o is not None and o.type == "MESH" and o.data and len(o.data.vertices) >= 8]
        if not meshes:
            continue
        b = _mesh_bounds_world(meshes)
        if b is None:
            continue
        appended[c_obj.name] = {"meshes": meshes, "bmin": b[0], "bmax": b[1], "size": b[1] - b[0]}

    return appended


def _make_road_marking_mat(name: str, color: tuple[float, float, float, float]) -> bpy.types.Material:
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Base Color"].default_value = color
    bsdf.inputs["Roughness"].default_value = 0.28
    bsdf.inputs["Metallic"].default_value = 0.05
    if "Emission Color" in bsdf.inputs:
        bsdf.inputs["Emission Color"].default_value = color
        bsdf.inputs["Emission Strength"].default_value = 0.22
    return mat


# ---------------------------------------------------------------------------
# Mega-World 4: Neo Shanghai Megacity (K032 + K052 cross-kitbash)
# ---------------------------------------------------------------------------


def build_neo_shanghai_megacity(cfg: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    configure_cycles_gpu(scene)

    neo_fbx = cfg["neoshanghai"]["asset_path"]
    neo_roots = [*cfg["neoshanghai"].get("texture_roots", []), str(Path(neo_fbx).parent)]
    tex_idx = build_texture_index(neo_roots)
    bpy.ops.import_scene.fbx(filepath=neo_fbx, use_image_search=True)
    remap_missing_textures(tex_idx)
    wired = auto_wire_fbx_pbr(list(bpy.data.materials), tex_idx, emissive_boost=3.2)

    groups = _collect_root_groups()
    lg_names = _find_by_prefix(groups, "BldgLG_")
    md_names = _find_by_prefix(groups, "BldgM_")
    sm_names = _find_by_prefix(groups, "BldgS_")

    # Normalize skyscrapers uniformly so street-level shops, mid-rises & mega-towers align properly
    scale = 42.0 / max(_median_height(groups, lg_names, 4200.0), 1.0)
    _hide_all_existing()
    col = _make_scene_col("NEOSHANGHAI_MEGA")

    # Rain-slicked dark asphalt avenue + raised sidewalks + painted crosswalk lines
    asphalt_mat = _make_procedural_pbr_mat(
        "MEGA_WET_ASPHALT",
        (0.025, 0.028, 0.036, 1.0),
        (0.065, 0.072, 0.090, 1.0),
        roughness=0.14,
        metallic=0.22,
        noise_scale=2.6,
        bump_strength=0.05,
    )
    walk_mat = _make_procedural_pbr_mat(
        "MEGA_SIDEWALK",
        (0.08, 0.085, 0.10, 1.0),
        (0.15, 0.16, 0.18, 1.0),
        roughness=0.38,
        metallic=0.08,
        noise_scale=6.0,
        bump_strength=0.14,
    )
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=(0.0, 26.0, 0.0))
    road = bpy.context.active_object
    road.name = "MEGA_AVENUE"
    road.scale = (140.0, 180.0, 1.0)
    for c in list(road.users_collection):
        c.objects.unlink(road)
    col.objects.link(road)
    road.data.materials.append(asphalt_mat)

    for sx, sname in [(-12.5, "WALK_L"), (12.5, "WALK_R")]:
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(sx, 26.0, 0.12))
        sw = bpy.context.active_object
        sw.name = sname
        sw.scale = (9.5, 160.0, 0.24)
        for c in list(sw.users_collection):
            c.objects.unlink(sw)
        col.objects.link(sw)
        sw.data.materials.append(walk_mat)

    # Reflective painted road markings (crosswalks + dashed center line) as strong leading lines
    white_line_mat = _make_road_marking_mat("MEGA_LINE_WHITE", (0.78, 0.84, 0.92, 1.0))
    amber_line_mat = _make_road_marking_mat("MEGA_LINE_AMBER", (0.98, 0.72, 0.22, 1.0))
    for cy in (-4.0, 22.0):
        for si, cx in enumerate((-6.0, -4.4, -2.8, -1.2, 0.4, 2.0, 3.6, 5.2)):
            bpy.ops.mesh.primitive_plane_add(size=1.0, location=(cx, cy, 0.015))
            stripe = bpy.context.active_object
            stripe.name = f"CROSSWALK_{int(cy)}_{si}"
            stripe.scale = (0.78, 3.4, 1.0)
            for c in list(stripe.users_collection):
                c.objects.unlink(stripe)
            col.objects.link(stripe)
            stripe.data.materials.append(white_line_mat)
    for dy in range(-22, 66, 7):
        bpy.ops.mesh.primitive_plane_add(size=1.0, location=(0.0, float(dy), 0.015))
        dash = bpy.context.active_object
        dash.name = f"CENTER_DASH_{dy}"
        dash.scale = (0.24, 3.2, 1.0)
        for c in list(dash.users_collection):
            c.objects.unlink(dash)
        col.objects.link(dash)
        dash.data.materials.append(amber_line_mat)

    regions: list[dict[str, Any]] = []
    rng = random.Random(101)

    def put_bldg(names: list[str], idx: int, label: str, x: float, y: float, yaw: float, s_mul: float = 1.0) -> None:
        if not names:
            return
        name = names[idx % len(names)]
        r = _place_asset(col, groups[name], label, loc=(x, y, 0.20), scale=scale * s_mul, yaw_deg=yaw, sink=0.25)
        regions.append(r)

    # Dense inner canyon: street-level shops & mid-rises tightly framing BOTH sides of the avenue
    for i, y in enumerate((-12.0, -2.0, 8.0, 18.0, 28.0, 38.0, 48.0, 58.0)):
        left_pool = sm_names if i % 2 == 0 else md_names
        right_pool = md_names if i % 2 == 0 else sm_names
        put_bldg(left_pool, i, f"canyon_l_{i}", -16.5 - rng.uniform(0.0, 2.5), y, 90.0 + rng.uniform(-5, 5), rng.uniform(0.95, 1.18))
        put_bldg(right_pool, i + 3, f"canyon_r_{i}", 16.5 + rng.uniform(0.0, 2.5), y, -90.0 + rng.uniform(-5, 5), rng.uniform(0.95, 1.18))

    # Street-front infill kiosks/shops between main blocks for rich low-angle silhouette density
    for i, y in enumerate((-7.0, 3.0, 13.0, 23.0, 33.0, 43.0, 53.0)):
        put_bldg(sm_names, i + 5, f"infill_l_{i}", -14.8 - rng.uniform(0.0, 1.2), y, 90.0 + rng.uniform(-4, 4), rng.uniform(0.72, 0.90))
        put_bldg(sm_names, i + 8, f"infill_r_{i}", 14.8 + rng.uniform(0.0, 1.2), y, -90.0 + rng.uniform(-4, 4), rng.uniform(0.72, 0.90))

    # Towering second row & horizon skyline closing the end of the avenue
    for i, y in enumerate((4.0, 20.0, 36.0, 54.0, 72.0)):
        put_bldg(lg_names, i, f"sky_l_{i}", -32.0 - rng.uniform(0.0, 6.0), y, 90.0, rng.uniform(1.05, 1.38))
        put_bldg(lg_names, i + 4, f"sky_r_{i}", 32.0 + rng.uniform(0.0, 6.0), y, -90.0, rng.uniform(1.05, 1.38))
    for i, x in enumerate((-22.0, -7.5, 7.5, 22.0)):
        put_bldg(lg_names, i + 2, f"horizon_{i}", x, 78.0 + rng.uniform(0, 12), rng.choice((0.0, 180.0)), rng.uniform(1.18, 1.48))

    # Cross-kitbash K052 Machinery: overhead steel sky-bridges/gantries + street-level utilities
    m_roots: list[str] = []
    if "machinery_foundry" in cfg:
        m_path = cfg["machinery_foundry"]["asset_path"]
        m_roots = [*cfg["machinery_foundry"].get("texture_roots", []), str(Path(m_path).parent)]
        m_groups = _append_blend_groups(
            m_path,
            ["Beam_", "Catwalk_", "Compressor_", "Generator_", "FuelTank", "Fan_", "HydraulicTrolley", "CoiledWire_"],
        )
        m_scale = 0.0115
        gantry_names = sorted(k for k in m_groups if "beam_" in k.lower() or "catwalk_" in k.lower())
        street_names = sorted(
            k for k in m_groups
            if any(t in k.lower() for t in ("compressor_", "generator_", "fueltank", "fan_", "hydraulictrolley", "coiledwire_"))
        )

        # 4 overhead steel sky-bridges / gantry trusses spanning the avenue
        for gi, (gy, gz, s_mul) in enumerate([(2.0, 11.8, 2.05), (16.0, 13.4, 2.15), (30.0, 12.2, 2.05), (44.0, 13.8, 2.15)]):
            if not gantry_names:
                break
            gname = gantry_names[gi % len(gantry_names)]
            r = _place_asset(col, m_groups[gname], f"sky_gantry_{gi}", loc=(0.0, gy, gz), scale=m_scale * s_mul, yaw_deg=0.0)
            regions.append(r)

        # 14 street-level industrial utilities lining BOTH sidewalks
        if street_names:
            for si, sy in enumerate((-10.5, -5.0, 1.5, 9.5, 16.5, 25.0, 34.5)):
                gl_name = street_names[si % len(street_names)]
                gr_name = street_names[(si + 3) % len(street_names)]
                rl = _place_asset(
                    col,
                    m_groups[gl_name],
                    f"util_l_{si}",
                    loc=(-9.6 - rng.uniform(0.0, 1.3), sy, 0.24),
                    scale=m_scale * rng.uniform(1.05, 1.32),
                    yaw_deg=90.0 + rng.uniform(-14.0, 14.0),
                )
                rr = _place_asset(
                    col,
                    m_groups[gr_name],
                    f"util_r_{si}",
                    loc=(9.6 + rng.uniform(0.0, 1.3), sy + 1.8, 0.24),
                    scale=m_scale * rng.uniform(1.05, 1.32),
                    yaw_deg=-90.0 + rng.uniform(-14.0, 14.0),
                )
                regions.append(rl)
                regions.append(rr)

    # Critical fix: remap all missing textures AFTER appending K052 Machinery so 0 textures miss!
    tex_stats = remap_missing_textures(build_texture_index([*neo_roots, *m_roots]))

    # Dense neon street lighting rig: alternating cyan, magenta & warm amber casting wet asphalt reflections!
    neon_colors = [(0.08, 0.90, 1.0), (1.0, 0.16, 0.58), (1.0, 0.64, 0.22)]
    for i, ly in enumerate((-6.0, 4.0, 14.0, 24.0, 34.0, 46.0)):
        c_l = neon_colors[i % 3]
        c_r = neon_colors[(i + 1) % 3]
        _add_point_light(col, f"NEON_L_{i}", (-8.2, ly, 5.2 + (i % 2) * 2.5), c_l, energy=3200.0, radius=0.9)
        _add_point_light(col, f"NEON_R_{i}", (8.2, ly, 4.8 + ((i + 1) % 2) * 2.5), c_r, energy=3200.0, radius=0.9)
    _add_area_light(col, "AVENUE_SKY_RIM", (0.0, 48.0, 42.0), (0.0, 12.0, 4.0), (0.35, 0.58, 1.0), energy=14000.0, size_x=28.0, size_y=18.0)

    _setup_moody_world(scene, (0.018, 0.028, 0.060, 1.0), 0.55, volume_density=0.0028)

    cam_data = bpy.data.cameras.new("MEGA_CAM")
    cam = bpy.data.objects.new("MEGA_CAM", cam_data)
    col.objects.link(cam)
    scene.camera = cam

    blend_path = out_dir / "neo_shanghai_megacity.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))

    cameras = [
        {"name": "avenue_canyon", "position": [0.8, -22.0, 2.2], "target": [0.0, 48.0, 16.0], "focal_mm": 24.0, "mood": "cyber_neon_studio"},
        {"name": "low_wet_reflection", "position": [-3.2, -14.5, 0.85], "target": [2.2, 34.0, 11.5], "focal_mm": 22.0, "mood": "cyber_neon_studio"},
        {"name": "overhead_gantry", "position": [7.5, -16.0, 12.8], "target": [-2.5, 36.0, 10.5], "focal_mm": 26.0, "mood": "chiaroscuro_rim", "poster": ["新上海苍穹", "NEO SHANGHAI MEGACITY", "#00E5FF"]},
        {"name": "street_left_neon", "position": [-4.5, 2.0, 2.8], "target": [-14.0, 22.0, 12.0], "focal_mm": 26.0, "mood": "cyber_neon_studio"},
        {"name": "street_right_neon", "position": [4.5, 8.0, 2.8], "target": [14.0, 28.0, 13.0], "focal_mm": 26.0, "mood": "cyber_neon_studio"},
        {"name": "skyline_tower_up", "position": [2.5, -8.0, 1.8], "target": [-6.0, 44.0, 32.0], "focal_mm": 20.0, "mood": "chiaroscuro_rim"},
    ]
    return {
        "name": "neo_shanghai_megacity",
        "blend_path": str(blend_path),
        "asset_count": len(regions),
        "wired_pbr_materials": wired,
        "textures": tex_stats,
        "cameras": cameras,
        "regions_3d": regions[:18],
        "build_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }


# ---------------------------------------------------------------------------
# Mega-World 5: Secret Lab Brutalist Bunker (K002 + K64 botanical core)
# ---------------------------------------------------------------------------


def build_secret_lab_bunker(cfg: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    configure_cycles_gpu(scene)

    lab_fbx = cfg["secretlabs"]["asset_path"]
    lab_roots = [*cfg["secretlabs"].get("texture_roots", []), str(Path(lab_fbx).parent)]
    tex_idx = build_texture_index(lab_roots)
    bpy.ops.import_scene.fbx(filepath=lab_fbx, use_image_search=True)
    remap_missing_textures(tex_idx)
    wired = auto_wire_fbx_pbr(list(bpy.data.materials), tex_idx, emissive_boost=2.4)

    groups = _collect_root_groups()
    lg_names = _find_by_prefix(groups, "BldgLG_")
    md_names = _find_by_prefix(groups, "BldgMD_")
    sm_names = _find_by_prefix(groups, "BldgSM_")
    airlock_names = _find_by_prefix(groups, "Airlock_")
    arm_names = _find_by_prefix(groups, "Arm_")
    barrier_names = _find_by_prefix(groups, "Barrier_")
    bed_names = _find_by_prefix(groups, "Bed_")
    barrel_names = _find_by_prefix(groups, "Barrell_")
    ac_names = _find_by_prefix(groups, "AC_")

    # Normalize dynamically to true 1:1 architectural meters (K002 Secret Labs FBX is already in meters!)
    scale = 6.0 / max(_median_height(groups, lg_names, 6.0), 1.0)
    _hide_all_existing()
    col = _make_scene_col("SECRET_LAB_BUNKER")

    # Monumental enclosed concrete research atrium (28m x 32m x 12m)
    floor_mat = _make_procedural_pbr_mat(
        "LAB_FLOOR_EPOXY",
        (0.055, 0.062, 0.072, 1.0),
        (0.115, 0.128, 0.145, 1.0),
        roughness=0.22,
        metallic=0.14,
        noise_scale=3.8,
        bump_strength=0.06,
    )
    wall_mat = _make_procedural_pbr_mat(
        "LAB_CONCRETE_WALL",
        (0.085, 0.092, 0.105, 1.0),
        (0.16, 0.17, 0.19, 1.0),
        roughness=0.74,
        metallic=0.12,
        noise_scale=5.2,
        bump_strength=0.24,
    )
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=(0.0, 2.0, 0.0))
    fl = bpy.context.active_object
    fl.name = "LAB_FLOOR"
    fl.scale = (30.0, 36.0, 1.0)
    for c in list(fl.users_collection):
        c.objects.unlink(fl)
    col.objects.link(fl)
    fl.data.materials.append(floor_mat)

    for wname, loc, sc in [
        ("LAB_BACK", (0.0, 18.0, 6.0), (30.0, 0.4, 12.0)),
        ("LAB_LEFT", (-14.5, 2.0, 6.0), (0.4, 36.0, 12.0)),
        ("LAB_RIGHT", (14.5, 2.0, 6.0), (0.4, 36.0, 12.0)),
        ("LAB_FRONT", (0.0, -14.0, 6.0), (30.0, 0.4, 12.0)),
        ("LAB_CEILING", (0.0, 2.0, 12.0), (30.0, 36.0, 0.4)),
    ]:
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
        w = bpy.context.active_object
        w.name = wname
        w.scale = sc
        for c in list(w.users_collection):
            c.objects.unlink(w)
        col.objects.link(w)
        w.data.materials.append(wall_mat)

    regions: list[dict[str, Any]] = []
    rng = random.Random(202)

    def put_lab(names: list[str], idx: int, label: str, x: float, y: float, z: float = 0.0, yaw: float = 0.0, s_mul: float = 1.0) -> None:
        if not names:
            return
        name = names[idx % len(names)]
        r = _place_asset(col, groups[name], label, loc=(x, y, z), scale=scale * s_mul, yaw_deg=yaw)
        regions.append(r)

    # Flanking scientific containment pods, laboratory modules & rear airlock focal point
    put_lab(airlock_names, 0, "rear_airlock_hero", 0.0, 15.8, 0.0, 0.0, s_mul=1.55)
    for i, y in enumerate((-4.0, 2.5, 9.0)):
        put_lab(md_names, i, f"lab_pod_l_{i}", -9.6, y, 0.0, 90.0, s_mul=1.18)
        put_lab(md_names, i + 3, f"lab_pod_r_{i}", 9.6, y, 0.0, -90.0, s_mul=1.18)
    for i, y in enumerate((-8.0, 6.0, 13.5)):
        put_lab(sm_names, i, f"lab_unit_l_{i}", -11.4, y, 0.0, 90.0, s_mul=1.1)
        put_lab(sm_names, i + 2, f"lab_unit_r_{i}", 11.4, y, 0.0, -90.0, s_mul=1.1)
    put_lab(lg_names, 0, "lab_upper_l", -10.5, 13.0, 0.0, 70.0, s_mul=0.92)
    put_lab(lg_names, 1, "lab_upper_r", 10.5, 13.0, 0.0, -70.0, s_mul=0.92)

    # Foreground/midground robotic arms, diagnostic beds, safety barriers & barrels
    put_lab(arm_names, 0, "robot_arm_l", -3.8, 1.8, 0.0, 35.0, s_mul=1.45)
    put_lab(arm_names, 0, "robot_arm_r", 3.8, 1.8, 0.0, -145.0, s_mul=1.45)
    put_lab(bed_names, 0, "diag_bed_l", -5.2, -3.2, 0.0, 22.0, s_mul=1.35)
    put_lab(bed_names, 1, "diag_bed_r", 5.2, -3.2, 0.0, -22.0, s_mul=1.35)
    for i, (bx, by, yaw) in enumerate([(-2.8, -5.5, 0.0), (2.8, -5.5, 0.0), (-4.2, 6.8, 35.0), (4.2, 6.8, -35.0)]):
        put_lab(barrier_names, i, f"barrier_{i}", bx, by, 0.0, yaw, s_mul=1.3)
    for i, (bx, by) in enumerate([(-6.8, -5.8), (-6.0, -6.2), (6.5, -5.4), (7.1, -4.6)]):
        put_lab(barrel_names, i, f"barrel_{i}", bx, by, 0.0, rng.uniform(0, 360), s_mul=1.45)
    put_lab(ac_names, 0, "ac_wall_l", -13.2, 0.0, 5.5, 90.0, s_mul=1.4)
    put_lab(ac_names, 1, "ac_wall_r", 13.2, 4.0, 5.5, -90.0, s_mul=1.4)

    # Dynamically discover & place extra K002 lab consoles/monitors/servers/crates around the dais
    extra_tokens = ("console", "desk", "monitor", "screen", "rack", "tank", "pipe", "crate", "box", "tube", "table", "server", "panel", "computer")
    extra_names = sorted(k for k in groups if any(tok in k.lower() for tok in extra_tokens))
    if extra_names:
        ring_positions = [
            (-5.4, 2.2, 85.0),
            (5.4, 2.2, -85.0),
            (-4.6, 5.2, 130.0),
            (4.6, 5.2, -130.0),
            (-6.8, 0.4, 72.0),
            (6.8, 0.4, -72.0),
            (-6.4, 8.2, 110.0),
            (6.4, 8.2, -110.0),
            (-3.6, -2.0, 42.0),
            (3.6, -2.0, -42.0),
            (-7.8, -1.8, 82.0),
            (7.8, -1.8, -82.0),
            (-5.6, 11.4, 145.0),
            (5.6, 11.4, -145.0),
            (-2.4, 10.6, 165.0),
            (2.4, 10.6, -165.0),
        ]
        for ei, (ex, ey, eyaw) in enumerate(ring_positions):
            put_lab(extra_names, ei, f"lab_prop_{ei}", ex, ey, 0.0, eyaw, s_mul=rng.uniform(1.05, 1.38))

    # Cross-kitbash K052 Machinery: overhead steel trusses, dual catwalks, exhaust fans & corner units
    m_roots: list[str] = []
    if "machinery_foundry" in cfg:
        m_path = cfg["machinery_foundry"]["asset_path"]
        m_roots = [*cfg["machinery_foundry"].get("texture_roots", []), str(Path(m_path).parent)]
        m_groups = _append_blend_groups(
            m_path,
            ["Beam_", "Catwalk_", "Fan_", "Compressor_", "Generator_", "CoiledWire_", "Anvil_"],
        )
        m_scale = 0.0115
        beam_names = sorted(k for k in m_groups if "beam_" in k.lower())
        cat_names = sorted(k for k in m_groups if "catwalk_" in k.lower())
        fan_names = sorted(k for k in m_groups if "fan_" in k.lower())
        corner_names = sorted(k for k in m_groups if any(t in k.lower() for t in ("compressor_", "generator_", "coiledwire_", "anvil_")))

        if beam_names:
            for bi, by in enumerate((-4.0, 3.0, 10.0)):
                rb = _place_asset(col, m_groups[beam_names[bi % len(beam_names)]], f"bunker_beam_{bi}", loc=(0.0, by, 9.4), scale=m_scale * 1.95, yaw_deg=0.0)
                regions.append(rb)
        if cat_names:
            rc_l = _place_asset(col, m_groups[cat_names[0]], "bunker_catwalk_l", loc=(-10.2, 2.5, 5.2), scale=m_scale * 1.45, yaw_deg=90.0)
            rc_r = _place_asset(col, m_groups[cat_names[min(1, len(cat_names) - 1)]], "bunker_catwalk_r", loc=(10.2, 2.5, 5.2), scale=m_scale * 1.45, yaw_deg=-90.0)
            regions.extend([rc_l, rc_r])
        if fan_names:
            rf_l = _place_asset(col, m_groups[fan_names[0]], "bunker_fan_l", loc=(-6.5, 16.0, 0.0), scale=m_scale * 1.35, yaw_deg=0.0)
            rf_r = _place_asset(col, m_groups[fan_names[min(1, len(fan_names) - 1)]], "bunker_fan_r", loc=(6.5, 16.0, 0.0), scale=m_scale * 1.35, yaw_deg=0.0)
            regions.extend([rf_l, rf_r])
        if corner_names:
            for ci, (cx, cy, cyaw) in enumerate([(-11.2, -9.8, 45.0), (11.2, -9.8, -45.0), (-11.6, 13.8, 120.0), (11.6, 13.8, -120.0)]):
                rc = _place_asset(col, m_groups[corner_names[ci % len(corner_names)]], f"bunker_corner_{ci}", loc=(cx, cy, 0.0), scale=m_scale * 1.25, yaw_deg=cyaw)
                regions.append(rc)

    # Critical fix: remap all missing textures AFTER appending K052 Machinery so 0 textures miss!
    tex_stats = remap_missing_textures(build_texture_index([*lab_roots, *m_roots]))

    # Central elevated warm-organic botanical/bamboo sanctuary core (contrast against cold sci-fi bunker!)
    bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=2.6, depth=0.35, location=(0.0, 2.2, 0.175))
    dais = bpy.context.active_object
    dais.name = "CORE_DAIS"
    for c in list(dais.users_collection):
        c.objects.unlink(dais)
    col.objects.link(dais)
    dais.data.materials.append(_make_procedural_pbr_mat("CORE_RING", (0.85, 0.72, 0.48, 1.0), (0.62, 0.46, 0.28, 1.0), roughness=0.32, metallic=0.65))

    # Glowing containment pedestal ring + crisp central focal sphere if Gaea link unavailable
    bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, radius=1.25, location=(0.0, 2.2, 2.15))
    core_orb = bpy.context.active_object
    core_orb.name = "CORE_REACTOR_ORB"
    for c in list(core_orb.users_collection):
        c.objects.unlink(core_orb)
    col.objects.link(core_orb)
    cmat = bpy.data.materials.new("CORE_ORB_MAT")
    cmat.use_nodes = True
    cbsdf = next(n for n in cmat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    cbsdf.inputs["Base Color"].default_value = (1.0, 0.72, 0.34, 1.0)
    cbsdf.inputs["Roughness"].default_value = 0.08
    if "Transmission Weight" in cbsdf.inputs:
        cbsdf.inputs["Transmission Weight"].default_value = 0.65
    if "Emission Color" in cbsdf.inputs:
        cbsdf.inputs["Emission Color"].default_value = (1.0, 0.68, 0.28, 1.0)
        cbsdf.inputs["Emission Strength"].default_value = 3.6
    core_orb.data.materials.append(cmat)
    regions.insert(0, {"id": "containment_core_orb", "aabb_min": [-1.3, 0.9, 0.9], "aabb_max": [1.3, 3.5, 3.4]})

    # High-contrast sci-fi lab lighting: cold cyan flank softboxes + warm amber core beacon + volumetric shaft
    _add_area_light(col, "LAB_TOP_SHAFT", (0.0, 2.2, 11.2), (0.0, 2.2, 0.0), (1.0, 0.86, 0.64), energy=9200.0, size_x=5.0, size_y=5.0)
    _add_area_light(col, "LAB_CYAN_L", (-11.5, 1.5, 6.2), (0.0, 2.2, 1.5), (0.12, 0.86, 1.0), energy=4800.0, size_x=6.0, size_y=3.0)
    _add_area_light(col, "LAB_BLUE_R", (11.5, 3.5, 6.2), (0.0, 2.2, 1.5), (0.28, 0.52, 1.0), energy=4800.0, size_x=6.0, size_y=3.0)
    _add_point_light(col, "LAB_CORE_GLOW", (0.0, 2.2, 2.4), (1.0, 0.68, 0.26), energy=3600.0, radius=1.1)
    _add_point_light(col, "LAB_REAR_AIRLOCK", (0.0, 13.8, 3.8), (0.15, 0.95, 0.72), energy=2200.0, radius=0.8)

    _setup_moody_world(scene, (0.015, 0.022, 0.036, 1.0), 0.35, volume_density=0.0042)

    cam_data = bpy.data.cameras.new("LAB_CAM")
    cam = bpy.data.objects.new("LAB_CAM", cam_data)
    col.objects.link(cam)
    scene.camera = cam

    blend_path = out_dir / "secret_lab_brutalist_bunker.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))

    cameras = [
        {"name": "atrium_symmetrical", "position": [0.4, -10.8, 2.5], "target": [0.0, 4.5, 2.2], "focal_mm": 24.0, "mood": "cyber_neon_studio"},
        {"name": "arm_closeup_l", "position": [-6.2, -2.5, 1.9], "target": [0.0, 2.2, 2.0], "focal_mm": 30.0, "mood": "chiaroscuro_rim"},
        {"name": "high_gallery_diag", "position": [8.4, -8.8, 6.4], "target": [-1.2, 3.2, 1.6], "focal_mm": 26.0, "mood": "cyber_neon_studio", "poster": ["秘密研究坞", "SECRET LAB BUNKER · 05", "#00E5FF"]},
        {"name": "low_core_reflection", "position": [-2.6, -7.8, 0.95], "target": [0.0, 3.8, 2.2], "focal_mm": 22.0, "mood": "chiaroscuro_rim"},
        {"name": "airlock_reverse", "position": [5.8, 10.5, 2.4], "target": [-0.5, 1.5, 2.0], "focal_mm": 26.0, "mood": "overcast_editorial"},
        {"name": "bed_bay_corridor", "position": [4.2, -7.2, 1.75], "target": [-2.8, 3.2, 1.8], "focal_mm": 28.0, "mood": "cyber_neon_studio"},
    ]
    return {
        "name": "secret_lab_brutalist_bunker",
        "blend_path": str(blend_path),
        "asset_count": len(regions),
        "wired_pbr_materials": wired,
        "textures": tex_stats,
        "cameras": cameras,
        "regions_3d": regions[:18],
        "build_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }


def main() -> None:
    cfg_path, out_dir = _parse_args()
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {}
    if "neoshanghai" in cfg:
        manifest["neo_shanghai_megacity"] = build_neo_shanghai_megacity(cfg, out_dir)
    if "secretlabs" in cfg:
        manifest["secret_lab_brutalist_bunker"] = build_secret_lab_bunker(cfg, out_dir)
    mpath = out_dir / "megascenes_manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote megascenes manifest: {mpath}")
    for k, v in manifest.items():
        print(f"  {k}: assets={v['asset_count']} wired_pbr={v['wired_pbr_materials']} build_ms={v['build_ms']} blend={v['blend_path']}")


if __name__ == "__main__":
    main()

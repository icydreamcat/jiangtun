#!/usr/bin/env python3
"""Stage 4 multi-zone designer studio room builder & exact pinhole GT projector.

Builds a grounded 110-150 object enclosed architectural studio room strictly
matching ``ude-scene3d`` ``#[serde(deny_unknown_fields)]`` schemas, using at
most 16 ``material_graph`` atlas slots (14 procedural 2D graphic textures).
"""

from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Any

from adapters.master_scenes import (
    MIN_ENV_INTENSITY,
    _hex_to_rgb01,
    _make_render_settings,
    _norm_vec3,
    validate_scene3d_schema,
)
from adapters.studio_textures import STUDIO_MOODS, generate_studio_textures

ROOM_X_MIN, ROOM_X_MAX = -3.2, 3.2
ROOM_Y_MIN, ROOM_Y_MAX = 0.0, 2.8
ROOM_Z_MIN, ROOM_Z_MAX = -2.8, 2.8

STUDIO_CAMERAS: dict[str, dict[str, Any]] = {
    "establishing_wide": {
        "position": [0.15, 1.52, 2.48],
        "target": [-0.08, 1.05, -1.75],
        "up": [0.0, 1.0, 0.0],
        "fov": 56.0,
        "driver": "establishing_depth",
    },
    "desk_workstation": {
        "position": [-0.08, 1.24, -0.58],
        "target": [-0.05, 1.08, -2.25],
        "up": [0.0, 1.0, 0.0],
        "fov": 48.0,
        "driver": "emissive_screen",
    },
    "bedside_warm_corner": {
        "position": [-0.95, 1.16, 0.42],
        "target": [-2.42, 0.86, -1.08],
        "up": [0.0, 1.0, 0.0],
        "fov": 50.0,
        "driver": "warm_practical_glow",
    },
    "vanity_mirror_wing": {
        "position": [0.78, 1.32, -0.25],
        "target": [2.72, 1.22, -1.18],
        "up": [0.0, 1.0, 0.0],
        "fov": 46.0,
        "driver": "halo_mirror_contrast",
    },
    "bookshelf_vinyl_closeup": {
        "position": [0.58, 1.04, 1.88],
        "target": [2.05, 0.66, 0.88],
        "up": [0.0, 1.0, 0.0],
        "fov": 44.0,
        "driver": "graphic_sleeve_detail",
    },
    "poster_and_shelf_wall": {
        "position": [0.65, 1.48, 0.52],
        "target": [3.08, 1.56, 0.25],
        "up": [0.0, 1.0, 0.0],
        "fov": 46.0,
        "driver": "editorial_typography",
    },
    "low_rug_diagonal": {
        "position": [-1.45, 0.48, 1.92],
        "target": [0.62, 0.82, -1.45],
        "up": [0.0, 1.0, 0.0],
        "fov": 54.0,
        "driver": "floor_light_streak",
    },
    "high_corner_overview": {
        "position": [-2.35, 2.38, 2.32],
        "target": [0.55, 0.72, -1.15],
        "up": [0.0, 1.0, 0.0],
        "fov": 58.0,
        "driver": "spatial_zone_layout",
    },
}

# ---------------------------------------------------------------------------
# Geometry & MaterialGraph helpers
# ---------------------------------------------------------------------------


def _mat(
    base_color: str,
    *,
    roughness: float = 0.68,
    metalness: float = 0.0,
    specular: float = 0.28,
    ior: float = 1.5,
    transmission: float = 0.0,
    emissive: float = 0.0,
    opacity: float = 1.0,
) -> dict[str, Any]:
    return {
        "base_color": base_color,
        "roughness": round(max(0.0, min(1.0, roughness)), 3),
        "metalness": round(max(0.0, min(1.0, metalness)), 3),
        "specular": round(max(0.0, min(1.0, specular)), 3),
        "ior": round(max(1.0, ior), 3),
        "transmission": round(max(0.0, min(1.0, transmission)), 3),
        "emissive": round(max(0.0, emissive), 3),
        "opacity": round(max(0.0, min(1.0, opacity)), 3),
    }


def _textured_graph(
    texture_path: Path | str,
    *,
    roughness: float = 0.58,
    specular: float = 0.30,
    emissive: float = 0.0,
    scale: tuple[float, float] = (1.0, -1.0),
) -> dict[str, Any]:
    """Build a MaterialGraph wired directly into Output sockets.

    Note: ``ude-scene3d`` ``Bsdf`` evaluates only its static ``base_color`` hex,
    so textured materials must wire the ``texture`` node directly to ``output``
    ``base_color``. Using ``scale=(1.0, -1.0)`` keeps PNG files right-side up on
    disk while matching ``scene3d_common.wgsl`` box UV (v=0 at bottom).
    """
    src = str(texture_path).replace("\\", "/")
    nodes: list[dict[str, Any]] = [
        {"id": 1, "type": "texture", "src": src, "scale": [round(scale[0], 3), round(scale[1], 3)]},
        {"id": 2, "type": "scalar", "value": round(roughness, 3)},
        {"id": 3, "type": "scalar", "value": round(specular, 3)},
    ]
    inputs: dict[str, int] = {
        "base_color": 1,
        "roughness": 2,
        "specular": 3,
    }
    next_id = 4
    if emissive > 0.0:
        nodes.append({"id": next_id, "type": "scalar", "value": round(emissive, 3)})
        inputs["emissive"] = next_id
        next_id += 1
    nodes.append({"id": next_id, "type": "output", "inputs": inputs})
    return {"output": next_id, "nodes": nodes}


def _box_on(
    x: float,
    y_bottom: float,
    z: float,
    w: float,
    h: float,
    d: float,
    color: str,
    *,
    rotation: list[float] | None = None,
    reflectivity: float = 0.0,
    emissive: float = 0.0,
    roughness: float = 0.68,
    metalness: float = 0.0,
    specular: float = 0.28,
    material_graph: dict[str, Any] | None = None,
) -> dict[str, Any]:
    obj: dict[str, Any] = {
        "shape": "box",
        "position": [round(x, 4), round(y_bottom + h * 0.5, 4), round(z, 4)],
        "rotation": [round(v, 4) for v in (rotation or [0.0, 0.0, 0.0])],
        "size": [round(w, 4), round(h, 4), round(d, 4)],
        "color": color,
        "reflectivity": round(reflectivity, 3),
        "emissive": round(emissive, 3),
        "material": _mat(
            color,
            roughness=roughness,
            metalness=metalness,
            specular=specular,
            emissive=emissive,
        ),
    }
    if material_graph is not None:
        obj["material_graph"] = material_graph
    return obj


def _sphere_on(
    x: float,
    y_bottom: float,
    z: float,
    radius: float,
    color: str,
    *,
    reflectivity: float = 0.0,
    emissive: float = 0.0,
    roughness: float = 0.45,
    metalness: float = 0.0,
    specular: float = 0.35,
) -> dict[str, Any]:
    d = round(radius * 2.0, 4)
    return {
        "shape": "sphere",
        "position": [round(x, 4), round(y_bottom + radius, 4), round(z, 4)],
        "rotation": [0.0, 0.0, 0.0],
        "size": [d, d, d],
        "color": color,
        "reflectivity": round(reflectivity, 3),
        "emissive": round(emissive, 3),
        "material": _mat(
            color,
            roughness=roughness,
            metalness=metalness,
            specular=specular,
            emissive=emissive,
        ),
    }


def _plane_at(
    x: float,
    y: float,
    z: float,
    w: float,
    d: float,
    color: str,
    *,
    roughness: float = 0.85,
    specular: float = 0.14,
    material_graph: dict[str, Any] | None = None,
) -> dict[str, Any]:
    obj: dict[str, Any] = {
        "shape": "plane",
        "position": [round(x, 4), round(y, 4), round(z, 4)],
        "rotation": [0.0, 0.0, 0.0],
        "size": [round(w, 4), 0.0, round(d, 4)],
        "color": color,
        "reflectivity": 0.0,
        "emissive": 0.0,
        "material": _mat(color, roughness=roughness, specular=specular),
    }
    if material_graph is not None:
        obj["material_graph"] = material_graph
    return obj


# ---------------------------------------------------------------------------
# Color & vector helpers for exact pinhole projection
# ---------------------------------------------------------------------------


def _sub(a: list[float], b: list[float]) -> list[float]:
    return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]


def _dot(a: list[float], b: list[float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a: list[float], b: list[float]) -> list[float]:
    return [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]


def _normalize(v: list[float]) -> list[float]:
    n = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if n < 1e-8:
        return [0.0, 0.0, 1.0]
    return [v[0] / n, v[1] / n, v[2] / n]


def _luma(hex_color: str) -> float:
    r, g, b = _hex_to_rgb01(hex_color)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _chroma(hex_color: str) -> float:
    r, g, b = _hex_to_rgb01(hex_color)
    return max(r, g, b) - min(r, g, b)


# ---------------------------------------------------------------------------
# Focal zone descriptors (for exact pinhole projection & saliency GT)
# ---------------------------------------------------------------------------


def _build_focal_zones(pal: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "id": "window_snow",
            "label": "雪景窗框",
            "aabb_min": [-1.12, 0.96, -2.88],
            "aabb_max": [1.12, 2.34, -2.74],
            "color": pal["sky_horizon"],
            "emissive": 0.95,
            "priority_bias": 1.28,
            "driver": "daylight_window",
        },
        {
            "id": "desk_monitor",
            "label": "设计显示器",
            "aabb_min": [-0.56, 0.86, -2.38],
            "aabb_max": [0.42, 1.44, -2.02],
            "color": pal["ui_accent"],
            "emissive": 1.15,
            "priority_bias": 1.38,
            "driver": "emissive_screen",
        },
        {
            "id": "bed_warm_lamp",
            "label": "床头暖灯角",
            "aabb_min": [-2.95, 0.42, -1.78],
            "aabb_max": [-1.95, 1.06, -0.78],
            "color": pal["lamp_glow"],
            "emissive": 1.45,
            "priority_bias": 1.34,
            "driver": "warm_practical_glow",
        },
        {
            "id": "showcase_shelf",
            "label": "背光展示柜",
            "aabb_min": [-3.16, 1.08, -2.52],
            "aabb_max": [-2.68, 2.12, -1.48],
            "color": pal["accent_warm"],
            "emissive": 0.72,
            "priority_bias": 1.18,
            "driver": "backlit_display",
        },
        {
            "id": "vanity_mirror",
            "label": "环形化妆镜",
            "aabb_min": [2.62, 0.88, -1.76],
            "aabb_max": [3.16, 1.82, -0.72],
            "color": pal["lamp_glow"],
            "emissive": 1.35,
            "priority_bias": 1.36,
            "driver": "halo_mirror_contrast",
        },
        {
            "id": "poster_wall",
            "label": "中文海报墙",
            "aabb_min": [2.98, 1.12, -0.25],
            "aabb_max": [3.19, 2.24, 1.08],
            "color": pal["accent_primary"],
            "emissive": 0.25,
            "priority_bias": 1.32,
            "driver": "editorial_typography",
        },
        {
            "id": "vinyl_bookshelf",
            "label": "黑胶书柜角",
            "aabb_min": [1.56, 0.04, 0.35],
            "aabb_max": [2.68, 1.12, 1.42],
            "color": pal["accent_primary"],
            "emissive": 0.22,
            "priority_bias": 1.30,
            "driver": "graphic_sleeve_detail",
        },
        {
            "id": "mini_fridge_cart",
            "label": "透明小冰箱",
            "aabb_min": [0.78, 0.0, -2.35],
            "aabb_max": [1.42, 0.78, -1.72],
            "color": "#DCEEF8",
            "emissive": 0.82,
            "priority_bias": 1.14,
            "driver": "lit_fridge_interior",
        },
        {
            "id": "rug_sunlight",
            "label": "光斑织毯",
            "aabb_min": [-1.25, 0.0, -1.15],
            "aabb_max": [1.25, 0.06, 1.25],
            "color": pal["rug_streak"],
            "emissive": 0.12,
            "priority_bias": 0.92,
            "driver": "floor_light_streak",
        },
    ]


def project_studio_regions(
    scene: dict[str, Any],
    focal_zones: list[dict[str, Any]],
    width: int,
    height: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Project 3D focal zone AABBs using exact ``ude-gpu`` pinhole camera math."""
    cam = scene["camera"]
    pos = [float(v) for v in cam["position"]]
    target = [float(v) for v in cam["target"]]
    up = [float(v) for v in cam["up"]]
    fov = float(cam["fov"])

    forward = _normalize(_sub(target, pos))
    right = _normalize(_cross(forward, up))
    cam_up = _normalize(_cross(right, forward))
    half_tan = math.tan(math.radians(fov) * 0.5)
    aspect = float(width) / max(1.0, float(height))

    regions: list[dict[str, Any]] = []
    for zone in focal_zones:
        lo = zone["aabb_min"]
        hi = zone["aabb_max"]
        corners = [
            [x, y, z]
            for x in (lo[0], hi[0])
            for y in (lo[1], hi[1])
            for z in (lo[2], hi[2])
        ]
        us: list[float] = []
        vs: list[float] = []
        zs: list[float] = []
        for corner in corners:
            rel = _sub(corner, pos)
            zc = _dot(rel, forward)
            if zc <= 0.15:
                continue
            ndc_x = _dot(rel, right) / (zc * half_tan * aspect)
            ndc_y = _dot(rel, cam_up) / (zc * half_tan)
            us.append(0.5 + 0.5 * ndc_x)
            vs.append(0.5 - 0.5 * ndc_y)
            zs.append(zc)
        if len(zs) < 2:
            continue

        u0 = max(0.0, min(1.0, min(us)))
        v0 = max(0.0, min(1.0, min(vs)))
        u1 = max(0.0, min(1.0, max(us)))
        v1 = max(0.0, min(1.0, max(vs)))
        bw = u1 - u0
        bh = v1 - v0
        if bw < 0.03 or bh < 0.03:
            continue

        # Heuristic visual-attention score combining projection centrality,
        # apparent scale, distance, luminance/emission, and chroma contrast.
        cx = 0.5 * (u0 + u1)
        cy = 0.5 * (v0 + v1)
        dist_center = math.sqrt((cx - 0.5) ** 2 + (cy - 0.5) ** 2)
        centrality = max(0.15, 1.0 - dist_center * 1.15)
        area = bw * bh
        scale_w = min(1.25, math.sqrt(area) * 2.2)
        avg_z = sum(zs) / len(zs)
        depth_w = max(0.45, min(1.25, 3.2 / max(0.9, avg_z)))
        lum_w = 0.55 + _luma(zone["color"]) * 0.55 + float(zone["emissive"]) * 0.35
        chroma_w = 0.75 + _chroma(zone["color"]) * 0.75
        score = centrality * scale_w * depth_w * lum_w * chroma_w * float(zone["priority_bias"])

        regions.append({
            "id": zone["id"],
            "label": zone["label"],
            "bbox": [round(u0, 4), round(v0, 4), round(u1, 4), round(v1, 4)],
            "depth": round(avg_z, 3),
            "area": round(area, 4),
            "score": round(score, 4),
            "driver": zone["driver"],
        })

    regions.sort(key=lambda r: r["score"], reverse=True)
    for rank, reg in enumerate(regions, start=1):
        reg["rank"] = rank

    expected_order = [r["id"] for r in regions]
    gt = {
        "expected_first": expected_order[0] if expected_order else None,
        "expected_order": expected_order,
        "expected_driver": regions[0]["driver"] if regions else "none",
        "expect_hijack": None,
    }
    return regions, gt


# ---------------------------------------------------------------------------
# Studio room builder
# ---------------------------------------------------------------------------


def build_studio_room(
    camera_preset: str = "establishing_wide",
    mood: str = "winter_daylight",
    texture_dir: str | Path | None = None,
    size: int = 512,
    mode: str = "raytrace",
    quality: str = "draft",
    seed: int = 42,
    jitter: float = 0.0,
) -> dict[str, Any]:
    """Assemble the enclosed multi-zone Stage 4 designer studio room."""
    if camera_preset not in STUDIO_CAMERAS:
        raise ValueError(
            f"Unknown camera_preset {camera_preset!r}; expected one of {sorted(STUDIO_CAMERAS)}"
        )
    if mood not in STUDIO_MOODS:
        raise ValueError(f"Unknown mood {mood!r}; expected one of {sorted(STUDIO_MOODS)}")

    pal = STUDIO_MOODS[mood]
    tex_root = Path(texture_dir) if texture_dir is not None else Path("studio_textures") / mood
    if texture_dir is not None:
        tex_paths = generate_studio_textures(tex_root, mood=mood, seed=seed)
    else:
        tex_paths = {
            name: tex_root / f"{name}.png"
            for name in (
                "window_snow_view",
                "monitor_ui",
                "poster_main_cn",
                "poster_typo_cn",
                "clock_led",
                "fridge_drinks",
                "book_spines_a",
                "book_spines_b",
                "showcase_art",
                "pegboard_wall",
                "vinyl_cover",
                "rug_weave",
                "packaging_labels",
                "wardrobe_fabrics",
            )
        }

    objects: list[dict[str, Any]] = []
    add = objects.append

    wall_col = pal["wall_tint"]
    floor_col = pal["floor_tint"]
    ceil_col = pal["ceiling_tint"]
    wood = pal["wood"]
    wood_d = pal["wood_dark"]
    sage = pal["sage"]
    cream = pal["cream"]
    charcoal = pal["charcoal"]
    acc_p = pal["accent_primary"]
    acc_s = pal["accent_secondary"]
    acc_w = pal["accent_warm"]
    glow = pal["lamp_glow"]

    # ------------------------------------------------------------------
    # 1. Room shell, window opening, blinds & curtains (~24 objects)
    # ------------------------------------------------------------------
    # Floor & sunlit woven rug (MaterialGraph #1: rug_weave)
    add(_plane_at(0.0, 0.0, 0.0, 6.4, 5.6, floor_col, roughness=0.72, specular=0.22))
    add(_plane_at(
        -0.08, 0.012, -0.05, 3.05, 2.65, pal["rug_base"],
        roughness=0.92, specular=0.08,
        material_graph=_textured_graph(tex_paths["rug_weave"], roughness=0.92, specular=0.08, scale=(1.0, 1.0)),
    ))
    # Ceiling & recessed LED panel
    add(_plane_at(0.0, 2.8, 0.0, 6.4, 5.6, ceil_col, roughness=0.88, specular=0.10))
    add(_box_on(0.0, 2.74, -0.35, 1.65, 0.05, 0.72, "#2F3238", roughness=0.5))
    add(_box_on(0.0, 2.73, -0.35, 1.52, 0.02, 0.60, "#FFF9EE", emissive=1.1, roughness=0.2))

    # Left & Right walls + baseboard trims
    add(_box_on(-3.26, 0.0, 0.0, 0.12, 2.8, 5.6, wall_col, roughness=0.86))
    add(_box_on(3.26, 0.0, 0.0, 0.12, 2.8, 5.6, wall_col, roughness=0.86))
    add(_box_on(-3.19, 0.0, 0.0, 0.02, 0.11, 5.6, wood_d, roughness=0.65))
    add(_box_on(3.19, 0.0, 0.0, 0.02, 0.11, 5.6, wood_d, roughness=0.65))

    # Back wall with central window opening x in [-1.15, 1.15], y in [0.95, 2.35]
    add(_box_on(-2.175, 0.0, -2.86, 2.05, 2.8, 0.12, wall_col, roughness=0.86))  # left
    add(_box_on(2.175, 0.0, -2.86, 2.05, 2.8, 0.12, wall_col, roughness=0.86))   # right
    add(_box_on(0.0, 0.0, -2.86, 2.30, 0.95, 0.12, wall_col, roughness=0.86))    # bottom
    add(_box_on(0.0, 2.35, -2.86, 2.30, 0.45, 0.12, wall_col, roughness=0.86))   # top
    add(_box_on(0.0, 0.0, -2.79, 6.4, 0.11, 0.02, wood_d, roughness=0.65))       # back baseboard

    # Window exterior winter view (MaterialGraph #2: window_snow_view)
    add(_box_on(
        0.0, 0.95, -2.96, 2.38, 1.44, 0.04, pal["sky_horizon"],
        emissive=0.55, roughness=0.35,
        material_graph=_textured_graph(tex_paths["window_snow_view"], roughness=0.35, specular=0.15, emissive=0.55),
    ))
    # Window sill & mullions
    add(_box_on(0.0, 0.92, -2.78, 2.48, 0.05, 0.22, cream, roughness=0.48))
    add(_box_on(-1.15, 0.95, -2.81, 0.06, 1.40, 0.08, cream, roughness=0.5))
    add(_box_on(1.15, 0.95, -2.81, 0.06, 1.40, 0.08, cream, roughness=0.5))
    add(_box_on(0.0, 0.95, -2.81, 0.05, 1.40, 0.07, cream, roughness=0.5))
    add(_box_on(0.0, 1.66, -2.81, 2.30, 0.04, 0.06, cream, roughness=0.5))
    # Venetian blind slats along upper window
    for i in range(4):
        add(_box_on(0.0, 2.02 + i * 0.08, -2.77, 2.22, 0.015, 0.05, "#E8E4DC", roughness=0.58))
    # Curtain rod & sage curtains flanking window
    add(_box_on(0.0, 2.44, -2.70, 2.86, 0.035, 0.035, charcoal, metalness=0.65, roughness=0.35))
    add(_box_on(-1.26, 0.08, -2.67, 0.36, 2.36, 0.12, sage, roughness=0.92))
    add(_box_on(1.26, 0.08, -2.67, 0.36, 2.36, 0.12, sage, roughness=0.92))

    # ------------------------------------------------------------------
    # 2. Center desk workstation & mini-fridge (~26 objects)
    # ------------------------------------------------------------------
    desk_y = 0.74
    add(_box_on(-0.08, desk_y, -2.18, 1.68, 0.045, 0.76, wood, roughness=0.52, specular=0.35))
    for lx in (-0.86, 0.70):
        for lz in (-2.50, -1.86):
            add(_box_on(lx, 0.0, lz, 0.055, desk_y, 0.055, charcoal, metalness=0.55, roughness=0.38))
    add(_box_on(-0.08, 0.16, -2.48, 1.56, 0.04, 0.04, charcoal, metalness=0.55, roughness=0.40))

    # Monitor stand + bezel + emissive screen (MaterialGraph #3: monitor_ui)
    add(_box_on(-0.08, desk_y + 0.045, -2.30, 0.24, 0.02, 0.18, charcoal, metalness=0.6, roughness=0.32))
    add(_box_on(-0.08, desk_y + 0.065, -2.34, 0.06, 0.24, 0.04, charcoal, metalness=0.6, roughness=0.32))
    add(_box_on(-0.08, desk_y + 0.18, -2.26, 0.90, 0.52, 0.035, "#1E222A", roughness=0.32, metalness=0.4))
    add(_box_on(
        -0.08, desk_y + 0.20, -2.238, 0.85, 0.47, 0.012, pal["ui_bg"],
        emissive=0.95, roughness=0.18, specular=0.45,
        material_graph=_textured_graph(tex_paths["monitor_ui"], roughness=0.18, specular=0.45, emissive=0.95),
    ))
    # Desk mat, keyboard, mouse, speaker pair
    add(_box_on(-0.08, desk_y + 0.045, -1.96, 0.86, 0.008, 0.34, charcoal, roughness=0.88))
    add(_box_on(-0.14, desk_y + 0.053, -1.96, 0.42, 0.022, 0.14, "#ECEAE4", roughness=0.46))
    add(_box_on(0.20, desk_y + 0.053, -1.96, 0.065, 0.026, 0.105, "#E2DFD9", roughness=0.38))
    for sx in (-0.68, 0.52):
        add(_box_on(sx, desk_y + 0.045, -2.26, 0.13, 0.20, 0.14, charcoal, roughness=0.55))
        add(_sphere_on(sx, desk_y + 0.09, -2.18, 0.042, "#5E6470", metalness=0.2, roughness=0.45))

    # Desk lamp on left corner
    add(_box_on(-0.74, desk_y + 0.045, -1.96, 0.14, 0.02, 0.14, cream, roughness=0.4))
    add(_box_on(-0.74, desk_y + 0.065, -1.99, 0.024, 0.38, 0.024, charcoal, metalness=0.7, roughness=0.3))
    add(_sphere_on(-0.70, desk_y + 0.38, -1.93, 0.065, glow, emissive=1.35, roughness=0.22))

    # Ceramic mug & stacked design notebooks on right corner
    add(_box_on(0.46, desk_y + 0.045, -1.94, 0.18, 0.028, 0.24, acc_p, roughness=0.65))
    add(_box_on(0.47, desk_y + 0.073, -1.93, 0.16, 0.022, 0.22, cream, roughness=0.62))
    add(_box_on(0.64, desk_y + 0.045, -1.92, 0.075, 0.095, 0.075, sage, roughness=0.35))

    # Ergonomic desk chair
    add(_box_on(-0.10, 0.0, -1.36, 0.52, 0.04, 0.06, charcoal, metalness=0.6, roughness=0.36))
    add(_box_on(-0.10, 0.0, -1.36, 0.06, 0.04, 0.52, charcoal, metalness=0.6, roughness=0.36))
    add(_box_on(-0.10, 0.04, -1.36, 0.06, 0.40, 0.06, charcoal, metalness=0.65, roughness=0.32))
    add(_box_on(-0.10, 0.44, -1.36, 0.48, 0.07, 0.46, sage, roughness=0.82))
    add(_box_on(-0.10, 0.51, -1.16, 0.44, 0.48, 0.07, sage, roughness=0.84))

    # Illuminated mini-fridge (MaterialGraph #4: fridge_drinks)
    add(_box_on(1.10, 0.0, -2.06, 0.56, 0.74, 0.54, "#D7DEE6", roughness=0.34, metalness=0.25))
    add(_box_on(
        1.10, 0.06, -1.78, 0.48, 0.60, 0.02, "#E8F4FA",
        emissive=0.58, roughness=0.18, specular=0.6,
        material_graph=_textured_graph(tex_paths["fridge_drinks"], roughness=0.18, specular=0.6, emissive=0.58),
    ))
    add(_box_on(1.10, 0.74, -2.06, 0.44, 0.04, 0.40, cream, roughness=0.5))

    # Rolling 3-tier utility cart beside desk
    add(_box_on(1.62, 0.08, -2.14, 0.40, 0.04, 0.34, cream, roughness=0.52))
    add(_box_on(1.62, 0.38, -2.14, 0.40, 0.04, 0.34, cream, roughness=0.52))
    add(_box_on(1.62, 0.68, -2.14, 0.40, 0.04, 0.34, cream, roughness=0.52))
    for cx in (1.44, 1.80):
        for cz in (-2.29, -1.99):
            add(_box_on(cx, 0.04, cz, 0.025, 0.68, 0.025, charcoal, metalness=0.55, roughness=0.35))
    add(_box_on(1.56, 0.72, -2.14, 0.14, 0.16, 0.14, acc_w, roughness=0.55))
    add(_box_on(1.70, 0.42, -2.14, 0.12, 0.18, 0.12, acc_s, roughness=0.52))

    # ------------------------------------------------------------------
    # 3. Left bed, warm orb lamp, 06:42 clock, showcase & pegboard (~34 objects)
    # ------------------------------------------------------------------
    # Bed frame & storage drawers
    add(_box_on(-2.18, 0.0, -0.58, 1.88, 0.28, 1.24, wood, roughness=0.62))
    add(_box_on(-1.23, 0.04, -0.88, 0.03, 0.18, 0.50, wood_d, roughness=0.58))
    add(_box_on(-1.23, 0.04, -0.28, 0.03, 0.18, 0.50, wood_d, roughness=0.58))
    # Headboard against left wall
    add(_box_on(-3.12, 0.0, -0.58, 0.10, 1.02, 1.32, wood_d, roughness=0.58))
    # Mattress, duvet, sage throw blanket
    add(_box_on(-2.18, 0.28, -0.58, 1.80, 0.20, 1.18, cream, roughness=0.90))
    add(_box_on(-2.00, 0.48, -0.58, 1.44, 0.08, 1.20, "#DFDBD2", roughness=0.92))
    add(_box_on(-1.66, 0.52, -0.58, 0.62, 0.07, 1.22, sage, roughness=0.94))
    # Layered pillows
    add(_box_on(-2.84, 0.48, -0.86, 0.34, 0.16, 0.46, cream, roughness=0.92))
    add(_box_on(-2.84, 0.48, -0.32, 0.34, 0.16, 0.46, cream, roughness=0.92))
    add(_box_on(-2.62, 0.50, -0.58, 0.24, 0.15, 0.36, acc_p, roughness=0.90))

    # Bedside nightstand, warm orb lamp, teapot & 06:42 LED clock
    add(_box_on(-2.68, 0.0, -1.56, 0.52, 0.48, 0.46, wood, roughness=0.58))
    add(_box_on(-2.41, 0.28, -1.56, 0.03, 0.14, 0.36, wood_d, roughness=0.56))
    add(_box_on(-2.41, 0.08, -1.56, 0.03, 0.14, 0.36, wood_d, roughness=0.56))
    # Glowing orb lamp
    add(_box_on(-2.78, 0.48, -1.62, 0.16, 0.04, 0.16, wood_d, roughness=0.48))
    add(_sphere_on(-2.78, 0.52, -1.62, 0.12, glow, emissive=1.55, roughness=0.20))
    # Digital 06:42 LED clock (MaterialGraph #5: clock_led)
    add(_box_on(-2.58, 0.48, -1.42, 0.18, 0.10, 0.06, charcoal, roughness=0.35))
    add(_box_on(
        -2.58, 0.49, -1.385, 0.16, 0.08, 0.012, pal["clock_bg"],
        emissive=1.05, roughness=0.18,
        material_graph=_textured_graph(tex_paths["clock_led"], roughness=0.18, specular=0.35, emissive=1.05),
    ))
    # Tiny teapot & cup
    add(_sphere_on(-2.74, 0.48, -1.42, 0.048, cream, roughness=0.28))
    add(_box_on(-2.64, 0.48, -1.48, 0.045, 0.048, 0.045, acc_s, roughness=0.30))

    # Backlit showcase cabinet on left-back wall (MaterialGraph #6: showcase_art)
    add(_box_on(-2.90, 0.96, -2.02, 0.44, 1.12, 0.96, wood_d, roughness=0.54))
    add(_box_on(
        -2.67, 1.06, -2.02, 0.025, 0.92, 0.84, "#3A3132",
        emissive=0.52, roughness=0.28,
        material_graph=_textured_graph(
            tex_paths["showcase_art"], roughness=0.28, specular=0.35, emissive=0.52, scale=(-1.0, -1.0)
        ),
    ))
    add(_box_on(-2.86, 0.0, -2.02, 0.48, 0.96, 0.98, wood, roughness=0.58))

    # Upper bookshelf above bed with book rows & plant
    add(_box_on(-3.02, 1.48, -0.58, 0.28, 0.04, 1.28, wood, roughness=0.58))
    add(_box_on(-3.02, 1.94, -0.58, 0.28, 0.04, 1.28, wood, roughness=0.58))
    add(_box_on(-3.02, 1.52, -0.82, 0.20, 0.26, 0.56, acc_s, roughness=0.68))
    add(_box_on(-3.02, 1.52, -0.28, 0.18, 0.22, 0.36, acc_p, roughness=0.68))
    add(_box_on(-3.00, 1.98, -0.96, 0.14, 0.14, 0.14, "#C57C5A", roughness=0.74))
    add(_sphere_on(-3.00, 2.09, -0.96, 0.12, "#4F7B58", roughness=0.80))
    add(_sphere_on(-2.96, 2.13, -0.88, 0.09, "#63946B", roughness=0.80))

    # Pegboard panel on left wall above desk edge (MaterialGraph #7: pegboard_wall)
    add(_box_on(
        -3.17, 1.18, 0.62, 0.03, 0.78, 0.88, "#E4E6E8",
        roughness=0.68,
        material_graph=_textured_graph(
            tex_paths["pegboard_wall"], roughness=0.68, specular=0.18, scale=(-1.0, -1.0)
        ),
    ))
    add(_box_on(-3.06, 0.0, 0.62, 0.32, 0.56, 0.84, wood, roughness=0.58))
    add(_box_on(-3.02, 0.56, 0.44, 0.16, 0.18, 0.16, acc_w, roughness=0.55))
    add(_box_on(-3.02, 0.56, 0.76, 0.18, 0.12, 0.24, cream, roughness=0.65))

    # ------------------------------------------------------------------
    # 4. Right wardrobe, vanity halo mirror & Chinese posters (~32 objects)
    # ------------------------------------------------------------------
    # Open wardrobe frame against right-back wall
    add(_box_on(2.86, 0.0, -2.28, 0.58, 2.28, 0.06, wood_d, roughness=0.56))
    add(_box_on(2.86, 0.0, -1.32, 0.58, 2.28, 0.06, wood_d, roughness=0.56))
    add(_box_on(2.86, 2.24, -1.80, 0.58, 0.06, 1.02, wood_d, roughness=0.56))
    add(_box_on(2.86, 1.82, -1.80, 0.54, 0.04, 0.94, wood, roughness=0.58))
    add(_box_on(2.86, 0.0, -1.80, 0.56, 0.36, 0.94, wood, roughness=0.58))
    add(_box_on(2.84, 1.72, -1.80, 0.03, 0.03, 0.90, charcoal, metalness=0.7, roughness=0.3))
    # Hanging fabrics textured panel (MaterialGraph #8: wardrobe_fabrics)
    add(_box_on(
        2.78, 0.56, -1.80, 0.32, 1.14, 0.84, sage,
        roughness=0.90,
        material_graph=_textured_graph(tex_paths["wardrobe_fabrics"], roughness=0.90, specular=0.10),
    ))
    # Upper shelf storage boxes & plush spheres
    add(_box_on(2.84, 1.86, -2.02, 0.34, 0.24, 0.32, cream, roughness=0.74))
    add(_sphere_on(2.82, 1.86, -1.58, 0.14, acc_w, roughness=0.86))

    # Vanity desk + stool + glowing LED halo mirror
    add(_box_on(2.82, 0.72, -0.78, 0.56, 0.045, 0.94, cream, roughness=0.42))
    for lz in (-1.20, -0.36):
        add(_box_on(2.58, 0.0, lz, 0.045, 0.72, 0.045, wood, roughness=0.54))
        add(_box_on(3.06, 0.0, lz, 0.045, 0.72, 0.045, wood, roughness=0.54))
    # Stool
    add(_box_on(2.22, 0.0, -0.78, 0.32, 0.04, 0.32, wood, roughness=0.58))
    add(_box_on(2.22, 0.04, -0.78, 0.05, 0.40, 0.05, wood_d, roughness=0.56))
    add(_sphere_on(2.22, 0.38, -0.78, 0.16, "#E8D5C4", roughness=0.88))

    # Glowing circular LED halo mirror on right wall
    add(_sphere_on(3.15, 0.92, -0.78, 0.36, glow, emissive=1.45, roughness=0.18))
    add(_box_on(3.12, 0.98, -0.78, 0.04, 0.60, 0.56, "#D8E4EC", reflectivity=0.82, roughness=0.06, metalness=0.18))

    # Packaging label box & cosmetic bottles (MaterialGraph #9: packaging_labels)
    add(_box_on(
        2.74, 0.765, -0.98, 0.16, 0.16, 0.16, cream,
        roughness=0.45,
        material_graph=_textured_graph(tex_paths["packaging_labels"], roughness=0.45, specular=0.25),
    ))
    add(_box_on(2.72, 0.765, -0.72, 0.06, 0.14, 0.06, acc_p, roughness=0.28))
    add(_box_on(2.82, 0.765, -0.62, 0.055, 0.18, 0.055, acc_s, roughness=0.25))
    add(_box_on(2.70, 0.765, -0.50, 0.065, 0.10, 0.065, acc_w, roughness=0.30))

    # Mounted Chinese exhibition posters on right wall
    # MaterialGraph #10: poster_main_cn
    add(_box_on(3.17, 1.12, 0.18, 0.025, 0.88, 0.60, charcoal, roughness=0.45))
    add(_box_on(
        3.15, 1.15, 0.18, 0.015, 0.82, 0.54, pal["poster_bg"],
        emissive=0.08, roughness=0.58,
        material_graph=_textured_graph(tex_paths["poster_main_cn"], roughness=0.58, specular=0.18, emissive=0.08),
    ))
    # MaterialGraph #11: poster_typo_cn
    add(_box_on(3.17, 1.24, 0.90, 0.025, 0.76, 0.52, charcoal, roughness=0.45))
    add(_box_on(
        3.15, 1.27, 0.90, 0.015, 0.70, 0.46, cream,
        emissive=0.06, roughness=0.58,
        material_graph=_textured_graph(tex_paths["poster_typo_cn"], roughness=0.58, specular=0.18, emissive=0.06),
    ))

    # ------------------------------------------------------------------
    # 5. Foreground right low bookshelf, vinyl turntable & plants (~24 objects)
    # ------------------------------------------------------------------
    add(_box_on(2.14, 0.0, 0.88, 1.12, 0.66, 0.50, wood, roughness=0.56))
    add(_box_on(2.14, 0.04, 0.88, 1.06, 0.28, 0.46, wood_d, roughness=0.60))
    add(_box_on(2.14, 0.34, 0.88, 1.06, 0.28, 0.46, wood_d, roughness=0.60))

    # Book spine textured blocks (MaterialGraph #12 & #13: book_spines_a / b)
    add(_box_on(
        1.86, 0.06, 0.63, 0.48, 0.26, 0.04, wood_d,
        roughness=0.68,
        material_graph=_textured_graph(tex_paths["book_spines_a"], roughness=0.68, specular=0.15),
    ))
    add(_box_on(
        2.38, 0.06, 0.63, 0.48, 0.26, 0.04, wood_d,
        roughness=0.68,
        material_graph=_textured_graph(tex_paths["book_spines_b"], roughness=0.68, specular=0.15),
    ))
    add(_box_on(1.88, 0.36, 0.63, 0.42, 0.24, 0.04, acc_s, roughness=0.68))
    add(_box_on(2.38, 0.36, 0.63, 0.44, 0.22, 0.04, acc_w, roughness=0.68))

    # Vinyl turntable plinth, dark platter & tonearm
    add(_box_on(1.94, 0.66, 0.88, 0.46, 0.075, 0.38, wood_d, roughness=0.45))
    add(_box_on(1.90, 0.735, 0.88, 0.30, 0.022, 0.30, "#181A20", metalness=0.35, roughness=0.22))
    add(_sphere_on(1.90, 0.742, 0.88, 0.042, acc_p, roughness=0.40))
    add(_box_on(2.10, 0.74, 0.86, 0.02, 0.025, 0.22, "#BFC6CF", metalness=0.82, roughness=0.22))

    # Leaned vinyl album sleeve (MaterialGraph #14: vinyl_cover)
    add(_box_on(
        2.44, 0.66, 0.96, 0.34, 0.34, 0.025, pal["poster_ink"],
        rotation=[-0.16, -0.22, 0.0],
        roughness=0.48, specular=0.25,
        material_graph=_textured_graph(tex_paths["vinyl_cover"], roughness=0.48, specular=0.25),
    ))

    # Potted greenery clusters (terracotta/white pots + green foliage spheres)
    pots = [
        (2.78, 0.0, 1.56, 0.14, 0.22, "#C47857", 0.18),
        (-2.36, 0.0, 1.38, 0.15, 0.24, cream, 0.20),
        (1.06, 0.92, -2.74, 0.08, 0.12, "#C47857", 0.10),
    ]
    for px, py, pz, pr, ph, pcol, fol_r in pots:
        add(_box_on(px, py, pz, pr * 2.0, ph, pr * 2.0, pcol, roughness=0.72))
        add(_sphere_on(px, py + ph - 0.02, pz, fol_r, "#487451", roughness=0.80))
        add(_sphere_on(px + fol_r * 0.45, py + ph + fol_r * 0.35, pz - fol_r * 0.3, fol_r * 0.72, "#629268", roughness=0.80))
        add(_sphere_on(px - fol_r * 0.38, py + ph + fol_r * 0.28, pz + fol_r * 0.35, fol_r * 0.65, "#3E6647", roughness=0.82))

    # Small foreground floor pouf & accent books on rug edge
    add(_sphere_on(-0.92, 0.0, 0.96, 0.26, acc_w, roughness=0.90))
    add(_box_on(-0.34, 0.014, 0.78, 0.28, 0.035, 0.22, acc_s, roughness=0.65))
    add(_box_on(-0.32, 0.049, 0.77, 0.24, 0.030, 0.20, cream, roughness=0.65))
    add(_box_on(0.32, 0.014, 0.86, 0.26, 0.04, 0.20, acc_p, roughness=0.65))

    # ------------------------------------------------------------------
    # Camera setup (optional gentle jitter clamped strictly inside room)
    # ------------------------------------------------------------------
    cam_cfg = STUDIO_CAMERAS[camera_preset]
    cam_pos = list(cam_cfg["position"])
    cam_tgt = list(cam_cfg["target"])
    fov = float(cam_cfg["fov"])
    if jitter > 0.0:
        jrng = random.Random(f"studio_cam:{camera_preset}:{mood}:{seed}")
        cam_pos = [
            max(ROOM_X_MIN + 0.28, min(ROOM_X_MAX - 0.28, cam_pos[0] + jrng.uniform(-jitter, jitter))),
            max(0.32, min(ROOM_Y_MAX - 0.28, cam_pos[1] + jrng.uniform(-jitter * 0.5, jitter * 0.5))),
            max(ROOM_Z_MIN + 0.35, min(ROOM_Z_MAX - 0.14, cam_pos[2] + jrng.uniform(-jitter, jitter))),
        ]
        cam_tgt = [
            cam_tgt[0] + jrng.uniform(-jitter * 0.45, jitter * 0.45),
            max(0.25, min(2.45, cam_tgt[1] + jrng.uniform(-jitter * 0.3, jitter * 0.3))),
            cam_tgt[2] + jrng.uniform(-jitter * 0.45, jitter * 0.45),
        ]
        fov = max(36.0, min(68.0, fov + jrng.uniform(-3.0, 3.0)))

    scene: dict[str, Any] = {
        "camera": {
            "position": [round(v, 4) for v in cam_pos],
            "target": [round(v, 4) for v in cam_tgt],
            "up": [float(v) for v in cam_cfg["up"]],
            "fov": round(fov, 2),
            "near": 0.1,
            "far": 40.0,
            "keyframes": [],
        },
        "light": {
            "direction": _norm_vec3(pal["light_dir"]),
            "color": pal["sun_color"],
            "intensity": float(pal["sun_intensity"]),
            "ambient": float(pal["ambient"]),
            "radius": 0.45,
            "shadow_samples": 4,
        },
        "environment": {
            "intensity": max(MIN_ENV_INTENSITY, float(pal["env_intensity"])),
            "rotation": 0.0,
            "sky": pal["env_sky"],
            "horizon": pal["env_horizon"],
            "ground": pal["env_ground"],
            "hdri": None,
        },
        "background": pal["bg"],
        "render": _make_render_settings(mode=mode, quality=quality),
        "objects": objects,
    }

    validate_scene3d_schema(scene)
    mat_graph_count = sum(1 for obj in objects if "material_graph" in obj)
    if mat_graph_count > 16:
        raise ValueError(f"bake_scene_atlas supports at most 16 material_graph objects, got {mat_graph_count}")

    focal_zones = _build_focal_zones(pal)
    regions_gt, gt = project_studio_regions(scene, focal_zones, width=size, height=size)

    return {
        "canvas": {"width": int(size), "height": int(size), "background": pal["bg"]},
        "layers": [
            {
                "tool": "scene3d_layer_add",
                "id": "studio_room_3d",
                "x": 0.0,
                "y": 0.0,
                "w": float(size),
                "h": float(size),
                "scene": scene,
            }
        ],
        "scene": scene,
        "regions_gt": regions_gt,
        "gt": gt,
        "meta": {
            "family": "studio_room_stage4",
            "camera_preset": camera_preset,
            "mood": mood,
            "seed": int(seed),
            "object_count": len(objects),
            "material_graph_count": mat_graph_count,
            "camera_driver": cam_cfg["driver"],
        },
    }


def sample_studio_view(
    texture_dir: str | Path,
    rng: random.Random,
    size: int = 256,
    mode: str = "raytrace",
    quality: str = "draft",
    jitter: float = 0.18,
) -> dict[str, Any]:
    """Sample a randomized camera preset, mood, and gentle jitter for streaming."""
    preset = rng.choice(tuple(STUDIO_CAMERAS.keys()))
    mood = rng.choice(tuple(STUDIO_MOODS.keys()))
    seed = rng.randint(1, 999999)
    return build_studio_room(
        camera_preset=preset,
        mood=mood,
        texture_dir=texture_dir,
        size=size,
        mode=mode,
        quality=quality,
        seed=seed,
        jitter=jitter,
    )

#!/usr/bin/env python3
"""Master Chinese + native 3D scene builders, correlated drift, and counterfactual pairs.

Produces deterministic scene specs strictly matching ``ude-scene3d``
``#[serde(deny_unknown_fields)]`` schemas and ``ude_synth.py`` MCP tool
field mappings (``text_add`` uses ``size``/``color``/``weight``;
``effect_add`` uses ``layer_id``).
"""

from __future__ import annotations

import copy
import math
import os
import platform
from pathlib import Path
from typing import Any, Callable

# ---------------------------------------------------------------------------
# Strict ude-scene3d #[serde(deny_unknown_fields)] key whitelists
# ---------------------------------------------------------------------------

SCENE3D_KEYS = frozenset({
    "camera",
    "light",
    "objects",
    "background",
    "render",
    "environment",
})
CAMERA_KEYS = frozenset({
    "position",
    "target",
    "up",
    "fov",
    "near",
    "far",
    "keyframes",
})
LIGHT_KEYS = frozenset({
    "direction",
    "color",
    "intensity",
    "ambient",
    "radius",
    "shadow_samples",
})
ENVIRONMENT_KEYS = frozenset({
    "intensity",
    "rotation",
    "sky",
    "horizon",
    "ground",
    "hdri",
})
RENDER_SETTINGS_KEYS = frozenset({
    "mode",
    "samples",
    "bounces",
    "scope",
    "selected_objects",
    "context",
    "quality",
    "allow_global_pathtrace",
})
OBJECT_KEYS = frozenset({
    "shape",
    "position",
    "rotation",
    "size",
    "color",
    "reflectivity",
    "emissive",
    "material",
    "material_graph",
})
MATERIAL_SPEC_KEYS = frozenset({
    "base_color",
    "roughness",
    "metalness",
    "specular",
    "ior",
    "transmission",
    "emissive",
    "opacity",
})

VALID_RENDER_MODES = frozenset({"raster", "raytrace", "pathtrace"})
VALID_RENDER_QUALITIES = frozenset({"draft", "preview", "hero", "custom"})
VALID_SHAPES = frozenset({"box", "sphere", "plane"})

DRIFT_TRAJECTORIES = (
    "fade_soft",
    "chiaroscuro",
    "warm_shift",
    "cool_shift",
    "light_sweep",
)
COUNTERFACTUAL_KINDS = (
    "light_focus_swap",
    "chroma_accent_swap",
    "grain_invariance",
)

MIN_ENV_INTENSITY = 0.45


# ---------------------------------------------------------------------------
# System CJK font probing (no hardcoded user or drive paths)
# ---------------------------------------------------------------------------


def pick_cjk_font() -> str:
    """Dynamically probe common system CJK fonts without hardcoding user/drive paths.

    Returns a clean font family name string suitable for ``text_add``.
    """
    system = platform.system().lower()
    if system == "windows":
        windir = os.environ.get("WINDIR") or os.environ.get("SystemRoot")
        if windir:
            fonts_dir = Path(windir) / "Fonts"
            candidates = (
                ("msyhbd.ttc", "Microsoft YaHei"),
                ("msyh.ttc", "Microsoft YaHei"),
                ("Dengb.ttf", "DengXian"),
                ("Deng.ttf", "DengXian"),
                ("simhei.ttf", "SimHei"),
                ("simsun.ttc", "SimSun"),
                ("NotoSansCJK-Regular.ttc", "Noto Sans CJK SC"),
            )
            for filename, family in candidates:
                if (fonts_dir / filename).is_file():
                    return family
        return "Microsoft YaHei"

    if system == "darwin":
        search_dirs = (Path("/System/Library/Fonts"), Path("/Library/Fonts"))
        candidates = (
            ("PingFang.ttc", "PingFang SC"),
            ("Hiragino Sans GB.ttc", "Hiragino Sans GB"),
            ("STHeiti Medium.ttc", "STHeiti"),
            ("Songti.ttc", "Songti SC"),
        )
        for d in search_dirs:
            for filename, family in candidates:
                if (d / filename).is_file():
                    return family
        return "PingFang SC"

    linux_dirs = (
        Path("/usr/share/fonts"),
        Path("/usr/local/share/fonts"),
    )
    linux_candidates = (
        ("NotoSansCJK-Bold.ttc", "Noto Sans CJK SC"),
        ("NotoSansCJK-Regular.ttc", "Noto Sans CJK SC"),
        ("NotoSansSC-Regular.otf", "Noto Sans SC"),
        ("wqy-zenhei.ttc", "WenQuanYi Zen Hei"),
    )
    for root in linux_dirs:
        if not root.is_dir():
            continue
        for filename, family in linux_candidates:
            try:
                if next(root.rglob(filename), None) is not None:
                    return family
            except OSError:
                continue
    return "Noto Sans CJK SC"


# ---------------------------------------------------------------------------
# Color & math helpers
# ---------------------------------------------------------------------------


def _hex_to_rgb01(color: str) -> tuple[float, float, float]:
    s = color.strip().lstrip("#")
    if len(s) < 6:
        raise ValueError(f"Expected #RRGGBB hex color, got {color!r}")
    return (
        int(s[0:2], 16) / 255.0,
        int(s[2:4], 16) / 255.0,
        int(s[4:6], 16) / 255.0,
    )


def _rgb01_to_hex(rgb: tuple[float, float, float]) -> str:
    r, g, b = (max(0, min(255, int(round(c * 255.0)))) for c in rgb)
    return f"#{r:02X}{g:02X}{b:02X}"


def _lerp_hex(c_a: str, c_b: str, t: float) -> str:
    t = max(0.0, min(1.0, float(t)))
    ra, ga, ba = _hex_to_rgb01(c_a)
    rb, gb, bb = _hex_to_rgb01(c_b)
    return _rgb01_to_hex((
        ra + (rb - ra) * t,
        ga + (gb - ga) * t,
        ba + (bb - ba) * t,
    ))


def _clamp01(v: float) -> float:
    return max(0.0, min(1.0, float(v)))


def _norm_vec3(v: list[float]) -> list[float]:
    n = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if n < 1e-8:
        return [0.0, 1.0, 0.0]
    return [round(v[0] / n, 4), round(v[1] / n, 4), round(v[2] / n, 4)]


def _make_render_settings(
    mode: str = "raster",
    quality: str = "draft",
    samples: int | None = None,
    bounces: int | None = None,
    allow_global_pathtrace: bool | None = None,
) -> dict[str, Any]:
    if mode not in VALID_RENDER_MODES:
        raise ValueError(f"Invalid render mode {mode!r}; expected one of {sorted(VALID_RENDER_MODES)}")
    if quality not in VALID_RENDER_QUALITIES:
        raise ValueError(
            f"Invalid render quality {quality!r}; expected one of {sorted(VALID_RENDER_QUALITIES)}"
        )
    if samples is None:
        if mode == "raster":
            samples = 1
        elif quality == "draft":
            samples = 2 if mode == "raytrace" else 4
        elif quality == "preview":
            samples = 4 if mode == "raytrace" else 8
        else:
            samples = 8 if mode == "raytrace" else 16
    if bounces is None:
        bounces = 1 if mode == "raster" else (2 if quality == "draft" else 3)
    if allow_global_pathtrace is None:
        allow_global_pathtrace = mode == "pathtrace"
    return {
        "mode": mode,
        "samples": int(samples),
        "bounces": int(bounces),
        "scope": "global",
        "selected_objects": [],
        "context": "master_scene",
        "quality": quality,
        "allow_global_pathtrace": bool(allow_global_pathtrace),
    }


def _make_material(
    base_color: str,
    roughness: float = 0.45,
    metalness: float = 0.0,
    specular: float = 0.5,
    ior: float = 1.45,
    transmission: float = 0.0,
    emissive: float = 0.0,
    opacity: float = 1.0,
) -> dict[str, Any]:
    return {
        "base_color": base_color,
        "roughness": round(_clamp01(roughness), 4),
        "metalness": round(_clamp01(metalness), 4),
        "specular": round(_clamp01(specular), 4),
        "ior": round(float(ior), 4),
        "transmission": round(_clamp01(transmission), 4),
        "emissive": round(max(0.0, float(emissive)), 4),
        "opacity": round(_clamp01(opacity), 4),
    }


def _bbox_norm(x: float, y: float, w: float, h: float, size: float) -> list[float]:
    nx = _clamp01(x / size)
    ny = _clamp01(y / size)
    nw = _clamp01(min(w / size, 1.0 - nx))
    nh = _clamp01(min(h / size, 1.0 - ny))
    return [round(nx, 4), round(ny, 4), round(nw, 4), round(nh, 4)]


# ---------------------------------------------------------------------------
# Strict schema validator
# ---------------------------------------------------------------------------


def validate_scene3d_schema(scene: dict[str, Any]) -> None:
    """Assert strict ``ude-scene3d`` ``#[serde(deny_unknown_fields)]`` compliance."""
    extra = set(scene.keys()) - SCENE3D_KEYS
    if extra:
        raise ValueError(f"Unknown Scene3d keys: {sorted(extra)}")

    cam = scene.get("camera")
    if not isinstance(cam, dict):
        raise ValueError("Scene3d.camera must be a dict")
    extra_cam = set(cam.keys()) - CAMERA_KEYS
    if extra_cam:
        raise ValueError(f"Unknown Camera keys: {sorted(extra_cam)}")

    light = scene.get("light")
    if not isinstance(light, dict):
        raise ValueError("Scene3d.light must be a dict")
    extra_light = set(light.keys()) - LIGHT_KEYS
    if extra_light:
        raise ValueError(f"Unknown Light keys: {sorted(extra_light)}")

    env = scene.get("environment")
    if not isinstance(env, dict):
        raise ValueError("Scene3d.environment must be a dict")
    extra_env = set(env.keys()) - ENVIRONMENT_KEYS
    if extra_env:
        raise ValueError(f"Unknown Environment keys: {sorted(extra_env)}")
    if float(env.get("intensity", 0.0)) < MIN_ENV_INTENSITY:
        raise ValueError(
            f"Environment.intensity must be >= {MIN_ENV_INTENSITY}, got {env.get('intensity')}"
        )

    render = scene.get("render")
    if not isinstance(render, dict):
        raise ValueError("Scene3d.render must be a dict")
    extra_render = set(render.keys()) - RENDER_SETTINGS_KEYS
    if extra_render:
        raise ValueError(f"Unknown RenderSettings keys: {sorted(extra_render)}")
    if render.get("mode") not in VALID_RENDER_MODES:
        raise ValueError(f"Invalid render.mode: {render.get('mode')!r}")
    if render.get("quality") not in VALID_RENDER_QUALITIES:
        raise ValueError(f"Invalid render.quality: {render.get('quality')!r}")

    objects = scene.get("objects")
    if not isinstance(objects, list) or not objects:
        raise ValueError("Scene3d.objects must be a non-empty list")
    for idx, obj in enumerate(objects):
        if not isinstance(obj, dict):
            raise ValueError(f"Scene3d.objects[{idx}] must be a dict")
        extra_obj = set(obj.keys()) - OBJECT_KEYS
        if extra_obj:
            raise ValueError(f"Unknown Object[{idx}] keys: {sorted(extra_obj)}")
        shape = obj.get("shape")
        if shape not in VALID_SHAPES:
            raise ValueError(f"Object[{idx}].shape invalid: {shape!r}")
        sz = obj.get("size")
        if not isinstance(sz, list) or len(sz) != 3:
            raise ValueError(f"Object[{idx}].size must be a 3-element list")
        if shape == "sphere":
            if not (abs(sz[0] - sz[1]) < 1e-4 and abs(sz[1] - sz[2]) < 1e-4 and sz[0] > 0):
                raise ValueError(f"Sphere[{idx}].size must be [2r, 2r, 2r], got {sz}")
        elif shape == "plane":
            if abs(sz[1]) > 1e-6:
                raise ValueError(f"Plane[{idx}].size must be [x, 0, z], got {sz}")
        mat = obj.get("material")
        if mat is not None:
            if not isinstance(mat, dict):
                raise ValueError(f"Object[{idx}].material must be a dict or None")
            extra_mat = set(mat.keys()) - MATERIAL_SPEC_KEYS
            if extra_mat:
                raise ValueError(f"Unknown MaterialSpec[{idx}] keys: {sorted(extra_mat)}")


# ---------------------------------------------------------------------------
# Master Scene 1: High-complexity Chinese + native 3D Tech Poster
# ---------------------------------------------------------------------------


def build_tech_3d_poster(
    size: int = 256,
    mode: str = "raster",
    quality: str = "draft",
    samples: int | None = None,
    bounces: int | None = None,
    film_grain: bool = False,
    font: str | None = None,
    accent_color: str = "#00E5FF",
    spec_id: str = "tech_3d_poster",
    pair_id: str | None = None,
    variant: str = "base",
) -> dict[str, Any]:
    """Build a Chinese + native 3D tech poster scene spec."""
    cjk_font = font or pick_cjk_font()
    s = float(size)
    sphere_r = 0.72

    scene3d: dict[str, Any] = {
        "camera": {
            "position": [0.0, 1.35, 4.15],
            "target": [0.0, 0.35, 0.0],
            "up": [0.0, 1.0, 0.0],
            "fov": 42.0,
            "near": 0.1,
            "far": 100.0,
            "keyframes": [],
        },
        "light": {
            "direction": _norm_vec3([0.65, 0.85, 0.45]),
            "color": "#FFF6E8",
            "intensity": 2.1,
            "ambient": 0.32,
            "radius": 0.4,
            "shadow_samples": 4,
        },
        "objects": [
            {
                "shape": "sphere",
                "position": [0.0, 0.78, 0.0],
                "rotation": [0.0, 0.0, 0.0],
                "size": [round(2.0 * sphere_r, 4)] * 3,
                "color": "#DCE3EC",
                "reflectivity": 0.88,
                "emissive": 0.0,
                "material": _make_material(
                    base_color="#DCE3EC",
                    roughness=0.14,
                    metalness=0.92,
                    specular=0.95,
                    ior=1.5,
                    transmission=0.0,
                    emissive=0.0,
                    opacity=1.0,
                ),
                "material_graph": None,
            },
            {
                "shape": "box",
                "position": [0.0, -0.18, 0.0],
                "rotation": [0.0, 0.2, 0.0],
                "size": [1.85, 0.48, 1.85],
                "color": "#202736",
                "reflectivity": 0.25,
                "emissive": 0.0,
                "material": _make_material(
                    base_color="#202736",
                    roughness=0.42,
                    metalness=0.25,
                    specular=0.55,
                ),
                "material_graph": None,
            },
            {
                "shape": "plane",
                "position": [0.0, -0.42, 0.0],
                "rotation": [0.0, 0.0, 0.0],
                "size": [14.0, 0.0, 14.0],
                "color": "#131822",
                "reflectivity": 0.35,
                "emissive": 0.0,
                "material": _make_material(
                    base_color="#131822",
                    roughness=0.58,
                    metalness=0.18,
                    specular=0.4,
                ),
                "material_graph": None,
            },
        ],
        "background": "#0E131B",
        "render": _make_render_settings(mode=mode, quality=quality, samples=samples, bounces=bounces),
        "environment": {
            "intensity": 0.68,
            "rotation": 0.25,
            "sky": "#2F4E73",
            "horizon": "#6E85A3",
            "ground": "#1B212E",
            "hdri": None,
        },
    }
    validate_scene3d_schema(scene3d)

    card_x = int(round(s * 0.06))
    card_y = int(round(s * 0.64))
    card_w = int(round(s * 0.88))
    card_h = int(round(s * 0.28))

    badge_x = card_x + int(round(card_w * 0.05))
    badge_y = card_y + int(round(card_h * 0.16))
    badge_w = max(20, int(round(card_w * 0.18)))
    badge_h = max(8, int(round(card_h * 0.20)))

    title_size = max(14, int(round(s * 0.105)))
    title_x = badge_x
    title_y = badge_y + badge_h + max(4, int(round(card_h * 0.08)))
    title_w = int(round(card_w * 0.86))
    title_h = max(title_size + 6, int(round(card_h * 0.44)))

    meta_size = max(9, int(round(s * 0.042)))
    meta_x = card_x + int(round(card_w * 0.54))
    meta_y = badge_y
    meta_w = int(round(card_w * 0.40))
    meta_h = max(meta_size + 6, int(round(card_h * 0.26)))

    guide_points = [
        [0.10, 0.18],
        [0.34, 0.18],
        [0.44, 0.28],
        [0.56, 0.28],
    ]

    layers: list[dict[str, Any]] = [
        {
            "id": "scene3d_hero",
            "type": "scene3d",
            "tool": "scene3d_layer_add",
            "x": 0,
            "y": 0,
            "w": size,
            "h": size,
            "scene": scene3d,
        },
        {
            "id": "guide_path",
            "type": "path",
            "tool": "path_add",
            "points": guide_points,
            "stroke": accent_color,
            "stroke_width": 2.0,
            "closed": False,
        },
        {
            "id": "card",
            "type": "rect",
            "tool": "layer_add",
            "x": card_x,
            "y": card_y,
            "w": card_w,
            "h": card_h,
            "fill": "#1A2230",
        },
        {
            "id": "badge",
            "type": "rect",
            "tool": "layer_add",
            "x": badge_x,
            "y": badge_y,
            "w": badge_w,
            "h": badge_h,
            "fill": accent_color,
        },
        {
            "id": "title",
            "type": "text",
            "tool": "text_add",
            "x": title_x,
            "y": title_y,
            "w": title_w,
            "h": title_h,
            "text": "光追核心",
            "font": cjk_font,
            "size": title_size,
            "color": "#F4F7FC",
            "weight": 700,
        },
        {
            "id": "meta",
            "type": "text",
            "tool": "text_add",
            "x": meta_x,
            "y": meta_y,
            "w": meta_w,
            "h": meta_h,
            "text": "第四期 · 2026",
            "font": cjk_font,
            "size": meta_size,
            "color": "#9BA8BC",
            "weight": 400,
        },
    ]

    effects: list[dict[str, Any]] = [
        {
            "layer_id": "card",
            "type": "dropShadow",
            "dx": 0,
            "dy": 8,
            "blur": 18,
            "color": "#00000088",
        }
    ]
    filters: list[dict[str, Any]] = []
    if film_grain:
        filters.append({"type": "filmGrain", "amount": 0.08, "scale": 1.5})

    regions_gt = [
        {
            "id": "scene3d_hero",
            "bbox": _bbox_norm(s * 0.25, s * 0.14, s * 0.50, s * 0.46, s),
            "rank": 0,
            "driver": "L",
        },
        {
            "id": "title",
            "bbox": _bbox_norm(title_x, title_y, title_w, title_h, s),
            "rank": 1,
            "driver": "L",
        },
        {
            "id": "badge",
            "bbox": _bbox_norm(badge_x, badge_y, badge_w, badge_h, s),
            "rank": 2,
            "driver": "C",
        },
        {
            "id": "meta",
            "bbox": _bbox_norm(meta_x, meta_y, meta_w, meta_h, s),
            "rank": 3,
            "driver": "L",
        },
    ]

    return {
        "id": spec_id,
        "family": "master_tech_3d_poster",
        "stage": "master3d",
        "pair_id": pair_id,
        "variant": variant,
        "canvas": {"width": size, "height": size, "background": "#0E131B"},
        "layers": layers,
        "effects": effects,
        "filters": filters,
        "mountain": None,
        "gt": {
            "expected_first": "scene3d_hero",
            "expected_order": ["scene3d_hero", "title", "badge", "meta"],
            "expected_driver": "L",
            "expect_hijack": None,
        },
        "regions_gt": regions_gt,
    }


# ---------------------------------------------------------------------------
# Master Scene 2: Cinematic Vertical Chinese + Monolith & Glowing Sphere
# ---------------------------------------------------------------------------


def build_cinematic_vertical_cn(
    size: int = 256,
    mode: str = "raster",
    quality: str = "draft",
    samples: int | None = None,
    bounces: int | None = None,
    film_grain: bool = False,
    font: str | None = None,
    glow_color: str = "#FF7A2F",
    spec_id: str = "cinematic_vertical_cn",
    pair_id: str | None = None,
    variant: str = "base",
) -> dict[str, Any]:
    """Build a monolith 3D scene + glowing sphere + vertical Chinese typography spec."""
    cjk_font = font or pick_cjk_font()
    s = float(size)
    orb_r = 0.42

    scene3d: dict[str, Any] = {
        "camera": {
            "position": [-0.35, 1.15, 4.65],
            "target": [0.0, 0.72, 0.0],
            "up": [0.0, 1.0, 0.0],
            "fov": 38.0,
            "near": 0.1,
            "far": 100.0,
            "keyframes": [],
        },
        "light": {
            "direction": _norm_vec3([-0.7, 0.65, 0.5]),
            "color": "#FFDCC0",
            "intensity": 1.85,
            "ambient": 0.24,
            "radius": 0.55,
            "shadow_samples": 4,
        },
        "objects": [
            {
                "shape": "box",
                "position": [-0.48, 0.85, -0.25],
                "rotation": [0.0, 0.28, 0.0],
                "size": [0.85, 2.55, 0.55],
                "color": "#1E232E",
                "reflectivity": 0.32,
                "emissive": 0.0,
                "material": _make_material(
                    base_color="#1E232E",
                    roughness=0.35,
                    metalness=0.45,
                    specular=0.65,
                ),
                "material_graph": None,
            },
            {
                "shape": "sphere",
                "position": [0.62, 0.92, 0.48],
                "rotation": [0.0, 0.0, 0.0],
                "size": [round(2.0 * orb_r, 4)] * 3,
                "color": glow_color,
                "reflectivity": 0.15,
                "emissive": 2.4,
                "material": _make_material(
                    base_color=glow_color,
                    roughness=0.2,
                    metalness=0.05,
                    specular=0.5,
                    emissive=2.4,
                ),
                "material_graph": None,
            },
            {
                "shape": "plane",
                "position": [0.0, -0.42, 0.0],
                "rotation": [0.0, 0.0, 0.0],
                "size": [16.0, 0.0, 16.0],
                "color": "#11141C",
                "reflectivity": 0.42,
                "emissive": 0.0,
                "material": _make_material(
                    base_color="#11141C",
                    roughness=0.48,
                    metalness=0.22,
                    specular=0.5,
                ),
                "material_graph": None,
            },
        ],
        "background": "#0B0D12",
        "render": _make_render_settings(mode=mode, quality=quality, samples=samples, bounces=bounces),
        "environment": {
            "intensity": 0.56,
            "rotation": -0.35,
            "sky": "#26324A",
            "horizon": "#584449",
            "ground": "#14161D",
            "hdri": None,
        },
    }
    validate_scene3d_schema(scene3d)

    # Vertical Chinese title column along the right side.
    col_size = max(14, int(round(s * 0.10)))
    col_x = int(round(s * 0.78))
    col_y = int(round(s * 0.12))
    col_w = int(round(s * 0.16))
    col_h = int(round(s * 0.62))

    meta_size = max(9, int(round(s * 0.042)))
    meta_x = int(round(s * 0.07))
    meta_y = int(round(s * 0.85))
    meta_w = int(round(s * 0.58))
    meta_h = max(meta_size + 6, int(round(s * 0.10)))

    guide_points = [
        [0.74, 0.14],
        [0.74, 0.72],
    ]

    layers: list[dict[str, Any]] = [
        {
            "id": "scene3d_monolith",
            "type": "scene3d",
            "tool": "scene3d_layer_add",
            "x": 0,
            "y": 0,
            "w": size,
            "h": size,
            "scene": scene3d,
        },
        {
            "id": "vertical_rule",
            "type": "path",
            "tool": "path_add",
            "points": guide_points,
            "stroke": glow_color,
            "stroke_width": 1.5,
            "closed": False,
        },
        {
            "id": "title_vertical",
            "type": "text",
            "tool": "text_add",
            "x": col_x,
            "y": col_y,
            "w": col_w,
            "h": col_h,
            "text": "星\n河\n入\n梦",
            "font": cjk_font,
            "size": col_size,
            "color": "#F5EFE6",
            "weight": 700,
        },
        {
            "id": "meta",
            "type": "text",
            "tool": "text_add",
            "x": meta_x,
            "y": meta_y,
            "w": meta_w,
            "h": meta_h,
            "text": "序章 · 寂静纪元",
            "font": cjk_font,
            "size": meta_size,
            "color": "#A39B91",
            "weight": 400,
        },
    ]

    effects: list[dict[str, Any]] = [
        {
            "layer_id": "title_vertical",
            "type": "dropShadow",
            "dx": 0,
            "dy": 4,
            "blur": 12,
            "color": "#000000AA",
        }
    ]
    filters: list[dict[str, Any]] = []
    if film_grain:
        filters.append({"type": "filmGrain", "amount": 0.08, "scale": 1.4})

    regions_gt = [
        {
            "id": "scene3d_monolith",
            "bbox": _bbox_norm(s * 0.44, s * 0.24, s * 0.26, s * 0.32, s),
            "rank": 0,
            "driver": "C",
        },
        {
            "id": "title_vertical",
            "bbox": _bbox_norm(col_x, col_y, col_w, col_h, s),
            "rank": 1,
            "driver": "L",
        },
        {
            "id": "meta",
            "bbox": _bbox_norm(meta_x, meta_y, meta_w, meta_h, s),
            "rank": 2,
            "driver": "L",
        },
    ]

    return {
        "id": spec_id,
        "family": "master_cinematic_vertical_cn",
        "stage": "master3d",
        "pair_id": pair_id,
        "variant": variant,
        "canvas": {"width": size, "height": size, "background": "#0B0D12"},
        "layers": layers,
        "effects": effects,
        "filters": filters,
        "mountain": None,
        "gt": {
            "expected_first": "scene3d_monolith",
            "expected_order": ["scene3d_monolith", "title_vertical", "meta"],
            "expected_driver": "C",
            "expect_hijack": None,
        },
        "regions_gt": regions_gt,
    }


# ---------------------------------------------------------------------------
# Correlated Drift Trajectories (5 trajectories)
# ---------------------------------------------------------------------------


def _get_scene3d_layer(spec: dict[str, Any]) -> dict[str, Any]:
    for layer in spec.get("layers", []):
        if layer.get("type") == "scene3d" or "scene" in layer:
            return layer
    raise ValueError(f"Spec {spec.get('id')!r} has no scene3d layer")


def _apply_drift_step(spec: dict[str, Any], trajectory: str, t: float) -> dict[str, Any]:
    out = copy.deepcopy(spec)
    s3d = _get_scene3d_layer(out)["scene"]
    light = s3d["light"]
    env = s3d["environment"]
    t = _clamp01(t)

    if trajectory == "fade_soft":
        light["intensity"] = round(max(0.55, light["intensity"] * (1.0 - 0.55 * t)), 4)
        light["ambient"] = round(min(0.85, light["ambient"] + 0.35 * t), 4)
        env["intensity"] = round(max(MIN_ENV_INTENSITY, env["intensity"] + 0.28 * t), 4)
        env["sky"] = _lerp_hex(env["sky"], "#9AA4B2", 0.55 * t)
        env["horizon"] = _lerp_hex(env["horizon"], "#C2C9D2", 0.55 * t)
        s3d["background"] = _lerp_hex(s3d["background"], "#303640", 0.6 * t)
        out["canvas"]["background"] = s3d["background"]
    elif trajectory == "chiaroscuro":
        light["intensity"] = round(light["intensity"] * (1.0 + 0.95 * t), 4)
        light["ambient"] = round(max(0.06, light["ambient"] * (1.0 - 0.72 * t)), 4)
        light["radius"] = round(max(0.08, light["radius"] * (1.0 - 0.65 * t)), 4)
        env["intensity"] = round(max(MIN_ENV_INTENSITY, env["intensity"] * (1.0 - 0.35 * t)), 4)
        s3d["background"] = _lerp_hex(s3d["background"], "#040507", 0.75 * t)
        out["canvas"]["background"] = s3d["background"]
    elif trajectory == "warm_shift":
        light["color"] = _lerp_hex(light["color"], "#FF9D4D", 0.85 * t)
        env["sky"] = _lerp_hex(env["sky"], "#7A4A36", 0.75 * t)
        env["horizon"] = _lerp_hex(env["horizon"], "#E69E68", 0.8 * t)
        env["ground"] = _lerp_hex(env["ground"], "#2D1E18", 0.6 * t)
        env["intensity"] = round(max(MIN_ENV_INTENSITY, env["intensity"]), 4)
        for layer in out["layers"]:
            if layer.get("id") in ("badge", "guide_path", "vertical_rule"):
                key = "fill" if "fill" in layer else "stroke"
                layer[key] = _lerp_hex(layer[key], "#FF7B2E", 0.8 * t)
    elif trajectory == "cool_shift":
        light["color"] = _lerp_hex(light["color"], "#8FD8FF", 0.85 * t)
        env["sky"] = _lerp_hex(env["sky"], "#1E4D7B", 0.75 * t)
        env["horizon"] = _lerp_hex(env["horizon"], "#69C5E8", 0.8 * t)
        env["ground"] = _lerp_hex(env["ground"], "#101B29", 0.6 * t)
        env["intensity"] = round(max(MIN_ENV_INTENSITY, env["intensity"]), 4)
        for layer in out["layers"]:
            if layer.get("id") in ("badge", "guide_path", "vertical_rule"):
                key = "fill" if "fill" in layer else "stroke"
                layer[key] = _lerp_hex(layer[key], "#00D4FF", 0.8 * t)
    elif trajectory == "light_sweep":
        angle = -1.2 + 2.4 * t
        light["direction"] = _norm_vec3([math.sin(angle), 0.72, math.cos(angle) * 0.65])
        env["rotation"] = round(env["rotation"] + 1.8 * t, 4)
        env["intensity"] = round(max(MIN_ENV_INTENSITY, env["intensity"]), 4)
    else:
        raise ValueError(
            f"Unknown drift trajectory {trajectory!r}; expected one of {DRIFT_TRAJECTORIES}"
        )

    validate_scene3d_schema(s3d)
    out["id"] = f"{spec['id']}_{trajectory}_{int(round(t * 100)):03d}"
    out["variant"] = f"{trajectory}_{t:.2f}"
    out["drift_meta"] = {"trajectory": trajectory, "t": round(t, 4)}
    return out


def generate_correlated_drift(
    base_scene_fn: Callable[..., dict[str, Any]] = build_tech_3d_poster,
    trajectory: str | None = None,
    steps: int = 3,
    size: int = 256,
    mode: str = "raster",
    quality: str = "draft",
    font: str | None = None,
) -> list[dict[str, Any]] | dict[str, list[dict[str, Any]]]:
    """Generate correlated drift trajectories over a master 3D scene.

    If ``trajectory`` is provided, returns a list of ``steps`` drifted specs.
    If ``trajectory`` is ``None``, returns a dict mapping all 5 trajectory names
    to their lists of drifted specs.
    """
    if steps < 1:
        raise ValueError("steps must be >= 1")
    base = base_scene_fn(size=size, mode=mode, quality=quality, font=font)
    ts = [1.0] if steps == 1 else [float(i + 1) / float(steps) for i in range(steps)]

    if trajectory is not None:
        if trajectory not in DRIFT_TRAJECTORIES:
            raise ValueError(
                f"Unknown drift trajectory {trajectory!r}; expected one of {DRIFT_TRAJECTORIES}"
            )
        return [_apply_drift_step(base, trajectory, t) for t in ts]

    return {
        traj: [_apply_drift_step(base, traj, t) for t in ts]
        for traj in DRIFT_TRAJECTORIES
    }


# ---------------------------------------------------------------------------
# Counterfactual Pairs (3 kinds)
# ---------------------------------------------------------------------------


def generate_counterfactual_pair(
    kind: str = "light_focus_swap",
    base_scene_fn: Callable[..., dict[str, Any]] = build_tech_3d_poster,
    size: int = 256,
    mode: str = "raster",
    quality: str = "draft",
    font: str | None = None,
    pair_idx: int = 0,
) -> dict[str, Any]:
    """Generate a deterministic counterfactual scene pair ``(a, b)`` with target metadata."""
    if kind not in COUNTERFACTUAL_KINDS:
        raise ValueError(
            f"Unknown counterfactual kind {kind!r}; expected one of {COUNTERFACTUAL_KINDS}"
        )

    pair_id = f"cf_{kind}_{pair_idx:03d}"
    spec_a = base_scene_fn(
        size=size,
        mode=mode,
        quality=quality,
        font=font,
        spec_id=f"{pair_id}_a",
        pair_id=pair_id,
        variant="a",
    )
    spec_b = copy.deepcopy(spec_a)
    spec_b["id"] = f"{pair_id}_b"
    spec_b["variant"] = "b"

    s3d_a = _get_scene3d_layer(spec_a)["scene"]
    s3d_b = _get_scene3d_layer(spec_b)["scene"]

    if kind == "light_focus_swap":
        dir_a = _norm_vec3([-0.82, 0.72, 0.35])
        dir_b = _norm_vec3([0.82, 0.72, 0.35])
        s3d_a["light"]["direction"] = dir_a
        s3d_a["light"]["intensity"] = 2.6
        s3d_b["light"]["direction"] = dir_b
        s3d_b["light"]["intensity"] = 2.6
        expected_shift = "shift"
        expected_direction = "left_to_right"
        target_metric = "horizontal_centroid_shift"
        details: dict[str, Any] = {"light_dir_a": dir_a, "light_dir_b": dir_b}
    elif kind == "chroma_accent_swap":
        accent_a = "#7C8798"
        accent_b = "#FF3B1F"
        for layer in spec_a["layers"]:
            if layer.get("id") in ("badge", "guide_path", "vertical_rule"):
                key = "fill" if "fill" in layer else "stroke"
                layer[key] = accent_a
        for layer in spec_b["layers"]:
            if layer.get("id") in ("badge", "guide_path", "vertical_rule"):
                key = "fill" if "fill" in layer else "stroke"
                layer[key] = accent_b
        for obj in s3d_b["objects"]:
            if obj.get("shape") == "sphere":
                if float(obj.get("emissive", 0.0)) > 0.0:
                    obj["color"] = "#00E5FF"
                    if obj.get("material"):
                        obj["material"]["base_color"] = "#00E5FF"
                else:
                    obj["color"] = "#E8EEF5"
        expected_shift = "shift"
        expected_direction = "neutral_to_chroma_accent"
        target_metric = "chroma_attention_increase"
        details = {"accent_a": accent_a, "accent_b": accent_b}
    else:  # grain_invariance
        spec_a["filters"] = []
        spec_b["filters"] = [{"type": "filmGrain", "amount": 0.08, "scale": 1.5}]
        expected_shift = "invariant"
        expected_direction = "invariant"
        target_metric = "symmetric_kl_invariance"
        details = {"grain_amount": 0.08, "grain_scale": 1.5}

    validate_scene3d_schema(s3d_a)
    validate_scene3d_schema(s3d_b)

    return {
        "kind": kind,
        "pair_id": pair_id,
        "a": spec_a,
        "b": spec_b,
        "expected_shift": expected_shift,
        "expected_direction": expected_direction,
        "target_metric": target_metric,
        "metadata": details,
    }


# ---------------------------------------------------------------------------
# MCP tool dispatch helper (matches ude_synth.py exact field conventions)
# ---------------------------------------------------------------------------


def apply_scene_to_mcp(client: Any, spec: dict[str, Any]) -> None:
    """Create a document and submit all layers/effects/filters of ``spec`` via ``McpClient``."""
    canvas = spec["canvas"]
    client.call_tool(
        "doc_create",
        {
            "width": int(canvas["width"]),
            "height": int(canvas["height"]),
            "background": canvas["background"],
        },
    )
    for layer in spec.get("layers", []):
        tool = layer.get("tool")
        if tool == "scene3d_layer_add" or layer.get("type") == "scene3d":
            args = {
                "id": layer["id"],
                "x": layer["x"],
                "y": layer["y"],
                "w": layer["w"],
                "h": layer["h"],
                "scene": layer["scene"],
            }
            client.call_tool("scene3d_layer_add", args)
        elif tool == "path_add" or layer.get("type") == "path":
            args = {
                "id": layer["id"],
                "x": float(layer.get("x", 0.0)),
                "y": float(layer.get("y", 0.0)),
                "w": float(layer.get("w", canvas["width"])),
                "h": float(layer.get("h", canvas["height"])),
                "points": layer["points"],
                "stroke": layer.get("stroke", "#FFFFFF"),
                "width": float(layer.get("width", layer.get("stroke_width", 2.0))),
                "closed": bool(layer.get("closed", False)),
            }
            client.call_tool("path_add", args)
        elif tool == "text_add" or layer.get("type") == "text" or "text" in layer:
            args = {
                "id": layer["id"],
                "x": layer["x"],
                "y": layer["y"],
                "w": layer["w"],
                "h": layer["h"],
                "text": layer["text"],
                "size": layer["size"],
                "color": layer["color"],
                "font": layer.get("font", pick_cjk_font()),
                "weight": int(layer.get("weight", 400)),
            }
            client.call_tool("text_add", args)
        else:
            args = {
                "id": layer["id"],
                "x": layer["x"],
                "y": layer["y"],
                "w": layer["w"],
                "h": layer["h"],
                "fill": layer["fill"],
            }
            client.call_tool("layer_add", args)

    for eff in spec.get("effects", []):
        eff_args = dict(eff)
        if "layer" in eff_args and "layer_id" not in eff_args:
            eff_args["layer_id"] = eff_args.pop("layer")
        client.call_tool("effect_add", eff_args)

    for flt in spec.get("filters", []):
        client.call_tool("filter_add", flt)

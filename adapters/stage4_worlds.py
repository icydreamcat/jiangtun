#!/usr/bin/env python3
"""Differentiated Stage 4 3D + graphic-design curriculum worlds & unified registry.

Provides two additional archetypes complementing ``adapters.studio_room``:
- ``gallery_exhibition`` (Tier 4A): architectural whitespace, directional spotlight,
  sculpture pedestals, and crisp Swiss/Chinese editorial posters (50-75 objects).
- ``night_street_kiosk`` (Tier 4C): dark-mode high-contrast emissive neon Chinese
  signboards, wet reflective asphalt, illuminated vending/UI kiosk (75-110 objects).

Together with ``cozy_studio_room`` (Tier 4B), these form ``STAGE4_ARCHETYPES``
for multi-tier, multi-style zero-disk streaming training.
"""

from __future__ import annotations

import random
import tempfile
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from adapters.master_scenes import (
    MIN_ENV_INTENSITY,
    _make_render_settings,
    _norm_vec3,
    validate_scene3d_schema,
)
from adapters.studio_room import (
    STUDIO_CAMERAS,
    _box_on,
    _sphere_on,
    _textured_graph,
    build_studio_room,
    project_studio_regions,
)
from adapters.studio_textures import STUDIO_MOODS, _load_cjk_pil_font

# ---------------------------------------------------------------------------
# Gallery Exhibition (Tier 4A) moods & cameras
# ---------------------------------------------------------------------------

GALLERY_MOODS: dict[str, dict[str, Any]] = {
    "museum_daylight": {
        "bg": "#E9E6DF",
        "wall": "#F1EFEA",
        "wall_side": "#E6E3DC",
        "floor": "#CFCBC2",
        "ceiling": "#F5F3EE",
        "baffle": "#DCD8CE",
        "pedestal": "#E5E2DB",
        "pedestal_dark": "#3A3D42",
        "bench": "#B58D63",
        "accent_a": "#D63A2F",
        "accent_b": "#1F5EA8",
        "accent_c": "#D69E2E",
        "ink": "#181B20",
        "light_dir": [-0.32, -0.88, -0.35],
        "sun_color": "#FFFBF2",
        "sun_intensity": 1.25,
        "ambient": 0.42,
        "env_intensity": 0.92,
        "env_sky": "#E8EDF5",
        "env_horizon": "#F4F0E8",
        "env_ground": "#ACA89E",
        "spot_emissive": 1.35,
        "poster_emissive": 0.14,
    },
    "warm_spotlight": {
        "bg": "#2B2622",
        "wall": "#DCD4C7",
        "wall_side": "#C8BFB1",
        "floor": "#948A7C",
        "ceiling": "#544C44",
        "baffle": "#6E645A",
        "pedestal": "#C7BEB0",
        "pedestal_dark": "#2C2926",
        "bench": "#8D623C",
        "accent_a": "#E04F33",
        "accent_b": "#2F6B7E",
        "accent_c": "#E8B04B",
        "ink": "#1C1916",
        "light_dir": [-0.42, -0.84, -0.34],
        "sun_color": "#FFD8A8",
        "sun_intensity": 1.40,
        "ambient": 0.26,
        "env_intensity": 0.68,
        "env_sky": "#6D5C4B",
        "env_horizon": "#D6B792",
        "env_ground": "#4F463D",
        "spot_emissive": 1.65,
        "poster_emissive": 0.24,
    },
    "cool_concrete": {
        "bg": "#CBD2DA",
        "wall": "#D4DBE2",
        "wall_side": "#C2CBD4",
        "floor": "#9AA4AF",
        "ceiling": "#DFE5EC",
        "baffle": "#AEB8C4",
        "pedestal": "#C5CDD6",
        "pedestal_dark": "#262D35",
        "bench": "#7C6753",
        "accent_a": "#E63946",
        "accent_b": "#0088B8",
        "accent_c": "#38A169",
        "ink": "#141A22",
        "light_dir": [0.35, -0.86, -0.36],
        "sun_color": "#E6F2FF",
        "sun_intensity": 1.18,
        "ambient": 0.36,
        "env_intensity": 0.85,
        "env_sky": "#C7DCF0",
        "env_horizon": "#DFE7F0",
        "env_ground": "#7B8590",
        "spot_emissive": 1.25,
        "poster_emissive": 0.16,
    },
    "evening_gala": {
        "bg": "#141821",
        "wall": "#313845",
        "wall_side": "#262C37",
        "floor": "#222730",
        "ceiling": "#1A1E26",
        "baffle": "#2A303B",
        "pedestal": "#434B59",
        "pedestal_dark": "#181C23",
        "bench": "#6B4E37",
        "accent_a": "#FF4D4D",
        "accent_b": "#38BDF8",
        "accent_c": "#F5B841",
        "ink": "#10141C",
        "light_dir": [-0.25, -0.92, -0.28],
        "sun_color": "#FFE4BE",
        "sun_intensity": 1.05,
        "ambient": 0.20,
        "env_intensity": 0.55,
        "env_sky": "#26324A",
        "env_horizon": "#5E5248",
        "env_ground": "#1E222A",
        "spot_emissive": 1.85,
        "poster_emissive": 0.48,
    },
}

GALLERY_CAMERAS: dict[str, dict[str, Any]] = {
    "gallery_wide": {
        "position": [0.0, 1.58, 3.05],
        "target": [0.0, 1.38, -2.8],
        "up": [0.0, 1.0, 0.0],
        "fov": 56.0,
        "driver": "whitespace_hierarchy",
    },
    "poster_wall_left": {
        "position": [-1.25, 1.62, 0.95],
        "target": [-2.05, 1.68, -3.2],
        "up": [0.0, 1.0, 0.0],
        "fov": 44.0,
        "driver": "swiss_poster_focal",
    },
    "hero_pedestal_center": {
        "position": [0.35, 1.28, 1.48],
        "target": [0.0, 1.18, -0.85],
        "up": [0.0, 1.0, 0.0],
        "fov": 46.0,
        "driver": "sculpture_specular",
    },
    "triptych_corridor": {
        "position": [-0.65, 1.56, 1.45],
        "target": [3.55, 1.58, -0.65],
        "up": [0.0, 1.0, 0.0],
        "fov": 48.0,
        "driver": "corridor_wayfinding",
    },
    "bench_low_angle": {
        "position": [1.55, 0.62, 2.35],
        "target": [-0.85, 1.45, -2.5],
        "up": [0.0, 1.0, 0.0],
        "fov": 52.0,
        "driver": "low_perspective_balance",
    },
    "corner_overview": {
        "position": [-3.15, 2.65, 2.75],
        "target": [0.65, 1.05, -1.35],
        "up": [0.0, 1.0, 0.0],
        "fov": 58.0,
        "driver": "spatial_negative_space",
    },
}

# ---------------------------------------------------------------------------
# Night Street Kiosk (Tier 4C) moods & cameras
# ---------------------------------------------------------------------------

NIGHT_KIOSK_MOODS: dict[str, dict[str, Any]] = {
    "cyber_cyan_magenta": {
        "bg": "#080B14",
        "asphalt": "#161B24",
        "sidewalk": "#2B303A",
        "facade": "#1C212C",
        "facade_alt": "#242A36",
        "kiosk_body": "#1B2230",
        "neon_a": "#00F0FF",
        "neon_b": "#FF2E93",
        "neon_c": "#FFB830",
        "lantern": "#FFAD5C",
        "light_dir": [-0.30, -0.85, -0.42],
        "sun_color": "#7BA8E8",
        "sun_intensity": 0.42,
        "ambient": 0.16,
        "env_intensity": 0.52,
        "env_sky": "#0E1A33",
        "env_horizon": "#2C1D42",
        "env_ground": "#10141C",
        "sign_emissive": 1.55,
    },
    "tokyo_amber_rain": {
        "bg": "#0B0A10",
        "asphalt": "#18171E",
        "sidewalk": "#2E2B32",
        "facade": "#232028",
        "facade_alt": "#2A2630",
        "kiosk_body": "#262124",
        "neon_a": "#FF7A29",
        "neon_b": "#35D6C6",
        "neon_c": "#FFE066",
        "lantern": "#FF9838",
        "light_dir": [0.28, -0.84, -0.45],
        "sun_color": "#F5B97A",
        "sun_intensity": 0.46,
        "ambient": 0.17,
        "env_intensity": 0.56,
        "env_sky": "#171B2C",
        "env_horizon": "#452E24",
        "env_ground": "#141218",
        "sign_emissive": 1.48,
    },
    "midnight_emerald": {
        "bg": "#060F10",
        "asphalt": "#131C1E",
        "sidewalk": "#253133",
        "facade": "#182326",
        "facade_alt": "#1F2D30",
        "kiosk_body": "#172527",
        "neon_a": "#2EF2A8",
        "neon_b": "#FF5C5C",
        "neon_c": "#66D9FF",
        "lantern": "#FFD078",
        "light_dir": [-0.35, -0.86, -0.36],
        "sun_color": "#7CD4C8",
        "sun_intensity": 0.44,
        "ambient": 0.16,
        "env_intensity": 0.54,
        "env_sky": "#0C2428",
        "env_horizon": "#1C3F3B",
        "env_ground": "#0D1517",
        "sign_emissive": 1.52,
    },
    "dawn_mist": {
        "bg": "#1A2233",
        "asphalt": "#252D3B",
        "sidewalk": "#3B4250",
        "facade": "#2F3747",
        "facade_alt": "#384152",
        "kiosk_body": "#2B3444",
        "neon_a": "#FF6B6B",
        "neon_b": "#4ECDC4",
        "neon_c": "#FFE66D",
        "lantern": "#FFC88A",
        "light_dir": [-0.45, -0.76, -0.45],
        "sun_color": "#E8B8A8",
        "sun_intensity": 0.65,
        "ambient": 0.24,
        "env_intensity": 0.68,
        "env_sky": "#334768",
        "env_horizon": "#846874",
        "env_ground": "#222833",
        "sign_emissive": 1.25,
    },
}

NIGHT_KIOSK_CAMERAS: dict[str, dict[str, Any]] = {
    "street_establishing": {
        "position": [0.15, 1.48, 2.95],
        "target": [-0.05, 1.38, -2.55],
        "up": [0.0, 1.0, 0.0],
        "fov": 56.0,
        "driver": "neon_reflection_hierarchy",
    },
    "kiosk_counter_front": {
        "position": [-0.35, 1.36, 1.25],
        "target": [-0.65, 1.42, -2.55],
        "up": [0.0, 1.0, 0.0],
        "fov": 46.0,
        "driver": "kiosk_menu_focus",
    },
    "neon_sign_upward": {
        "position": [0.45, 0.92, 2.15],
        "target": [-1.85, 2.25, -1.95],
        "up": [0.0, 1.0, 0.0],
        "fov": 50.0,
        "driver": "vertical_neon_signage",
    },
    "vending_and_ui_screen": {
        "position": [-0.15, 1.28, 1.42],
        "target": [2.25, 1.25, -1.15],
        "up": [0.0, 1.0, 0.0],
        "fov": 48.0,
        "driver": "kiosk_ui_and_vending",
    },
    "wet_reflection_low": {
        "position": [-0.55, 0.42, 2.55],
        "target": [0.35, 1.12, -2.45],
        "up": [0.0, 1.0, 0.0],
        "fov": 54.0,
        "driver": "wet_asphalt_specular",
    },
    "alley_diagonal": {
        "position": [2.45, 1.85, 2.55],
        "target": [-1.45, 1.28, -1.75],
        "up": [0.0, 1.0, 0.0],
        "fov": 54.0,
        "driver": "urban_multi_sign_flow",
    },
}

# ---------------------------------------------------------------------------
# Procedural graphic-design texture generators
# ---------------------------------------------------------------------------


def _zone(
    zid: str,
    center: list[float],
    size: list[float],
    *,
    driver: str,
    weight: float,
    emissive: float,
    color: str,
) -> dict[str, Any]:
    return {
        "id": zid,
        "label": zid,
        "aabb_min": [center[0] - size[0] * 0.5, center[1] - size[1] * 0.5, center[2] - size[2] * 0.5],
        "aabb_max": [center[0] + size[0] * 0.5, center[1] + size[1] * 0.5, center[2] + size[2] * 0.5],
        "driver": driver,
        "priority_bias": weight,
        "emissive": emissive,
        "color": color,
    }


def _hex_rgb(hex_color: str) -> tuple[int, int, int]:
    s = hex_color.strip().lstrip("#")
    return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))


def _mix_rgb(a: tuple[int, int, int], b: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    return (
        int(a[0] + (b[0] - a[0]) * t),
        int(a[1] + (b[1] - a[1]) * t),
        int(a[2] + (b[2] - a[2]) * t),
    )


def generate_gallery_textures(
    out_dir: str | Path,
    mood: str = "museum_daylight",
    seed: int = 42,
) -> dict[str, Path]:
    """Generate 7 crisp Swiss/Chinese exhibition textures for ``gallery_exhibition``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pal = GALLERY_MOODS[mood]
    rng = random.Random(f"gallery_tex:{mood}:{seed}")
    acc_a = _hex_rgb(pal["accent_a"])
    acc_b = _hex_rgb(pal["accent_b"])
    acc_c = _hex_rgb(pal["accent_c"])
    ink = _hex_rgb(pal["ink"])
    paper = (246, 243, 236)

    f_xl = _load_cjk_pil_font(44, bold=True)
    f_lg = _load_cjk_pil_font(30, bold=True)
    f_md = _load_cjk_pil_font(20, bold=True)
    f_sm = _load_cjk_pil_font(14, bold=False)

    paths: dict[str, Path] = {}

    # 1. gallery_poster_left: "形色之界 · 2026"
    img = Image.new("RGB", (256, 360), paper)
    d = ImageDraw.Draw(img)
    for gx in range(16, 256, 32):
        d.line([(gx, 16), (gx, 344)], fill=(228, 224, 215), width=1)
    d.rectangle([16, 16, 240, 190], fill=ink)
    d.ellipse([54, 34, 202, 182], fill=acc_a)
    d.rectangle([128, 96, 228, 176], fill=acc_b)
    d.text((22, 206), "形色之界", fill=ink, font=f_xl)
    d.line([(22, 266), (234, 266)], fill=ink, width=3)
    d.text((22, 278), "2026 当代平面与空间展", fill=(70, 74, 82), font=f_sm)
    d.rectangle([22, 312, 92, 334], fill=acc_a)
    d.text((30, 315), "HALL 01", fill=paper, font=f_sm)
    p = out / "gallery_poster_left.png"
    img.save(p)
    paths["gallery_poster_left"] = p

    # 2. gallery_poster_center: "留白法则" minimalist focal centerpiece
    img = Image.new("RGB", (280, 360), (250, 248, 244))
    d = ImageDraw.Draw(img)
    d.rectangle([14, 14, 266, 346], outline=ink, width=3)
    d.ellipse([64, 58, 216, 210], fill=acc_a)
    d.ellipse([128, 122, 198, 192], fill=(250, 248, 244))
    d.text((48, 236), "留白法则", fill=ink, font=f_xl)
    d.text((52, 294), "NEGATIVE SPACE · FORM", fill=(95, 98, 105), font=f_sm)
    p = out / "gallery_poster_center.png"
    img.save(p)
    paths["gallery_poster_center"] = p

    # 3. gallery_poster_right: "光构秩序" modernist Bauhaus blocks
    img = Image.new("RGB", (256, 360), (242, 238, 230))
    d = ImageDraw.Draw(img)
    d.rectangle([20, 20, 140, 140], fill=acc_b)
    d.rectangle([140, 80, 236, 220], fill=acc_c)
    d.rectangle([20, 140, 110, 230], fill=ink)
    d.line([(20, 248), (236, 248)], fill=ink, width=4)
    d.text((20, 260), "光构秩序", fill=ink, font=f_xl)
    d.text((22, 318), "STRUCTURE & LIGHT 03", fill=(80, 82, 88), font=f_sm)
    p = out / "gallery_poster_right.png"
    img.save(p)
    paths["gallery_poster_right"] = p

    # 4 & 5. Side wall diptych color-study prints
    for idx, (key, c1, c2, label) in enumerate([
        ("gallery_triptych_a", acc_b, acc_c, "光谱序列 A"),
        ("gallery_triptych_b", acc_a, acc_b, "光谱序列 B"),
    ]):
        img = Image.new("RGB", (256, 256), paper)
        d = ImageDraw.Draw(img)
        for band in range(5):
            t = band / 4.0
            col = _mix_rgb(c1, c2, t)
            y0 = 24 + band * 34
            d.rectangle([24, y0, 232, y0 + 26], fill=col)
        d.text((24, 204), label, fill=ink, font=f_md)
        d.rectangle([188, 206, 232, 232], fill=ink)
        d.text((196, 210), f"0{idx + 1}", fill=paper, font=f_sm)
        p = out / f"{key}.png"
        img.save(p)
        paths[key] = p

    # 6. gallery_wayfinding: museum directional signage
    img = Image.new("RGB", (320, 180), ink)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 14, 180], fill=acc_c)
    d.text((28, 24), "01 雕塑中庭  →", fill=paper, font=f_lg)
    d.line([(28, 74), (296, 74)], fill=(75, 82, 95), width=2)
    d.text((28, 92), "02 平面展区  ↑", fill=acc_c, font=f_lg)
    d.text((28, 142), "UDE MUSEUM · LEVEL 02", fill=(165, 172, 184), font=f_sm)
    p = out / "gallery_wayfinding.png"
    img.save(p)
    paths["gallery_wayfinding"] = p

    # 7. gallery_placard: wall title vinyl & catalog info
    img = Image.new("RGB", (256, 180), (248, 246, 240))
    d = ImageDraw.Draw(img)
    d.rectangle([12, 12, 244, 168], outline=(180, 176, 168), width=2)
    d.rectangle([24, 26, 68, 34], fill=acc_a)
    d.text((24, 44), "空间与感知", fill=ink, font=f_lg)
    d.text((24, 88), "策展单位：江豚视觉实验室", fill=(72, 76, 84), font=f_sm)
    d.text((24, 114), "展期：2026.12 — 2027.03", fill=(96, 100, 108), font=f_sm)
    _ = rng.random()
    p = out / "gallery_placard.png"
    img.save(p)
    paths["gallery_placard"] = p

    return paths


def generate_night_kiosk_textures(
    out_dir: str | Path,
    mood: str = "cyber_cyan_magenta",
    seed: int = 42,
) -> dict[str, Path]:
    """Generate 8 high-contrast emissive signage/UI textures for ``night_street_kiosk``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pal = NIGHT_KIOSK_MOODS[mood]
    rng = random.Random(f"kiosk_tex:{mood}:{seed}")
    na = _hex_rgb(pal["neon_a"])
    nb = _hex_rgb(pal["neon_b"])
    nc = _hex_rgb(pal["neon_c"])
    dark = (14, 18, 28)

    f_xl = _load_cjk_pil_font(42, bold=True)
    f_lg = _load_cjk_pil_font(28, bold=True)
    f_md = _load_cjk_pil_font(20, bold=True)
    f_sm = _load_cjk_pil_font(14, bold=False)

    paths: dict[str, Path] = {}

    # 1. neon_sign_main: vertical glowing Chinese signboard "深夜设计局"
    img = Image.new("RGB", (180, 384), (16, 12, 26))
    d = ImageDraw.Draw(img)
    d.rectangle([8, 8, 172, 376], outline=nb, width=6)
    d.rectangle([18, 18, 162, 366], outline=na, width=2)
    for i, ch in enumerate("深夜设计局"):
        d.text((66, 30 + i * 64), ch, fill=(255, 245, 252), font=f_xl)
    d.rectangle([34, 344, 146, 360], fill=nb)
    p = out / "neon_sign_main.png"
    img.save(p)
    paths["neon_sign_main"] = p

    # 2. neon_sign_studio: horizontal cyan-magenta signboard "24H 视觉工坊"
    img = Image.new("RGB", (360, 140), (10, 20, 32))
    d = ImageDraw.Draw(img)
    d.rectangle([6, 6, 354, 134], outline=na, width=5)
    d.rectangle([16, 22, 102, 118], fill=nb)
    d.text((24, 48), "24H", fill=(255, 255, 255), font=f_lg)
    d.text((118, 36), "视觉工坊", fill=na, font=f_xl)
    d.text((120, 94), "VISUAL LAB · OPEN ALL NIGHT", fill=(205, 230, 245), font=f_sm)
    p = out / "neon_sign_studio.png"
    img.save(p)
    paths["neon_sign_studio"] = p

    # 3. neon_sign_cafe: warm amber signboard "咖啡 · 黑胶"
    img = Image.new("RGB", (320, 140), (28, 18, 12))
    d = ImageDraw.Draw(img)
    d.rectangle([8, 8, 312, 132], outline=nc, width=5)
    d.ellipse([24, 34, 96, 106], fill=nc)
    d.ellipse([44, 54, 76, 86], fill=(28, 18, 12))
    d.text((114, 36), "咖啡·黑胶", fill=(255, 242, 210), font=f_lg)
    d.text((116, 86), "NIGHT ROAST & VINYL", fill=nc, font=f_sm)
    p = out / "neon_sign_cafe.png"
    img.save(p)
    paths["neon_sign_cafe"] = p

    # 4. kiosk_menu_board: backlit menu board
    img = Image.new("RGB", (340, 160), (20, 24, 34))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 340, 36], fill=nc)
    d.text((16, 6), "夜间饮品单  MENU", fill=dark, font=f_md)
    items = [("冷萃美式", "¥24"), ("桂花拿铁", "¥28"), ("柚子苏打", "¥20"), ("抹茶燕麦", "¥30")]
    for idx, (title, price) in enumerate(items):
        col = idx % 2
        row = idx // 2
        ox = 16 + col * 164
        oy = 50 + row * 50
        d.rectangle([ox, oy, ox + 150, oy + 40], fill=(32, 38, 52), outline=na, width=1)
        d.text((ox + 8, oy + 10), title, fill=(242, 246, 252), font=f_sm)
        d.text((ox + 104, oy + 10), price, fill=nc, font=f_sm)
    p = out / "kiosk_menu_board.png"
    img.save(p)
    paths["kiosk_menu_board"] = p

    # 5. vending_front: illuminated beverage vending showcase
    img = Image.new("RGB", (240, 360), (24, 30, 42))
    d = ImageDraw.Draw(img)
    d.rectangle([12, 14, 228, 252], fill=(228, 242, 250), outline=na, width=3)
    bottle_cols = [na, nb, nc, (90, 220, 140), (255, 130, 70), (130, 170, 255)]
    for row in range(3):
        ry = 26 + row * 74
        d.rectangle([18, ry + 54, 222, ry + 62], fill=(55, 65, 82))
        for b in range(6):
            bx = 24 + b * 32
            bcol = bottle_cols[(row * 3 + b + rng.randint(0, 2)) % len(bottle_cols)]
            d.rectangle([bx, ry + 10, bx + 22, ry + 54], fill=bcol)
            d.rectangle([bx + 4, ry + 22, bx + 18, ry + 36], fill=(250, 250, 250))
            d.rectangle([bx + 6, ry + 4, bx + 16, ry + 10], fill=(40, 46, 56))
    d.rectangle([18, 268, 160, 342], fill=(12, 16, 24), outline=(80, 92, 110), width=2)
    d.rectangle([172, 268, 224, 342], fill=nb)
    d.text((180, 294), "取货", fill=(255, 255, 255), font=f_md)
    p = out / "vending_front.png"
    img.save(p)
    paths["vending_front"] = p

    # 6. touch_kiosk_ui: vertical glowing city map & brand UI
    img = Image.new("RGB", (220, 360), (10, 16, 28))
    d = ImageDraw.Draw(img)
    d.rectangle([8, 8, 212, 352], outline=na, width=3)
    d.rectangle([16, 18, 204, 62], fill=na)
    d.text((28, 28), "城市设计地图", fill=dark, font=f_md)
    for gx in range(28, 200, 28):
        d.line([(gx, 76), (gx, 244)], fill=(28, 44, 68), width=1)
    for gy in range(84, 244, 28):
        d.line([(20, gy), (200, gy)], fill=(28, 44, 68), width=1)
    d.line([(26, 226), (96, 152), (186, 112)], fill=nb, width=5)
    d.ellipse([84, 140, 108, 164], fill=nc)
    d.rectangle([20, 262, 200, 300], fill=(24, 34, 52), outline=nb, width=2)
    d.text((34, 272), "点击导航 · 展区入口", fill=(240, 246, 255), font=f_sm)
    d.rectangle([20, 310, 106, 338], fill=nb)
    d.rectangle([114, 310, 200, 338], fill=nc)
    p = out / "touch_kiosk_ui.png"
    img.save(p)
    paths["touch_kiosk_ui"] = p

    # 7. street_poster_billboard: backlit exhibition lightbox
    img = Image.new("RGB", (256, 340), (18, 14, 32))
    d = ImageDraw.Draw(img)
    d.polygon([(0, 0), (256, 0), (256, 190), (0, 240)], fill=nb)
    d.ellipse([54, 42, 202, 190], fill=na)
    d.ellipse([90, 78, 166, 154], fill=(18, 14, 32))
    d.text((26, 232), "夜间光谱", fill=(255, 255, 255), font=f_xl)
    d.text((28, 290), "NIGHT SPECTRUM · LIVE", fill=nc, font=f_sm)
    p = out / "street_poster_billboard.png"
    img.save(p)
    paths["street_poster_billboard"] = p

    # 8. shutter_graffiti: ribbed shutter with bold geometric stencil
    img = Image.new("RGB", (256, 256), (48, 54, 66))
    d = ImageDraw.Draw(img)
    for sy in range(0, 256, 16):
        d.line([(0, sy), (256, sy)], fill=(34, 39, 48), width=3)
    d.polygon([(24, 210), (118, 42), (220, 210)], outline=na, width=8)
    d.ellipse([86, 106, 170, 190], fill=nb)
    d.text((62, 198), "UDE // 04", fill=nc, font=f_md)
    p = out / "shutter_graffiti.png"
    img.save(p)
    paths["shutter_graffiti"] = p

    return paths


# ---------------------------------------------------------------------------
# World A: Minimalist Gallery / Exhibition Hall (Tier 4A)
# ---------------------------------------------------------------------------


def build_gallery_exhibition(
    camera_preset: str = "gallery_wide",
    mood: str = "museum_daylight",
    texture_dir: str | Path | None = None,
    size: int = 512,
    mode: str = "raytrace",
    quality: str = "draft",
    seed: int = 42,
    jitter: float = 0.0,
) -> dict[str, Any]:
    """Build the Tier 4A Minimalist Gallery / Exhibition Hall (50-75 objects)."""
    if camera_preset not in GALLERY_CAMERAS:
        raise ValueError(f"Unknown gallery camera_preset: {camera_preset}")
    if mood not in GALLERY_MOODS:
        raise ValueError(f"Unknown gallery mood: {mood}")

    pal = GALLERY_MOODS[mood]
    tex_root = Path(texture_dir) if texture_dir is not None else Path(tempfile.gettempdir()) / "jiangtun_gallery_tex"
    tex_paths = generate_gallery_textures(tex_root / f"gallery_{mood}_{seed}", mood=mood, seed=seed)

    objects: list[dict[str, Any]] = []
    add = objects.append

    wall = pal["wall"]
    wall_s = pal["wall_side"]
    floor = pal["floor"]
    ceil = pal["ceiling"]
    baffle = pal["baffle"]
    ped = pal["pedestal"]
    ped_d = pal["pedestal_dark"]
    bench = pal["bench"]
    ink = pal["ink"]
    pe = float(pal["poster_emissive"])
    se = float(pal["spot_emissive"])

    # 1. Architectural shell (floor, ceiling, 3 walls, baseboards, skylight baffles)
    add(_box_on(0.0, -0.04, 0.0, 8.2, 0.04, 7.2, floor, roughness=0.32, reflectivity=0.14, specular=0.45))
    add(_box_on(0.0, 3.40, 0.0, 8.2, 0.05, 7.2, ceil, roughness=0.88))
    add(_box_on(0.0, 0.0, -3.55, 8.2, 3.45, 0.10, wall, roughness=0.82))
    add(_box_on(-4.05, 0.0, 0.0, 0.10, 3.45, 7.2, wall_s, roughness=0.82))
    add(_box_on(4.05, 0.0, 0.0, 0.10, 3.45, 7.2, wall_s, roughness=0.82))
    add(_box_on(0.0, 0.0, -3.48, 8.0, 0.09, 0.03, ped_d, roughness=0.6))
    add(_box_on(-3.98, 0.0, 0.0, 0.03, 0.09, 7.0, ped_d, roughness=0.6))
    add(_box_on(3.98, 0.0, 0.0, 0.03, 0.09, 7.0, ped_d, roughness=0.6))

    # Ceiling skylight baffles + linear gallery light bars
    for bz in (-2.4, -1.2, 0.0, 1.2, 2.4):
        add(_box_on(0.0, 3.22, bz, 7.6, 0.18, 0.12, baffle, roughness=0.78))
    for lx in (-2.1, 0.0, 2.1):
        add(_box_on(lx, 3.34, -1.8, 1.35, 0.04, 0.14, "#FFFDF7", emissive=se, roughness=0.2))
        add(_box_on(lx, 3.34, 0.5, 1.35, 0.04, 0.14, "#FFFDF7", emissive=se * 0.85, roughness=0.2))

    # Track spotlight fixtures aimed at main wall
    for sx in (-2.2, 0.0, 2.2):
        add(_box_on(sx, 3.16, -2.25, 0.10, 0.16, 0.16, ink, metalness=0.6, roughness=0.32))
        add(_sphere_on(sx, 3.10, -2.25, 0.045, "#FFF5E0", emissive=se * 1.1, roughness=0.2))

    # 2. Back wall: 3 large framed Swiss/Chinese exhibition posters (MaterialGraph #1-#3)
    posters = [
        (-2.15, "gallery_poster_left", 1.18, 1.62),
        (0.00, "gallery_poster_center", 1.28, 1.68),
        (2.15, "gallery_poster_right", 1.18, 1.62),
    ]
    for px, key, pw, ph in posters:
        add(_box_on(px, 0.92, -3.48, pw + 0.08, ph + 0.08, 0.045, ink, roughness=0.42))
        add(_box_on(
            px, 0.96, -3.45, pw, ph, 0.018, "#F8F6F0",
            emissive=pe, roughness=0.52,
            material_graph=_textured_graph(tex_paths[key], roughness=0.52, specular=0.2, emissive=pe),
        ))
        add(_box_on(px + pw * 0.5 + 0.14, 1.18, -3.48, 0.14, 0.18, 0.012, "#F6F4EE", roughness=0.5))

    # 3. Right corridor wall: Diptych prints + museum wayfinding (MaterialGraph #4-#6)
    add(_box_on(3.98, 1.08, -1.55, 0.045, 1.12, 1.12, ink, roughness=0.42))
    add(_box_on(
        3.95, 1.12, -1.55, 0.018, 1.04, 1.04, "#F8F6F0",
        emissive=pe, roughness=0.52,
        material_graph=_textured_graph(tex_paths["gallery_triptych_a"], roughness=0.52, specular=0.2, emissive=pe),
    ))
    add(_box_on(3.98, 1.08, -0.10, 0.045, 1.12, 1.12, ink, roughness=0.42))
    add(_box_on(
        3.95, 1.12, -0.10, 0.018, 1.04, 1.04, "#F8F6F0",
        emissive=pe, roughness=0.52,
        material_graph=_textured_graph(tex_paths["gallery_triptych_b"], roughness=0.52, specular=0.2, emissive=pe),
    ))
    add(_box_on(3.98, 1.24, 1.32, 0.04, 0.72, 1.22, ink, roughness=0.38))
    add(_box_on(
        3.95, 1.27, 1.32, 0.018, 0.66, 1.16, ink,
        emissive=pe * 1.4, roughness=0.42,
        material_graph=_textured_graph(tex_paths["gallery_wayfinding"], roughness=0.42, specular=0.25, emissive=pe * 1.4),
    ))

    # Left wall exhibition title placard (MaterialGraph #7)
    add(_box_on(
        -3.96, 1.22, -0.95, 0.02, 0.88, 1.24, "#F8F6F0",
        emissive=pe, roughness=0.55,
        material_graph=_textured_graph(
            tex_paths["gallery_placard"], roughness=0.55, specular=0.18, emissive=pe, scale=(-1.0, -1.0)
        ),
    ))
    add(_box_on(-3.98, 1.20, 0.85, 0.05, 1.45, 0.92, pal["accent_b"], roughness=0.65))

    # 4. Three sculpture pedestals (chrome sphere, terracotta monolith, brushed gold cubes)
    add(_box_on(0.0, 0.0, -0.85, 0.76, 0.96, 0.76, ped_d, roughness=0.38))
    add(_box_on(0.0, 0.96, -0.85, 0.70, 0.04, 0.70, ped, roughness=0.32))
    add(_sphere_on(0.0, 1.00, -0.85, 0.30, "#D8E0E8", metalness=0.92, roughness=0.08, reflectivity=0.88))

    add(_box_on(-2.05, 0.0, -1.10, 0.62, 0.84, 0.62, ped, roughness=0.52))
    add(_box_on(-2.05, 0.84, -1.10, 0.28, 0.72, 0.24, pal["accent_a"], rotation=[0.0, 0.28, 0.0], roughness=0.72))
    add(_box_on(-1.96, 1.26, -1.06, 0.20, 0.20, 0.20, pal["accent_c"], rotation=[0.0, -0.35, 0.0], roughness=0.45))

    add(_box_on(1.95, 0.0, -1.10, 0.62, 0.84, 0.62, ped, roughness=0.52))
    add(_box_on(1.95, 0.84, -1.10, 0.34, 0.34, 0.34, "#D6A84E", metalness=0.78, roughness=0.22))
    add(_box_on(1.95, 1.18, -1.10, 0.24, 0.24, 0.24, "#E6C272", rotation=[0.0, 0.65, 0.0], metalness=0.82, roughness=0.18))

    # 5. Oak gallery bench & minimal stanchion posts
    add(_box_on(0.0, 0.42, 1.15, 2.10, 0.08, 0.56, bench, roughness=0.52))
    add(_box_on(-0.82, 0.0, 1.15, 0.10, 0.42, 0.48, ink, metalness=0.55, roughness=0.35))
    add(_box_on(0.82, 0.0, 1.15, 0.10, 0.42, 0.48, ink, metalness=0.55, roughness=0.35))
    add(_box_on(0.45, 0.50, 1.15, 0.26, 0.03, 0.32, pal["accent_a"], roughness=0.58))

    for sx in (-0.85, 0.85):
        for sz in (-0.15, -1.55):
            add(_box_on(sx, 0.0, sz, 0.12, 0.03, 0.12, ink, metalness=0.6, roughness=0.3))
            add(_box_on(sx, 0.03, sz, 0.03, 0.72, 0.03, ink, metalness=0.7, roughness=0.28))

    for px in (-3.35, 3.35):
        add(_box_on(px, 0.0, -2.95, 0.46, 0.52, 0.46, ped_d, roughness=0.56))
        add(_sphere_on(px, 0.50, -2.95, 0.28, "#476B50", roughness=0.82))
        add(_sphere_on(px, 0.82, -2.95, 0.22, "#5D8766", roughness=0.80))

    cam_cfg = GALLERY_CAMERAS[camera_preset]
    cam_pos = list(cam_cfg["position"])
    cam_tgt = list(cam_cfg["target"])
    fov = float(cam_cfg["fov"])
    if jitter > 0.0:
        jrng = random.Random(f"gallery_cam:{camera_preset}:{mood}:{seed}")
        cam_pos = [
            max(-3.55, min(3.55, cam_pos[0] + jrng.uniform(-jitter, jitter))),
            max(0.42, min(3.05, cam_pos[1] + jrng.uniform(-jitter * 0.45, jitter * 0.45))),
            max(-2.95, min(3.15, cam_pos[2] + jrng.uniform(-jitter, jitter))),
        ]
        cam_tgt = [
            cam_tgt[0] + jrng.uniform(-jitter * 0.4, jitter * 0.4),
            max(0.35, min(2.8, cam_tgt[1] + jrng.uniform(-jitter * 0.3, jitter * 0.3))),
            cam_tgt[2] + jrng.uniform(-jitter * 0.4, jitter * 0.4),
        ]
        fov = max(38.0, min(64.0, fov + jrng.uniform(-2.5, 2.5)))

    scene: dict[str, Any] = {
        "camera": {
            "position": [round(v, 4) for v in cam_pos],
            "target": [round(v, 4) for v in cam_tgt],
            "up": [float(v) for v in cam_cfg["up"]],
            "fov": round(fov, 2),
            "near": 0.1,
            "far": 45.0,
            "keyframes": [],
        },
        "light": {
            "direction": _norm_vec3(pal["light_dir"]),
            "color": pal["sun_color"],
            "intensity": float(pal["sun_intensity"]),
            "ambient": float(pal["ambient"]),
            "radius": 0.35,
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
        raise ValueError(f"gallery_exhibition exceeded 16 material_graph slots: {mat_graph_count}")

    focal_zones = [
        _zone("poster_center", [0.0, 1.80, -3.44], [1.32, 1.72, 0.10], driver="C", weight=1.32, emissive=pe, color=pal["accent_a"]),
        _zone("poster_left", [-2.15, 1.76, -3.44], [1.22, 1.66, 0.10], driver="C", weight=1.24, emissive=pe, color=pal["accent_b"]),
        _zone("poster_right", [2.15, 1.76, -3.44], [1.22, 1.66, 0.10], driver="C", weight=1.18, emissive=pe, color=pal["accent_c"]),
        _zone("hero_sculpture", [0.0, 1.18, -0.85], [0.78, 1.45, 0.78], driver="L", weight=1.28, emissive=0.4, color="#D8E0E8"),
        _zone("wayfinding_corridor", [3.95, 1.62, 0.25], [0.16, 1.25, 3.20], driver="K", weight=1.22, emissive=pe * 1.4, color=pal["accent_c"]),
        _zone("terracotta_monolith", [-2.05, 1.12, -1.10], [0.64, 1.45, 0.64], driver="C", weight=1.08, emissive=0.1, color=pal["accent_a"]),
        _zone("gallery_bench", [0.0, 0.34, 1.15], [2.10, 0.56, 0.56], driver="L", weight=0.86, emissive=0.0, color=bench),
    ]
    regions_gt, gt = project_studio_regions(scene, focal_zones, width=size, height=size)

    return {
        "canvas": {"width": int(size), "height": int(size), "background": pal["bg"]},
        "layers": [
            {
                "tool": "scene3d_layer_add",
                "id": "gallery_exhibition_3d",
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
            "family": "gallery_exhibition_stage4",
            "archetype": "gallery_exhibition",
            "camera_preset": camera_preset,
            "mood": mood,
            "seed": int(seed),
            "object_count": len(objects),
            "material_graph_count": mat_graph_count,
            "camera_driver": cam_cfg["driver"],
        },
    }


# ---------------------------------------------------------------------------
# World B: Night Commercial Street & Brand Kiosk (Tier 4C)
# ---------------------------------------------------------------------------


def build_night_street_kiosk(
    camera_preset: str = "street_establishing",
    mood: str = "cyber_cyan_magenta",
    texture_dir: str | Path | None = None,
    size: int = 512,
    mode: str = "raytrace",
    quality: str = "draft",
    seed: int = 42,
    jitter: float = 0.0,
) -> dict[str, Any]:
    """Build the Tier 4C Night Commercial Street & Brand Kiosk (75-110 objects)."""
    if camera_preset not in NIGHT_KIOSK_CAMERAS:
        raise ValueError(f"Unknown night kiosk camera_preset: {camera_preset}")
    if mood not in NIGHT_KIOSK_MOODS:
        raise ValueError(f"Unknown night kiosk mood: {mood}")

    pal = NIGHT_KIOSK_MOODS[mood]
    tex_root = Path(texture_dir) if texture_dir is not None else Path(tempfile.gettempdir()) / "jiangtun_kiosk_tex"
    tex_paths = generate_night_kiosk_textures(tex_root / f"kiosk_{mood}_{seed}", mood=mood, seed=seed)

    objects: list[dict[str, Any]] = []
    add = objects.append

    asphalt = pal["asphalt"]
    sidewalk = pal["sidewalk"]
    facade = pal["facade"]
    facade_a = pal["facade_alt"]
    kiosk = pal["kiosk_body"]
    na = pal["neon_a"]
    nb = pal["neon_b"]
    nc = pal["neon_c"]
    lantern = pal["lantern"]
    se = float(pal["sign_emissive"])

    # 1. Wet reflective asphalt street + sidewalk curb + crosswalk stripes
    add(_box_on(0.0, -0.05, 0.40, 8.4, 0.05, 7.6, asphalt, roughness=0.12, metalness=0.35, reflectivity=0.35, specular=0.75))
    add(_box_on(0.0, 0.0, -2.35, 7.8, 0.14, 2.40, sidewalk, roughness=0.45, reflectivity=0.15))
    add(_box_on(-3.05, 0.0, 0.45, 1.35, 0.14, 5.20, sidewalk, roughness=0.45, reflectivity=0.15))
    add(_box_on(3.05, 0.0, 0.45, 1.35, 0.14, 5.20, sidewalk, roughness=0.45, reflectivity=0.15))
    add(_box_on(-0.65, 0.002, 0.55, 1.85, 0.004, 1.25, "#101620", roughness=0.05, metalness=0.55, reflectivity=0.62))
    add(_box_on(1.05, 0.002, 1.05, 1.45, 0.004, 1.10, "#101620", roughness=0.05, metalness=0.55, reflectivity=0.62))
    for rx in (-2.0, -0.7, 0.6, 1.9):
        add(_box_on(rx, 0.003, 1.65, 0.72, 0.004, 0.12, "#8C94A0", roughness=0.55))

    # 2. Architectural corner facades, columns, window grilles & upper trim
    add(_box_on(0.0, 0.0, -3.45, 7.8, 3.85, 0.18, facade, roughness=0.78))
    add(_box_on(-3.65, 0.0, 0.0, 0.18, 3.85, 7.2, facade_a, roughness=0.78))
    add(_box_on(3.65, 0.0, 0.0, 0.18, 3.85, 7.2, facade_a, roughness=0.78))
    for px in (-3.35, -1.95, 0.95, 3.35):
        add(_box_on(px, 0.14, -3.28, 0.24, 3.65, 0.22, "#2B3240", roughness=0.65))
    for wx in (-2.65, -0.55, 1.95):
        add(_box_on(wx, 2.72, -3.32, 0.92, 0.68, 0.06, "#141820", roughness=0.35))
        add(_box_on(wx, 2.76, -3.29, 0.80, 0.58, 0.03, "#3D4B66", emissive=0.35, roughness=0.2))
    add(_box_on(0.0, 3.42, -2.55, 7.2, 0.06, 0.06, "#181C24", metalness=0.6, roughness=0.38))
    add(_box_on(0.0, 3.24, -1.25, 7.2, 0.03, 0.03, "#141820", metalness=0.5, roughness=0.4))
    # MaterialGraph #1: shutter_graffiti
    add(_box_on(
        -3.52, 0.14, -0.35, 0.05, 1.95, 1.75, "#363D4A",
        roughness=0.48, metalness=0.35,
        material_graph=_textured_graph(
            tex_paths["shutter_graffiti"], roughness=0.48, specular=0.35, scale=(-1.0, -1.0)
        ),
    ))

    # 3. Corner brand kiosk: counter, overhang canopy, lanterns, cups & menu
    add(_box_on(-0.65, 0.14, -2.65, 2.45, 1.02, 1.15, kiosk, roughness=0.55))
    add(_box_on(-0.65, 1.16, -2.42, 2.55, 0.06, 1.38, "#3C4454", roughness=0.35, metalness=0.25))
    add(_box_on(-0.65, 1.22, -3.18, 2.20, 1.12, 0.08, "#2A2422", emissive=0.48, roughness=0.4))
    add(_box_on(-1.82, 1.22, -2.12, 0.10, 1.25, 0.10, "#1E2430", metalness=0.6, roughness=0.3))
    add(_box_on(0.52, 1.22, -2.12, 0.10, 1.25, 0.10, "#1E2430", metalness=0.6, roughness=0.3))
    add(_box_on(-0.65, 2.38, -2.15, 2.76, 0.16, 1.55, "#232A38", roughness=0.42, metalness=0.4))
    add(_box_on(-0.65, 2.36, -1.36, 2.76, 0.05, 0.04, na, emissive=se * 1.15, roughness=0.18))
    for lx in (-1.42, -0.65, 0.12):
        add(_box_on(lx, 2.22, -1.55, 0.02, 0.16, 0.02, "#1A1E26", roughness=0.5))
        add(_sphere_on(lx, 1.98, -1.55, 0.11, lantern, emissive=1.55, roughness=0.22))
    # MaterialGraph #2: kiosk_menu_board
    add(_box_on(
        -0.65, 1.84, -2.28, 1.65, 0.56, 0.04, "#1C2230",
        emissive=se * 0.85, roughness=0.22,
        material_graph=_textured_graph(tex_paths["kiosk_menu_board"], roughness=0.22, specular=0.4, emissive=se * 0.85),
    ))
    add(_box_on(-1.35, 1.22, -2.62, 0.42, 0.36, 0.32, "#B8C2CC", metalness=0.82, roughness=0.22))
    add(_box_on(-0.52, 1.22, -2.12, 0.10, 0.14, 0.10, "#F2EFE9", roughness=0.45))
    add(_box_on(-0.34, 1.22, -2.14, 0.10, 0.14, 0.10, nc, roughness=0.45))
    add(_box_on(0.05, 1.22, -2.22, 0.34, 0.20, 0.26, "#D8E4EE", roughness=0.18, specular=0.75))
    for sx in (-1.28, -0.65, -0.02):
        add(_box_on(sx, 0.14, -1.55, 0.06, 0.62, 0.06, "#222834", metalness=0.65, roughness=0.3))
        add(_box_on(sx, 0.76, -1.55, 0.30, 0.06, 0.30, nb, roughness=0.55))

    # 4. Neon Chinese signboards (MaterialGraph #3, #4, #5)
    add(_box_on(-2.12, 1.38, -2.42, 0.18, 1.68, 0.18, "#1A1E28", metalness=0.55, roughness=0.35))
    add(_box_on(
        -2.12, 1.42, -2.30, 0.68, 1.56, 0.08, "#181026",
        emissive=se, roughness=0.18,
        material_graph=_textured_graph(tex_paths["neon_sign_main"], roughness=0.18, specular=0.45, emissive=se),
    ))
    add(_box_on(
        -0.65, 2.58, -1.34, 1.98, 0.68, 0.09, "#0D1826",
        emissive=se, roughness=0.18,
        material_graph=_textured_graph(tex_paths["neon_sign_studio"], roughness=0.18, specular=0.45, emissive=se),
    ))
    add(_box_on(
        3.48, 2.28, -0.75, 0.09, 0.72, 1.55, "#261810",
        emissive=se * 0.95, roughness=0.20,
        material_graph=_textured_graph(tex_paths["neon_sign_cafe"], roughness=0.20, specular=0.4, emissive=se * 0.95),
    ))

    # 5. Illuminated beverage vending machine & vertical touch UI kiosk (MaterialGraph #6 & #7)
    add(_box_on(1.92, 0.14, -2.72, 1.06, 1.92, 0.78, "#252D3D", roughness=0.38, metalness=0.3))
    add(_box_on(
        1.92, 0.24, -2.31, 0.94, 1.72, 0.04, "#DCECF6",
        emissive=se * 0.78, roughness=0.16,
        material_graph=_textured_graph(tex_paths["vending_front"], roughness=0.16, specular=0.55, emissive=se * 0.78),
    ))
    add(_box_on(2.72, 0.14, -0.62, 0.22, 1.96, 0.86, "#1C2330", metalness=0.55, roughness=0.3))
    add(_box_on(
        2.59, 0.42, -0.62, 0.04, 1.48, 0.76, "#0C1422",
        emissive=se * 0.92, roughness=0.15,
        material_graph=_textured_graph(tex_paths["touch_kiosk_ui"], roughness=0.15, specular=0.5, emissive=se * 0.92),
    ))

    # 6. Backlit street exhibition lightbox on left sidewalk (MaterialGraph #8)
    add(_box_on(-2.92, 0.14, 1.15, 0.18, 1.92, 1.12, "#1A202C", metalness=0.5, roughness=0.35))
    add(_box_on(
        -2.81, 0.34, 1.15, 0.04, 1.56, 0.98, "#181028",
        emissive=se * 0.85, roughness=0.18,
        material_graph=_textured_graph(
            tex_paths["street_poster_billboard"], roughness=0.18, specular=0.45, emissive=se * 0.85, scale=(-1.0, -1.0)
        ),
    ))

    # 7. Street props: bollards, trash bin, crates, AC units & street lamp
    for bx in (-2.38, -1.15, 0.85, 2.38):
        add(_box_on(bx, 0.14, -1.18, 0.11, 0.66, 0.11, "#2A3240", metalness=0.6, roughness=0.32))
        add(_box_on(bx, 0.68, -1.18, 0.12, 0.06, 0.12, nc, emissive=1.1, roughness=0.2))
    add(_box_on(3.18, 0.14, 0.92, 0.52, 0.96, 0.56, "#343D4C", roughness=0.58))
    add(_box_on(1.08, 0.14, -2.72, 0.42, 0.78, 0.42, "#2D3646", roughness=0.52))
    for ay in (2.48, 3.04):
        add(_box_on(3.38, ay, 0.88, 0.38, 0.42, 0.66, "#5C6574", roughness=0.62))
    # Sidewalk crates, planter & awning support trims (pushes scene comfortably into 75-110 range)
    add(_box_on(-3.02, 0.14, -1.65, 0.42, 0.34, 0.42, "#384050", roughness=0.68))
    add(_box_on(-3.02, 0.48, -1.65, 0.34, 0.28, 0.34, "#4A3A30", roughness=0.72))
    add(_box_on(3.08, 0.14, -1.85, 0.46, 0.44, 0.46, "#2A313E", roughness=0.58))
    add(_sphere_on(3.08, 0.56, -1.85, 0.24, "#3A5F4C", roughness=0.82))
    add(_box_on(-2.55, 0.14, 2.15, 0.12, 3.25, 0.12, "#1F2632", metalness=0.72, roughness=0.3))
    add(_box_on(-2.22, 3.30, 2.15, 0.68, 0.08, 0.14, "#1F2632", metalness=0.7, roughness=0.3))
    add(_sphere_on(-1.95, 3.16, 2.15, 0.11, "#FFE4B5", emissive=1.8, roughness=0.18))
    for sx in (-2.4, -1.2, 0.0, 1.2, 2.4):
        add(_box_on(sx, 0.14, -1.24, 0.06, 0.06, 0.06, "#525C6E", roughness=0.4))

    cam_cfg = NIGHT_KIOSK_CAMERAS[camera_preset]
    cam_pos = list(cam_cfg["position"])
    cam_tgt = list(cam_cfg["target"])
    fov = float(cam_cfg["fov"])
    if jitter > 0.0:
        jrng = random.Random(f"kiosk_cam:{camera_preset}:{mood}:{seed}")
        cam_pos = [
            max(-3.15, min(3.15, cam_pos[0] + jrng.uniform(-jitter, jitter))),
            max(0.32, min(3.10, cam_pos[1] + jrng.uniform(-jitter * 0.45, jitter * 0.45))),
            max(-1.05, min(3.15, cam_pos[2] + jrng.uniform(-jitter, jitter))),
        ]
        cam_tgt = [
            cam_tgt[0] + jrng.uniform(-jitter * 0.4, jitter * 0.4),
            max(0.35, min(3.1, cam_tgt[1] + jrng.uniform(-jitter * 0.3, jitter * 0.3))),
            cam_tgt[2] + jrng.uniform(-jitter * 0.4, jitter * 0.4),
        ]
        fov = max(40.0, min(64.0, fov + jrng.uniform(-2.5, 2.5)))

    scene: dict[str, Any] = {
        "camera": {
            "position": [round(v, 4) for v in cam_pos],
            "target": [round(v, 4) for v in cam_tgt],
            "up": [float(v) for v in cam_cfg["up"]],
            "fov": round(fov, 2),
            "near": 0.1,
            "far": 45.0,
            "keyframes": [],
        },
        "light": {
            "direction": _norm_vec3(pal["light_dir"]),
            "color": pal["sun_color"],
            "intensity": float(pal["sun_intensity"]),
            "ambient": float(pal["ambient"]),
            "radius": 0.38,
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
        raise ValueError(f"night_street_kiosk exceeded 16 material_graph slots: {mat_graph_count}")

    focal_zones = [
        _zone("neon_sign_main", [-2.12, 2.20, -2.30], [0.74, 1.62, 0.22], driver="C", weight=1.38, emissive=se, color=nb),
        _zone("neon_sign_studio", [-0.65, 2.92, -1.34], [2.04, 0.74, 0.18], driver="C", weight=1.32, emissive=se, color=na),
        _zone("kiosk_menu_counter", [-0.65, 1.75, -2.18], [2.20, 1.25, 0.90], driver="L", weight=1.26, emissive=se * 0.9, color=lantern),
        _zone("vending_showcase", [1.92, 1.10, -2.32], [1.06, 1.85, 0.65], driver="L", weight=1.24, emissive=se * 0.78, color=na),
        _zone("touch_kiosk_ui", [2.62, 1.16, -0.62], [0.28, 1.56, 0.86], driver="C", weight=1.30, emissive=se * 0.92, color=na),
        _zone("street_lightbox", [-2.82, 1.12, 1.15], [0.24, 1.62, 1.08], driver="C", weight=1.20, emissive=se * 0.85, color=nb),
        _zone("wet_puddle_glint", [0.15, 0.02, 0.78], [2.60, 0.08, 1.45], driver="L", weight=0.92, emissive=0.25, color=na),
    ]
    regions_gt, gt = project_studio_regions(scene, focal_zones, width=size, height=size)

    return {
        "canvas": {"width": int(size), "height": int(size), "background": pal["bg"]},
        "layers": [
            {
                "tool": "scene3d_layer_add",
                "id": "night_street_kiosk_3d",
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
            "family": "night_street_kiosk_stage4",
            "archetype": "night_street_kiosk",
            "camera_preset": camera_preset,
            "mood": mood,
            "seed": int(seed),
            "object_count": len(objects),
            "material_graph_count": mat_graph_count,
            "camera_driver": cam_cfg["driver"],
        },
    }


# ---------------------------------------------------------------------------
# Unified Stage 4 Multi-Archetype Registry
# ---------------------------------------------------------------------------

STAGE4_ARCHETYPES: tuple[str, ...] = (
    "gallery_exhibition",
    "cozy_studio_room",
    "night_street_kiosk",
)

ARCHETYPE_CAMERAS: dict[str, dict[str, dict[str, Any]]] = {
    "gallery_exhibition": GALLERY_CAMERAS,
    "cozy_studio_room": STUDIO_CAMERAS,
    "night_street_kiosk": NIGHT_KIOSK_CAMERAS,
}

ARCHETYPE_MOODS: dict[str, dict[str, dict[str, Any]]] = {
    "gallery_exhibition": GALLERY_MOODS,
    "cozy_studio_room": STUDIO_MOODS,
    "night_street_kiosk": NIGHT_KIOSK_MOODS,
}


MATERIAL_THEMES: tuple[str, ...] = (
    "nordic_wood_fabric",
    "industrial_concrete_metal",
    "glossy_lacquer_glass",
)


def apply_material_theme(spec: dict[str, Any], theme: str) -> dict[str, Any]:
    """Return a deep copy of ``spec`` with non-textured, non-emissive materials themed."""
    import copy

    if theme not in MATERIAL_THEMES:
        raise ValueError(f"Unknown material_theme '{theme}'; expected one of {MATERIAL_THEMES}")
    out = copy.deepcopy(spec)
    scene = out["scene"]
    for idx, obj in enumerate(scene["objects"]):
        if "material_graph" in obj:
            continue
        mat = dict(obj.get("material") or {})
        emissive = float(mat.get("emissive", obj.get("emissive", 0.0)))
        if emissive > 0.15:
            continue
        shape = obj.get("shape", "box")
        sx, sy, sz = (float(v) for v in obj.get("size", [1.0, 1.0, 1.0]))
        py = float(obj.get("position", [0.0, 0.0, 0.0])[1])
        area_xz = sx * sz
        is_floor_or_large = area_xz >= 6.0 and sy <= 0.25
        is_accent = shape == "sphere" or (max(sx, sy, sz) <= 0.75 and py >= 0.4)

        if theme == "nordic_wood_fabric":
            if is_floor_or_large:
                mat.update(roughness=0.58, metalness=0.0, specular=0.22, transmission=0.0, ior=1.45)
                obj["reflectivity"] = 0.0
            elif is_accent:
                mat.update(roughness=0.46, metalness=0.05, specular=0.38, transmission=0.0, ior=1.48)
                obj["reflectivity"] = 0.05
            else:
                mat.update(roughness=0.88, metalness=0.0, specular=0.14, transmission=0.0, ior=1.42)
                obj["reflectivity"] = 0.0
        elif theme == "industrial_concrete_metal":
            if is_floor_or_large:
                mat.update(roughness=0.86, metalness=0.04, specular=0.28, transmission=0.0, ior=1.50)
                obj["reflectivity"] = 0.04
            elif is_accent or (idx % 3 == 0 and area_xz < 2.5):
                mat.update(roughness=0.24, metalness=0.86, specular=0.82, transmission=0.0, ior=1.60)
                obj["reflectivity"] = 0.78
            else:
                mat.update(roughness=0.68, metalness=0.18, specular=0.42, transmission=0.0, ior=1.50)
                obj["reflectivity"] = 0.12
        elif theme == "glossy_lacquer_glass":
            if is_floor_or_large:
                mat.update(roughness=0.09, metalness=0.08, specular=0.88, transmission=0.0, ior=1.54)
                obj["reflectivity"] = 0.28
            elif shape == "sphere" and sx <= 0.65:
                mat.update(roughness=0.06, metalness=0.0, specular=0.92, transmission=0.72, ior=1.52)
                obj["reflectivity"] = 0.12
            elif is_accent and idx % 2 == 0:
                mat.update(roughness=0.07, metalness=0.92, specular=0.95, transmission=0.0, ior=1.60)
                obj["reflectivity"] = 0.88
            else:
                mat.update(roughness=0.16, metalness=0.12, specular=0.82, transmission=0.0, ior=1.52)
                obj["reflectivity"] = 0.22
        obj["material"] = mat

    validate_scene3d_schema(scene)
    out.setdefault("meta", {})["material_theme"] = theme
    return out


def build_archetype_scene(
    archetype: str,
    camera_preset: str | None = None,
    mood: str | None = None,
    texture_dir: str | Path | None = None,
    size: int = 512,
    mode: str = "raytrace",
    quality: str = "draft",
    seed: int = 42,
    jitter: float = 0.0,
    material_theme: str | None = None,
) -> dict[str, Any]:
    """Build any Stage 4 archetype by name with default camera/mood fallbacks."""
    if archetype not in STAGE4_ARCHETYPES:
        raise ValueError(f"Unknown Stage 4 archetype '{archetype}'; expected one of {STAGE4_ARCHETYPES}")
    cam = camera_preset or next(iter(ARCHETYPE_CAMERAS[archetype].keys()))
    md = mood or next(iter(ARCHETYPE_MOODS[archetype].keys()))
    if archetype == "gallery_exhibition":
        spec = build_gallery_exhibition(
            camera_preset=cam, mood=md, texture_dir=texture_dir, size=size, mode=mode, quality=quality, seed=seed, jitter=jitter
        )
    elif archetype == "cozy_studio_room":
        spec = build_studio_room(
            camera_preset=cam, mood=md, texture_dir=texture_dir, size=size, mode=mode, quality=quality, seed=seed, jitter=jitter
        )
        spec["meta"]["archetype"] = "cozy_studio_room"
    else:
        spec = build_night_street_kiosk(
            camera_preset=cam, mood=md, texture_dir=texture_dir, size=size, mode=mode, quality=quality, seed=seed, jitter=jitter
        )
    if material_theme is not None:
        spec = apply_material_theme(spec, material_theme)
    return spec


def generate_material_counterfactual_pair(
    archetype: str,
    camera_preset: str | None = None,
    mood: str | None = None,
    texture_dir: str | Path | None = None,
    themes: tuple[str, str] = ("nordic_wood_fabric", "glossy_lacquer_glass"),
    size: int = 256,
    mode: str = "raytrace",
    quality: str = "draft",
    seed: int = 42,
) -> dict[str, Any]:
    """Build a matched scene pair differing only in physical surface material theme."""
    base = build_archetype_scene(
        archetype=archetype,
        camera_preset=camera_preset,
        mood=mood,
        texture_dir=texture_dir,
        size=size,
        mode=mode,
        quality=quality,
        seed=seed,
        jitter=0.0,
    )
    return {
        "kind": "material_theme_swap",
        "themes": list(themes),
        "expected_shift": "shift",
        "a": apply_material_theme(base, themes[0]),
        "b": apply_material_theme(base, themes[1]),
    }


def sample_archetype_view(
    texture_dir: str | Path,
    rng: random.Random,
    archetypes: tuple[str, ...] | list[str] = STAGE4_ARCHETYPES,
    size: int = 256,
    mode: str = "raytrace",
    quality: str = "draft",
    jitter: float = 0.16,
) -> dict[str, Any]:
    """Sample a randomized Stage 4 archetype, camera preset, mood, and gentle jitter."""
    pool = tuple(archetypes) if archetypes else STAGE4_ARCHETYPES
    arch = rng.choice(pool)
    cam = rng.choice(tuple(ARCHETYPE_CAMERAS[arch].keys()))
    md = rng.choice(tuple(ARCHETYPE_MOODS[arch].keys()))
    seed = rng.randint(1, 999999)
    return build_archetype_scene(
        archetype=arch,
        camera_preset=cam,
        mood=md,
        texture_dir=texture_dir,
        size=size,
        mode=mode,
        quality=quality,
        seed=seed,
        jitter=jitter,
    )

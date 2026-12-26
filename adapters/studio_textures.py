#!/usr/bin/env python3
"""Procedural high-contrast 2D graphic-design textures for the Stage 4 studio room.

Generates 14 deterministic PNG textures (via Pillow) tailored to each mood in
``STUDIO_MOODS`` using dynamic system CJK font discovery (no hardcoded paths).
"""

from __future__ import annotations

import math
import os
import platform
import random
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from adapters.master_scenes import pick_cjk_font

TEXTURE_NAMES: tuple[str, ...] = (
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

STUDIO_MOODS: dict[str, dict[str, Any]] = {
    "winter_daylight": {
        "sky_top": "#7FA9D6",
        "sky_horizon": "#DCE9F5",
        "roof_dark": "#566374",
        "snow": "#F4F8FC",
        "branch": "#3B3734",
        "accent_primary": "#D94336",
        "accent_secondary": "#268C9B",
        "accent_warm": "#E8A24A",
        "ui_bg": "#1B2433",
        "ui_panel": "#263348",
        "ui_accent": "#58C7D4",
        "ui_highlight": "#F4A261",
        "poster_bg": "#F4EFE6",
        "poster_ink": "#1A1D24",
        "clock_bg": "#10141C",
        "clock_fg": "#B8F2FF",
        "rug_base": "#9C968D",
        "rug_streak": "#EDE4D3",
        "rug_shadow": "#726D66",
        "wall_tint": "#D8D2C8",
        "floor_tint": "#9D8468",
        "ceiling_tint": "#EAE5DC",
        "sage": "#6E8574",
        "cream": "#EAE2D3",
        "charcoal": "#353A42",
        "wood": "#A98258",
        "wood_dark": "#6E4F35",
        "lamp_glow": "#FFE0A8",
        "sun_color": "#FFF6E6",
        "sun_intensity": 1.35,
        "ambient": 0.42,
        "env_intensity": 0.72,
        "env_sky": "#9FC4E8",
        "env_horizon": "#DDE8F3",
        "env_ground": "#6F6A63",
        "bg": "#CBD8E6",
        "light_dir": [-0.36, -0.52, 0.77],
    },
    "golden_hour": {
        "sky_top": "#4A5A86",
        "sky_horizon": "#F6B47B",
        "roof_dark": "#5A443A",
        "snow": "#FCE7D2",
        "branch": "#38261E",
        "accent_primary": "#D4522E",
        "accent_secondary": "#2A7F86",
        "accent_warm": "#F4B44E",
        "ui_bg": "#211C28",
        "ui_panel": "#33293A",
        "ui_accent": "#F49D55",
        "ui_highlight": "#F8D17B",
        "poster_bg": "#F8EFE2",
        "poster_ink": "#251C19",
        "clock_bg": "#151114",
        "clock_fg": "#FFD28F",
        "rug_base": "#A98E76",
        "rug_streak": "#FFE0B2",
        "rug_shadow": "#6E5847",
        "wall_tint": "#DFCBB5",
        "floor_tint": "#9A6E4B",
        "ceiling_tint": "#EFE0CC",
        "sage": "#74826A",
        "cream": "#F2E2CC",
        "charcoal": "#3B312E",
        "wood": "#AD7749",
        "wood_dark": "#6B4326",
        "lamp_glow": "#FFD080",
        "sun_color": "#FFD39B",
        "sun_intensity": 1.55,
        "ambient": 0.38,
        "env_intensity": 0.65,
        "env_sky": "#9E7E94",
        "env_horizon": "#F2BE8B",
        "env_ground": "#6B523F",
        "bg": "#DFB892",
        "light_dir": [-0.52, -0.34, 0.78],
    },
    "late_night_neon": {
        "sky_top": "#0C1124",
        "sky_horizon": "#232F5A",
        "roof_dark": "#161B2E",
        "snow": "#6B80B5",
        "branch": "#0E101A",
        "accent_primary": "#FF4F7D",
        "accent_secondary": "#32E6D6",
        "accent_warm": "#FFB65C",
        "ui_bg": "#0D1326",
        "ui_panel": "#182442",
        "ui_accent": "#32E6D6",
        "ui_highlight": "#FF4F7D",
        "poster_bg": "#1D2233",
        "poster_ink": "#F0F4FF",
        "clock_bg": "#080B12",
        "clock_fg": "#3BF2E4",
        "rug_base": "#44495C",
        "rug_streak": "#6C83A8",
        "rug_shadow": "#2B2F3D",
        "wall_tint": "#4B5268",
        "floor_tint": "#4C3E38",
        "ceiling_tint": "#3B4052",
        "sage": "#486963",
        "cream": "#B9BCC9",
        "charcoal": "#1E222E",
        "wood": "#5F493A",
        "wood_dark": "#3A2B22",
        "lamp_glow": "#FFB969",
        "sun_color": "#89B4FF",
        "sun_intensity": 0.92,
        "ambient": 0.34,
        "env_intensity": 0.52,
        "env_sky": "#1A2547",
        "env_horizon": "#35457A",
        "env_ground": "#222430",
        "bg": "#18213D",
        "light_dir": [0.32, -0.58, 0.75],
    },
    "soft_nordic": {
        "sky_top": "#A6BAC9",
        "sky_horizon": "#E4ECEF",
        "roof_dark": "#6E7B85",
        "snow": "#F6F8F9",
        "branch": "#4F4D4A",
        "accent_primary": "#C96A5B",
        "accent_secondary": "#5E8B8A",
        "accent_warm": "#D9B675",
        "ui_bg": "#2B323A",
        "ui_panel": "#3B454F",
        "ui_accent": "#83B9B8",
        "ui_highlight": "#E6BE8A",
        "poster_bg": "#F2F0EB",
        "poster_ink": "#292E33",
        "clock_bg": "#191E24",
        "clock_fg": "#E6F0EC",
        "rug_base": "#B3B0A8",
        "rug_streak": "#EDEBE6",
        "rug_shadow": "#8B8880",
        "wall_tint": "#E1DED8",
        "floor_tint": "#B8A58D",
        "ceiling_tint": "#F0EEEA",
        "sage": "#829889",
        "cream": "#F0ECE4",
        "charcoal": "#43494E",
        "wood": "#C4A682",
        "wood_dark": "#8A7155",
        "lamp_glow": "#FDE6BE",
        "sun_color": "#F5F7FA",
        "sun_intensity": 1.18,
        "ambient": 0.48,
        "env_intensity": 0.80,
        "env_sky": "#C2D2DC",
        "env_horizon": "#E7ECEE",
        "env_ground": "#8B8880",
        "bg": "#D9E2E8",
        "light_dir": [-0.24, -0.62, 0.75],
    },
    "dramatic_lamp": {
        "sky_top": "#1A2236",
        "sky_horizon": "#455370",
        "roof_dark": "#232938",
        "snow": "#9AA8C4",
        "branch": "#171A21",
        "accent_primary": "#E04E39",
        "accent_secondary": "#3898A8",
        "accent_warm": "#F4A642",
        "ui_bg": "#141820",
        "ui_panel": "#222936",
        "ui_accent": "#F4B055",
        "ui_highlight": "#E05A47",
        "poster_bg": "#EFE6D8",
        "poster_ink": "#18191D",
        "clock_bg": "#0C0E14",
        "clock_fg": "#FFC978",
        "rug_base": "#665E55",
        "rug_streak": "#BA996C",
        "rug_shadow": "#3A3530",
        "wall_tint": "#6E655D",
        "floor_tint": "#684E38",
        "ceiling_tint": "#524B45",
        "sage": "#516356",
        "cream": "#CFC4B3",
        "charcoal": "#22252B",
        "wood": "#7A583B",
        "wood_dark": "#47311F",
        "lamp_glow": "#FFCC70",
        "sun_color": "#FFD188",
        "sun_intensity": 1.28,
        "ambient": 0.28,
        "env_intensity": 0.48,
        "env_sky": "#26324B",
        "env_horizon": "#5B647D",
        "env_ground": "#3A322B",
        "bg": "#2B3448",
        "light_dir": [-0.46, -0.44, 0.77],
    },
}


# ---------------------------------------------------------------------------
# Color & font helpers
# ---------------------------------------------------------------------------


def _hex(color: str) -> tuple[int, int, int]:
    s = color.strip().lstrip("#")
    return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))


def _lerp_rgb(
    a: tuple[int, int, int], b: tuple[int, int, int], t: float
) -> tuple[int, int, int]:
    t = max(0.0, min(1.0, t))
    return (
        int(round(a[0] + (b[0] - a[0]) * t)),
        int(round(a[1] + (b[1] - a[1]) * t)),
        int(round(a[2] + (b[2] - a[2]) * t)),
    )


_FONT_PATH_CACHE: dict[bool, Path | None] = {}


def _find_cjk_font_path(bold: bool = False) -> Path | None:
    if bold in _FONT_PATH_CACHE:
        return _FONT_PATH_CACHE[bold]

    # Trigger repo-level family probing so conventions stay unified.
    _ = pick_cjk_font()

    system = platform.system().lower()
    found: Path | None = None
    if system == "windows":
        windir = os.environ.get("WINDIR") or os.environ.get("SystemRoot")
        if windir:
            fonts_dir = Path(windir) / "Fonts"
            names = (
                ("msyhbd.ttc", "Dengb.ttf", "simhei.ttf", "msyh.ttc", "simsun.ttc")
                if bold
                else ("msyh.ttc", "Deng.ttf", "msyhbd.ttc", "simhei.ttf", "simsun.ttc")
            )
            for name in names:
                cand = fonts_dir / name
                if cand.is_file():
                    found = cand
                    break
    elif system == "darwin":
        names = ("PingFang.ttc", "Hiragino Sans GB.ttc", "STHeiti Medium.ttc", "Songti.ttc")
        for root in (Path("/System/Library/Fonts"), Path("/Library/Fonts")):
            for name in names:
                cand = root / name
                if cand.is_file():
                    found = cand
                    break
            if found is not None:
                break
    else:
        names = (
            ("NotoSansCJK-Bold.ttc", "NotoSansCJK-Regular.ttc", "NotoSansSC-Regular.otf", "wqy-zenhei.ttc")
            if bold
            else ("NotoSansCJK-Regular.ttc", "NotoSansCJK-Bold.ttc", "NotoSansSC-Regular.otf", "wqy-zenhei.ttc")
        )
        for root in (Path("/usr/share/fonts"), Path("/usr/local/share/fonts")):
            if not root.is_dir():
                continue
            for name in names:
                try:
                    hit = next(root.rglob(name), None)
                except OSError:
                    hit = None
                if hit is not None:
                    found = hit
                    break
            if found is not None:
                break

    _FONT_PATH_CACHE[bold] = found
    return found


def _load_cjk_pil_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    font_path = _find_cjk_font_path(bold=bold)
    if font_path is not None:
        try:
            return ImageFont.truetype(str(font_path), size=size)
        except OSError:
            pass
    return ImageFont.load_default()


def _vertical_gradient(w: int, h: int, top: str, bottom: str) -> Image.Image:
    ct = _hex(top)
    cb = _hex(bottom)
    img = Image.new("RGB", (w, h))
    draw = ImageDraw.Draw(img)
    for y in range(h):
        t = y / max(1, h - 1)
        draw.line([(0, y), (w, y)], fill=_lerp_rgb(ct, cb, t))
    return img


# ---------------------------------------------------------------------------
# Individual texture painters
# ---------------------------------------------------------------------------


def _draw_window_snow_view(palette: dict[str, Any], rng: random.Random) -> Image.Image:
    w, h = 384, 384
    img = _vertical_gradient(w, h, palette["sky_top"], palette["sky_horizon"])
    draw = ImageDraw.Draw(img)

    # Sun/moon glow orb
    sx = int(w * 0.24)
    sy = int(h * 0.26)
    sky_h = _hex(palette["sky_horizon"])
    glow = _hex(palette["lamp_glow"])
    for r in range(88, 10, -8):
        t = 1.0 - r / 88.0
        col = _lerp_rgb(sky_h, glow, 0.35 + 0.55 * t)
        draw.ellipse([sx - r, sy - r, sx + r, sy + r], fill=col)

    # Soft cloud ribbons
    for _ in range(5):
        cy = rng.randint(55, 195)
        cx = rng.randint(10, 290)
        cw = rng.randint(80, 150)
        ch = rng.randint(12, 24)
        cloud_col = _lerp_rgb(sky_h, _hex(palette["snow"]), 0.65)
        draw.rounded_rectangle([cx, cy, cx + cw, cy + ch], radius=ch // 2, fill=cloud_col)

    # Distant snow-dusted rooftops
    roof_dark = _hex(palette["roof_dark"])
    snow_col = _hex(palette["snow"])
    horizon_y = int(h * 0.66)
    draw.rectangle([0, horizon_y, w, h], fill=_lerp_rgb(roof_dark, snow_col, 0.22))
    buildings = [
        (0, 228, 72, 384),
        (58, 206, 146, 384),
        (134, 242, 238, 384),
        (220, 214, 316, 384),
        (304, 232, 384, 384),
    ]
    for x0, y0, x1, y1 in buildings:
        draw.rectangle([x0, y0, x1, y1], fill=roof_dark)
        # Sloped roof triangle + snow cap
        peak_x = (x0 + x1) // 2 + rng.randint(-8, 8)
        peak_y = y0 - rng.randint(18, 34)
        draw.polygon([(x0 - 4, y0), (peak_x, peak_y), (x1 + 4, y0)], fill=_lerp_rgb(roof_dark, (30, 34, 42), 0.28))
        draw.polygon([(x0 - 4, y0), (peak_x, peak_y), (peak_x, peak_y + 9), (x0 + 6, y0)], fill=snow_col)
        draw.polygon([(peak_x, peak_y), (x1 + 4, y0), (x1 - 6, y0), (peak_x, peak_y + 9)], fill=_lerp_rgb(snow_col, sky_h, 0.28))
        # Tiny lit windows
        for wy in range(y0 + 18, y1 - 24, 26):
            for wx in range(x0 + 12, x1 - 14, 20):
                if rng.random() < 0.42:
                    draw.rectangle([wx, wy, wx + 8, wy + 12], fill=_hex(palette["lamp_glow"]))

    # Foreground dark winter tree branches with snow highlights
    branch_col = _hex(palette["branch"])
    def _branch(x0: float, y0: float, angle: float, length: float, width: float, depth: int) -> None:
        if depth <= 0 or length < 10:
            return
        x1 = x0 + math.cos(angle) * length
        y1 = y0 + math.sin(angle) * length
        draw.line([(x0, y0), (x1, y1)], fill=branch_col, width=max(1, int(width)))
        draw.line([(x0, y0 - 2), (x1, y1 - 2)], fill=snow_col, width=max(1, int(width * 0.45)))
        _branch(x1, y1, angle - 0.34 - rng.uniform(0.0, 0.14), length * 0.72, width * 0.68, depth - 1)
        _branch(x1, y1, angle + 0.28 + rng.uniform(0.0, 0.14), length * 0.68, width * 0.65, depth - 1)

    _branch(w + 8, h * 0.56, -2.55, 118, 10, 4)
    _branch(-6, h * 0.76, -0.58, 92, 8, 3)

    # Gentle falling snow specks
    for _ in range(42):
        fx = rng.randint(6, w - 6)
        fy = rng.randint(6, h - 20)
        fr = rng.choice([1, 1, 2])
        draw.ellipse([fx - fr, fy - fr, fx + fr, fy + fr], fill=snow_col)

    return img


def _draw_monitor_ui(palette: dict[str, Any], rng: random.Random) -> Image.Image:
    w, h = 384, 256
    img = Image.new("RGB", (w, h), _hex(palette["ui_bg"]))
    draw = ImageDraw.Draw(img)

    panel = _hex(palette["ui_panel"])
    accent = _hex(palette["ui_accent"])
    hi = _hex(palette["ui_highlight"])
    ink = (238, 244, 252)
    muted = (140, 155, 178)

    # Top title bar with Chinese label
    draw.rectangle([0, 0, w, 28], fill=_lerp_rgb(panel, (12, 16, 26), 0.35))
    for i, c in enumerate(((255, 95, 86), (255, 189, 46), (39, 201, 63))):
        draw.ellipse([12 + i * 16, 9, 22 + i * 16, 19], fill=c)
    f_bar = _load_cjk_pil_font(13, bold=True)
    draw.text((66, 6), "UDE 空间设计 · 2026 冬季画册", fill=ink, font=f_bar)

    # Left tool rail
    draw.rectangle([0, 28, 38, h], fill=_lerp_rgb(panel, (18, 22, 34), 0.25))
    for i in range(6):
        by = 42 + i * 32
        col = accent if i == 1 else muted
        draw.rounded_rectangle([9, by, 29, by + 20], radius=4, outline=col, width=2)

    # Central artboard canvas with editorial geometric wallpaper
    cx0, cy0, cx1, cy1 = 50, 40, 286, 224
    draw.rounded_rectangle([cx0, cy0, cx1, cy1], radius=6, fill=panel, outline=_lerp_rgb(panel, ink, 0.22), width=1)
    # Inner graphic composition
    ax0, ay0, ax1, ay1 = cx0 + 18, cy0 + 18, cx1 - 18, cy1 - 18
    draw.rectangle([ax0, ay0, ax1, ay1], fill=_hex(palette["sky_horizon"]))
    draw.polygon([(ax0, ay1), (ax0 + 75, ay0 + 38), (ax0 + 145, ay1)], fill=_hex(palette["accent_secondary"]))
    draw.polygon([(ax0 + 82, ay1), (ax0 + 152, ay0 + 54), (ax1, ay1)], fill=_hex(palette["roof_dark"]))
    draw.ellipse([ax0 + 28, ay0 + 18, ax0 + 74, ay0 + 64], fill=hi)
    draw.rectangle([ax0 + 18, ay1 - 36, ax1 - 18, ay1 - 12], fill=(22, 26, 36))
    f_art = _load_cjk_pil_font(14, bold=True)
    draw.text((ax0 + 28, ay1 - 33), "光影构图 04", fill=(250, 250, 252), font=f_art)

    # Right inspector HUD
    ix0, iy0, ix1, iy1 = 298, 40, 374, 224
    draw.rounded_rectangle([ix0, iy0, ix1, iy1], radius=6, fill=panel)
    f_lbl = _load_cjk_pil_font(11, bold=False)
    draw.text((ix0 + 8, iy0 + 8), "色板 / 图层", fill=ink, font=f_lbl)
    swatches = [accent, hi, _hex(palette["accent_primary"]), _hex(palette["sage"])]
    for i, sc in enumerate(swatches):
        sx = ix0 + 8 + i * 16
        draw.rectangle([sx, iy0 + 28, sx + 12, iy0 + 44], fill=sc)
    for row in range(4):
        ry = iy0 + 60 + row * 28
        draw.rectangle([ix0 + 8, ry, ix1 - 8, ry + 8], fill=(38, 48, 66))
        bar_w = int((ix1 - ix0 - 16) * rng.uniform(0.35, 0.92))
        draw.rectangle([ix0 + 8, ry, ix0 + 8 + bar_w, ry + 8], fill=accent if row % 2 == 0 else hi)
        draw.rectangle([ix0 + 8, ry + 13, ix1 - 24, ry + 17], fill=muted)

    # Bottom status bar
    draw.rectangle([0, 232, w, h], fill=_lerp_rgb(panel, (10, 14, 22), 0.45))
    draw.text((12, 236), "光线追踪 · 60 FPS · 100%", fill=accent, font=f_lbl)
    return img


def _draw_poster_main_cn(palette: dict[str, Any], rng: random.Random) -> Image.Image:
    w, h = 256, 384
    bg = _hex(palette["poster_bg"])
    ink = _hex(palette["poster_ink"])
    red = _hex(palette["accent_primary"])
    cyan = _hex(palette["accent_secondary"])
    img = Image.new("RGB", (w, h), bg)
    draw = ImageDraw.Draw(img)

    # Subtle Swiss grid
    grid_col = _lerp_rgb(bg, ink, 0.12)
    for x in range(24, w, 52):
        draw.line([(x, 16), (x, h - 16)], fill=grid_col, width=1)
    for y in range(24, h, 48):
        draw.line([(16, y), (w - 16, y)], fill=grid_col, width=1)

    # Outer border
    draw.rectangle([14, 14, w - 14, h - 14], outline=ink, width=3)

    # Bold geometric centerpiece
    draw.rectangle([28, 36, w - 28, 198], fill=cyan)
    draw.ellipse([54, 48, 202, 196], fill=red)
    draw.rectangle([118, 36, 138, 198], fill=bg)
    draw.polygon([(28, 198), (128, 118), (228, 198)], fill=ink)

    # Chinese exhibition title
    f_title = _load_cjk_pil_font(34, bold=True)
    f_sub = _load_cjk_pil_font(20, bold=True)
    f_meta = _load_cjk_pil_font(12, bold=False)
    draw.text((28, 214), "光影空间", fill=ink, font=f_title)
    draw.text((28, 260), "· 2026 展", fill=red, font=f_sub)

    draw.line([(28, 298), (w - 28, 298)], fill=ink, width=3)
    draw.text((28, 308), "STUDIO EXHIBITION", fill=ink, font=f_meta)
    draw.text((28, 326), "12.08 — 01.30", fill=ink, font=f_meta)
    draw.rectangle([28, 348, 92, 358], fill=red)
    draw.rectangle([98, 348, 148, 358], fill=cyan)
    draw.rectangle([154, 348, 184, 358], fill=ink)
    _ = rng
    return img


def _draw_poster_typo_cn(palette: dict[str, Any], rng: random.Random) -> Image.Image:
    w, h = 256, 384
    bg = _hex(palette["cream"])
    ink = _hex(palette["charcoal"])
    acc = _hex(palette["accent_primary"])
    warm = _hex(palette["accent_warm"])
    img = Image.new("RGB", (w, h), bg)
    draw = ImageDraw.Draw(img)

    draw.rectangle([12, 12, w - 12, h - 12], outline=ink, width=2)
    draw.rectangle([24, 24, w - 24, 64], fill=ink)
    f_hdr = _load_cjk_pil_font(14, bold=True)
    draw.text((34, 34), "ISSUE 04 / WINTER", fill=bg, font=f_hdr)

    # Vertical Chinese typography column
    f_vert = _load_cjk_pil_font(56, bold=True)
    chars = ["冬", "日", "造", "物"]
    for i, ch in enumerate(chars):
        cy = 78 + i * 62
        col = acc if i == 1 else ink
        draw.text((38, cy), ch, fill=col, font=f_vert)

    # Right side color swatches & editorial lines
    swatches = [acc, warm, _hex(palette["accent_secondary"]), _hex(palette["sage"]), ink]
    for i, sc in enumerate(swatches):
        sy = 88 + i * 32
        draw.rectangle([148, sy, 224, sy + 22], fill=sc)

    # Barcode block at bottom right
    bx = 148
    by = 282
    for i in range(26):
        bw = 1 if rng.random() < 0.55 else 2
        if rng.random() < 0.72:
            draw.rectangle([bx, by, bx + bw, by + 56], fill=ink)
        bx += bw + 1
    f_meta = _load_cjk_pil_font(12, bold=False)
    draw.text((36, 342), "DESIGN ARCHIVE 2026", fill=ink, font=f_meta)
    return img


def _draw_clock_led(palette: dict[str, Any], rng: random.Random) -> Image.Image:
    w, h = 256, 128
    bg = _hex(palette["clock_bg"])
    fg = _hex(palette["clock_fg"])
    dim = _lerp_rgb(bg, fg, 0.14)
    img = Image.new("RGB", (w, h), bg)
    draw = ImageDraw.Draw(img)

    # Bezel border
    draw.rounded_rectangle([6, 6, w - 6, h - 6], radius=14, outline=_lerp_rgb(bg, fg, 0.35), width=3)

    # 7-segment helper
    segs = {
        "0": "abcfed",
        "6": "acdefg",
        "4": "bcfg",
        "2": "abdeg",
    }

    def _digit(x: int, y: int, ch: str) -> None:
        dw, dh, t = 34, 66, 7
        coords = {
            "a": [x + t, y, x + dw - t, y + t],
            "b": [x + dw - t, y + t, x + dw, y + dh // 2 - 2],
            "c": [x + dw - t, y + dh // 2 + 2, x + dw, y + dh - t],
            "d": [x + t, y + dh - t, x + dw - t, y + dh],
            "e": [x, y + dh // 2 + 2, x + t, y + dh - t],
            "f": [x, y + t, x + t, y + dh // 2 - 2],
            "g": [x + t, y + dh // 2 - t // 2, x + dw - t, y + dh // 2 + t // 2],
        }
        on = set(segs[ch])
        for k, box in coords.items():
            draw.rounded_rectangle(box, radius=2, fill=fg if k in on else dim)

    _digit(28, 30, "0")
    _digit(72, 30, "6")
    # Colon dots
    draw.ellipse([122, 46, 132, 56], fill=fg)
    draw.ellipse([122, 72, 132, 82], fill=fg)
    _digit(148, 30, "4")
    _digit(192, 30, "2")
    _ = rng
    return img


def _draw_fridge_drinks(palette: dict[str, Any], rng: random.Random) -> Image.Image:
    w, h = 256, 256
    img = _vertical_gradient(w, h, "#EFF6FB", "#BFD4E6")
    draw = ImageDraw.Draw(img)

    # Interior recessed frame & glowing light bar
    draw.rectangle([0, 0, w, h], outline=(168, 184, 200), width=10)
    draw.rectangle([16, 12, w - 16, 22], fill=(255, 252, 232))

    # Shelf divider
    draw.rectangle([12, 126, w - 12, 136], fill=(214, 224, 235))

    row_colors = [
        [(235, 196, 62), (76, 168, 92), (226, 134, 48), (235, 196, 62), (82, 162, 196)],
        [(214, 86, 68), (238, 198, 72), (88, 174, 106), (224, 146, 56), (92, 152, 204)],
    ]
    for r_idx, shelf_y in enumerate((126, 240)):
        colors = row_colors[r_idx]
        for i, col in enumerate(colors):
            bx = 24 + i * 44
            bh = 74 if r_idx == 0 else 78
            by = shelf_y - bh
            # Bottle body
            draw.rounded_rectangle([bx, by + 16, bx + 32, shelf_y], radius=6, fill=col)
            # Bottle neck + cap
            draw.rectangle([bx + 10, by + 5, bx + 22, by + 18], fill=_lerp_rgb(col, (255, 255, 255), 0.35))
            draw.rectangle([bx + 9, by, bx + 23, by + 7], fill=(242, 246, 250))
            # Crisp graphic label band
            draw.rectangle([bx + 2, by + 34, bx + 30, by + 56], fill=(250, 248, 244))
            draw.rectangle([bx + 6, by + 40, bx + 26, by + 46], fill=_lerp_rgb(col, (30, 30, 36), 0.4))
            # Specular highlight
            draw.line([(bx + 6, by + 20), (bx + 6, shelf_y - 8)], fill=(255, 255, 255), width=2)
    _ = (palette, rng)
    return img


def _draw_book_spines(palette: dict[str, Any], rng: random.Random, variant: str = "a") -> Image.Image:
    w, h = 256, 256
    img = Image.new("RGB", (w, h), _hex(palette["wood_dark"]))
    draw = ImageDraw.Draw(img)

    if variant == "a":
        colors = [
            "#D94E3B", "#2E5A7B", "#E6C77A", "#4A6E5C", "#EAE3D2",
            "#2B2F38", "#C87D4F", "#5F8FA8", "#B5485D", "#6F737A",
        ]
        labels = ["光", "影", "造", "物", "设", "计", "建", "筑", "色", "彩"]
    else:
        colors = [
            "#3D5E59", "#E9D9B8", "#9D3B36", "#31425A", "#D29B47",
            "#687D8F", "#25262B", "#C68B7A", "#4D7C6B", "#DDD7CC",
        ]
        labels = ["画", "册", "版", "式", "空", "间", "美", "学", "工", "艺"]

    f_spine = _load_cjk_pil_font(12, bold=True)
    x = 4
    idx = 0
    while x < w - 12:
        bw = rng.randint(18, 28)
        if x + bw > w - 2:
            bw = w - 2 - x
        bh = rng.randint(190, 240)
        y0 = h - bh
        col = _hex(colors[idx % len(colors)])
        draw.rectangle([x, y0, x + bw - 2, h], fill=col)
        # Spine bands
        is_light = (col[0] + col[1] + col[2]) > 460
        ink = (30, 32, 38) if is_light else (244, 240, 232)
        draw.rectangle([x + 2, y0 + 18, x + bw - 4, y0 + 26], fill=ink)
        draw.rectangle([x + 2, h - 34, x + bw - 4, h - 26], fill=_lerp_rgb(col, ink, 0.72))
        if bw >= 18:
            draw.text((x + 3, y0 + 52), labels[idx % len(labels)], fill=ink, font=f_spine)
            draw.text((x + 3, y0 + 74), f"{(idx + 1):02d}", fill=ink, font=f_spine)
        x += bw
        idx += 1
    return img


def _draw_showcase_art(palette: dict[str, Any], rng: random.Random) -> Image.Image:
    w, h = 256, 256
    img = _vertical_gradient(w, h, "#2D2A33", "#6B5648")
    draw = ImageDraw.Draw(img)

    # Warm backlit radial halo
    glow = _hex(palette["lamp_glow"])
    base = _hex("#4A3E3A")
    for r in range(106, 12, -10):
        t = 1.0 - r / 106.0
        draw.ellipse([128 - r, 118 - r, 128 + r, 118 + r], fill=_lerp_rgb(base, glow, 0.25 + 0.65 * t))

    # Pedestal & minimalist figurine silhouettes
    draw.rectangle([20, 206, w - 20, 242], fill=(38, 34, 36))
    draw.rectangle([20, 204, w - 20, 208], fill=glow)

    # Center tall minimalist character silhouette
    draw.ellipse([108, 72, 148, 112], fill=(246, 232, 218))
    draw.polygon([(92, 204), (104, 114), (152, 114), (164, 204)], fill=(48, 66, 86))
    draw.ellipse([116, 126, 140, 150], fill=_hex(palette["accent_primary"]))

    # Two side collectible spheres/totems
    draw.rounded_rectangle([46, 150, 82, 204], radius=16, fill=_hex(palette["sage"]))
    draw.ellipse([54, 126, 74, 146], fill=(244, 236, 224))
    draw.rounded_rectangle([176, 142, 212, 204], radius=14, fill=_hex(palette["accent_warm"]))
    draw.ellipse([182, 118, 206, 142], fill=(246, 234, 220))
    _ = rng
    return img


def _draw_pegboard_wall(palette: dict[str, Any], rng: random.Random) -> Image.Image:
    w, h = 256, 256
    bg = (232, 234, 236)
    hole = (146, 152, 160)
    img = Image.new("RGB", (w, h), bg)
    draw = ImageDraw.Draw(img)

    # Perforated pegboard dot grid
    for y in range(16, h, 20):
        for x in range(16, w, 20):
            draw.ellipse([x - 2, y - 2, x + 2, y + 2], fill=hole)

    # Mint over-ear headphones hung on left
    mint = (122, 198, 178)
    draw.arc([34, 48, 108, 122], start=180, end=360, fill=mint, width=10)
    draw.rounded_rectangle([28, 86, 52, 134], radius=10, fill=(46, 54, 62), outline=mint, width=3)
    draw.rounded_rectangle([90, 86, 114, 134], radius=10, fill=(46, 54, 62), outline=mint, width=3)

    # Sticky notes on right
    notes = [
        ([138, 34, 186, 82], (248, 228, 134)),
        ([194, 44, 238, 88], (166, 220, 226)),
        ([150, 96, 204, 146], (246, 186, 168)),
    ]
    for box, col in notes:
        draw.rectangle(box, fill=col)
        draw.line([(box[0] + 8, box[1] + 16), (box[2] - 8, box[1] + 16)], fill=(90, 88, 82), width=2)
        draw.line([(box[0] + 8, box[1] + 28), (box[2] - 14, box[1] + 28)], fill=(110, 108, 102), width=2)

    # Small shelf tray & hanging ruler/tools
    draw.rectangle([24, 176, 232, 192], fill=_hex(palette["wood"]))
    draw.rectangle([52, 198, 68, 240], fill=(196, 198, 204))
    draw.rectangle([90, 198, 104, 236], fill=_hex(palette["accent_primary"]))
    draw.rectangle([136, 198, 220, 214], fill=_hex(palette["accent_warm"]))
    _ = rng
    return img


def _draw_vinyl_cover(palette: dict[str, Any], rng: random.Random) -> Image.Image:
    w, h = 256, 256
    bg = _hex(palette["poster_ink"])
    cream = _hex(palette["poster_bg"])
    acc = _hex(palette["accent_primary"])
    sec = _hex(palette["accent_secondary"])
    img = Image.new("RGB", (w, h), bg)
    draw = ImageDraw.Draw(img)

    # Bold circular album graphic
    draw.ellipse([26, 26, 230, 230], fill=cream)
    draw.ellipse([54, 54, 202, 202], fill=sec)
    draw.ellipse([96, 96, 160, 160], fill=acc)
    draw.ellipse([118, 118, 138, 138], fill=bg)
    draw.rectangle([18, 174, 238, 234], fill=bg)

    f_title = _load_cjk_pil_font(28, bold=True)
    f_sub = _load_cjk_pil_font(12, bold=False)
    draw.text((34, 180), "星河慢板", fill=cream, font=f_title)
    draw.text((168, 192), "LP · 33", fill=acc, font=f_sub)
    draw.text((36, 214), "STARLIGHT ADAGIO", fill=(180, 188, 204), font=f_sub)
    _ = rng
    return img


def _draw_rug_weave(palette: dict[str, Any], rng: random.Random) -> Image.Image:
    w, h = 384, 384
    base = _hex(palette["rug_base"])
    streak = _hex(palette["rug_streak"])
    shadow = _hex(palette["rug_shadow"])
    img = Image.new("RGB", (w, h), base)
    draw = ImageDraw.Draw(img)

    # Woven horizontal/vertical threads
    for y in range(0, h, 4):
        col = _lerp_rgb(base, shadow if (y // 4) % 2 == 0 else streak, 0.14)
        draw.line([(0, y), (w, y)], fill=col, width=2)
    for x in range(0, w, 6):
        col = _lerp_rgb(base, shadow if (x // 6) % 2 == 0 else streak, 0.08)
        draw.line([(x, 0), (x, h)], fill=col, width=1)

    # Dappled diagonal window sunlight bands
    bands = [
        [(20, 0), (120, 0), (260, h), (150, h)],
        [(168, 0), (258, 0), (384, 270), (384, 384), (310, h)],
    ]
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    for poly in bands:
        od.polygon(poly, fill=(streak[0], streak[1], streak[2], 125))
    img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
    draw = ImageDraw.Draw(img)

    # Subtle woven border frame
    draw.rectangle([10, 10, w - 10, h - 10], outline=_lerp_rgb(base, shadow, 0.45), width=6)
    draw.rectangle([20, 20, w - 20, h - 20], outline=_lerp_rgb(base, streak, 0.35), width=2)
    _ = rng
    return img


def _draw_packaging_labels(palette: dict[str, Any], rng: random.Random) -> Image.Image:
    w, h = 256, 256
    cream = _hex(palette["cream"])
    ink = _hex(palette["charcoal"])
    acc = _hex(palette["accent_primary"])
    sage = _hex(palette["sage"])
    img = Image.new("RGB", (w, h), cream)
    draw = ImageDraw.Draw(img)

    # 2x2 grid of crisp minimalist studio packaging labels
    cells = [
        (0, 0, 128, 128, acc, "茶", "OOLONG"),
        (128, 0, 256, 128, sage, "香", "CEDAR"),
        (0, 128, 128, 256, _hex(palette["accent_secondary"]), "蜡", "AMBER"),
        (128, 128, 256, 256, _hex(palette["accent_warm"]), "膏", "NO.07"),
    ]
    f_big = _load_cjk_pil_font(34, bold=True)
    f_sm = _load_cjk_pil_font(12, bold=True)
    for x0, y0, x1, y1, col, ch, en in cells:
        draw.rectangle([x0 + 8, y0 + 8, x1 - 8, y1 - 8], outline=ink, width=2)
        draw.rectangle([x0 + 8, y0 + 8, x1 - 8, y0 + 34], fill=col)
        draw.text((x0 + 18, y0 + 14), en, fill=(250, 248, 244), font=f_sm)
        draw.text((x0 + 44, y0 + 50), ch, fill=ink, font=f_big)
        draw.line([(x0 + 22, y1 - 24), (x1 - 22, y1 - 24)], fill=ink, width=2)
    _ = rng
    return img


def _draw_wardrobe_fabrics(palette: dict[str, Any], rng: random.Random) -> Image.Image:
    w, h = 256, 256
    img = Image.new("RGB", (w, h), _hex(palette["wood_dark"]))
    draw = ImageDraw.Draw(img)

    garments = [
        (10, 62, palette["sage"]),
        (66, 114, palette["cream"]),
        (118, 168, palette["charcoal"]),
        (172, 214, palette["wood"]),
        (218, 248, palette["sage"]),
    ]
    for x0, x1, col_hex in garments:
        base = _hex(col_hex)
        dark = _lerp_rgb(base, (18, 20, 24), 0.32)
        light = _lerp_rgb(base, (250, 248, 242), 0.22)
        draw.rectangle([x0, 12, x1, h - 8], fill=base)
        # Vertical pleat folds
        step = max(8, (x1 - x0) // 4)
        for px in range(x0 + 4, x1 - 4, step):
            draw.rectangle([px, 18, px + 3, h - 10], fill=dark)
            draw.rectangle([px + 3, 18, px + 5, h - 10], fill=light)
        # Shoulder seam line
        draw.line([(x0 + 2, 20), (x1 - 2, 20)], fill=dark, width=3)
    _ = rng
    return img


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def generate_studio_textures(
    out_dir: str | Path,
    mood: str = "winter_daylight",
    seed: int = 42,
) -> dict[str, Path]:
    """Generate all 14 crisp studio PNG textures into ``out_dir``.

    Returns a mapping ``texture_name -> Path``. Caller manages ``out_dir`` cleanup.
    """
    if mood not in STUDIO_MOODS:
        raise ValueError(f"Unknown studio mood {mood!r}; expected one of {sorted(STUDIO_MOODS)}")
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    palette = STUDIO_MOODS[mood]
    rng = random.Random(f"studio_tex:{mood}:{seed}")

    painters = {
        "window_snow_view": lambda: _draw_window_snow_view(palette, rng),
        "monitor_ui": lambda: _draw_monitor_ui(palette, rng),
        "poster_main_cn": lambda: _draw_poster_main_cn(palette, rng),
        "poster_typo_cn": lambda: _draw_poster_typo_cn(palette, rng),
        "clock_led": lambda: _draw_clock_led(palette, rng),
        "fridge_drinks": lambda: _draw_fridge_drinks(palette, rng),
        "book_spines_a": lambda: _draw_book_spines(palette, rng, variant="a"),
        "book_spines_b": lambda: _draw_book_spines(palette, rng, variant="b"),
        "showcase_art": lambda: _draw_showcase_art(palette, rng),
        "pegboard_wall": lambda: _draw_pegboard_wall(palette, rng),
        "vinyl_cover": lambda: _draw_vinyl_cover(palette, rng),
        "rug_weave": lambda: _draw_rug_weave(palette, rng),
        "packaging_labels": lambda: _draw_packaging_labels(palette, rng),
        "wardrobe_fabrics": lambda: _draw_wardrobe_fabrics(palette, rng),
    }

    paths: dict[str, Path] = {}
    for name in TEXTURE_NAMES:
        path = target / f"{name}.png"
        painters[name]().save(path, format="PNG")
        paths[name] = path
    return paths

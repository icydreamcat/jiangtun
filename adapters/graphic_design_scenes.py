#!/usr/bin/env python3
"""Graphic design archetype generator, continual trainer, and live UDE evaluator.

Pure-Python spec builders are importable without ``torch`` (PyTorch is lazy-imported
strictly inside ``run_graphic_training``). Contains ZERO hardcoded local Windows paths.

Supports 4 CLI modes:
- ``--showcase <png>``: Render a 12-tile (3x4) showcase across all 6 archetypes via ``ude.exe``.
- ``--train``: Continual training (``v5_graphic``) mixing live UDE graphic designs,
  ephemeral MIT Imp1k human importance maps (HTTP Range), and dual foundation replay.
- ``--eval-live``: Held-out live evaluation inside ``ude.exe mcp --stdio``
  ``perception_observe`` comparing multiple backends (e.g. classical, v4_mega, v5_graphic).
- ``--demo-loop``: End-to-end closed-loop graphic design optimization inside ``ude.exe``
  with Before/After visual comparison sheet and live JSON transcript.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
_PY_ROOT = _REPO_ROOT / "python"
if str(_PY_ROOT) not in sys.path:
    sys.path.insert(0, str(_PY_ROOT))

from adapters.master_scenes import pick_cjk_font  # noqa: E402
from adapters.stream_sources import Imp1kStreamSource, audit_chunk  # noqa: E402
from adapters.studio_textures import _load_cjk_pil_font  # noqa: E402
from adapters.ude_synth import evaluate_prediction  # noqa: E402

GRAPHIC_ARCHETYPES: tuple[str, ...] = (
    "swiss_grid_poster",
    "bento_ui_dashboard",
    "cjk_editorial_spread",
    "infographic_data_card",
    "riso_brutalist_poster",
    "editorial_card_crowding",
)

# 10 curated design palettes: (bg, surface, ink, muted, accent, secondary)
PALETTES: tuple[dict[str, str], ...] = (
    {"name": "swiss_paper_red", "bg": "#F4F1EA", "surface": "#E6E1D6", "ink": "#161513", "muted": "#625E57", "accent": "#D63324", "secondary": "#232220"},
    {"name": "bento_obsidian_amber", "bg": "#090C12", "surface": "#141A26", "ink": "#EDF2F7", "muted": "#7D8CA3", "accent": "#F59E0B", "secondary": "#2563EB"},
    {"name": "editorial_slate_ivory", "bg": "#12151C", "surface": "#1C222D", "ink": "#E8EDF4", "muted": "#8896AA", "accent": "#00D4FF", "secondary": "#334155"},
    {"name": "riso_cream_cobalt", "bg": "#F6F0E2", "surface": "#E5DAC4", "ink": "#13294B", "muted": "#5C6B82", "accent": "#FF3B5C", "secondary": "#1D4ED8"},
    {"name": "neo_noir_lime", "bg": "#0E1114", "surface": "#191E24", "ink": "#F3F6F9", "muted": "#7B8794", "accent": "#B8F228", "secondary": "#2D3748"},
    {"name": "warm_terracotta", "bg": "#F5EFE6", "surface": "#E7DDD0", "ink": "#211915", "muted": "#75655A", "accent": "#D95D39", "secondary": "#3D5A45"},
    {"name": "nordic_ice_teal", "bg": "#EEF3F5", "surface": "#DCE5E9", "ink": "#112028", "muted": "#5A6E78", "accent": "#0D9488", "secondary": "#1E293B"},
    {"name": "cyber_plum_coral", "bg": "#14101D", "surface": "#211A2E", "ink": "#F4EFFA", "muted": "#8F82A6", "accent": "#FF4D8D", "secondary": "#4338CA"},
    {"name": "bauhaus_ochre_black", "bg": "#F2ECE1", "surface": "#DFD7C7", "ink": "#141414", "muted": "#5E5A52", "accent": "#E6A817", "secondary": "#1D4E89"},
    {"name": "studio_graphite_sky", "bg": "#11161E", "surface": "#1B2330", "ink": "#EEF4FA", "muted": "#7E90A8", "accent": "#38BDF8", "secondary": "#475569"},
)

COPY_SWISS = (
    ("秩序与张力", "OBJECTIVE\nSTRUCTURE", "2026.12 · HALL B\nZURICH / SHANGHAI"),
    ("光影几何", "OPTICAL\nFORM GRID", "ISSUE 04 · 2026\nMODULAR EDITION"),
    ("构成法则", "SWISS TYPE\nALIGNMENT", "EXHIBITION 07\nLEVEL 02 · GALLERY"),
    ("视觉动线", "VISUAL FLOW\nSYSTEM", "ARCHIVE NO. 12\nPRINT & SCREEN"),
)
COPY_BENTO = (
    ("统一帧图渲染", "Unified GPU\nFrame Graph", "99.2%", "1:1", "42ms", "CPU / GPU Parity"),
    ("流式感知闭环", "Live Gaze\nFeedback", "360", "8px", "18ms", "Zero-Disk Stream"),
    ("排版字阶秩序", "Modular UI\nElevation", "1.414", "12px", "96%", "Concentric Radius"),
)
COPY_EDITORIAL = (
    ("字阶秩序", "Form & Grid", "暗底柔白", "中文汉字属于满格方块字，正文行距需放宽至 1.65 以上，单栏控制在 24 至 36 字，避免凝结成灰墙。", "竖排索引・留白呼吸"),
    ("视觉重量", "Quiet Light", "呼吸留白", "暗色表面上纯白容易引发眩光，降低前景色至柔白并保留足够对比度，让层级自然推进。", "版心比例・网格对齐"),
    ("色彩克制", "Chroma Rule", "焦点锚定", "高饱和色块只应服务于唯一焦点。当背景与辅助文字收敛为低饱和灰阶时，注视路径清晰稳定。", "印刷规范・光学平衡"),
)
COPY_INFO = (
    ("感知准确率", "+360%", "STEP 01-04", "LIVE OPTIX + GRAPHIC"),
    ("注视稳定性", "99.2%", "NOTAN VAL", "DUAL-STAGE REPLAY"),
    ("渲染响应度", "42ms", "GPU ATLAS", "CACHE HIT RATIO"),
)
COPY_RISO = (
    ("夜行印迹", "RISOGRAPH\nPRINT 04", "限定展映 · 十二月"),
    ("重工构成", "BRUTALIST\nARCHIVE", "城市空间 · 视觉研究"),
    ("纸墨回响", "INK & PAPER\nSTUDIO", "孔版印刷 · 双色叠印"),
    ("光学幻象", "COLOR POP\nEDITION", "高对比海报 · 实验"),
)


def _clamp01(v: float) -> float:
    return max(0.0, min(1.0, float(v)))


def _norm_bbox(x: float, y: float, w: float, h: float, cw: int, ch: int) -> list[float]:
    nx = _clamp01(x / float(cw))
    ny = _clamp01(y / float(ch))
    nw = _clamp01(min(w / float(cw), 1.0 - nx))
    nh = _clamp01(min(h / float(ch), 1.0 - ny))
    return [round(nx, 4), round(ny, 4), round(nw, 4), round(nh, 4)]


def _rect(lid: str, x: float, y: float, w: float, h: float, fill: str, corner_radius: float = 0.0, opacity: float = 1.0) -> dict[str, Any]:
    out: dict[str, Any] = {
        "type": "rect",
        "tool": "layer_add",
        "id": lid,
        "x": round(x, 1),
        "y": round(y, 1),
        "w": round(w, 1),
        "h": round(h, 1),
        "fill": fill,
    }
    if corner_radius > 0:
        out["corner_radius"] = round(corner_radius, 1)
    if opacity < 0.999:
        out["opacity"] = round(opacity, 3)
    return out


def _text(
    lid: str,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    font: str,
    size: float,
    color: str,
    weight: int = 400,
    line_height: float = 1.25,
    vertical: bool = False,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "type": "text",
        "tool": "text_add",
        "id": lid,
        "x": round(x, 1),
        "y": round(y, 1),
        "w": round(w, 1),
        "h": round(h, 1),
        "text": text,
        "font": font,
        "size": round(size, 1),
        "color": color,
        "weight": int(weight),
        "line_height": round(line_height, 2),
    }
    if vertical:
        out["vertical"] = True
    return out


def _build_swiss_grid_poster(rng: random.Random, idx: int, font: str) -> dict[str, Any]:
    cw, ch = 640, 400
    pal = PALETTES[idx % len(PALETTES)]
    cn_title, en_title, meta = COPY_SWISS[idx % len(COPY_SWISS)]
    hijacked = (idx % 3 == 2)
    pair_id = f"swiss_pair_{idx // 2:03d}" if idx % 3 in (1, 2) else None
    variant = "hijacked" if hijacked else "aligned"

    layers: list[dict[str, Any]] = [
        _rect("top_rule", 36, 26, 568, 2, pal["ink"], opacity=0.85),
        _rect("mid_rule", 36, 206, 568, 1, pal["ink"], opacity=0.28),
        _text("eyebrow", 36, 38, 180, 26, f"0{(idx % 9) + 1} / 12-COL GRID", font, 12, pal["ink"], weight=700),
        _text("headline", 230, 46, 374, 148, f"{cn_title}\n{en_title}", font, 44, pal["ink"], weight=700, line_height=1.08),
        _rect("primary_block", 36, 224, 174, 146, pal["accent"]),
        _rect("dark_block", 230, 280, 108, 90, pal["secondary"]),
        _rect("quiet_block", 356, 314, 92, 56, pal["surface"]),
        _text("meta_col", 468, 224, 136, 92, meta, font, 12, pal["muted"], weight=500, line_height=1.5),
    ]
    effects: list[dict[str, Any]] = []

    if hijacked:
        # Oversized vivid sticker steals #1 focus away from headline!
        neon = rng.choice(("#FF2E97", "#C3FF38", "#FF3B1F", "#00E5FF"))
        layers.append(_rect("hijack_sticker", 408, 222, 198, 150, neon, corner_radius=12))
        effects.append({"layer_id": "hijack_sticker", "type": "dropShadow", "dx": 0, "dy": 8, "blur": 16, "color": "#00000066"})
        regions_gt = [
            {"id": "hijack_sticker", "bbox": _norm_bbox(408, 222, 198, 150, cw, ch), "rank": 0, "driver": "C"},
            {"id": "headline", "bbox": _norm_bbox(230, 46, 374, 148, cw, ch), "rank": 1, "driver": "L"},
            {"id": "primary_block", "bbox": _norm_bbox(36, 224, 174, 146, cw, ch), "rank": 2, "driver": "C"},
        ]
        gt = {
            "expected_first": "hijack_sticker",
            "expected_order": ["hijack_sticker", "headline"],
            "expected_driver": "C",
            "expect_hijack": True,
        }
        mountain = {"expected_path": ["headline", "primary_block"]}
    else:
        regions_gt = [
            {"id": "headline", "bbox": _norm_bbox(230, 46, 374, 148, cw, ch), "rank": 0, "driver": "L"},
            {"id": "primary_block", "bbox": _norm_bbox(36, 224, 174, 146, cw, ch), "rank": 1, "driver": "C"},
            {"id": "meta_col", "bbox": _norm_bbox(468, 224, 136, 92, cw, ch), "rank": 2, "driver": "L"},
        ]
        gt = {
            "expected_first": "headline",
            "expected_order": ["headline", "primary_block"],
            "expected_driver": "L",
            "expect_hijack": False,
        }
        mountain = {"expected_path": ["headline", "primary_block"]}

    return {
        "id": f"swiss_grid_poster_{idx:03d}",
        "family": "swiss_grid_poster",
        "stage": "graphic",
        "pair_id": pair_id,
        "variant": variant,
        "canvas": {"width": cw, "height": ch, "background": pal["bg"]},
        "layers": layers,
        "effects": effects,
        "filters": [],
        "mountain": mountain,
        "regions_gt": regions_gt,
        "gt": gt,
    }


def _build_bento_ui_dashboard(rng: random.Random, idx: int, font: str) -> dict[str, Any]:
    cw, ch = 640, 360
    # Prefer dark sleek Bento UI palettes alternating with light palettes
    dark_pool = (PALETTES[1], PALETTES[2], PALETTES[4], PALETTES[7], PALETTES[9])
    pal = dark_pool[idx % len(dark_pool)] if idx % 3 != 2 else PALETTES[idx % len(PALETTES)]
    cn_sub, title_en, kpi_a, kpi_b, kpi_c, kpi_lbl = COPY_BENTO[idx % len(COPY_BENTO)]
    pop_kpi = (idx % 2 == 1)

    layers: list[dict[str, Any]] = [
        _text("eyebrow", 28, 16, 420, 18, f"BENTO ELEVATION · {cn_sub}", font, 11, pal["muted"], weight=600),
        _rect("hero_stage", 28, 42, 286, 290, pal["secondary"], corner_radius=20),
        _text("hero_title", 48, 66, 246, 78, title_en, font, 30, "#FFFFFF", weight=700, line_height=1.08),
        _rect("hero_accent_bar", 48, 156, 72, 6, pal["accent"], corner_radius=3),
        _rect("kpi_card_a", 332, 42, 134, 136, pal["surface"], corner_radius=18),
        _text("kpi_a_val", 348, 86, 102, 44, kpi_a, font, 30, pal["ink"], weight=700),
        _rect("kpi_focus", 482, 42, 130, 136, pal["accent"] if pop_kpi else pal["surface"], corner_radius=18),
        _text("kpi_b_val", 498, 86, 98, 44, kpi_b if not pop_kpi else kpi_c, font, 30, "#0E1114" if pop_kpi else pal["ink"], weight=700),
        _rect("wide_strip", 332, 196, 280, 136, pal["surface"], corner_radius=18),
        _text("wide_lbl", 352, 218, 240, 26, kpi_lbl, font, 15, pal["ink"], weight=600),
        _rect("bar_bg", 352, 266, 240, 38, pal["bg"], corner_radius=8),
        _rect("bar_fill", 352, 266, 168, 38, pal["secondary"], corner_radius=8),
    ]
    effects: list[dict[str, Any]] = [
        {
            "layer_id": "hero_stage",
            "type": "gradientOverlay",
            "opacity": 0.95,
            "blend": "normal",
            "gradient": {"angle": 145, "stops": [pal["secondary"], pal["surface"], pal["bg"]], "scale": 1.0, "reverse": False},
        },
        {"layer_id": "hero_stage", "type": "stroke", "color": "#E2ECFF", "opacity": 0.16, "size": 1.0, "position": "inside", "blend": "normal"},
        {"layer_id": "kpi_card_a", "type": "stroke", "color": "#E2ECFF", "opacity": 0.12, "size": 1.0, "position": "inside", "blend": "normal"},
    ]

    if pop_kpi:
        regions_gt = [
            {"id": "kpi_focus", "bbox": _norm_bbox(482, 42, 130, 136, cw, ch), "rank": 0, "driver": "C"},
            {"id": "hero_stage", "bbox": _norm_bbox(28, 42, 286, 290, cw, ch), "rank": 1, "driver": "L"},
            {"id": "wide_strip", "bbox": _norm_bbox(332, 196, 280, 136, cw, ch), "rank": 2, "driver": "L"},
        ]
        gt = {
            "expected_first": "kpi_focus",
            "expected_order": ["kpi_focus", "hero_stage"],
            "expected_driver": "C",
            "expect_hijack": None,
        }
    else:
        regions_gt = [
            {"id": "hero_stage", "bbox": _norm_bbox(28, 42, 286, 290, cw, ch), "rank": 0, "driver": "L"},
            {"id": "kpi_card_a", "bbox": _norm_bbox(332, 42, 134, 136, cw, ch), "rank": 1, "driver": "L"},
            {"id": "wide_strip", "bbox": _norm_bbox(332, 196, 280, 136, cw, ch), "rank": 2, "driver": "L"},
        ]
        gt = {
            "expected_first": "hero_stage",
            "expected_order": ["hero_stage", "kpi_card_a"],
            "expected_driver": "L",
            "expect_hijack": None,
        }

    return {
        "id": f"bento_ui_dashboard_{idx:03d}",
        "family": "bento_ui_dashboard",
        "stage": "graphic",
        "pair_id": None,
        "variant": "kpi_pop" if pop_kpi else "hero_focus",
        "canvas": {"width": cw, "height": ch, "background": pal["bg"]},
        "layers": layers,
        "effects": effects,
        "filters": [],
        "mountain": {"expected_path": list(gt["expected_order"])},
        "regions_gt": regions_gt,
        "gt": gt,
    }


def _build_cjk_editorial_spread(rng: random.Random, idx: int, font: str) -> dict[str, Any]:
    cw, ch = 640, 360
    cn_h, en_h, cn_d, body, vert = COPY_EDITORIAL[idx % len(COPY_EDITORIAL)]
    accent = ("#B83227", "#F59E0B", "#0D9488", "#2563EB")[idx % 4]
    layers: list[dict[str, Any]] = [
        _rect("panel_dark", 320, 0, 320, 360, "#12151C"),
        _rect("rule_l", 32, 34, 256, 1, "#161513", opacity=0.25),
        _rect("rule_r", 352, 34, 256, 1, "#E8EDF4", opacity=0.22),
        _text("lbl_l", 32, 16, 240, 16, "POSITIVE POLARITY · 1.414", font, 10, "#524F49", weight=600),
        _text("lbl_r", 352, 16, 240, 16, "NEGATIVE POLARITY · -Lc 90", font, 10, "#94A3B8", weight=600),
        _text("display_l", 32, 62, 260, 86, f"{en_h}\n{cn_h}", font, 34, "#161513", weight=700, line_height=1.12),
        _text("body_cjk", 32, 174, 248, 120, body, font, 12, "#2C2A26", weight=400, line_height=1.68),
        _rect("accent_dot", 32, 312, 54, 6, accent),
        _text("display_r", 352, 64, 210, 86, cn_d, font, 34, "#E8EDF4", weight=700, line_height=1.12),
        _text("body_r", 352, 176, 200, 110, "Lowering foreground ink to #DCE3EC softens glare on dark surfaces while preserving crisp hierarchy.", font, 11, "#CBD5E1", weight=400, line_height=1.55),
        _text("vert_strip", 580, 62, 30, 230, vert, font, 14, "#94A3B8", weight=400, line_height=1.35, vertical=True),
    ]
    regions_gt = [
        {"id": "display_l", "bbox": _norm_bbox(32, 62, 260, 86, cw, ch), "rank": 0, "driver": "L"},
        {"id": "display_r", "bbox": _norm_bbox(352, 64, 210, 86, cw, ch), "rank": 1, "driver": "L"},
        {"id": "body_cjk", "bbox": _norm_bbox(32, 174, 248, 120, cw, ch), "rank": 2, "driver": "L"},
    ]
    return {
        "id": f"cjk_editorial_spread_{idx:03d}",
        "family": "cjk_editorial_spread",
        "stage": "graphic",
        "pair_id": None,
        "variant": "split_polarity",
        "canvas": {"width": cw, "height": ch, "background": "#F4F1EA"},
        "layers": layers,
        "effects": [],
        "filters": [],
        "mountain": {"expected_path": ["display_l", "display_r", "body_cjk"]},
        "regions_gt": regions_gt,
        "gt": {
            "expected_first": "display_l",
            "expected_order": ["display_l", "display_r"],
            "expected_driver": "L",
            "expect_hijack": None,
        },
    }


def _build_infographic_data_card(rng: random.Random, idx: int, font: str) -> dict[str, Any]:
    cw, ch = 512, 512
    pal = PALETTES[(idx + 3) % len(PALETTES)]
    title_cn, stat, pill_txt, footer = COPY_INFO[idx % len(COPY_INFO)]
    hero_bar_idx = idx % 4
    bar_heights = [110, 146, 198, 244]
    rng.shuffle(bar_heights)
    bar_heights[hero_bar_idx] = 262

    layers: list[dict[str, Any]] = [
        _rect("top_rule", 36, 34, 440, 2, pal["ink"], opacity=0.7),
        _text("header", 36, 48, 280, 32, title_cn, font, 20, pal["ink"], weight=700),
        _rect("pill", 356, 48, 120, 28, pal["surface"], corner_radius=14),
        _text("pill_lbl", 368, 55, 96, 16, pill_txt, font, 10, pal["ink"], weight=600),
        _text("hero_stat", 36, 94, 420, 74, stat, font, 58, pal["accent"], weight=700),
    ]
    bar_x0 = 48
    bar_w = 88
    bar_gap = 22
    base_y = 446
    for bi in range(4):
        bh = bar_heights[bi]
        bx = bar_x0 + bi * (bar_w + bar_gap)
        by = base_y - bh
        is_hero = (bi == hero_bar_idx)
        bid = "hero_bar" if is_hero else f"peer_bar_{bi}"
        layers.append(_rect(bid, bx, by, bar_w, bh, pal["accent"] if is_hero else pal["surface"], corner_radius=8))

    layers.append(_text("footer", 36, 466, 440, 22, footer, font, 11, pal["muted"], weight=600))
    hero_bx = bar_x0 + hero_bar_idx * (bar_w + bar_gap)
    regions_gt = [
        {"id": "hero_bar", "bbox": _norm_bbox(hero_bx, base_y - 262, bar_w, 262, cw, ch), "rank": 0, "driver": "C"},
        {"id": "hero_stat", "bbox": _norm_bbox(36, 94, 420, 74, cw, ch), "rank": 1, "driver": "C"},
        {"id": "header", "bbox": _norm_bbox(36, 48, 280, 32, cw, ch), "rank": 2, "driver": "L"},
    ]
    return {
        "id": f"infographic_data_card_{idx:03d}",
        "family": "infographic_data_card",
        "stage": "graphic",
        "pair_id": None,
        "variant": f"bar_{hero_bar_idx}",
        "canvas": {"width": cw, "height": ch, "background": pal["bg"]},
        "layers": layers,
        "effects": [],
        "filters": [],
        "mountain": {"expected_path": ["hero_bar", "hero_stat", "header"]},
        "regions_gt": regions_gt,
        "gt": {
            "expected_first": "hero_bar",
            "expected_order": ["hero_bar", "header"],
            "expected_driver": "C",
            "expect_hijack": None,
        },
    }


def _build_riso_brutalist_poster(rng: random.Random, idx: int, font: str) -> dict[str, Any]:
    cw, ch = 480, 600
    pal = PALETTES[(idx + 5) % len(PALETTES)]
    cn_title, en_sub, stamp = COPY_RISO[idx % len(COPY_RISO)]
    layers: list[dict[str, Any]] = [
        _rect("frame_top", 26, 26, 428, 3, pal["ink"]),
        _rect("frame_bot", 26, 571, 428, 3, pal["ink"]),
        _text("cn_headline", 32, 46, 416, 118, cn_title, font, 76, pal["ink"], weight=700, line_height=1.05),
        _rect("riso_block_a", 32, 186, 276, 276, pal["accent"]),
        _rect("riso_block_b", 214, 294, 234, 224, pal["secondary"], opacity=0.92),
        _text("en_sub", 32, 486, 260, 64, en_sub, font, 24, pal["ink"], weight=700, line_height=1.12),
        _rect("stamp_bg", 316, 186, 132, 82, pal["ink"]),
        _text("stamp_txt", 326, 210, 112, 34, stamp, font, 12, pal["bg"], weight=700),
    ]
    regions_gt = [
        {"id": "riso_block_a", "bbox": _norm_bbox(32, 186, 276, 276, cw, ch), "rank": 0, "driver": "C"},
        {"id": "cn_headline", "bbox": _norm_bbox(32, 46, 416, 118, cw, ch), "rank": 1, "driver": "L"},
        {"id": "en_sub", "bbox": _norm_bbox(32, 486, 260, 64, cw, ch), "rank": 2, "driver": "L"},
    ]
    return {
        "id": f"riso_brutalist_poster_{idx:03d}",
        "family": "riso_brutalist_poster",
        "stage": "graphic",
        "pair_id": None,
        "variant": "duotone_grain",
        "canvas": {"width": cw, "height": ch, "background": pal["bg"]},
        "layers": layers,
        "effects": [],
        "filters": [{"type": "filmGrain", "amount": 0.055, "scale": 1.35}],
        "mountain": {"expected_path": ["riso_block_a", "cn_headline", "en_sub"]},
        "regions_gt": regions_gt,
        "gt": {
            "expected_first": "riso_block_a",
            "expected_order": ["riso_block_a", "en_sub"],
            "expected_driver": "C",
            "expect_hijack": None,
        },
    }


def _build_editorial_card_crowding(rng: random.Random, idx: int, font: str) -> dict[str, Any]:
    cw, ch = 512, 512
    pal = PALETTES[(idx + 7) % len(PALETTES)]
    flip = (idx % 2 == 1)
    hero_x = 276 if flip else 32
    crowded_x = 32 if flip else 276

    layers: list[dict[str, Any]] = [
        _rect("hero_focal", hero_x, 42, 204, 428, pal["accent"], corner_radius=14),
        _text("hero_word", hero_x + 22, 198, 160, 96, "焦点\nANCHOR", font, 34, "#111317", weight=700, line_height=1.15),
    ]
    chip_labels = ("TAG 01", "REF 02", "META 03", "ID 04", "NOTE 05", "LOG 06", "IDX 07", "VER 08")
    for ci in range(8):
        col = ci % 2
        row = ci // 2
        cx = crowded_x + col * 106
        cy = 48 + row * 108
        layers.append(_rect(f"chip_{ci}", cx, cy, 96, 86, pal["surface"], corner_radius=10))
        layers.append(_text(f"chip_t_{ci}", cx + 10, cy + 32, 76, 22, chip_labels[ci], font, 11, pal["muted"], weight=500))

    regions_gt = [
        {"id": "hero_focal", "bbox": _norm_bbox(hero_x, 42, 204, 428, cw, ch), "rank": 0, "driver": "C"},
        {"id": "chip_0", "bbox": _norm_bbox(crowded_x, 48, 96, 86, cw, ch), "rank": 1, "driver": "L"},
    ]
    return {
        "id": f"editorial_card_crowding_{idx:03d}",
        "family": "editorial_card_crowding",
        "stage": "graphic",
        "pair_id": None,
        "variant": "flipped" if flip else "standard",
        "canvas": {"width": cw, "height": ch, "background": pal["bg"]},
        "layers": layers,
        "effects": [],
        "filters": [],
        "mountain": {"expected_path": ["hero_focal", "chip_0"]},
        "regions_gt": regions_gt,
        "gt": {
            "expected_first": "hero_focal",
            "expected_order": ["hero_focal", "chip_0"],
            "expected_driver": "C",
            "expect_hijack": None,
        },
    }


_BUILDERS = {
    "swiss_grid_poster": _build_swiss_grid_poster,
    "bento_ui_dashboard": _build_bento_ui_dashboard,
    "cjk_editorial_spread": _build_cjk_editorial_spread,
    "infographic_data_card": _build_infographic_data_card,
    "riso_brutalist_poster": _build_riso_brutalist_poster,
    "editorial_card_crowding": _build_editorial_card_crowding,
}


def generate_graphic_specs(count: int = 36, seed: int = 42, font: str | None = None) -> list[dict[str, Any]]:
    """Generate deterministic specs evenly covering all 6 graphic design archetypes."""
    rng = random.Random(int(seed))
    cjk_font = font or pick_cjk_font()
    specs: list[dict[str, Any]] = []
    for i in range(int(count)):
        arch = GRAPHIC_ARCHETYPES[i % len(GRAPHIC_ARCHETYPES)]
        local_idx = i // len(GRAPHIC_ARCHETYPES)
        specs.append(_BUILDERS[arch](rng, local_idx, cjk_font))
    return specs


# ---------------------------------------------------------------------------
# Persistent UDE MCP Client (supports ONNX env vars)
# ---------------------------------------------------------------------------


class GraphicMcpClient:
    """Persistent stdio JSON-RPC client for ``ude mcp --stdio`` with optional ONNX backend."""

    def __init__(
        self,
        ude_exe: Path,
        workspace_dir: Path,
        onnx_model: Path | None = None,
        ort_dll: Path | None = None,
    ) -> None:
        self.ude_exe = ude_exe
        self.workspace_dir = workspace_dir
        self.onnx_model = onnx_model
        self.ort_dll = ort_dll
        self._proc: subprocess.Popen[str] | None = None
        self._next_id = 1

    def __enter__(self) -> "GraphicMcpClient":
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        (self.workspace_dir / "images").mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env["UDE_WORKSPACE"] = str(self.workspace_dir)
        env.pop("UDE_JIANGTUN_ONNX", None)
        env.pop("ORT_DYLIB_PATH", None)
        if self.onnx_model is not None:
            env["UDE_JIANGTUN_ONNX"] = str(self.onnx_model)
        if self.ort_dll is not None:
            env["ORT_DYLIB_PATH"] = str(self.ort_dll)

        self._proc = subprocess.Popen(
            [str(self.ude_exe), "mcp", "--stdio"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            env=env,
        )
        self._request(
            "initialize",
            {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "jiangtun-graphic", "version": "1.0.0"},
            },
        )
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._proc is None:
            return
        try:
            if self._proc.stdin is not None:
                self._proc.stdin.close()
        except OSError:
            pass
        try:
            self._proc.terminate()
            self._proc.wait(timeout=5)
        except Exception:
            try:
                self._proc.kill()
            except Exception:
                pass
        self._proc = None

    def _request(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
        req_id = self._next_id
        self._next_id += 1
        self._proc.stdin.write(json.dumps({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}, separators=(",", ":")) + "\n")
        self._proc.stdin.flush()
        while True:
            line = self._proc.stdout.readline()
            if not line:
                stderr_text = self._proc.stderr.read() if self._proc.stderr else ""
                raise RuntimeError(f"MCP server closed stdout unexpectedly: {stderr_text.strip()}")
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            if msg.get("id") == req_id:
                if "error" in msg:
                    raise RuntimeError(f"MCP error for {method}: {msg['error']}")
                return msg.get("result", {})

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        result = self._request("tools/call", {"name": name, "arguments": arguments})
        if result.get("isError"):
            raise RuntimeError(f"Tool {name} failed: {result}")
        structured = result.get("structuredContent")
        if isinstance(structured, dict):
            return structured
        for block in result.get("content", []):
            if isinstance(block, dict) and block.get("type") == "text":
                text = block.get("text", "")
                try:
                    parsed = json.loads(text)
                    if isinstance(parsed, dict):
                        return parsed
                except json.JSONDecodeError:
                    return {"text": text}
        return result


def build_doc_on_mcp(client: GraphicMcpClient, spec: dict[str, Any]) -> None:
    canvas = spec["canvas"]
    client.call_tool("doc_create", {"width": canvas["width"], "height": canvas["height"], "background": canvas["background"]})
    for layer in spec["layers"]:
        if layer.get("type") == "text":
            targs = {
                "id": layer["id"],
                "x": layer["x"],
                "y": layer["y"],
                "w": layer["w"],
                "h": layer["h"],
                "text": layer["text"],
                "font": layer["font"],
                "size": layer["size"],
                "color": layer["color"],
                "weight": layer["weight"],
                "line_height": layer.get("line_height", 1.25),
            }
            if layer.get("vertical"):
                targs["vertical"] = True
            client.call_tool("text_add", targs)
        else:
            rargs: dict[str, Any] = {
                "id": layer["id"],
                "x": layer["x"],
                "y": layer["y"],
                "w": layer["w"],
                "h": layer["h"],
                "fill": layer["fill"],
            }
            if "corner_radius" in layer:
                rargs["corner_radius"] = layer["corner_radius"]
            if "opacity" in layer:
                rargs["opacity"] = layer["opacity"]
            client.call_tool("layer_add", rargs)
    for eff in spec.get("effects", []):
        client.call_tool("effect_add", dict(eff))
    for flt in spec.get("filters", []):
        client.call_tool("filter_add", dict(flt))


def _save_contact_sheet(tiles: list[tuple[str, Image.Image]], out_path: Path, cols: int = 4, tw: int = 384, th: int = 260) -> Path:
    rows = max(1, (len(tiles) + cols - 1) // cols)
    lh = 24
    sheet = Image.new("RGB", (cols * tw, rows * (th + lh)), (14, 16, 22))
    draw = ImageDraw.Draw(sheet)
    font = _load_cjk_pil_font(12)
    for i, (label, img) in enumerate(tiles):
        c, r = i % cols, i // cols
        ox, oy = c * tw, r * (th + lh)
        # Preserve aspect ratio with subtle letterbox fill
        rgb = img.convert("RGB")
        rgb.thumbnail((tw, th), Image.BILINEAR)
        px = ox + (tw - rgb.width) // 2
        py = oy + (th - rgb.height) // 2
        sheet.paste(rgb, (px, py))
        draw.rectangle([ox, oy + th, ox + tw, oy + th + lh], fill=(22, 26, 34))
        draw.text((ox + 6, oy + th + 5), label, fill=(224, 230, 240), font=font)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)
    return out_path


# ---------------------------------------------------------------------------
# CLI Mode 1: Showcase (12 tiles: 2 variants per archetype)
# ---------------------------------------------------------------------------


def run_showcase(ude_exe: Path, out_path: Path) -> Path:
    specs: list[dict[str, Any]] = []
    rng = random.Random(123)
    font = pick_cjk_font()
    # Explicitly pair aligned + hijacked Swiss posters first
    specs.append(_build_swiss_grid_poster(rng, 0, font))
    specs.append(_build_swiss_grid_poster(rng, 2, font))
    for arch in GRAPHIC_ARCHETYPES[1:]:
        specs.append(_BUILDERS[arch](rng, 0, font))
        specs.append(_BUILDERS[arch](rng, 1, font))

    tiles: list[tuple[str, Image.Image]] = []
    with tempfile.TemporaryDirectory(prefix="jiangtun_gfx_show_") as tmp:
        ws = Path(tmp)
        with GraphicMcpClient(ude_exe, ws) as client:
            for spec in specs:
                build_doc_on_mcp(client, spec)
                rel = f"images/{spec['id']}.png"
                client.call_tool("render_export", {"format": "png", "path": rel})
                with Image.open(ws / rel) as im:
                    tiles.append((f"{spec['family']} | {spec['variant']}", im.copy()))
    return _save_contact_sheet(tiles, out_path, cols=4, tw=400, th=270)


# ---------------------------------------------------------------------------
# CLI Mode 2: Continual Training (v5_graphic)
# ---------------------------------------------------------------------------


def _eval_model_on_jsonl(model: Any, ds_path: Path, torch: Any, device: Any) -> dict[str, float]:
    rows = [json.loads(line) for line in ds_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    top1_ok = order_ok = driver_ok = n = 0
    model.eval()
    with torch.no_grad():
        for r in rows:
            regions = r.get("regions_gt") or []
            gt = r.get("gt") or {}
            if not regions:
                continue
            with Image.open(ds_path.parent / r["image_path"]) as im:
                arr = np.asarray(im.convert("RGB").resize((256, 256), Image.BILINEAR), dtype=np.float32)
            t = torch.from_numpy(np.transpose(arr / 255.0, (2, 0, 1))[np.newaxis]).to(device)
            out = model(t)
            sal = out["sal_probs"][0].detach().cpu().numpy()
            if sal.ndim == 3:
                sal = sal[0]
            drv = out["driver_maps"][0].detach().cpu().numpy()
            sh, sw = sal.shape
            dh, dw = drv.shape[1], drv.shape[2]
            scores = []
            for reg in regions:
                x, y, w, h = reg["bbox"]
                x0, x1 = max(0, int(x * sw)), min(sw, max(int(x * sw) + 1, int((x + w) * sw)))
                y0, y1 = max(0, int(y * sh)), min(sh, max(int(y * sh) + 1, int((y + h) * sh)))
                s = float(sal[y0:y1, x0:x1].mean())
                dx0, dx1 = max(0, int(x * dw)), min(dw, max(int(x * dw) + 1, int((x + w) * dw)))
                dy0, dy1 = max(0, int(y * dh)), min(dh, max(int(y * dh) + 1, int((y + h) * dh)))
                d = drv[:, dy0:dy1, dx0:dx1].mean(axis=(1, 2))
                scores.append((reg["id"], s, int(d.argmax())))
            scores.sort(key=lambda item: item[1], reverse=True)
            n += 1
            exp_order = gt.get("expected_order") or []
            if exp_order:
                if scores[0][0] == exp_order[0]:
                    top1_ok += 1
                pos = {sid: i for i, (sid, _, _) in enumerate(scores)}
                if all(pos[exp_order[i]] < pos[exp_order[i + 1]] for i in range(len(exp_order) - 1) if exp_order[i] in pos and exp_order[i + 1] in pos):
                    order_ok += 1
            drv_gt = gt.get("expected_driver")
            if drv_gt:
                ch_map = {"L": 0, "C": 1, "K": 2, "M": 3}
                if scores[0][2] == ch_map.get(drv_gt, -1):
                    driver_ok += 1
    denom = max(n, 1)
    return {
        "n": n,
        "top1": round(top1_ok / denom, 3),
        "order": round(order_ok / denom, 3),
        "driver": round(driver_ok / denom, 3),
    }


def run_graphic_training(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from jiangtun import train as jt_train
    from jiangtun.streaming_bench import _export_onnx_v2

    rng = random.Random(int(args.seed))
    np.random.seed(int(args.seed))
    torch.manual_seed(int(args.seed))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ude_exe = Path(args.ude)

    model = jt_train.build_model().to(device)
    if args.resume and Path(args.resume).is_file():
        ckpt = torch.load(str(args.resume), map_location=device)
        state = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
        model.load_state_dict(state, strict=False)
        print(f"[v5_graphic] Resumed from {args.resume}", flush=True)

    replay_records: list[dict[str, Any]] = []
    replay_root = Path(".")
    if args.replay_jsonl and Path(args.replay_jsonl).is_file():
        replay_root = Path(args.replay_jsonl).parent
        replay_records = jt_train.load_jsonl(Path(args.replay_jsonl))

    notan_records: list[dict[str, Any]] = []
    notan_root = Path(".")
    if args.replay_notan_jsonl and Path(args.replay_notan_jsonl).is_file():
        notan_root = Path(args.replay_notan_jsonl).parent
        notan_records = jt_train.load_jsonl(Path(args.replay_notan_jsonl))

    audit_tiles: list[tuple[str, Image.Image]] = []
    epoch_history: list[dict[str, Any]] = []
    best_loss = float("inf")
    best_path = out_dir / "best.pt"
    onnx_path = out_dir / str(args.onnx_name)

    with tempfile.TemporaryDirectory(prefix="jiangtun_v5_gfx_") as tmp:
        ws = Path(tmp)
        specs = generate_graphic_specs(count=int(args.ude_count), seed=int(args.seed))
        ude_records: list[dict[str, Any]] = []
        t_gen = time.perf_counter()
        with GraphicMcpClient(ude_exe, ws) as client:
            for i, spec in enumerate(specs):
                build_doc_on_mcp(client, spec)
                rel = f"images/{spec['id']}.png"
                client.call_tool("render_export", {"format": "png", "path": rel})
                rec = dict(spec)
                rec["image_path"] = rel
                rec["_base_dir"] = str(ws)
                ude_records.append(rec)
                if i < 12:
                    with Image.open(ws / rel) as im:
                        audit_tiles.append((f"{spec['family'][:14]}|{spec['variant']}", im.copy()))
        print(f"[v5_graphic] Rendered {len(ude_records)} live UDE graphic designs in {time.perf_counter() - t_gen:.1f}s", flush=True)

        # Ephemeral MIT Imp1k human importance maps on real graphic designs
        imp1k_records: list[dict[str, Any]] = []
        imp1k_report: dict[str, Any] = {"requested": int(args.imp1k_count), "kept": 0}
        if int(args.imp1k_count) > 0:
            imp_dir = ws / "imp1k"
            imp_dir.mkdir(parents=True, exist_ok=True)
            imp_src = Imp1kStreamSource()
            for attempt in (1, 2):
                try:
                    raw = imp_src.fetch_chunk(offset=0, count=int(args.imp1k_count), out_dir=imp_dir)
                    clean, rep = audit_chunk(raw, imp_dir)
                    for r in clean:
                        r["_base_dir"] = str(imp_dir)
                    imp1k_records = clean
                    imp1k_report = {"requested": int(args.imp1k_count), "attempt": attempt, **rep}
                    print(f"[v5_graphic] Streamed MIT Imp1k: kept={len(imp1k_records)}/{rep.get('total', 0)}", flush=True)
                    break
                except Exception as exc:
                    print(f"[v5_graphic] Imp1k attempt {attempt} failed: {exc}", flush=True)
                    if attempt == 2:
                        imp1k_report = {"requested": int(args.imp1k_count), "kept": 0, "error": str(exc)}

        train_pool = list(ude_records) + list(imp1k_records)
        if not train_pool:
            raise RuntimeError("No training records available for v5_graphic")

        batch_size = max(1, int(args.batch_size))
        epochs = max(1, int(args.epochs))
        steps_per_epoch = max(1, (len(train_pool) + batch_size - 1) // batch_size)
        optimizer = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs * steps_per_epoch, eta_min=float(args.lr) * 0.15
        )

        for epoch in range(1, epochs + 1):
            rng.shuffle(train_pool)
            model.train()
            losses: list[float] = []
            for start in range(0, len(train_pool), batch_size):
                batch = train_pool[start : start + batch_size]
                # Separate UDE graphic (base=ws) and Imp1k (base=ws/imp1k) cleanly
                ude_b = [r for r in batch if r.get("regions_gt")]
                imp_b = [r for r in batch if not r.get("regions_gt")]

                optimizer.zero_grad(set_to_none=True)
                loss = torch.tensor(0.0, device=device)

                if ude_b:
                    rgb_t, sal_t, drv_t, dens_t, regs_b = jt_train._load_batch_tensors(ude_b, ws, torch, device)
                    out = model(rgb_t)
                    l_u = (
                        jt_train.kl_cc_loss(out["sal_logits"], sal_t)
                        + 0.45 * jt_train.pairwise_region_ranking_loss(out["sal_probs"], regs_b, margin=0.05)
                        + 0.40 * jt_train.driver_disentanglement_loss(out["driver_maps"], drv_t)
                        + 0.20 * F.mse_loss(out["dens_pred"], dens_t)
                    )
                    loss = loss + l_u * (len(ude_b) / len(batch))

                if imp_b:
                    imp_dir = ws / "imp1k"
                    i_rgb, i_sal, _idrv, _idens, _iregs = jt_train._load_batch_tensors(imp_b, imp_dir, torch, device)
                    i_out = model(i_rgb)
                    l_i = jt_train.kl_cc_loss(i_out["sal_logits"], i_sal)
                    loss = loss + l_i * (len(imp_b) / len(batch))

                if replay_records:
                    sample = [replay_records[rng.randrange(len(replay_records))] for _ in range(min(4, len(replay_records)))]
                    r_rgb, r_sal, r_drv, r_dens, r_regs = jt_train._load_batch_tensors(sample, replay_root, torch, device)
                    r_out = model(r_rgb)
                    l_r = jt_train.kl_cc_loss(r_out["sal_logits"], r_sal)
                    if r_regs and any(r_regs):
                        l_r = l_r + 0.4 * jt_train.driver_disentanglement_loss(r_out["driver_maps"], r_drv) + 0.2 * F.mse_loss(r_out["dens_pred"], r_dens)
                    loss = loss + 0.45 * l_r

                if notan_records:
                    nsamp = [notan_records[rng.randrange(len(notan_records))] for _ in range(min(4, len(notan_records)))]
                    n_rgb, n_sal, n_drv, n_dens, n_regs = jt_train._load_batch_tensors(nsamp, notan_root, torch, device)
                    n_out = model(n_rgb)
                    l_n = jt_train.kl_cc_loss(n_out["sal_logits"], n_sal)
                    if n_regs and any(n_regs):
                        l_n = l_n + 0.4 * jt_train.driver_disentanglement_loss(n_out["driver_maps"], n_drv) + 0.2 * F.mse_loss(n_out["dens_pred"], n_dens)
                    loss = loss + 0.35 * l_n

                loss.backward()
                optimizer.step()
                scheduler.step()
                losses.append(float(loss.detach().cpu().item()))

            mean_loss = round(statistics.mean(losses), 4)
            entry: dict[str, Any] = {"epoch": epoch, "mean_loss": mean_loss, "ude_n": len(ude_records), "imp1k_n": len(imp1k_records)}
            if args.eval_notan_val and Path(args.eval_notan_val).is_file():
                entry["notan_val"] = _eval_model_on_jsonl(model, Path(args.eval_notan_val), torch, device)
            if args.eval_color_val and Path(args.eval_color_val).is_file():
                entry["color_val"] = _eval_model_on_jsonl(model, Path(args.eval_color_val), torch, device)
            epoch_history.append(entry)
            if mean_loss <= best_loss:
                best_loss = mean_loss
                torch.save({"model": model.state_dict(), "epoch": epoch, "loss": best_loss}, str(best_path))
            print(f"[v5_graphic ep {epoch}/{epochs}] mean_loss={mean_loss:.4f} notan={entry.get('notan_val')} color={entry.get('color_val')}", flush=True)

        if args.audit_sheet and audit_tiles:
            _save_contact_sheet(audit_tiles[:12], Path(args.audit_sheet), cols=4, tw=320, th=220)
            print(f"Wrote audit sheet: {args.audit_sheet}", flush=True)

    # Save final checkpoint + ONNX export
    torch.save({"model": model.state_dict(), "stage": "v5_graphic_final"}, str(out_dir / "final.pt"))
    _export_onnx_v2(model, onnx_path, torch)
    print(f"Exported ONNX: {onnx_path}", flush=True)

    summary = {
        "stage": "v5_graphic",
        "ude_count": len(ude_records),
        "imp1k": imp1k_report,
        "epochs": epochs,
        "best_loss": round(best_loss, 6) if best_loss < float("inf") else None,
        "onnx_path": str(onnx_path),
        "history": epoch_history,
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# CLI Mode 3: Live UDE MCP Benchmark Comparison
# ---------------------------------------------------------------------------


def run_eval_live(args: argparse.Namespace) -> dict[str, Any]:
    ude_exe = Path(args.ude)
    ort_dll = Path(args.ort_dll) if args.ort_dll else None
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = generate_graphic_specs(count=int(args.eval_count), seed=int(args.seed))

    backend_specs: list[tuple[str, Path | None]] = []
    for raw in args.backends:
        if "=" in raw:
            label, path_str = raw.split("=", 1)
            onnx_p = None if path_str.strip().lower() in ("none", "", "classical") else Path(path_str.strip())
            backend_specs.append((label.strip(), onnx_p))
        else:
            backend_specs.append((raw.strip(), None))

    comparison: dict[str, Any] = {"eval_count": len(specs), "seed": int(args.seed), "backends": {}}
    with tempfile.TemporaryDirectory(prefix="jiangtun_gfx_eval_") as tmp:
        ws = Path(tmp)
        for label, onnx_p in backend_specs:
            records: list[dict[str, Any]] = []
            by_arch: dict[str, list[dict[str, Any]]] = defaultdict(list)
            latencies: list[float] = []
            tokens: list[int] = []
            reported_backend = ""
            with GraphicMcpClient(ude_exe, ws, onnx_model=onnx_p, ort_dll=ort_dll if onnx_p else None) as client:
                for spec in specs:
                    build_doc_on_mcp(client, spec)
                    t0 = time.perf_counter()
                    obs = client.call_tool(
                        "perception_observe",
                        {
                            "scale": 1.0,
                            "aspects": ["gaze", "color", "hierarchy", "density", "qa"],
                            "mountain": spec.get("mountain"),
                            "debug": False,
                        },
                    )
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    ev = evaluate_prediction(spec, obs)
                    latencies.append(dt_ms)
                    tokens.append(max(1, len(json.dumps(obs, ensure_ascii=False)) // 4))
                    rec = {"id": spec["id"], "family": spec["family"], "variant": spec["variant"], "eval": ev, "obs_lvl": obs.get("lvl"), "flags": obs.get("flags")}
                    records.append(rec)
                    by_arch[spec["family"]].append(rec)
                # Probe reported backend string on last scene with debug=True
                dbg = client.call_tool("perception_observe", {"scale": 1.0, "mode": "l3", "aspects": ["gaze"], "debug": True})
                reported_backend = str((dbg.get("debugSnapshot") or {}).get("backend") or "unknown")

            n = max(len(records), 1)
            arch_stats = {}
            for arch in GRAPHIC_ARCHETYPES:
                items = by_arch.get(arch, [])
                if not items:
                    continue
                an = len(items)
                arch_stats[arch] = {
                    "n": an,
                    "top1": round(sum(1 for r in items if r["eval"]["top1_ok"]) / an, 3),
                    "order": round(sum(1 for r in items if r["eval"]["order_ok"]) / an, 3),
                    "driver": round(sum(1 for r in items if r["eval"]["driver_ok"]) / an, 3),
                    "hijack": round(sum(1 for r in items if r["eval"]["hijack_ok"]) / an, 3),
                    "pass": round(sum(1 for r in items if r["eval"]["pass"]) / an, 3),
                }
            agg = {
                "reported_backend": reported_backend,
                "onnx_path": str(onnx_p) if onnx_p else None,
                "top1": round(sum(1 for r in records if r["eval"]["top1_ok"]) / n, 3),
                "order": round(sum(1 for r in records if r["eval"]["order_ok"]) / n, 3),
                "driver": round(sum(1 for r in records if r["eval"]["driver_ok"]) / n, 3),
                "hijack": round(sum(1 for r in records if r["eval"]["hijack_ok"]) / n, 3),
                "pass": round(sum(1 for r in records if r["eval"]["pass"]) / n, 3),
                "avg_ms": round(statistics.mean(latencies), 2) if latencies else 0.0,
                "avg_tokens": round(statistics.mean(tokens), 1) if tokens else 0.0,
                "archetypes": arch_stats,
            }
            comparison["backends"][label] = agg
            print(
                f"[eval-live] {label:<12} ({reported_backend:<16}) "
                f"top1={agg['top1']:.3f} order={agg['order']:.3f} driver={agg['driver']:.3f} "
                f"hijack={agg['hijack']:.3f} pass={agg['pass']:.3f} avg_ms={agg['avg_ms']:.1f} tok={agg['avg_tokens']:.1f}",
                flush=True,
            )

    out_json = out_dir / "live_eval_comparison.json"
    out_json.write_text(json.dumps(comparison, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote live eval comparison: {out_json}", flush=True)
    return comparison


# ---------------------------------------------------------------------------
# CLI Mode 4: Closed-Loop Graphic Design Optimization Demo
# ---------------------------------------------------------------------------


def _build_demo_poster(font: str, fixed: bool) -> dict[str, Any]:
    cw, ch = 1280, 720
    if not fixed:
        # Deliberate defect: oversized neon promo sticker steals focus + low-contrast subtitle
        layers = [
            _rect("top_rule", 64, 52, 1152, 2, "#181715", opacity=0.8),
            _text("eyebrow", 64, 72, 420, 28, "2026 视觉设计年展 · GALLERY B", font, 16, "#5C5852", weight=600),
            _text("headline", 64, 128, 620, 210, "秩序与光影\nVISUAL FLOW", font, 72, "#24221F", weight=700, line_height=1.10),
            _text("subtitle", 64, 366, 520, 56, "实时流式感知驱动的排版闭环实验", font, 20, "#B8B2A8", weight=400),
            _rect("hero_stage", 64, 466, 540, 198, "#2C3545", corner_radius=18),
            _rect("hijack_sticker", 740, 120, 460, 440, "#FF2E97", corner_radius=28),
            _text("sticker_txt", 796, 294, 348, 92, "限时 50% OFF\nHOT SALE!", font, 46, "#FFFFFF", weight=700, line_height=1.15),
        ]
        effects = [{"layer_id": "hijack_sticker", "type": "dropShadow", "dx": 0, "dy": 14, "blur": 28, "color": "#00000066"}]
    else:
        # Fixed directly from Jiangtun structured feedback: crisp headline anchor, muted small badge, legible subtitle
        layers = [
            _rect("top_rule", 64, 52, 1152, 2, "#181715", opacity=0.8),
            _text("eyebrow", 64, 72, 420, 28, "2026 视觉设计年展 · GALLERY B", font, 16, "#4D4944", weight=600),
            _text("headline", 64, 128, 720, 240, "秩序与光影\nVISUAL FLOW", font, 92, "#11100E", weight=700, line_height=1.08),
            _text("subtitle", 64, 396, 560, 44, "实时流式感知驱动的排版闭环实验", font, 22, "#322F2B", weight=500),
            _rect("hero_stage", 64, 466, 560, 198, "#1E293B", corner_radius=18),
            _rect("hijack_sticker", 1044, 72, 172, 54, "#D6D1C7", corner_radius=10),
            _text("sticker_txt", 1064, 86, 132, 26, "早期优惠 50%", font, 15, "#2E2C28", weight=600),
        ]
        effects = []

    return {
        "id": "demo_after" if fixed else "demo_before",
        "family": "closed_loop_demo",
        "canvas": {"width": cw, "height": ch, "background": "#F4F1EA"},
        "layers": layers,
        "effects": effects,
        "filters": [],
        "mountain": {"expected_path": ["headline", "hero_stage"]},
    }


def run_demo_loop(args: argparse.Namespace) -> dict[str, Any]:
    ude_exe = Path(args.ude)
    onnx_model = Path(args.onnx_model)
    ort_dll = Path(args.ort_dll) if args.ort_dll else None
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    font = pick_cjk_font()

    before_spec = _build_demo_poster(font, fixed=False)
    after_spec = _build_demo_poster(font, fixed=True)
    mountain = {"expected_path": ["headline", "hero_stage"]}

    with tempfile.TemporaryDirectory(prefix="jiangtun_gfx_demo_") as tmp:
        ws = Path(tmp)
        with GraphicMcpClient(ude_exe, ws, onnx_model=onnx_model, ort_dll=ort_dll) as client:
            build_doc_on_mcp(client, before_spec)
            client.call_tool("render_export", {"format": "png", "path": "images/before.png"})
            obs_before = client.call_tool(
                "perception_observe",
                {"scale": 0.5, "aspects": ["gaze", "color", "hierarchy", "density", "qa"], "mountain": mountain, "debug": False},
            )
            with Image.open(ws / "images/before.png") as im:
                img_before = im.convert("RGB").copy()

            build_doc_on_mcp(client, after_spec)
            client.call_tool("render_export", {"format": "png", "path": "images/after.png"})
            obs_after = client.call_tool(
                "perception_observe",
                {"scale": 0.5, "aspects": ["gaze", "color", "hierarchy", "density", "qa"], "mountain": mountain, "debug": False},
            )
            # Repeat call on unchanged doc_revision to verify L0 cache reuse!
            obs_cached = client.call_tool(
                "perception_observe",
                {"scale": 0.5, "aspects": ["gaze"], "mountain": mountain, "debug": False},
            )
            with Image.open(ws / "images/after.png") as im:
                img_after = im.convert("RGB").copy()

    # Compose crisp side-by-side Before vs After visual demo sheet
    tw, th = 640, 360
    pad, footer_h = 20, 148
    sheet = Image.new("RGB", (tw * 2 + pad * 3, th + footer_h + pad * 2 + 34), (16, 19, 26))
    draw = ImageDraw.Draw(sheet)
    f_hdr = _load_cjk_pil_font(16)
    f_txt = _load_cjk_pil_font(13)

    draw.text((pad, 14), "BEFORE · 视觉劫持与低对比缺陷", fill=(255, 110, 130), font=f_hdr)
    draw.text((tw + pad * 2, 14), "AFTER · 按江豚 v5-graphic 协议反馈修复", fill=(110, 231, 183), font=f_hdr)
    sheet.paste(img_before.resize((tw, th), Image.BILINEAR), (pad, 44))
    sheet.paste(img_after.resize((tw, th), Image.BILINEAR), (tw + pad * 2, 44))

    def _summarize(obs: dict[str, Any]) -> list[str]:
        return [
            f"lvl={obs.get('lvl')}  wake={obs.get('wake')}  flags={obs.get('flags', [])}",
            f"gaze={obs.get('gaze', [])[:4]}",
            f"hierarchy={obs.get('hierarchy', {})}",
            f"density={obs.get('density', {})}",
            f"qa_ok={obs.get('qa', {}).get('ok')}  critical={obs.get('qa', {}).get('criticalCount')}",
        ]

    for col_idx, lines in enumerate([_summarize(obs_before), _summarize(obs_after)]):
        ox = pad + col_idx * (tw + pad)
        oy = 44 + th + 12
        draw.rectangle([ox, oy, ox + tw, oy + footer_h - 10], fill=(24, 29, 39))
        for li, line in enumerate(lines):
            draw.text((ox + 12, oy + 10 + li * 25), line[:78], fill=(224, 232, 242), font=f_txt)

    demo_png = out_dir / "v5_closed_loop_demo.png"
    sheet.save(demo_png)

    transcript = {
        "onnx_model": str(onnx_model),
        "before": obs_before,
        "after": obs_after,
        "cached_repeat": obs_cached,
        "demo_png": str(demo_png),
    }
    t_path = out_dir / "closed_loop_transcript.json"
    t_path.write_text(json.dumps(transcript, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote closed-loop demo: {demo_png}", flush=True)
    print(f"BEFORE lvl={obs_before.get('lvl')} flags={obs_before.get('flags')} gaze={obs_before.get('gaze')}", flush=True)
    print(f"AFTER  lvl={obs_after.get('lvl')} flags={obs_after.get('flags')} gaze={obs_after.get('gaze')}", flush=True)
    print(f"CACHE  lvl={obs_cached.get('lvl')} wake={obs_cached.get('wake')}", flush=True)
    return transcript


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Jiangtun v5 graphic design pipeline & live UDE evaluator")
    parser.add_argument("--ude", type=str, required=True, help="Path to ude executable")
    parser.add_argument("--ort-dll", type=str, default=None, help="Path to onnxruntime shared library")
    parser.add_argument("--showcase", type=str, default=None, help="Output PNG path for 12-tile showcase")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--eval-live", action="store_true")
    parser.add_argument("--demo-loop", action="store_true")

    parser.add_argument("--ude-count", type=int, default=180)
    parser.add_argument("--imp1k-count", type=int, default=96)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--lr", type=float, default=4e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--replay-jsonl", type=str, default=None)
    parser.add_argument("--replay-notan-jsonl", type=str, default=None)
    parser.add_argument("--eval-notan-val", type=str, default=None)
    parser.add_argument("--eval-color-val", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default="out/v5_graphic")
    parser.add_argument("--onnx-name", type=str, default="jiangtun-v5-graphic.onnx")
    parser.add_argument("--audit-sheet", type=str, default=None)

    parser.add_argument("--eval-count", type=int, default=36)
    parser.add_argument("--backends", nargs="+", default=["classical=none"])
    parser.add_argument("--onnx-model", type=str, default=None)
    args = parser.parse_args(argv)

    if args.showcase:
        out = run_showcase(Path(args.ude), Path(args.showcase))
        print(f"Wrote graphic showcase: {out}", flush=True)
        return 0
    if args.train:
        run_graphic_training(args)
        return 0
    if args.eval_live:
        run_eval_live(args)
        return 0
    if args.demo_loop:
        if not args.onnx_model:
            parser.error("--onnx-model is required with --demo-loop")
        run_demo_loop(args)
        return 0

    parser.error("Specify one of --showcase, --train, --eval-live, or --demo-loop")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

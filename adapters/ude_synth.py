#!/usr/bin/env python3
"""Synthetic ground-truth dataset generator and evaluator for Jiangtun perception.

Stdlib-only tool that generates deterministic multi-family visual scenes with
known perceptual ground truth, optionally renders and observes them via a
persistent ``ude mcp --stdio`` subprocess, and evaluates predicted gaze/flags.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

NOTAN_FAMILIES = (
    "scale_dominance",
    "luma_contrast",
    "noise_invariance",
    "hierarchy_3step",
    "notan_crowding",
)
COLOR_FAMILIES = (
    "chroma_pop",
    "hijack_pair",
    "chroma_override",
)
LAYOUT_FAMILIES = (
    "poster_typography",
)
FAMILIES = NOTAN_FAMILIES + COLOR_FAMILIES
ALL_FAMILIES = FAMILIES + LAYOUT_FAMILIES
PAIRED_FAMILIES = ("noise_invariance", "hijack_pair", "chroma_override")
STAGES = ("all", "notan", "color", "layout")

BG_NOTAN = "#161616"
BG_DARK = "#14181E"
VIVID_HUES = ("#FF3B1F", "#C3FF38", "#00E5FF", "#FF2E97", "#FFB800")
CHROMA_OVERRIDE_ACCENTS = ("#FF3B1F", "#C3FF38", "#00E5FF")


def family_stage(family: str) -> str:
    """Return curriculum stage ('notan', 'color', or 'layout') for a scene family."""
    if family in NOTAN_FAMILIES:
        return "notan"
    if family in LAYOUT_FAMILIES:
        return "layout"
    return "color"


def _parse_hex_rgb(color: str) -> tuple[int, int, int]:
    s = color.strip().lstrip("#")
    if len(s) != 6:
        raise ValueError(f"Expected #RRGGBB color, got {color!r}")
    return int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)


def matched_bt709_gray(color: str) -> str:
    """Return a neutral #YYYYYY hex color matched in BT.709 luminance."""
    r, g, b = _parse_hex_rgb(color)
    y = max(0, min(255, round(0.2126 * r + 0.7152 * g + 0.0722 * b)))
    return f"#{y:02X}{y:02X}{y:02X}"


def _clamp_int(val: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, val))


def _place_in_slot(
    rng: random.Random,
    slot: tuple[int, int, int, int],
    w: int,
    h: int,
) -> tuple[int, int, int, int]:
    """Place a w x h rectangle strictly inside slot (sx, sy, sw, sh)."""
    sx, sy, sw, sh = slot
    rw = _clamp_int(w, 12, max(12, sw))
    rh = _clamp_int(h, 12, max(12, sh))
    dx = max(0, sw - rw)
    dy = max(0, sh - rh)
    x = sx + (rng.randint(0, dx) if dx > 0 else 0)
    y = sy + (rng.randint(0, dy) if dy > 0 else 0)
    return x, y, rw, rh


def _two_slots(
    rng: random.Random,
    size: int,
    margin: int,
    gap: int,
) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int]]:
    """Split safe interior into two strictly disjoint slots."""
    usable = size - 2 * margin
    half = (usable - gap) // 2
    if rng.random() < 0.5:
        s1 = (margin, margin, half, usable)
        s2 = (margin + half + gap, margin, half, usable)
    else:
        s1 = (margin, margin, usable, half)
        s2 = (margin, margin + half + gap, usable, half)
    if rng.random() < 0.5:
        return s1, s2
    return s2, s1


def _three_slots(
    rng: random.Random,
    size: int,
    margin: int,
    gap: int,
) -> list[tuple[int, int, int, int]]:
    """Split safe interior into three strictly disjoint slots."""
    usable = size - 2 * margin
    top_h = int(usable * 0.52)
    bot_h = usable - top_h - gap
    bot_w = (usable - gap) // 2
    if rng.random() < 0.5:
        slots = [
            (margin, margin, usable, top_h),
            (margin, margin + top_h + gap, bot_w, bot_h),
            (margin + bot_w + gap, margin + top_h + gap, bot_w, bot_h),
        ]
    else:
        slots = [
            (margin, margin + bot_h + gap, usable, top_h),
            (margin, margin, bot_w, bot_h),
            (margin + bot_w + gap, margin, bot_w, bot_h),
        ]
    rng.shuffle(slots)
    return slots


def _make_layer(layer_id: str, rect: tuple[int, int, int, int], fill: str) -> dict[str, Any]:
    x, y, w, h = rect
    return {"id": layer_id, "x": x, "y": y, "w": w, "h": h, "fill": fill}


def _distribute_counts(total: int, families: tuple[str, ...] = FAMILIES) -> dict[str, int]:
    """Distribute total scenes across families, keeping paired families even."""
    base = total // len(families)
    rem = total % len(families)
    counts = {f: base for f in families}
    for i in range(rem):
        counts[families[i]] += 1
    non_paired = [f for f in families if f not in PAIRED_FAMILIES]
    sink = non_paired[0] if non_paired else families[0]
    for paired in PAIRED_FAMILIES:
        if paired in counts and counts[paired] >= 2 and counts[paired] % 2 == 1:
            counts[paired] -= 1
            counts[sink] += 1
    return counts


def _build_scale_dominance(
    rng: random.Random,
    idx: int,
    size: int,
    margin: int,
    gap: int,
) -> dict[str, Any]:
    slot_a, slot_b = _two_slots(rng, size, margin, gap)
    max_aw, max_ah = slot_a[2], slot_a[3]
    primary_w = int(max_aw * rng.uniform(0.76, 0.92))
    primary_h = int(max_ah * rng.uniform(0.70, 0.90))
    secondary_side = int(min(slot_b[2], slot_b[3]) * rng.uniform(0.28, 0.42))
    neutral_fill = rng.choice(("#DEDEDE", "#E8E8E8", "#D0D0D0"))
    return {
        "id": f"scale_dominance_{idx:03d}",
        "family": "scale_dominance",
        "stage": "notan",
        "pair_id": None,
        "variant": "single",
        "canvas": {"width": size, "height": size, "background": BG_NOTAN},
        "layers": [
            _make_layer("primary", _place_in_slot(rng, slot_a, primary_w, primary_h), neutral_fill),
            _make_layer(
                "secondary",
                _place_in_slot(rng, slot_b, secondary_side, secondary_side),
                neutral_fill,
            ),
        ],
        "filters": [],
        "mountain": None,
        "gt": {
            "expected_first": "primary",
            "expected_order": ["primary", "secondary"],
            "expected_driver": "L",
            "expect_hijack": None,
        },
    }


def _build_luma_contrast(
    rng: random.Random,
    idx: int,
    size: int,
    margin: int,
    gap: int,
) -> dict[str, Any]:
    slot_a, slot_b = _two_slots(rng, size, margin, gap)
    w = int(min(slot_a[2], slot_b[2]) * rng.uniform(0.68, 0.86))
    h = int(min(slot_a[3], slot_b[3]) * rng.uniform(0.68, 0.86))
    return {
        "id": f"luma_contrast_{idx:03d}",
        "family": "luma_contrast",
        "stage": "notan",
        "pair_id": None,
        "variant": "single",
        "canvas": {"width": size, "height": size, "background": BG_NOTAN},
        "layers": [
            _make_layer("high_luma", _place_in_slot(rng, slot_a, w, h), "#EAEAEA"),
            _make_layer("low_luma", _place_in_slot(rng, slot_b, w, h), "#343434"),
        ],
        "filters": [],
        "mountain": None,
        "gt": {
            "expected_first": "high_luma",
            "expected_order": ["high_luma", "low_luma"],
            "expected_driver": "L",
            "expect_hijack": None,
        },
    }


def _build_chroma_pop(
    rng: random.Random,
    idx: int,
    size: int,
    margin: int,
    gap: int,
) -> dict[str, Any]:
    slot_a, slot_b = _two_slots(rng, size, margin, gap)
    w = int(min(slot_a[2], slot_b[2]) * rng.uniform(0.68, 0.86))
    h = int(min(slot_a[3], slot_b[3]) * rng.uniform(0.68, 0.86))
    vivid = VIVID_HUES[idx % len(VIVID_HUES)]
    gray_peer = matched_bt709_gray(vivid)
    return {
        "id": f"chroma_pop_{idx:03d}",
        "family": "chroma_pop",
        "stage": "color",
        "pair_id": None,
        "variant": "single",
        "canvas": {"width": size, "height": size, "background": BG_DARK},
        "layers": [
            _make_layer("chroma_pop", _place_in_slot(rng, slot_a, w, h), vivid),
            _make_layer("neutral_peer", _place_in_slot(rng, slot_b, w, h), gray_peer),
        ],
        "filters": [],
        "mountain": None,
        "gt": {
            "expected_first": "chroma_pop",
            "expected_order": ["chroma_pop", "neutral_peer"],
            "expected_driver": "C",
            "expect_hijack": None,
        },
    }


def _build_noise_invariance_pair(
    rng: random.Random,
    pair_idx: int,
    size: int,
    margin: int,
    gap: int,
) -> list[dict[str, Any]]:
    pair_id = f"noise_pair_{pair_idx:03d}"
    slot_a, slot_b = _two_slots(rng, size, margin, gap)
    focal_w = int(slot_a[2] * rng.uniform(0.74, 0.90))
    focal_h = int(slot_a[3] * rng.uniform(0.70, 0.88))
    sec_w = int(slot_b[2] * rng.uniform(0.34, 0.50))
    sec_h = int(slot_b[3] * rng.uniform(0.34, 0.50))
    focal_rect = _place_in_slot(rng, slot_a, focal_w, focal_h)
    sec_rect = _place_in_slot(rng, slot_b, sec_w, sec_h)
    layers = [
        _make_layer("focal", focal_rect, "#E8E8E8"),
        _make_layer("secondary", sec_rect, "#4A4A4A"),
    ]
    gt = {
        "expected_first": "focal",
        "expected_order": ["focal", "secondary"],
        "expected_driver": "L",
        "expect_hijack": None,
    }
    clean = {
        "id": f"{pair_id}_clean",
        "family": "noise_invariance",
        "stage": "notan",
        "pair_id": pair_id,
        "variant": "clean",
        "canvas": {"width": size, "height": size, "background": BG_NOTAN},
        "layers": [dict(l) for l in layers],
        "filters": [],
        "mountain": None,
        "gt": dict(gt),
    }
    noisy = {
        "id": f"{pair_id}_noisy",
        "family": "noise_invariance",
        "stage": "notan",
        "pair_id": pair_id,
        "variant": "noisy",
        "canvas": {"width": size, "height": size, "background": BG_NOTAN},
        "layers": [dict(l) for l in layers],
        "filters": [{"type": "filmGrain", "amount": 0.08, "scale": 1.5}],
        "mountain": None,
        "gt": dict(gt),
    }
    return [clean, noisy]


def _build_hierarchy_3step(
    rng: random.Random,
    idx: int,
    size: int,
    margin: int,
    gap: int,
) -> dict[str, Any]:
    slots = _three_slots(rng, size, margin, gap)
    # Assign tier1 to the largest slot by area so it clearly dominates.
    slots_sorted = sorted(slots, key=lambda s: s[2] * s[3], reverse=True)
    s1, s2, s3 = slots_sorted
    r1 = _place_in_slot(rng, s1, int(s1[2] * 0.84), int(s1[3] * 0.82))
    r2 = _place_in_slot(rng, s2, int(s2[2] * 0.72), int(s2[3] * 0.70))
    r3 = _place_in_slot(rng, s3, int(s3[2] * 0.42), int(s3[3] * 0.42))
    return {
        "id": f"hierarchy_3step_{idx:03d}",
        "family": "hierarchy_3step",
        "stage": "notan",
        "pair_id": None,
        "variant": "single",
        "canvas": {"width": size, "height": size, "background": BG_NOTAN},
        "layers": [
            _make_layer("tier1", r1, "#F0F0F0"),
            _make_layer("tier2", r2, "#8E8E8E"),
            _make_layer("tier3", r3, "#3A3A3A"),
        ],
        "filters": [],
        "mountain": None,
        "gt": {
            "expected_first": "tier1",
            "expected_order": ["tier1", "tier2", "tier3"],
            "expected_driver": "L",
            "expect_hijack": None,
        },
    }


def _build_notan_crowding(
    rng: random.Random,
    idx: int,
    size: int,
    margin: int,
    gap: int,
) -> dict[str, Any]:
    """1 clean bright focal block vs 4-6 tightly packed dim/mid-gray clutter rects."""
    slot_a, slot_b = _two_slots(rng, size, margin, gap)
    focal_w = int(slot_a[2] * rng.uniform(0.70, 0.88))
    focal_h = int(slot_a[3] * rng.uniform(0.66, 0.86))
    focal_rect = _place_in_slot(rng, slot_a, focal_w, focal_h)

    n_clutter = rng.randint(4, 6)
    sx, sy, sw, sh = slot_b
    # Choose grid orientation matching slot aspect ratio so cells stay balanced.
    if sw >= sh:
        cols, rows = 3, 2
    else:
        cols, rows = 2, 3
    inner_gap = max(2, min(8, min(sw, sh) // 18))
    cell_w = max(8, (sw - inner_gap * (cols - 1)) // cols)
    cell_h = max(8, (sh - inner_gap * (rows - 1)) // rows)

    cells: list[tuple[int, int, int, int]] = []
    for r in range(rows):
        for c in range(cols):
            cx = sx + c * (cell_w + inner_gap)
            cy = sy + r * (cell_h + inner_gap)
            cells.append((cx, cy, cell_w, cell_h))
    rng.shuffle(cells)

    clutter_fills = ("#444444", "#505050", "#5C5C5C", "#666666", "#3E3E3E", "#707070")
    layers = [_make_layer("focal", focal_rect, "#E8E8E8")]
    for ci in range(n_clutter):
        cx, cy, cw, ch = cells[ci]
        rw = max(6, int(cw * rng.uniform(0.70, 0.92)))
        rh = max(6, int(ch * rng.uniform(0.70, 0.92)))
        dx = max(0, cw - rw)
        dy = max(0, ch - rh)
        x = cx + (rng.randint(0, dx) if dx > 0 else 0)
        y = cy + (rng.randint(0, dy) if dy > 0 else 0)
        fill = clutter_fills[rng.randrange(len(clutter_fills))]
        layers.append(_make_layer(f"clutter_{ci}", (x, y, rw, rh), fill))

    return {
        "id": f"notan_crowding_{idx:03d}",
        "family": "notan_crowding",
        "stage": "notan",
        "pair_id": None,
        "variant": "single",
        "canvas": {"width": size, "height": size, "background": BG_NOTAN},
        "layers": layers,
        "filters": [],
        "mountain": None,
        "gt": {
            "expected_first": "focal",
            "expected_order": ["focal"],
            "expected_driver": "L",
            "expect_hijack": None,
        },
    }


def _build_hijack_pair(
    rng: random.Random,
    pair_idx: int,
    size: int,
    margin: int,
    gap: int,
) -> list[dict[str, Any]]:
    pair_id = f"hijack_pair_{pair_idx:03d}"
    slot_a, slot_b = _two_slots(rng, size, margin, gap)
    accent = VIVID_HUES[pair_idx % len(VIVID_HUES)]
    mountain = {"expected_path": ["title", "decor"]}

    aligned = {
        "id": f"{pair_id}_aligned",
        "family": "hijack_pair",
        "stage": "color",
        "pair_id": pair_id,
        "variant": "aligned",
        "canvas": {"width": size, "height": size, "background": BG_DARK},
        "layers": [
            _make_layer(
                "title",
                _place_in_slot(rng, slot_a, int(slot_a[2] * 0.84), int(slot_a[3] * 0.80)),
                "#EEF1F5",
            ),
            _make_layer(
                "decor",
                _place_in_slot(rng, slot_b, int(slot_b[2] * 0.34), int(slot_b[3] * 0.34)),
                "#3B424E",
            ),
        ],
        "filters": [],
        "mountain": mountain,
        "gt": {
            "expected_first": "title",
            "expected_order": ["title", "decor"],
            "expected_driver": "L",
            "expect_hijack": False,
        },
    }
    hijacked = {
        "id": f"{pair_id}_hijacked",
        "family": "hijack_pair",
        "stage": "color",
        "pair_id": pair_id,
        "variant": "hijacked",
        "canvas": {"width": size, "height": size, "background": BG_DARK},
        "layers": [
            _make_layer(
                "title",
                _place_in_slot(rng, slot_a, int(slot_a[2] * 0.34), int(slot_a[3] * 0.34)),
                "#3B424E",
            ),
            _make_layer(
                "decor",
                _place_in_slot(rng, slot_b, int(slot_b[2] * 0.86), int(slot_b[3] * 0.84)),
                accent,
            ),
        ],
        "filters": [],
        "mountain": mountain,
        "gt": {
            "expected_first": "decor",
            "expected_order": ["decor", "title"],
            "expected_driver": None,
            "expect_hijack": True,
        },
    }
    return [aligned, hijacked]


def _build_chroma_override_pair(
    rng: random.Random,
    pair_idx: int,
    size: int,
    margin: int,
    gap: int,
) -> list[dict[str, Any]]:
    """Paired (notan_base, chroma_boosted) with identical geometry."""
    pair_id = f"chroma_override_{pair_idx:03d}"
    slot_a, slot_b = _two_slots(rng, size, margin, gap)
    large_w = int(slot_a[2] * rng.uniform(0.76, 0.90))
    large_h = int(slot_a[3] * rng.uniform(0.74, 0.88))
    target_w = int(slot_b[2] * rng.uniform(0.54, 0.68))
    target_h = int(slot_b[3] * rng.uniform(0.54, 0.68))
    large_rect = _place_in_slot(rng, slot_a, large_w, large_h)
    target_rect = _place_in_slot(rng, slot_b, target_w, target_h)
    accent = CHROMA_OVERRIDE_ACCENTS[pair_idx % len(CHROMA_OVERRIDE_ACCENTS)]
    muted_gray = rng.choice(("#777777", "#808080"))

    notan_base = {
        "id": f"{pair_id}_notan_base",
        "family": "chroma_override",
        "stage": "color",
        "pair_id": pair_id,
        "variant": "notan_base",
        "canvas": {"width": size, "height": size, "background": BG_DARK},
        "layers": [
            _make_layer("neutral_large", large_rect, "#CCCCCC"),
            _make_layer("accent_target", target_rect, "#666666"),
        ],
        "filters": [],
        "mountain": None,
        "gt": {
            "expected_first": "neutral_large",
            "expected_order": ["neutral_large", "accent_target"],
            "expected_driver": "L",
            "expect_hijack": None,
        },
    }
    chroma_boosted = {
        "id": f"{pair_id}_chroma_boosted",
        "family": "chroma_override",
        "stage": "color",
        "pair_id": pair_id,
        "variant": "chroma_boosted",
        "canvas": {"width": size, "height": size, "background": BG_DARK},
        "layers": [
            _make_layer("neutral_large", large_rect, muted_gray),
            _make_layer("accent_target", target_rect, accent),
        ],
        "filters": [],
        "mountain": None,
        "gt": {
            "expected_first": "accent_target",
            "expected_order": ["accent_target", "neutral_large"],
            "expected_driver": "C",
            "expect_hijack": None,
        },
    }
    return [notan_base, chroma_boosted]


def _build_poster_typography(
    rng: random.Random,
    idx: int,
    size: int,
    margin: int,
) -> dict[str, Any]:
    """Layout poster scene with container card, bold title, muted meta, and accent badge."""
    dark_card = (idx % 2 == 0)
    bg = "#0E1116" if dark_card else "#E6E8EC"
    card_fill = "#1B212C" if dark_card else "#FAFAFC"
    title_color = "#F4F6FA" if dark_card else "#14181F"
    meta_color = "#8A94A6" if dark_card else "#5C6574"

    vivid_badge = ((idx // 2) % 2 == 1)
    if vivid_badge:
        badge_fill = VIVID_HUES[idx % len(VIVID_HUES)]
    else:
        badge_fill = "#3A4250" if dark_card else "#C8CDD6"

    card_x = margin
    card_y = margin
    card_w = size - 2 * margin
    card_h = size - 2 * margin
    pad_x = max(12, int(round(card_w * 0.09)))
    pad_y = max(12, int(round(card_h * 0.10)))
    inner_w = max(40, card_w - 2 * pad_x)

    # Top-left small accent pill/tag.
    badge_w = max(24, int(round(inner_w * rng.uniform(0.18, 0.28))))
    badge_h = max(10, int(round(card_h * rng.uniform(0.06, 0.09))))
    badge_x = card_x + pad_x
    badge_y = card_y + pad_y

    # Large bold display headline with high contrast vs card.
    title_size = max(20, int(round(size * rng.uniform(0.11, 0.15))))
    title_x = card_x + pad_x
    title_y = badge_y + badge_h + max(10, int(round(card_h * 0.07)))
    title_w = inner_w
    title_h = max(title_size + 12, int(round(card_h * 0.28)))
    headline = rng.choice(("FORM", "GRID", "TONE", "APEX", "WAVE", "ECHO"))

    # Smaller muted subtitle/date text below the title.
    meta_size = max(10, int(round(size * rng.uniform(0.045, 0.06))))
    meta_x = card_x + pad_x
    meta_y = min(card_y + card_h - pad_y - meta_size - 6, title_y + title_h + max(8, int(round(card_h * 0.06))))
    meta_w = max(32, int(round(inner_w * rng.uniform(0.55, 0.80))))
    meta_h = max(meta_size + 8, int(round(card_h * 0.12)))
    meta_text = rng.choice(("ISSUE 04 · 2026", "EDITION 12", "STUDIO ARCHIVE", "VOLUME III"))

    effects: list[dict[str, Any]] = []
    if idx % 3 == 0:
        effects.append(
            {
                "layer": "card",
                "type": "dropShadow",
                "dx": 0,
                "dy": 8,
                "blur": 18,
                "color": "#00000066",
            }
        )

    filters: list[dict[str, Any]] = []
    if idx % 4 == 1:
        filters.append({"type": "filmGrain", "amount": 0.05, "scale": 1.2})

    return {
        "id": f"poster_typography_{idx:03d}",
        "family": "poster_typography",
        "stage": "layout",
        "pair_id": None,
        "variant": "vivid_badge" if vivid_badge else "neutral_badge",
        "canvas": {"width": size, "height": size, "background": bg},
        "layers": [
            _make_layer("card", (card_x, card_y, card_w, card_h), card_fill),
            _make_layer("badge", (badge_x, badge_y, badge_w, badge_h), badge_fill),
            {
                "id": "title",
                "type": "text",
                "text": headline,
                "x": title_x,
                "y": title_y,
                "w": title_w,
                "h": title_h,
                "font": "Arial",
                "font_size": title_size,
                "font_weight": "bold",
                "fill": title_color,
            },
            {
                "id": "meta",
                "type": "text",
                "text": meta_text,
                "x": meta_x,
                "y": meta_y,
                "w": meta_w,
                "h": meta_h,
                "font": "Arial",
                "font_size": meta_size,
                "font_weight": "normal",
                "fill": meta_color,
            },
        ],
        "effects": effects,
        "filters": filters,
        "mountain": None,
        "gt": {
            "expected_first": "title",
            "expected_order": ["title", "meta"],
            "expected_driver": "L",
            "expect_hijack": None,
        },
    }


def build_regions_gt(spec: dict[str, Any]) -> list[dict[str, Any]]:
    """Build normalized per-region ground-truth annotations for a scene spec."""
    canvas = spec["canvas"]
    cw = float(canvas["width"])
    ch = float(canvas["height"])
    gt = spec.get("gt", {})
    expected_order = list(gt.get("expected_order") or [])
    expected_driver = gt.get("expected_driver")

    regions: list[dict[str, Any]] = []
    for layer in spec.get("layers", []):
        layer_id = str(layer["id"])
        bbox = [
            round(float(layer["x"]) / cw, 4),
            round(float(layer["y"]) / ch, 4),
            round(float(layer["w"]) / cw, 4),
            round(float(layer["h"]) / ch, 4),
        ]
        if layer_id in expected_order:
            rank = expected_order.index(layer_id)
        else:
            rank = len(expected_order)
        if rank == 0 and expected_driver is not None:
            driver = str(expected_driver)
        elif layer_id.startswith("clutter_"):
            driver = "K"
        else:
            driver = "L"
        regions.append({"id": layer_id, "bbox": bbox, "rank": rank, "driver": driver})
    return regions


def generate_specs(
    count: int = 36,
    seed: int = 42,
    size: int = 256,
    stage: str = "all",
) -> list[dict[str, Any]]:
    """Generate deterministic synthetic scene specs for the requested curriculum stage."""
    if count <= 0:
        raise ValueError("count must be positive")
    if size < 96:
        raise ValueError("size must be at least 96")
    if stage not in STAGES:
        raise ValueError(f"stage must be one of {STAGES}, got {stage!r}")

    if stage == "notan":
        active_families = NOTAN_FAMILIES
    elif stage == "color":
        active_families = COLOR_FAMILIES
    elif stage == "layout":
        active_families = LAYOUT_FAMILIES
    else:
        active_families = FAMILIES

    rng = random.Random(seed)
    margin = max(12, int(round(size * 0.08)))
    gap = max(10, int(round(size * 0.06)))
    counts = _distribute_counts(count, active_families)
    specs: list[dict[str, Any]] = []

    for i in range(counts.get("scale_dominance", 0)):
        specs.append(_build_scale_dominance(rng, i, size, margin, gap))
    for i in range(counts.get("luma_contrast", 0)):
        specs.append(_build_luma_contrast(rng, i, size, margin, gap))
    for i in range(counts.get("chroma_pop", 0)):
        specs.append(_build_chroma_pop(rng, i, size, margin, gap))

    noise_n = counts.get("noise_invariance", 0)
    for i in range(noise_n // 2):
        specs.extend(_build_noise_invariance_pair(rng, i, size, margin, gap))
    if noise_n % 2 == 1:
        specs.append(_build_noise_invariance_pair(rng, noise_n // 2, size, margin, gap)[0])

    for i in range(counts.get("hierarchy_3step", 0)):
        specs.append(_build_hierarchy_3step(rng, i, size, margin, gap))

    for i in range(counts.get("notan_crowding", 0)):
        specs.append(_build_notan_crowding(rng, i, size, margin, gap))

    hijack_n = counts.get("hijack_pair", 0)
    for i in range(hijack_n // 2):
        specs.extend(_build_hijack_pair(rng, i, size, margin, gap))
    if hijack_n % 2 == 1:
        specs.append(_build_hijack_pair(rng, hijack_n // 2, size, margin, gap)[0])

    override_n = counts.get("chroma_override", 0)
    for i in range(override_n // 2):
        specs.extend(_build_chroma_override_pair(rng, i, size, margin, gap))
    if override_n % 2 == 1:
        specs.append(_build_chroma_override_pair(rng, override_n // 2, size, margin, gap)[0])

    for i in range(counts.get("poster_typography", 0)):
        specs.append(_build_poster_typography(rng, i, size, margin))

    for spec in specs:
        spec.setdefault("stage", family_stage(spec["family"]))
        spec["regions_gt"] = build_regions_gt(spec)

    return specs


def _strip_zone(layer_id: str) -> str:
    return layer_id.split("@", 1)[0]


def evaluate_prediction(spec: dict[str, Any], obs: dict[str, Any]) -> dict[str, Any]:
    """Evaluate a compact Jiangtun observation dict against a scene's ground truth."""
    gt = spec.get("gt", {})
    raw_gaze = obs.get("gaze", [])
    gaze_ids: list[str] = []
    gaze_drivers: list[str] = []
    for item in raw_gaze:
        if isinstance(item, (list, tuple)) and len(item) >= 1:
            gaze_ids.append(_strip_zone(str(item[0])))
            gaze_drivers.append(str(item[2]) if len(item) >= 3 else "")

    pred_first = gaze_ids[0] if gaze_ids else None
    pred_driver = gaze_drivers[0] if gaze_drivers else None

    expected_first = gt.get("expected_first")
    expected_order = list(gt.get("expected_order") or [])
    expected_driver = gt.get("expected_driver")
    expect_hijack = gt.get("expect_hijack")

    top1_ok = pred_first == expected_first if expected_first is not None else True

    if expected_order:
        if gaze_ids[: len(expected_order)] == expected_order:
            order_ok = True
        else:
            positions = [gaze_ids.index(eid) for eid in expected_order if eid in gaze_ids]
            order_ok = len(positions) == len(expected_order) and positions == sorted(positions)
    else:
        order_ok = True

    driver_ok = pred_driver == expected_driver if expected_driver is not None else True

    flags = [str(f) for f in (obs.get("flags") or [])]
    has_hijack = any(f.startswith("!HIJ:") for f in flags)
    hijack_ok = True if expect_hijack is None else (has_hijack == bool(expect_hijack))

    return {
        "predicted_first": pred_first,
        "predicted_order": gaze_ids,
        "predicted_driver": pred_driver,
        "has_hijack": has_hijack,
        "top1_ok": top1_ok,
        "order_ok": order_ok,
        "driver_ok": driver_ok,
        "hijack_ok": hijack_ok,
        "pass": bool(top1_ok and order_ok and driver_ok and hijack_ok),
    }


class McpClient:
    """Persistent stdio JSON-RPC client for ``ude mcp --stdio``."""

    def __init__(self, ude_exe: Path, out_dir: Path) -> None:
        self.ude_exe = ude_exe
        self.out_dir = out_dir
        self.workspace_dir = out_dir / "workspace"
        self.images_dir = self.workspace_dir / "images"
        self._proc: subprocess.Popen[str] | None = None
        self._next_id = 1

    def __enter__(self) -> "McpClient":
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.images_dir.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env["UDE_WORKSPACE"] = str(self.workspace_dir)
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
                "clientInfo": {"name": "jiangtun-synth", "version": "1.0.0"},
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
        if self._proc is None or self._proc.stdin is None or self._proc.stdout is None:
            raise RuntimeError("MCP client is not running")
        req_id = self._next_id
        self._next_id += 1
        payload = {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}
        self._proc.stdin.write(json.dumps(payload, separators=(",", ":")) + "\n")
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
        content = result.get("content", [])
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                text = block.get("text", "")
                try:
                    parsed = json.loads(text)
                    if isinstance(parsed, dict):
                        return parsed
                except json.JSONDecodeError:
                    return {"text": text}
        return result


def aggregate_results(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute per-family accuracy, noise pair consistency, latency, and token stats."""
    by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    noise_pairs: dict[str, dict[str, str | None]] = defaultdict(dict)
    latencies: list[float] = []
    tokens: list[float] = []

    for rec in records:
        by_family[rec["family"]].append(rec)
        latencies.append(float(rec.get("latency_ms", 0.0)))
        tokens.append(float(rec.get("token_est", 0.0)))
        if rec["family"] == "noise_invariance" and rec.get("pair_id"):
            noise_pairs[rec["pair_id"]][rec["variant"]] = rec["eval"]["predicted_first"]

    family_summary: dict[str, dict[str, Any]] = {}
    for fam in ALL_FAMILIES:
        items = by_family.get(fam, [])
        n = len(items)
        if n == 0:
            continue
        family_summary[fam] = {
            "count": n,
            "top1": round(sum(1 for r in items if r["eval"]["top1_ok"]) / n, 4),
            "order": round(sum(1 for r in items if r["eval"]["order_ok"]) / n, 4),
            "driver": round(sum(1 for r in items if r["eval"]["driver_ok"]) / n, 4),
            "hijack": round(sum(1 for r in items if r["eval"]["hijack_ok"]) / n, 4),
            "pass": round(sum(1 for r in items if r["eval"]["pass"]) / n, 4),
        }

    complete_pairs = [p for p in noise_pairs.values() if "clean" in p and "noisy" in p]
    noise_consistency = (
        round(
            sum(1 for p in complete_pairs if p["clean"] == p["noisy"]) / len(complete_pairs),
            4,
        )
        if complete_pairs
        else None
    )

    total = len(records)
    return {
        "total": total,
        "overall_pass": round(sum(1 for r in records if r["eval"]["pass"]) / total, 4) if total else 0.0,
        "noise_pair_consistency": noise_consistency,
        "avg_latency_ms": round(sum(latencies) / total, 2) if total else 0.0,
        "avg_token_est": round(sum(tokens) / total, 1) if total else 0.0,
        "families": family_summary,
    }


def _print_summary_table(summary: dict[str, Any]) -> None:
    print(f"{'family':<18} {'n':>3} {'top1':>6} {'order':>6} {'driver':>6} {'hijack':>6} {'pass':>6}")
    print("-" * 58)
    for fam, stats in summary["families"].items():
        print(
            f"{fam:<18} {stats['count']:>3d} {stats['top1']:>6.2f} {stats['order']:>6.2f} "
            f"{stats['driver']:>6.2f} {stats['hijack']:>6.2f} {stats['pass']:>6.2f}"
        )
    print("-" * 58)
    print(
        f"total={summary['total']} overall_pass={summary['overall_pass']:.2f} "
        f"noise_consistency={summary['noise_pair_consistency']} "
        f"avg_latency_ms={summary['avg_latency_ms']:.2f} "
        f"avg_token_est={summary['avg_token_est']:.1f}"
    )


def run_dataset(args: argparse.Namespace) -> int:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = generate_specs(count=args.count, seed=args.seed, size=args.size, stage=args.stage)

    specs_path = out_dir / "specs.json"
    specs_path.write_text(json.dumps(specs, indent=2), encoding="utf-8")

    if args.dry_run:
        by_fam: dict[str, int] = defaultdict(int)
        for s in specs:
            by_fam[s["family"]] += 1
        print(f"Dry run wrote {len(specs)} specs (stage={args.stage}) to {specs_path}")
        for fam in ALL_FAMILIES:
            if by_fam[fam] > 0:
                print(f"  {fam:<18} {by_fam[fam]}")
        return 0

    if not args.ude:
        print("error: --ude is required unless --dry-run is set", file=sys.stderr)
        return 2

    ude_exe = Path(args.ude)
    if not ude_exe.is_file():
        print(f"error: ude executable not found: {ude_exe}", file=sys.stderr)
        return 2

    records: list[dict[str, Any]] = []
    with McpClient(ude_exe=ude_exe, out_dir=out_dir) as client:
        for spec in specs:
            canvas = spec["canvas"]
            client.call_tool(
                "doc_create",
                {
                    "width": canvas["width"],
                    "height": canvas["height"],
                    "background": canvas["background"],
                },
            )
            for layer in spec["layers"]:
                if layer.get("type") == "text" or "text" in layer:
                    text_args = {
                        "id": layer["id"],
                        "x": layer["x"],
                        "y": layer["y"],
                        "w": layer["w"],
                        "h": layer["h"],
                        "text": layer["text"],
                        "size": layer.get("size", layer.get("font_size", 16)),
                        "color": layer.get("color", layer.get("fill", "#FFFFFF")),
                        "font": layer.get("font", "Arial"),
                    }
                    weight = layer.get("weight", layer.get("font_weight"))
                    if weight in ("bold", 700):
                        text_args["weight"] = 700
                    elif isinstance(weight, int):
                        text_args["weight"] = weight
                    client.call_tool("text_add", text_args)
                else:
                    client.call_tool("layer_add", layer)
            for eff in spec.get("effects", []):
                eff_args = dict(eff)
                if "layer" in eff_args and "layer_id" not in eff_args:
                    eff_args["layer_id"] = eff_args.pop("layer")
                client.call_tool("effect_add", eff_args)
            for flt in spec.get("filters", []):
                client.call_tool("filter_add", flt)

            rel_image_path = f"images/{spec['id']}.png"
            client.call_tool(
                "render_export",
                {
                    "format": "png",
                    "path": rel_image_path,
                    "scale": 1.0,
                    "inline_image": False,
                },
            )

            obs_args: dict[str, Any] = {
                "scale": 1.0,
                "mode": "l2",
                "aspects": ["gaze", "color", "hierarchy", "density", "qa"],
            }
            if spec.get("mountain") is not None:
                obs_args["mountain"] = spec["mountain"]

            t0 = time.perf_counter()
            obs = client.call_tool("perception_observe", obs_args)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            token_est = len(json.dumps(obs, separators=(",", ":"))) / 4.0
            ev = evaluate_prediction(spec, obs)

            records.append(
                {
                    "id": spec["id"],
                    "family": spec["family"],
                    "stage": spec["stage"],
                    "pair_id": spec["pair_id"],
                    "variant": spec["variant"],
                    "canvas": spec["canvas"],
                    "image_path": f"workspace/{rel_image_path}",
                    "gt": spec["gt"],
                    "regions_gt": spec["regions_gt"],
                    "mountain": spec.get("mountain"),
                    "obs": obs,
                    "eval": ev,
                    "latency_ms": round(latency_ms, 2),
                    "token_est": round(token_est, 1),
                }
            )

    dataset_path = out_dir / "dataset.jsonl"
    with dataset_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, separators=(",", ":")) + "\n")

    summary = aggregate_results(records)
    summary_path = out_dir / "eval_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _print_summary_table(summary)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Jiangtun synthetic dataset generator & evaluator")
    parser.add_argument("--ude", type=str, default=None, help="Path to ude executable (required unless --dry-run)")
    parser.add_argument("--out", type=str, required=True, help="External output directory")
    parser.add_argument("--count", type=int, default=36, help="Total number of specs across active families")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    parser.add_argument("--size", type=int, default=256, help="Square canvas size in pixels")
    parser.add_argument(
        "--stage",
        choices=STAGES,
        default="all",
        help="Curriculum stage: all (8 core families), notan (5 grayscale), color (3 color), or layout (poster typography)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Generate specs.json without spawning ude")
    return parser


def main(argv: list[str] | None = None) -> int:
    return run_dataset(build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())

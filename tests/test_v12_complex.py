"""Unit tests for v12_complex_fovea repulsion IOR, purity gate, and tiled teacher stitching."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from adapters.complex_sources import score_complex_graphic_purity
from jiangtun.fovea_model import (
    FOVEA_CROP_FRAC,
    FOVEA_IOR_STRENGTH,
    select_next_saccade_np,
)


def test_fovea_v12_constants() -> None:
    assert abs(FOVEA_CROP_FRAC - 0.30) < 1e-6
    assert abs(FOVEA_IOR_STRENGTH - 0.95) < 1e-6


def test_select_next_saccade_spatial_repulsion_jumps_islands() -> None:
    sal = np.zeros((32, 32), dtype=np.float32)
    # Dominant island near (0.25, 0.25)
    sal[6:10, 6:10] = 1.0
    # Secondary island near (0.75, 0.75)
    sal[22:26, 22:26] = 0.75
    vis = np.zeros((32, 32), dtype=np.float32)

    c1, _, _ = select_next_saccade_np(sal, vis, (1000, 1000), prev_centers_orig=[])
    assert c1[0] < 0.45 and c1[1] < 0.45

    # With repulsion on c1, next saccade MUST jump to the second island
    c2, _, _ = select_next_saccade_np(sal, vis, (1000, 1000), prev_centers_orig=[c1])
    assert c2[0] > 0.55 and c2[1] > 0.55


def test_purity_gate_rejects_minimal_and_accepts_dense_collage() -> None:
    # Blank minimal image -> rejected
    minimal = Image.new("RGB", (600, 600), (245, 245, 245))
    dr = ImageDraw.Draw(minimal)
    dr.rectangle([260, 260, 340, 340], fill=(20, 20, 20))
    res_min = score_complex_graphic_purity(minimal)
    assert res_min["passed"] is False

    # Dense multi-island graphic collage -> accepted
    dense = Image.new("RGB", (800, 800), (18, 20, 24))
    dr2 = ImageDraw.Draw(dense)
    rng = np.random.default_rng(42)
    palette = [(220, 240, 40), (220, 50, 40), (235, 235, 235), (80, 190, 240), (160, 120, 80)]
    for i in range(48):
        x0 = int(rng.integers(0, 660))
        y0 = int(rng.integers(0, 660))
        w = int(rng.integers(45, 160))
        h = int(rng.integers(35, 140))
        col = palette[i % len(palette)]
        dr2.rectangle([x0, y0, x0 + w, y0 + h], fill=col if i % 3 == 0 else None, outline=col, width=3)
        dr2.line([x0, y0 + 12, x0 + w, y0 + 12], fill=(255, 255, 255), width=2)
    res_dense = score_complex_graphic_purity(dense)
    assert res_dense["passed"] is True
    assert res_dense["peak_count"] >= 3

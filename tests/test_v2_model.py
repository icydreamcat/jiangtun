#!/usr/bin/env python3
"""Offline unit tests for pure-NumPy/PIL helpers in ``jiangtun.v2_model``."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

_ROOT = Path(__file__).resolve().parents[1]
_PY_DIR = _ROOT / "python"
for _p in (str(_ROOT), str(_PY_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from jiangtun.v2_model import (  # noqa: E402
    compute_physics_targets_np,
    letterbox_bbox_norm,
    letterbox_box_params,
    letterbox_heatmap_np,
    letterbox_rgb_pil,
    unletterbox_saliency_np,
)


class TestV2LetterboxAndPhysics(unittest.TestCase):
    def test_letterbox_preserves_aspect_ratio_and_roundtrips_saliency(self) -> None:
        img = Image.new("RGB", (640, 320), (120, 80, 60))
        lb, (ox, oy, nw, nh) = letterbox_rgb_pil(img, size=384)
        self.assertEqual(lb.size, (384, 384))
        self.assertEqual((ox, oy, nw, nh), letterbox_box_params(640, 320, 384))
        self.assertEqual(nw, 384)
        self.assertEqual(nh, 192)
        self.assertEqual(oy, 96)

        # Put a hotspot in the top-left quadrant of original image
        gt = np.zeros((32, 32), dtype=np.float32)
        gt[2:10, 2:10] = 1.0
        lb_hm = letterbox_heatmap_np(gt, (640, 320), grid=32, size=384)
        self.assertAlmostEqual(float(lb_hm.sum()), 1.0, places=5)
        # Padding rows should be strictly zero
        self.assertEqual(float(lb_hm[:6, :].sum()), 0.0)
        self.assertEqual(float(lb_hm[-6:, :].sum()), 0.0)

        recovered = unletterbox_saliency_np(lb_hm, (640, 320), size=384, out_grid=32)
        self.assertEqual(recovered.shape, (32, 32))
        self.assertAlmostEqual(float(recovered.sum()), 1.0, places=5)
        # Peak stays in top-left quadrant
        py, px = divmod(int(np.argmax(recovered)), 32)
        self.assertLess(py, 14)
        self.assertLess(px, 14)

    def test_letterbox_bbox_norm(self) -> None:
        b = letterbox_bbox_norm([0.0, 0.0, 1.0, 1.0], (640, 320), size=384)
        self.assertAlmostEqual(b[0], 0.0, places=3)
        self.assertAlmostEqual(b[1], 0.25, places=3)
        self.assertAlmostEqual(b[2], 1.0, places=3)
        self.assertAlmostEqual(b[3], 0.5, places=3)

    def test_compute_physics_targets_shapes_and_padding_mask(self) -> None:
        arr = np.full((384, 384, 3), 20, dtype=np.uint8)
        # Put vivid red square inside active middle band
        arr[120:220, 60:160] = [255, 40, 30]
        phys = compute_physics_targets_np(arr, (640, 320), grid=32, size=384)
        drv = phys["driver_prior"]
        dens = phys["dens_target"]
        self.assertEqual(drv.shape, (4, 32, 32))
        self.assertEqual(dens.shape, (2,))
        self.assertTrue(np.isfinite(drv).all())
        self.assertTrue((dens >= 0.0).all() and (dens <= 1.0).all())
        # Padding rows zeroed out
        self.assertEqual(float(drv[:, :6, :].sum()), 0.0)


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3
"""Offline unit tests for pure-Python helpers in ``adapters.blender_stream``."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from adapters.blender_stream import (
    apply_cn_poster_overlay,
    discover_texture_index,
    load_worlds_config,
)


class TestBlenderStreamHelpers(unittest.TestCase):
    def test_discover_texture_index_case_insensitive(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sub = Path(tmp) / "KB3DTextures"
            sub.mkdir()
            (sub / "Metal_BaseColor.JPG").write_bytes(b"img")
            (sub / "README.txt").write_text("ignore", encoding="utf-8")
            idx = discover_texture_index([tmp])
            self.assertIn("metal_basecolor.jpg", idx)
            self.assertNotIn("readme.txt", idx)

    def test_apply_cn_poster_overlay_shape_and_bbox(self) -> None:
        plate = np.full((256, 256, 3), 40, dtype=np.uint8)
        comp, region = apply_cn_poster_overlay(plate, "重工纪元", "INDUSTRIAL 2026", "#FF8A2B")
        self.assertEqual(comp.shape, (256, 256, 3))
        self.assertEqual(comp.dtype, np.uint8)
        self.assertFalse(np.array_equal(plate, comp))
        u0, v0, u1, v1 = region["bbox"]
        self.assertTrue(0.0 <= u0 < u1 <= 1.0)
        self.assertTrue(0.0 <= v0 < v1 <= 1.0)
        self.assertEqual(region["id"], "cn_poster_headline")

    def test_load_worlds_config_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "worlds.json"
            cfg_path.write_text(json.dumps({"demo": {"asset_path": "scene.blend"}}), encoding="utf-8")
            loaded = load_worlds_config(cfg_path)
            self.assertIn("demo", loaded)
            bad_path = Path(tmp) / "bad.json"
            bad_path.write_text(json.dumps({"demo": {}}), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_worlds_config(bad_path)


    def test_diegetic_sign_textures_and_color_grades(self) -> None:
        import random
        from adapters.blender_stream import (
            COLOR_GRADES,
            DIEGETIC_SIGN_KINDS,
            apply_color_grade,
            generate_diegetic_sign_texture,
        )

        rng = random.Random(7)
        with tempfile.TemporaryDirectory() as tmp:
            for kind in DIEGETIC_SIGN_KINDS:
                p = generate_diegetic_sign_texture(Path(tmp) / f"{kind}.png", kind, rng)
                self.assertTrue(p.is_file())
                self.assertGreater(p.stat().st_size, 500)
        plate = np.full((64, 64, 3), [100, 120, 140], dtype=np.uint8)
        outputs = set()
        for g in COLOR_GRADES:
            graded = apply_color_grade(plate, g)
            self.assertEqual(graded.shape, (64, 64, 3))
            self.assertEqual(graded.dtype, np.uint8)
            outputs.add(tuple(int(v) for v in graded[0, 0]))
        self.assertGreaterEqual(len(outputs), 5)

    def test_world_poster_copy_includes_megascenes(self) -> None:
        from adapters.blender_stream import WORLD_POSTER_COPY

        for key in (
            "shangrila_mountain_citadel",
            "gaea_canal_village",
            "cyber_garage_bay",
            "neo_shanghai_megacity",
            "secret_lab_brutalist_bunker",
        ):
            self.assertIn(key, WORLD_POSTER_COPY)
            self.assertEqual(len(WORLD_POSTER_COPY[key]), 3)


if __name__ == "__main__":
    unittest.main()

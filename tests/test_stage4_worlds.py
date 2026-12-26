#!/usr/bin/env python3
"""Offline unit tests for Stage 4 differentiated worlds (gallery & night kiosk)."""

from __future__ import annotations

import random
import tempfile
import unittest
from pathlib import Path

from adapters.master_scenes import validate_scene3d_schema
from adapters.stage4_worlds import (
    ARCHETYPE_CAMERAS,
    ARCHETYPE_MOODS,
    GALLERY_CAMERAS,
    GALLERY_MOODS,
    NIGHT_KIOSK_CAMERAS,
    NIGHT_KIOSK_MOODS,
    STAGE4_ARCHETYPES,
    build_archetype_scene,
    build_gallery_exhibition,
    build_night_street_kiosk,
    generate_gallery_textures,
    generate_night_kiosk_textures,
    sample_archetype_view,
)


class Stage4WorldsTests(unittest.TestCase):
    def test_textures_generate_cleanly_in_tempdir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            g_tex = generate_gallery_textures(Path(tmp) / "g", mood="museum_daylight", seed=7)
            k_tex = generate_night_kiosk_textures(Path(tmp) / "k", mood="cyber_cyan_magenta", seed=7)
            self.assertEqual(len(g_tex), 7)
            self.assertEqual(len(k_tex), 8)
            for p in (*g_tex.values(), *k_tex.values()):
                self.assertTrue(p.is_file(), f"Missing generated texture: {p}")
                self.assertGreater(p.stat().st_size, 500)

    def test_gallery_schema_counts_and_distinct_focal_zones(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            firsts: set[str] = set()
            for mood in GALLERY_MOODS:
                for cam in GALLERY_CAMERAS:
                    spec = build_gallery_exhibition(camera_preset=cam, mood=mood, texture_dir=tmp, size=256)
                    validate_scene3d_schema(spec["scene"])
                    self.assertGreaterEqual(spec["meta"]["object_count"], 45)
                    self.assertLessEqual(spec["meta"]["material_graph_count"], 16)
                    self.assertEqual(len(spec["layers"]), 1)
                    self.assertEqual(spec["layers"][0]["tool"], "scene3d_layer_add")
                    self.assertGreaterEqual(len(spec["regions_gt"]), 1)
                    for reg in spec["regions_gt"]:
                        u0, v0, u1, v1 = reg["bbox"]
                        self.assertTrue(0.0 <= u0 < u1 <= 1.0)
                        self.assertTrue(0.0 <= v0 < v1 <= 1.0)
                    if mood == "museum_daylight":
                        firsts.add(spec["gt"]["expected_first"])
            self.assertGreaterEqual(len(firsts), 3, f"Expected >= 3 distinct gallery focals, got {firsts}")

    def test_night_kiosk_schema_counts_and_distinct_focal_zones(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            firsts: set[str] = set()
            for mood in NIGHT_KIOSK_MOODS:
                for cam in NIGHT_KIOSK_CAMERAS:
                    spec = build_night_street_kiosk(camera_preset=cam, mood=mood, texture_dir=tmp, size=256)
                    validate_scene3d_schema(spec["scene"])
                    self.assertGreaterEqual(spec["meta"]["object_count"], 70)
                    self.assertLessEqual(spec["meta"]["material_graph_count"], 16)
                    self.assertEqual(len(spec["layers"]), 1)
                    self.assertEqual(spec["layers"][0]["tool"], "scene3d_layer_add")
                    self.assertGreaterEqual(len(spec["regions_gt"]), 1)
                    for reg in spec["regions_gt"]:
                        u0, v0, u1, v1 = reg["bbox"]
                        self.assertTrue(0.0 <= u0 < u1 <= 1.0)
                        self.assertTrue(0.0 <= v0 < v1 <= 1.0)
                    if mood == "cyber_cyan_magenta":
                        firsts.add(spec["gt"]["expected_first"])
            self.assertGreaterEqual(len(firsts), 3, f"Expected >= 3 distinct night kiosk focals, got {firsts}")

    def test_unified_registry_and_sampler(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rng = random.Random(123)
            seen_archetypes: set[str] = set()
            for arch in STAGE4_ARCHETYPES:
                self.assertIn(arch, ARCHETYPE_CAMERAS)
                self.assertIn(arch, ARCHETYPE_MOODS)
                spec = build_archetype_scene(arch, texture_dir=tmp, size=256)
                validate_scene3d_schema(spec["scene"])
                self.assertEqual(len(spec["layers"]), 1)
            for _ in range(18):
                sample = sample_archetype_view(tmp, rng, size=256, jitter=0.14)
                validate_scene3d_schema(sample["scene"])
                self.assertTrue(sample["gt"]["expected_order"])
                seen_archetypes.add(sample["meta"]["archetype"])
            self.assertEqual(seen_archetypes, set(STAGE4_ARCHETYPES))


    def test_material_themes_and_counterfactual_pair(self) -> None:
        from adapters.stage4_worlds import MATERIAL_THEMES, generate_material_counterfactual_pair

        with tempfile.TemporaryDirectory() as tmp:
            pair = generate_material_counterfactual_pair(
                "gallery_exhibition",
                camera_preset="gallery_wide",
                mood="museum_daylight",
                texture_dir=tmp,
                themes=("nordic_wood_fabric", "glossy_lacquer_glass"),
                size=256,
            )
            self.assertEqual(pair["kind"], "material_theme_swap")
            validate_scene3d_schema(pair["a"]["scene"])
            validate_scene3d_schema(pair["b"]["scene"])
            objs_a = pair["a"]["scene"]["objects"]
            objs_b = pair["b"]["scene"]["objects"]
            rough_a = [o["material"]["roughness"] for o in objs_a if "material_graph" not in o and o.get("material")]
            rough_b = [o["material"]["roughness"] for o in objs_b if "material_graph" not in o and o.get("material")]
            trans_b = [o["material"].get("transmission", 0.0) for o in objs_b if "material_graph" not in o and o.get("material")]
            self.assertGreater(sum(rough_a) / len(rough_a), sum(rough_b) / len(rough_b))
            self.assertGreater(max(trans_b), 0.5)
            for theme in MATERIAL_THEMES:
                s = build_archetype_scene("gallery_exhibition", texture_dir=tmp, size=256, material_theme=theme)
                validate_scene3d_schema(s["scene"])
                self.assertEqual(s["meta"]["material_theme"], theme)


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3
"""Offline unit tests for Stage 4 multi-zone designer studio room."""

from __future__ import annotations

import random
import tempfile
import unittest
from pathlib import Path

from adapters.master_scenes import validate_scene3d_schema
from adapters.studio_room import (
    ROOM_X_MAX,
    ROOM_X_MIN,
    ROOM_Y_MAX,
    ROOM_Y_MIN,
    ROOM_Z_MAX,
    ROOM_Z_MIN,
    STUDIO_CAMERAS,
    build_studio_room,
    sample_studio_view,
)
from adapters.studio_textures import STUDIO_MOODS, TEXTURE_NAMES, generate_studio_textures


class TestStudioRoom(unittest.TestCase):
    def test_generate_all_14_textures_and_determinism(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dir_a = Path(tmp) / "a"
            dir_b = Path(tmp) / "b"
            paths_a = generate_studio_textures(dir_a, mood="winter_daylight", seed=42)
            paths_b = generate_studio_textures(dir_b, mood="winter_daylight", seed=42)

            self.assertEqual(len(paths_a), 14)
            self.assertEqual(set(paths_a.keys()), set(TEXTURE_NAMES))
            for name in TEXTURE_NAMES:
                pa, pb = paths_a[name], paths_b[name]
                self.assertTrue(pa.is_file(), f"Missing generated texture: {pa}")
                self.assertGreater(pa.stat().st_size, 500, f"Texture unexpectedly small: {pa}")
                self.assertEqual(pa.read_bytes(), pb.read_bytes(), f"Non-deterministic texture: {name}")

    def test_all_camera_by_mood_combinations_valid_schema(self) -> None:
        self.assertEqual(len(STUDIO_CAMERAS), 8)
        self.assertEqual(len(STUDIO_MOODS), 5)

        with tempfile.TemporaryDirectory() as tmp:
            checked = 0
            for mood in STUDIO_MOODS:
                tex_dir = Path(tmp) / mood
                for preset in STUDIO_CAMERAS:
                    spec = build_studio_room(
                        camera_preset=preset,
                        mood=mood,
                        texture_dir=tex_dir,
                        size=256,
                        mode="raytrace",
                        quality="draft",
                        seed=42,
                    )
                    validate_scene3d_schema(spec["scene"])
                    meta = spec["meta"]
                    self.assertGreaterEqual(meta["object_count"], 90)
                    self.assertLessEqual(meta["material_graph_count"], 16)
                    self.assertEqual(meta["material_graph_count"], 14)

                    cam_pos = spec["scene"]["camera"]["position"]
                    self.assertGreater(cam_pos[0], ROOM_X_MIN)
                    self.assertLess(cam_pos[0], ROOM_X_MAX)
                    self.assertGreater(cam_pos[1], ROOM_Y_MIN)
                    self.assertLess(cam_pos[1], ROOM_Y_MAX)
                    self.assertGreater(cam_pos[2], ROOM_Z_MIN)
                    self.assertLess(cam_pos[2], ROOM_Z_MAX)

                    # Verify every material_graph wires texture -> output.base_color directly
                    for obj in spec["scene"]["objects"]:
                        mg = obj.get("material_graph")
                        if mg is None:
                            continue
                        nodes = {n["id"]: n for n in mg["nodes"]}
                        out_node = nodes[mg["output"]]
                        self.assertEqual(out_node["type"], "output")
                        self.assertNotIn("surface", out_node.get("inputs", {}))
                        bc_id = out_node["inputs"]["base_color"]
                        self.assertEqual(nodes[bc_id]["type"], "texture")
                        self.assertTrue(Path(nodes[bc_id]["src"]).is_file())
                    checked += 1

            self.assertEqual(checked, 40)

    def test_projected_regions_and_distinct_first_zones(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tex_dir = Path(tmp) / "winter"
            first_zones: set[str] = set()
            for preset in STUDIO_CAMERAS:
                spec = build_studio_room(
                    camera_preset=preset,
                    mood="winter_daylight",
                    texture_dir=tex_dir,
                    size=512,
                )
                regions = spec["regions_gt"]
                self.assertGreater(len(regions), 0, f"No visible regions for preset {preset}")
                for reg in regions:
                    u0, v0, u1, v1 = reg["bbox"]
                    self.assertGreaterEqual(u0, 0.0)
                    self.assertGreaterEqual(v0, 0.0)
                    self.assertLessEqual(u1, 1.0)
                    self.assertLessEqual(v1, 1.0)
                    self.assertGreater(u1, u0)
                    self.assertGreater(v1, v0)
                first = spec["gt"]["expected_first"]
                self.assertIsNotNone(first)
                first_zones.add(first)
                self.assertEqual(spec["gt"]["expected_order"][0], first)

            self.assertGreaterEqual(
                len(first_zones),
                4,
                f"Expected >= 4 distinct expected_first zones across 8 cameras, got {sorted(first_zones)}",
            )

    def test_sample_studio_view(self) -> None:
        rng = random.Random(2026)
        with tempfile.TemporaryDirectory() as tmp:
            for _ in range(6):
                spec = sample_studio_view(
                    texture_dir=Path(tmp) / "stream",
                    rng=rng,
                    size=256,
                    mode="raytrace",
                    quality="draft",
                    jitter=0.18,
                )
                validate_scene3d_schema(spec["scene"])
                self.assertGreater(len(spec["gt"]["expected_order"]), 0)
                self.assertLessEqual(spec["meta"]["material_graph_count"], 16)


if __name__ == "__main__":
    unittest.main()

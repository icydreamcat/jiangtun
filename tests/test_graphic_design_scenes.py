#!/usr/bin/env python3
"""Offline unit tests for ``adapters.graphic_design_scenes``."""

from __future__ import annotations

import unittest

from adapters.graphic_design_scenes import (
    GRAPHIC_ARCHETYPES,
    PALETTES,
    generate_graphic_specs,
)


class TestGraphicDesignScenes(unittest.TestCase):
    def test_all_archetypes_generated_and_normalized(self) -> None:
        specs = generate_graphic_specs(count=36, seed=7)
        self.assertEqual(len(specs), 36)
        seen_fams = {s["family"] for s in specs}
        self.assertEqual(seen_fams, set(GRAPHIC_ARCHETYPES))

        for spec in specs:
            cw = spec["canvas"]["width"]
            ch = spec["canvas"]["height"]
            self.assertGreater(cw, 0)
            self.assertGreater(ch, 0)
            self.assertTrue(spec["layers"])
            self.assertTrue(spec["regions_gt"])
            for reg in spec["regions_gt"]:
                x, y, w, h = reg["bbox"]
                self.assertGreaterEqual(x, 0.0)
                self.assertGreaterEqual(y, 0.0)
                self.assertGreater(w, 0.0)
                self.assertGreater(h, 0.0)
                self.assertLessEqual(x + w, 1.0001)
                self.assertLessEqual(y + h, 1.0001)

    def test_swiss_hijack_variant_flag(self) -> None:
        specs = [s for s in generate_graphic_specs(count=36, seed=42) if s["family"] == "swiss_grid_poster"]
        variants = {s["variant"] for s in specs}
        self.assertIn("aligned", variants)
        self.assertIn("hijacked", variants)
        for s in specs:
            if s["variant"] == "hijacked":
                self.assertTrue(s["gt"]["expect_hijack"])
                self.assertEqual(s["gt"]["expected_first"], "hijack_sticker")
            else:
                self.assertFalse(s["gt"]["expect_hijack"])
                self.assertEqual(s["gt"]["expected_first"], "headline")

    def test_deterministic_seeding_and_palette_diversity(self) -> None:
        self.assertGreaterEqual(len(PALETTES), 10)
        a = generate_graphic_specs(count=12, seed=99, font="Sans")
        b = generate_graphic_specs(count=12, seed=99, font="Sans")
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()

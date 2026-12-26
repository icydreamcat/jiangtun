from __future__ import annotations

import sys
import unittest
from pathlib import Path

ADAPTERS_DIR = Path(__file__).resolve().parents[1] / "adapters"
sys.path.insert(0, str(ADAPTERS_DIR))

from ude_synth import (  # noqa: E402
    COLOR_FAMILIES,
    FAMILIES,
    LAYOUT_FAMILIES,
    NOTAN_FAMILIES,
    aggregate_results,
    build_regions_gt,
    evaluate_prediction,
    generate_specs,
    matched_bt709_gray,
)


def _is_grayscale_hex(color: str) -> bool:
    s = color.strip().lstrip("#")
    return len(s) == 6 and s[0:2].upper() == s[2:4].upper() == s[4:6].upper()


def _rects_overlap(a: dict, b: dict) -> bool:
    ax1, ay1 = a["x"], a["y"]
    ax2, ay2 = ax1 + a["w"], ay1 + a["h"]
    bx1, by1 = b["x"], b["y"]
    bx2, by2 = bx1 + b["w"], by1 + b["h"]
    return not (ax2 <= bx1 or bx2 <= ax1 or ay2 <= by1 or by2 <= ay1)


class GenerateSpecsTests(unittest.TestCase):
    def test_determinism_and_family_coverage(self) -> None:
        a = generate_specs(count=18, seed=42)
        b = generate_specs(count=18, seed=42)
        self.assertEqual(a, b)
        self.assertEqual(len(a), 18)
        present = {s["family"] for s in a}
        self.assertEqual(present, set(FAMILIES))

    def test_different_seed_varies_geometry(self) -> None:
        a = generate_specs(count=18, seed=42)
        b = generate_specs(count=18, seed=99)
        self.assertNotEqual(a, b)

    def test_rects_inside_canvas_and_non_overlapping(self) -> None:
        specs = generate_specs(count=36, seed=42, size=256)
        for spec in specs:
            w = spec["canvas"]["width"]
            h = spec["canvas"]["height"]
            layers = spec["layers"]
            self.assertGreaterEqual(len(layers), 2, spec["id"])
            for layer in layers:
                self.assertGreater(layer["x"], 0, spec["id"])
                self.assertGreater(layer["y"], 0, spec["id"])
                self.assertGreater(layer["w"], 0, spec["id"])
                self.assertGreater(layer["h"], 0, spec["id"])
                self.assertLess(layer["x"] + layer["w"], w, spec["id"])
                self.assertLess(layer["y"] + layer["h"], h, spec["id"])
            for i in range(len(layers)):
                for j in range(i + 1, len(layers)):
                    self.assertFalse(
                        _rects_overlap(layers[i], layers[j]),
                        f"Overlap in {spec['id']}: {layers[i]} vs {layers[j]}",
                    )

    def test_noise_and_hijack_pairs(self) -> None:
        specs = generate_specs(count=18, seed=42)
        noise = [s for s in specs if s["family"] == "noise_invariance"]
        hijack = [s for s in specs if s["family"] == "hijack_pair"]
        self.assertEqual(len(noise) % 2, 0)
        self.assertEqual(len(hijack) % 2, 0)

        noise_by_pair: dict[str, dict[str, dict]] = {}
        for s in noise:
            self.assertIsNotNone(s["pair_id"])
            noise_by_pair.setdefault(s["pair_id"], {})[s["variant"]] = s
        for pid, variants in noise_by_pair.items():
            self.assertEqual(set(variants.keys()), {"clean", "noisy"}, pid)
            self.assertEqual(variants["clean"]["filters"], [])
            self.assertEqual(variants["noisy"]["filters"][0]["type"], "filmGrain")
            self.assertEqual(variants["clean"]["gt"], variants["noisy"]["gt"])

        hijack_by_pair: dict[str, dict[str, dict]] = {}
        for s in hijack:
            self.assertIsNotNone(s["pair_id"])
            self.assertEqual(s["mountain"], {"expected_path": ["title", "decor"]})
            hijack_by_pair.setdefault(s["pair_id"], {})[s["variant"]] = s
        for pid, variants in hijack_by_pair.items():
            self.assertEqual(set(variants.keys()), {"aligned", "hijacked"}, pid)
            self.assertFalse(variants["aligned"]["gt"]["expect_hijack"])
            self.assertTrue(variants["hijacked"]["gt"]["expect_hijack"])

    def test_matched_bt709_gray_format(self) -> None:
        gray = matched_bt709_gray("#FF3B1F")
        self.assertTrue(gray.startswith("#") and len(gray) == 7)
        self.assertEqual(gray[1:3], gray[3:5])
        self.assertEqual(gray[3:5], gray[5:7])

    def test_notan_stage_strictly_achromatic(self) -> None:
        specs = generate_specs(count=24, seed=42, stage="notan")
        self.assertEqual(len(specs), 24)
        self.assertEqual({s["family"] for s in specs}, set(NOTAN_FAMILIES))
        for spec in specs:
            self.assertEqual(spec["stage"], "notan", spec["id"])
            bg = spec["canvas"]["background"]
            self.assertTrue(_is_grayscale_hex(bg), f"Non-gray bg in {spec['id']}: {bg}")
            for layer in spec["layers"]:
                fill = layer["fill"]
                self.assertTrue(
                    _is_grayscale_hex(fill),
                    f"Non-gray fill in {spec['id']}.{layer['id']}: {fill}",
                )

    def test_color_stage_and_chroma_override_pairs(self) -> None:
        specs = generate_specs(count=24, seed=42, stage="color")
        self.assertEqual(len(specs), 24)
        self.assertEqual({s["family"] for s in specs}, set(COLOR_FAMILIES))
        for spec in specs:
            self.assertEqual(spec["stage"], "color", spec["id"])

        overrides = [s for s in specs if s["family"] == "chroma_override"]
        self.assertGreaterEqual(len(overrides), 2)
        self.assertEqual(len(overrides) % 2, 0)

        by_pair: dict[str, dict[str, dict]] = {}
        for s in overrides:
            self.assertIsNotNone(s["pair_id"])
            by_pair.setdefault(s["pair_id"], {})[s["variant"]] = s

        for pid, variants in by_pair.items():
            self.assertEqual(set(variants.keys()), {"notan_base", "chroma_boosted"}, pid)
            base = variants["notan_base"]
            boost = variants["chroma_boosted"]
            self.assertEqual(base["gt"]["expected_first"], "neutral_large", pid)
            self.assertEqual(base["gt"]["expected_driver"], "L", pid)
            self.assertEqual(boost["gt"]["expected_first"], "accent_target", pid)
            self.assertEqual(boost["gt"]["expected_driver"], "C", pid)

            base_geom = {l["id"]: (l["x"], l["y"], l["w"], l["h"]) for l in base["layers"]}
            boost_geom = {l["id"]: (l["x"], l["y"], l["w"], l["h"]) for l in boost["layers"]}
            self.assertEqual(base_geom, boost_geom, pid)

            base_fills = {l["id"]: l["fill"] for l in base["layers"]}
            boost_fills = {l["id"]: l["fill"] for l in boost["layers"]}
            self.assertTrue(_is_grayscale_hex(base_fills["neutral_large"]), pid)
            self.assertTrue(_is_grayscale_hex(base_fills["accent_target"]), pid)
            self.assertTrue(_is_grayscale_hex(boost_fills["neutral_large"]), pid)
            self.assertFalse(_is_grayscale_hex(boost_fills["accent_target"]), pid)

    def test_notan_crowding_clutter_count_and_bounds(self) -> None:
        specs = [s for s in generate_specs(count=24, seed=42, stage="notan") if s["family"] == "notan_crowding"]
        self.assertGreaterEqual(len(specs), 1)
        for spec in specs:
            self.assertEqual(spec["gt"]["expected_first"], "focal")
            self.assertEqual(spec["gt"]["expected_order"], ["focal"])
            self.assertEqual(spec["gt"]["expected_driver"], "L")
            layers = spec["layers"]
            clutter = [l for l in layers if l["id"].startswith("clutter_")]
            self.assertGreaterEqual(len(clutter), 4, spec["id"])
            self.assertLessEqual(len(clutter), 6, spec["id"])
            w = spec["canvas"]["width"]
            h = spec["canvas"]["height"]
            for layer in layers:
                self.assertGreater(layer["x"], 0, spec["id"])
                self.assertGreater(layer["y"], 0, spec["id"])
                self.assertLess(layer["x"] + layer["w"], w, spec["id"])
                self.assertLess(layer["y"] + layer["h"], h, spec["id"])
            for i in range(len(layers)):
                for j in range(i + 1, len(layers)):
                    self.assertFalse(
                        _rects_overlap(layers[i], layers[j]),
                        f"Overlap in {spec['id']}: {layers[i]} vs {layers[j]}",
                    )

    def test_regions_gt_normalized_bounds(self) -> None:
        specs = generate_specs(count=36, seed=42, size=256, stage="all")
        for spec in specs:
            regions = spec["regions_gt"]
            self.assertEqual(regions, build_regions_gt(spec), spec["id"])
            self.assertEqual(len(regions), len(spec["layers"]), spec["id"])
            for reg in regions:
                bx, by, bw, bh = reg["bbox"]
                self.assertGreaterEqual(bx, 0.0, spec["id"])
                self.assertGreaterEqual(by, 0.0, spec["id"])
                self.assertGreater(bw, 0.0, spec["id"])
                self.assertGreater(bh, 0.0, spec["id"])
                self.assertLessEqual(bx + bw, 1.0, spec["id"])
                self.assertLessEqual(by + bh, 1.0, spec["id"])
                self.assertGreaterEqual(reg["rank"], 0, spec["id"])
                if reg["id"].startswith("clutter_"):
                    self.assertEqual(reg["driver"], "K", spec["id"])

    def test_layout_stage_poster_typography(self) -> None:
        specs = generate_specs(count=12, seed=42, size=256, stage="layout")
        self.assertEqual(len(specs), 12)
        self.assertEqual({s["family"] for s in specs}, set(LAYOUT_FAMILIES))
        self.assertEqual({s["stage"] for s in specs}, {"layout"})

        variants = {s["variant"] for s in specs}
        self.assertEqual(variants, {"neutral_badge", "vivid_badge"})

        for spec in specs:
            self.assertEqual(spec["gt"]["expected_first"], "title", spec["id"])
            self.assertEqual(spec["gt"]["expected_order"], ["title", "meta"], spec["id"])
            self.assertEqual(spec["gt"]["expected_driver"], "L", spec["id"])

            by_id = {l["id"]: l for l in spec["layers"]}
            self.assertEqual(set(by_id.keys()), {"card", "badge", "title", "meta"}, spec["id"])

            for tid in ("title", "meta"):
                layer = by_id[tid]
                self.assertEqual(layer.get("type"), "text", spec["id"])
                self.assertTrue(str(layer.get("text", "")).strip(), spec["id"])
                self.assertEqual(layer.get("font"), "Arial", spec["id"])
                self.assertGreater(layer["font_size"], 0, spec["id"])
                self.assertTrue(str(layer.get("fill", "")).startswith("#"), spec["id"])

            self.assertGreater(by_id["title"]["font_size"], by_id["meta"]["font_size"], spec["id"])

            regions = spec["regions_gt"]
            self.assertEqual(regions, build_regions_gt(spec), spec["id"])
            self.assertEqual(len(regions), 4, spec["id"])
            for reg in regions:
                bx, by, bw, bh = reg["bbox"]
                self.assertGreaterEqual(bx, 0.0, spec["id"])
                self.assertGreaterEqual(by, 0.0, spec["id"])
                self.assertGreater(bw, 0.0, spec["id"])
                self.assertGreater(bh, 0.0, spec["id"])
                self.assertLessEqual(bx + bw, 1.0, spec["id"])
                self.assertLessEqual(by + bh, 1.0, spec["id"])


class EvaluatePredictionTests(unittest.TestCase):
    def _spec_by_family(self, family: str, variant: str | None = None) -> dict:
        for s in generate_specs(count=18, seed=42):
            if s["family"] == family and (variant is None or s["variant"] == variant):
                return s
        raise AssertionError(f"Spec not found: {family} {variant}")

    def test_scale_dominance_pass_and_fail(self) -> None:
        spec = self._spec_by_family("scale_dominance")
        ok = evaluate_prediction(
            spec,
            {"gaze": [["primary", 72, "L"], ["secondary", 28, "L"]], "flags": []},
        )
        self.assertTrue(ok["pass"])
        self.assertTrue(ok["top1_ok"])
        self.assertTrue(ok["order_ok"])
        self.assertTrue(ok["driver_ok"])

        bad = evaluate_prediction(
            spec,
            {"gaze": [["secondary", 55, "L"], ["primary", 45, "L"]], "flags": []},
        )
        self.assertFalse(bad["pass"])
        self.assertFalse(bad["top1_ok"])
        self.assertFalse(bad["order_ok"])

    def test_chroma_pop_pass_and_driver_fail(self) -> None:
        spec = self._spec_by_family("chroma_pop")
        ok = evaluate_prediction(
            spec,
            {"gaze": [["chroma_pop", 68, "C"], ["neutral_peer", 32, "L"]], "flags": []},
        )
        self.assertTrue(ok["pass"])

        bad_driver = evaluate_prediction(
            spec,
            {"gaze": [["chroma_pop", 68, "L"], ["neutral_peer", 32, "L"]], "flags": []},
        )
        self.assertFalse(bad_driver["pass"])
        self.assertTrue(bad_driver["top1_ok"])
        self.assertFalse(bad_driver["driver_ok"])

    def test_hijack_pair_aligned_and_hijacked(self) -> None:
        aligned = self._spec_by_family("hijack_pair", "aligned")
        ev_aligned_ok = evaluate_prediction(
            aligned,
            {"gaze": [["title", 75, "L"], ["decor", 25, "L"]], "flags": []},
        )
        self.assertTrue(ev_aligned_ok["pass"])

        ev_aligned_bad = evaluate_prediction(
            aligned,
            {"gaze": [["title", 75, "L"], ["decor", 25, "L"]], "flags": ["!HIJ:decor>title"]},
        )
        self.assertFalse(ev_aligned_bad["pass"])
        self.assertFalse(ev_aligned_bad["hijack_ok"])

        hijacked = self._spec_by_family("hijack_pair", "hijacked")
        ev_hij_ok = evaluate_prediction(
            hijacked,
            {"gaze": [["decor", 80, "C"], ["title", 20, "L"]], "flags": ["!HIJ:decor>title"]},
        )
        self.assertTrue(ev_hij_ok["pass"])

        ev_hij_missing_flag = evaluate_prediction(
            hijacked,
            {"gaze": [["decor", 80, "C"], ["title", 20, "L"]], "flags": []},
        )
        self.assertFalse(ev_hij_missing_flag["pass"])
        self.assertFalse(ev_hij_missing_flag["hijack_ok"])

    def test_zone_suffix_stripping(self) -> None:
        spec = self._spec_by_family("scale_dominance")
        ev = evaluate_prediction(
            spec,
            {"gaze": [["primary@MC", 70, "L"], ["secondary@BR", 30, "L"]], "flags": []},
        )
        self.assertTrue(ev["pass"])
        self.assertEqual(ev["predicted_first"], "primary")
        self.assertEqual(ev["predicted_order"], ["primary", "secondary"])

    def test_aggregate_noise_consistency(self) -> None:
        specs = generate_specs(count=18, seed=42)
        records = []
        for s in specs:
            first = s["gt"]["expected_first"]
            ev = {
                "predicted_first": first,
                "top1_ok": True,
                "order_ok": True,
                "driver_ok": True,
                "hijack_ok": True,
                "pass": True,
            }
            records.append(
                {
                    "family": s["family"],
                    "pair_id": s["pair_id"],
                    "variant": s["variant"],
                    "eval": ev,
                    "latency_ms": 10.0,
                    "token_est": 40.0,
                }
            )
        summary = aggregate_results(records)
        self.assertEqual(summary["overall_pass"], 1.0)
        self.assertEqual(summary["noise_pair_consistency"], 1.0)


if __name__ == "__main__":
    unittest.main()

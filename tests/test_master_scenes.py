#!/usr/bin/env python3
"""Offline unit tests for master Chinese + native 3D scenes, drift, and counterfactual pairs."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
PY_ROOT = REPO_ROOT / "python"
if str(PY_ROOT) not in sys.path:
    sys.path.insert(0, str(PY_ROOT))

from adapters.master_scenes import (  # noqa: E402
    CAMERA_KEYS,
    COUNTERFACTUAL_KINDS,
    DRIFT_TRAJECTORIES,
    ENVIRONMENT_KEYS,
    LIGHT_KEYS,
    MATERIAL_SPEC_KEYS,
    MIN_ENV_INTENSITY,
    OBJECT_KEYS,
    RENDER_SETTINGS_KEYS,
    SCENE3D_KEYS,
    build_cinematic_vertical_cn,
    build_tech_3d_poster,
    generate_correlated_drift,
    generate_counterfactual_pair,
    pick_cjk_font,
    validate_scene3d_schema,
)


def _assert_spec_valid(tc: unittest.TestCase, spec: dict) -> None:
    """Validate strict scene3d schema, normalized coords, text_add and effect_add fields."""
    tc.assertIn("canvas", spec)
    tc.assertIn("layers", spec)
    tc.assertIn("regions_gt", spec)

    scene3d_found = False
    for layer in spec["layers"]:
        if layer.get("type") == "scene3d" or layer.get("tool") == "scene3d_layer_add":
            scene3d_found = True
            scene = layer["scene"]
            validate_scene3d_schema(scene)
            tc.assertTrue(set(scene.keys()) <= SCENE3D_KEYS)
            tc.assertTrue(set(scene["camera"].keys()) <= CAMERA_KEYS)
            tc.assertTrue(set(scene["light"].keys()) <= LIGHT_KEYS)
            tc.assertTrue(set(scene["environment"].keys()) <= ENVIRONMENT_KEYS)
            tc.assertTrue(set(scene["render"].keys()) <= RENDER_SETTINGS_KEYS)
            tc.assertGreaterEqual(float(scene["environment"]["intensity"]), MIN_ENV_INTENSITY)
            for obj in scene["objects"]:
                tc.assertTrue(set(obj.keys()) <= OBJECT_KEYS)
                if obj.get("material") is not None:
                    tc.assertTrue(set(obj["material"].keys()) <= MATERIAL_SPEC_KEYS)

        if layer.get("type") == "path" or layer.get("tool") == "path_add":
            points = layer.get("points", [])
            tc.assertGreaterEqual(len(points), 2)
            for pt in points:
                tc.assertEqual(len(pt), 2)
                tc.assertGreaterEqual(float(pt[0]), 0.0)
                tc.assertLessEqual(float(pt[0]), 1.0)
                tc.assertGreaterEqual(float(pt[1]), 0.0)
                tc.assertLessEqual(float(pt[1]), 1.0)

        if layer.get("type") == "text" or layer.get("tool") == "text_add":
            tc.assertIn("size", layer)
            tc.assertIn("color", layer)
            tc.assertIn("weight", layer)
            tc.assertNotIn("font_size", layer)
            tc.assertNotIn("font_weight", layer)

    tc.assertTrue(scene3d_found, f"Spec {spec.get('id')} missing scene3d layer")

    for eff in spec.get("effects", []):
        tc.assertIn("layer_id", eff)
        tc.assertNotIn("layer", eff)

    for reg in spec.get("regions_gt", []):
        bbox = reg["bbox"]
        tc.assertEqual(len(bbox), 4)
        x, y, w, h = (float(v) for v in bbox)
        tc.assertGreaterEqual(x, 0.0)
        tc.assertGreaterEqual(y, 0.0)
        tc.assertGreaterEqual(w, 0.0)
        tc.assertGreaterEqual(h, 0.0)
        tc.assertLessEqual(x + w, 1.0001)
        tc.assertLessEqual(y + h, 1.0001)


class TestMasterScenes(unittest.TestCase):
    def test_pick_cjk_font_returns_nonempty_string(self) -> None:
        font = pick_cjk_font()
        self.assertIsInstance(font, str)
        self.assertTrue(font.strip())

    def test_build_tech_3d_poster_strict_schema(self) -> None:
        spec = build_tech_3d_poster(size=256, mode="raytrace", quality="preview", film_grain=True)
        _assert_spec_valid(self, spec)
        self.assertEqual(len(spec["filters"]), 1)
        self.assertEqual(spec["filters"][0]["type"], "filmGrain")

        layer_ids = {l["id"] for l in spec["layers"]}
        self.assertTrue({"scene3d_hero", "guide_path", "card", "badge", "title", "meta"} <= layer_ids)

    def test_build_cinematic_vertical_cn_strict_schema(self) -> None:
        spec = build_cinematic_vertical_cn(size=256, mode="pathtrace", quality="draft")
        _assert_spec_valid(self, spec)
        text_layers = [l for l in spec["layers"] if l.get("type") == "text"]
        self.assertTrue(any("\n" in l["text"] for l in text_layers))

        scene = next(l["scene"] for l in spec["layers"] if l.get("type") == "scene3d")
        self.assertTrue(any(obj["shape"] == "box" for obj in scene["objects"]))
        self.assertTrue(any(obj["shape"] == "sphere" and obj["emissive"] > 0 for obj in scene["objects"]))

    def test_schema_validator_rejects_unknown_fields_and_dark_env(self) -> None:
        spec = build_tech_3d_poster(size=256)
        scene = next(l["scene"] for l in spec["layers"] if l.get("type") == "scene3d")

        bad_extra = json.loads(json.dumps(scene))
        bad_extra["unknown_key"] = 123
        with self.assertRaises(ValueError):
            validate_scene3d_schema(bad_extra)

        bad_env = json.loads(json.dumps(scene))
        bad_env["environment"]["intensity"] = 0.2
        with self.assertRaises(ValueError):
            validate_scene3d_schema(bad_env)

    def test_all_five_drift_trajectories_distinct_and_valid(self) -> None:
        drifts = generate_correlated_drift(
            base_scene_fn=build_tech_3d_poster,
            trajectory=None,
            steps=3,
            size=256,
        )
        self.assertIsInstance(drifts, dict)
        self.assertEqual(tuple(drifts.keys()), DRIFT_TRAJECTORIES)
        self.assertEqual(len(DRIFT_TRAJECTORIES), 5)

        signatures: set[str] = set()
        for traj in DRIFT_TRAJECTORIES:
            seq = drifts[traj]
            self.assertEqual(len(seq), 3)
            for s in seq:
                _assert_spec_valid(self, s)
            final_sig = json.dumps(seq[-1]["layers"], sort_keys=True)
            signatures.add(final_sig)
        self.assertEqual(len(signatures), 5)

    def test_all_three_counterfactual_pairs_valid_with_metadata(self) -> None:
        self.assertEqual(len(COUNTERFACTUAL_KINDS), 3)
        for kind in COUNTERFACTUAL_KINDS:
            pair = generate_counterfactual_pair(
                kind=kind,
                base_scene_fn=build_tech_3d_poster,
                size=256,
                mode="raster",
                quality="draft",
            )
            self.assertEqual(pair["kind"], kind)
            self.assertIn("pair_id", pair)
            self.assertIn("expected_shift", pair)
            self.assertIn("expected_direction", pair)
            self.assertIn("target_metric", pair)
            self.assertIn("metadata", pair)
            _assert_spec_valid(self, pair["a"])
            _assert_spec_valid(self, pair["b"])
            if kind == "grain_invariance":
                self.assertEqual(pair["expected_shift"], "invariant")
            else:
                self.assertEqual(pair["expected_shift"], "shift")
            self.assertNotEqual(
                json.dumps(pair["a"], sort_keys=True),
                json.dumps(pair["b"], sort_keys=True),
            )

    def test_streaming_bench_pure_helpers_importable_without_torch(self) -> None:
        from jiangtun.streaming_bench import (
            BENCHMARK_PROFILES,
            BENCHMARK_RESOLUTIONS,
            build_preview_sheet_specs,
            format_benchmark_table,
            summarize_timings,
        )

        self.assertEqual(len(BENCHMARK_PROFILES), 5)
        self.assertEqual(BENCHMARK_RESOLUTIONS, (256, 512))
        row = summarize_timings("raster", "draft", 256, [10.0, 20.0, 30.0])
        self.assertEqual(row["n"], 3)
        self.assertEqual(row["median_ms"], 20.0)
        table = format_benchmark_table([row])
        self.assertIn("raster/draft", table)
        preview = build_preview_sheet_specs(size=256)
        self.assertEqual(len(preview), 16)
        for _label, spec in preview:
            _assert_spec_valid(self, spec)


if __name__ == "__main__":
    unittest.main()

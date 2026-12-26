from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

PYTHON_DIR = Path(__file__).resolve().parents[1] / "python"
sys.path.insert(0, str(PYTHON_DIR))

from jiangtun.train import (  # noqa: E402
    DRIVER_TO_IDX,
    IDX_TO_DRIVER,
    build_model,
    evaluate_predictions_batch,
    group_pairs,
    pool_region_scores,
    rasterize_targets,
)


class JiangtunTrainNumpyTests(unittest.TestCase):
    def test_rasterize_targets_shape_sum_peak_and_driver(self) -> None:
        record = {
            "id": "sample_01",
            "family": "luma_contrast",
            "regions_gt": [
                {"id": "hero", "bbox": [0.1, 0.1, 0.3, 0.3], "rank": 0, "driver": "L"},
                {"id": "accent", "bbox": [0.6, 0.6, 0.25, 0.25], "rank": 1, "driver": "C"},
            ],
        }
        out = rasterize_targets(record, grid=32)
        sal = out["target_sal"]
        drv = out["target_driver_mask"]
        dens = out["target_dens"]

        self.assertEqual(sal.shape, (32, 32))
        self.assertEqual(sal.dtype, np.float32)
        self.assertAlmostEqual(float(sal.sum()), 1.0, places=5)

        py, px = np.unravel_index(int(np.argmax(sal)), sal.shape)
        # Peak must lie inside rank-0 hero bbox [0.1, 0.4] x [0.1, 0.4] -> cells ~[3, 13]
        self.assertGreaterEqual(px, 3)
        self.assertLess(px, 13)
        self.assertGreaterEqual(py, 3)
        self.assertLess(py, 13)

        self.assertEqual(drv.shape, (4, 32, 32))
        self.assertEqual(drv.dtype, np.float32)
        self.assertGreater(float(drv[DRIVER_TO_IDX["L"]].sum()), 0.0)
        self.assertGreater(float(drv[DRIVER_TO_IDX["C"]].sum()), 0.0)
        self.assertEqual(float(drv[DRIVER_TO_IDX["K"]].sum()), 0.0)
        self.assertEqual(float(drv[DRIVER_TO_IDX["M"]].sum()), 0.0)

        self.assertEqual(dens.shape, (2,))
        self.assertTrue(0.0 <= float(dens[0]) <= 1.0)
        self.assertTrue(0.0 <= float(dens[1]) <= 1.0)

    def test_rasterize_targets_empty_fallback_uniform(self) -> None:
        out = rasterize_targets({"id": "empty", "regions_gt": []}, grid=32)
        sal = out["target_sal"]
        self.assertEqual(sal.shape, (32, 32))
        self.assertAlmostEqual(float(sal.sum()), 1.0, places=5)
        self.assertTrue(np.allclose(sal, 1.0 / (32 * 32)))

    def test_pool_region_scores_recovers_order_and_driver(self) -> None:
        regions = [
            {"id": "secondary", "bbox": [0.55, 0.55, 0.3, 0.3], "rank": 1, "driver": "C"},
            {"id": "primary", "bbox": [0.1, 0.1, 0.3, 0.3], "rank": 0, "driver": "L"},
        ]
        sal = np.zeros((32, 32), dtype=np.float32)
        sal[4:12, 4:12] = 0.9
        sal[18:26, 18:26] = 0.3

        drv = np.zeros((4, 32, 32), dtype=np.float32)
        drv[DRIVER_TO_IDX["L"], 4:12, 4:12] = 2.0
        drv[DRIVER_TO_IDX["C"], 18:26, 18:26] = 1.5

        pooled = pool_region_scores(sal, drv, regions)
        self.assertEqual([item["id"] for item in pooled], ["primary", "secondary"])
        self.assertEqual(pooled[0]["driver"], "L")
        self.assertEqual(pooled[1]["driver"], "C")
        self.assertIn(pooled[0]["driver"], IDX_TO_DRIVER)
        self.assertAlmostEqual(sum(item["weight_pct"] for item in pooled), 100.0, places=4)

    def test_group_pairs_deterministic_and_ignores_none(self) -> None:
        records = [
            {"id": "n_b", "family": "noise_invariance", "pair_id": "noise_01", "variant": "noisy"},
            {"id": "solo", "family": "scale_dominance", "pair_id": None, "variant": None},
            {"id": "c_b", "family": "chroma_override", "pair_id": "chroma_01", "variant": "vivid"},
            {"id": "n_a", "family": "noise_invariance", "pair_id": "noise_01", "variant": "clean"},
            {"id": "c_a", "family": "chroma_override", "pair_id": "chroma_01", "variant": "base"},
        ]
        grouped = group_pairs(records)
        self.assertEqual(list(grouped.keys()), ["chroma_01", "noise_01"])
        self.assertEqual([r["id"] for r in grouped["noise_01"]], ["n_a", "n_b"])
        self.assertEqual([r["id"] for r in grouped["chroma_01"]], ["c_a", "c_b"])

    def test_evaluate_predictions_batch_exact_metrics(self) -> None:
        regions_noise = [
            {"id": "r0", "bbox": [0.1, 0.1, 0.3, 0.3], "rank": 0, "driver": "L"},
            {"id": "r1", "bbox": [0.6, 0.6, 0.3, 0.3], "rank": 1, "driver": "C"},
        ]
        regions_chroma = [
            {"id": "hero", "bbox": [0.1, 0.1, 0.3, 0.3], "rank": 0, "driver": "C"},
            {"id": "bg", "bbox": [0.6, 0.6, 0.3, 0.3], "rank": 1, "driver": "L"},
        ]
        records = [
            {
                "id": "noise_clean",
                "family": "noise_invariance",
                "pair_id": "p1",
                "variant": "clean",
                "regions_gt": regions_noise,
            },
            {
                "id": "noise_noisy",
                "family": "noise_invariance",
                "pair_id": "p1",
                "variant": "noisy",
                "regions_gt": regions_noise,
            },
            {
                "id": "chroma_1",
                "family": "chroma_override",
                "pair_id": None,
                "variant": None,
                "regions_gt": regions_chroma,
            },
        ]

        sal_batch = np.zeros((3, 32, 32), dtype=np.float32)
        drv_batch = np.zeros((3, 4, 32, 32), dtype=np.float32)

        # noise_clean: exact match
        sal_batch[0, 4:12, 4:12] = 0.8
        sal_batch[0, 20:28, 20:28] = 0.2
        drv_batch[0, DRIVER_TO_IDX["L"], 4:12, 4:12] = 1.0
        drv_batch[0, DRIVER_TO_IDX["C"], 20:28, 20:28] = 1.0

        # noise_noisy: exact match & consistent with clean
        sal_batch[1, 4:12, 4:12] = 0.75
        sal_batch[1, 20:28, 20:28] = 0.25
        drv_batch[1, DRIVER_TO_IDX["L"], 4:12, 4:12] = 1.0
        drv_batch[1, DRIVER_TO_IDX["C"], 20:28, 20:28] = 1.0

        # chroma_1: swapped order (wrong top1 & order), swapped drivers (0/2 driver hits)
        sal_batch[2, 4:12, 4:12] = 0.2
        sal_batch[2, 20:28, 20:28] = 0.8
        drv_batch[2, DRIVER_TO_IDX["L"], 4:12, 4:12] = 1.0
        drv_batch[2, DRIVER_TO_IDX["C"], 20:28, 20:28] = 1.0

        metrics = evaluate_predictions_batch(records, sal_batch, drv_batch)
        self.assertEqual(metrics["count"], 3)
        self.assertAlmostEqual(metrics["top1_acc"], 2.0 / 3.0, places=6)
        self.assertAlmostEqual(metrics["order_acc"], 2.0 / 3.0, places=6)
        self.assertAlmostEqual(metrics["driver_acc"], 4.0 / 6.0, places=6)
        self.assertAlmostEqual(metrics["noise_consistency"], 1.0, places=6)
        self.assertEqual(metrics["noise_pair_count"], 1)
        self.assertIn("noise_invariance", metrics["per_family"])
        self.assertIn("chroma_override", metrics["per_family"])
        self.assertAlmostEqual(metrics["per_family"]["noise_invariance"]["top1_acc"], 1.0, places=6)
        self.assertAlmostEqual(metrics["per_family"]["chroma_override"]["top1_acc"], 0.0, places=6)

    @unittest.skipIf(importlib.util.find_spec("torch") is not None, "torch is installed")
    def test_lazy_torch_error_message(self) -> None:
        with self.assertRaises(RuntimeError) as ctx:
            build_model()
        self.assertIn("requirements.txt", str(ctx.exception))

    def test_partial_expected_order_notan_crowding(self) -> None:
        record = {
            "id": "crowd_001",
            "family": "notan_crowding",
            "gt": {"expected_first": "focal", "expected_order": ["focal"], "expected_driver": "L"},
            "regions_gt": [
                {"id": "focal", "bbox": [0.08, 0.1, 0.35, 0.6], "rank": 0, "driver": "L"},
                {"id": "clutter_0", "bbox": [0.55, 0.1, 0.15, 0.2], "rank": 1, "driver": "K"},
                {"id": "clutter_1", "bbox": [0.75, 0.1, 0.15, 0.2], "rank": 1, "driver": "K"},
            ],
        }
        sal = np.zeros((1, 32, 32), dtype=np.float32)
        sal[0, 3:22, 3:14] = 0.85
        sal[0, 3:10, 18:22] = 0.08
        sal[0, 3:10, 24:29] = 0.07
        drv = np.zeros((1, 4, 32, 32), dtype=np.float32)
        drv[0, DRIVER_TO_IDX["L"], 3:22, 3:14] = 1.0
        drv[0, DRIVER_TO_IDX["K"], 3:10, 18:29] = 1.0

        metrics = evaluate_predictions_batch([record], sal, drv)
        self.assertEqual(metrics["count"], 1)
        self.assertEqual(metrics["region_count"], 1)
        self.assertAlmostEqual(metrics["top1_acc"], 1.0, places=6)
        self.assertAlmostEqual(metrics["order_acc"], 1.0, places=6)
        self.assertAlmostEqual(metrics["driver_acc"], 1.0, places=6)

    def test_rasterize_targets_heatmap_and_has_regions_false(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            maps_dir = tmp_path / "maps"
            maps_dir.mkdir()

            hm = np.zeros((64, 64), dtype=np.uint8)
            hm[8:24, 40:56] = 255
            Image.fromarray(hm, mode="L").save(maps_dir / "fix_01.png")

            zero_hm = np.zeros((32, 32), dtype=np.uint8)
            Image.fromarray(zero_hm, mode="L").save(maps_dir / "zero_01.png")

            rec = {
                "id": "fix_01",
                "family": "human_saliency",
                "stage": "real",
                "target_sal_path": "maps/fix_01.png",
                "regions_gt": [],
            }
            out = rasterize_targets(rec, grid=32, base_dir=tmp_path)
            self.assertFalse(out["has_regions"])
            sal = out["target_sal"]
            self.assertEqual(sal.shape, (32, 32))
            self.assertEqual(sal.dtype, np.float32)
            self.assertAlmostEqual(float(sal.sum()), 1.0, places=5)
            py, px = np.unravel_index(int(np.argmax(sal)), sal.shape)
            self.assertTrue(4 <= py < 12)
            self.assertTrue(20 <= px < 28)

            # Fallback to record["_base_dir"] and uniform map when sum <= 1e-8.
            rec_zero = {
                "id": "zero_01",
                "family": "human_saliency",
                "stage": "real",
                "target_sal_path": "maps/zero_01.png",
                "_base_dir": str(tmp_path),
                "regions_gt": [],
            }
            out_zero = rasterize_targets(rec_zero, grid=32)
            self.assertFalse(out_zero["has_regions"])
            self.assertAlmostEqual(float(out_zero["target_sal"].sum()), 1.0, places=5)
            self.assertTrue(np.allclose(out_zero["target_sal"], 1.0 / (32 * 32)))

    def test_evaluate_predictions_batch_mean_kl_cc(self) -> None:
        tgt = np.zeros((2, 32, 32), dtype=np.float32)
        tgt[0, 4:12, 4:12] = 1.0
        tgt[0] /= tgt[0].sum()
        tgt[1, 20:28, 20:28] = 1.0
        tgt[1] /= tgt[1].sum()

        records = [
            {"id": "h0", "family": "human_saliency", "regions_gt": []},
            {"id": "h1", "family": "human_saliency", "regions_gt": []},
        ]
        drv = np.zeros((2, 4, 32, 32), dtype=np.float32)

        perfect = evaluate_predictions_batch(records, tgt.copy(), drv, target_sal_batch=tgt)
        self.assertEqual(perfect["count"], 2)
        self.assertEqual(perfect["region_count"], 0)
        self.assertAlmostEqual(perfect["mean_kl"], 0.0, places=5)
        self.assertAlmostEqual(perfect["mean_cc"], 1.0, places=5)

        swapped = np.stack([tgt[1], tgt[0]], axis=0)
        bad = evaluate_predictions_batch(records, swapped, drv, target_sal_batch=tgt)
        self.assertGreater(bad["mean_kl"], 1.0)
        self.assertLess(bad["mean_cc"], 0.0)


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3
"""Offline unit tests for streaming sources, audit gating, and continual cursor state."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

_ROOT = Path(__file__).resolve().parents[1]
_PY_DIR = _ROOT / "python"
for _p in (str(_ROOT), str(_PY_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from adapters.stream_sources import (  # noqa: E402
    Imp1kStreamSource,
    PkuPosterStreamSource,
    UEyesStreamSource,
    _extract_zip_member_direct,
    _make_ssl_context,
    audit_chunk,
    render_audit_sheet,
)
from jiangtun.continual import load_cursor, save_cursor, should_accept_update  # noqa: E402


class TestImp1kPairZipNames(unittest.TestCase):
    def test_round_robin_interleave_and_matching(self) -> None:
        names = [
            "__MACOSX/imp1k/imgs/ads/._a1.jpg",
            "imp1k/imgs/ads/",
            "imp1k/imgs/webpages/w1.png",
            "imp1k/maps/webpages/w1.png",
            "imp1k/imgs/ads/a1.jpg",
            "imp1k/maps/ads/a1.png",
            "imp1k/imgs/ads/a2.jpg",
            "imp1k/maps/ads/a2.png",
            "imp1k/imgs/ads/orphan.jpg",
            "imp1k/imgs/mobile_uis/m1.jpg",
            "imp1k/maps/mobile_uis/m1.png",
            "imp1k/imgs/infographics/i1.jpg",
            "imp1k/maps/infographics/i1.png",
            "imp1k/imgs/movie_posters/p1.jpg",
            "imp1k/maps/movie_posters/p1.png",
        ]
        pairs = Imp1kStreamSource.pair_zip_names(names)
        self.assertEqual(len(pairs), 6)

        first_five_cats = [p[0] for p in pairs[:5]]
        self.assertEqual(
            first_five_cats,
            ["ads", "infographics", "mobile_uis", "movie_posters", "webpages"],
        )
        # Second round contains the remaining ad pair.
        self.assertEqual(pairs[5][0], "ads")
        self.assertEqual(pairs[5][1], "a2")
        self.assertEqual(pairs[0][2], "imp1k/imgs/ads/a1.jpg")
        self.assertEqual(pairs[0][3], "imp1k/maps/ads/a1.png")


class TestUEyesPairZipEntries(unittest.TestCase):
    def test_split_isolation_and_round_robin(self) -> None:
        names = [
            "__MACOSX/UEyes_dataset/images/._d1.png",
            "UEyes_dataset/images/d1.png",
            "UEyes_dataset/images/m1.png",
            "UEyes_dataset/images/p1.jpg",
            "UEyes_dataset/images/w1.png",
            "UEyes_dataset/images/t1.png",
            "UEyes_dataset/saliency_maps/heatmaps_3s/d1.png",
            "UEyes_dataset/saliency_maps/heatmaps_3s/m1.png",
            "UEyes_dataset/saliency_maps/heatmaps_3s/p1.jpg",
            "UEyes_dataset/saliency_maps/heatmaps_3s/w1.png",
            "UEyes_dataset/saliency_maps/heatmaps_3s/t1.png",
        ]
        csv_text = "\n".join([
            "Image Name;Category;Block;Train/Test",
            "d1.png;desktop;0;Train",
            "m1.png;mobile;0;Train",
            "p1.jpg;poster;0;Train",
            "w1.png;web;0;Train",
            "t1.png;poster;0;Test",
        ])
        train_pairs = UEyesStreamSource.pair_zip_entries(names, csv_text, split="Train", window="3s")
        test_pairs = UEyesStreamSource.pair_zip_entries(names, csv_text, split="Test", window="3s")
        self.assertEqual([p[0] for p in train_pairs], ["desktop", "mobile", "poster", "web"])
        self.assertEqual([p[1] for p in test_pairs], ["t1"])
        self.assertIsNotNone(_make_ssl_context())

    def test_extract_zip_member_direct_stored_and_deflated(self) -> None:
        import io
        import zipfile
        from unittest import mock
        import adapters.stream_sources as ss

        buf = io.BytesIO()
        payload_s = b"stored-payload-123456"
        payload_d = b"deflated-" * 40
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("a/stored.bin", payload_s, compress_type=zipfile.ZIP_STORED)
            zf.writestr("a/deflated.bin", payload_d, compress_type=zipfile.ZIP_DEFLATED)
        blob = buf.getvalue()

        def fake_fetch(req, timeout=18.0, retries=3):
            rng = req.headers["Range"].split("=", 1)[1]
            s, e = rng.split("-", 1)
            return blob[int(s) : int(e) + 1]

        with zipfile.ZipFile(io.BytesIO(blob), "r") as zf, mock.patch.object(ss, "_fetch_bytes_with_retry", side_effect=fake_fetch):
            out_s = _extract_zip_member_direct("https://example/x.zip", len(blob), zf.getinfo("a/stored.bin"))
            out_d = _extract_zip_member_direct("https://example/x.zip", len(blob), zf.getinfo("a/deflated.bin"))
        self.assertEqual(out_s, payload_s)
        self.assertEqual(out_d, payload_d)

    def test_ueyes_horizon_indexing_and_pku_heatmap_synthesis(self) -> None:
        names = [
            "UEyes_dataset/saliency_maps/heatmaps_1s/abc123.png",
            "UEyes_dataset/saliency_maps/heatmaps_7s/abc123.jpg",
            "__MACOSX/UEyes_dataset/saliency_maps/heatmaps_1s/._abc123.png",
        ]
        idx_1s = UEyesStreamSource._index_horizon_maps(names, "1s")
        idx_7s = UEyesStreamSource._index_horizon_maps(names, "7s")
        self.assertIn("abc123", idx_1s)
        self.assertIn("abc123", idx_7s)

        pfpn = np.zeros((100, 80), dtype=np.float32)
        pfpn[60:90, 20:60] = 0.8
        ann = {"cls_elem": [0, 1], "box_elem": [[10, 10, 70, 30], [50, 70, 75, 90]]}
        fused = PkuPosterStreamSource.synthesize_poster_heatmap(pfpn, ann, (80, 100))
        self.assertEqual(fused.shape, (100, 80))
        self.assertEqual(fused.dtype, np.uint8)
        self.assertGreater(int(fused[20, 40]), 50)


class TestAuditAndSheet(unittest.TestCase):
    def test_audit_chunk_filters_invalid_records(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            # 1. Valid pair.
            valid_img = base / "valid.png"
            valid_sal = base / "valid_sal.png"
            Image.new("RGB", (64, 64), (100, 140, 200)).save(valid_img)
            sal_arr = np.zeros((64, 64), dtype=np.uint8)
            sal_arr[16:48, 16:48] = 220
            Image.fromarray(sal_arr, mode="L").save(valid_sal)

            # 2. All-black heatmap.
            black_sal = base / "black_sal.png"
            Image.new("L", (64, 64), 0).save(black_sal)

            # 3. Corrupt image.
            corrupt_img = base / "corrupt.png"
            corrupt_img.write_bytes(b"not-a-valid-png")

            # 4. Extreme aspect ratio (> 6.0).
            extreme_img = base / "extreme.png"
            Image.new("RGB", (260, 40), (80, 90, 100)).save(extreme_img)

            records = [
                {
                    "id": "ok",
                    "family": "imp1k_ads",
                    "image_path": "valid.png",
                    "target_sal_path": "valid_sal.png",
                },
                {
                    "id": "black",
                    "family": "imp1k_ads",
                    "image_path": "valid.png",
                    "target_sal_path": "black_sal.png",
                },
                {
                    "id": "missing",
                    "family": "salicon",
                    "image_path": "does_not_exist.png",
                    "target_sal_path": "valid_sal.png",
                },
                {
                    "id": "corrupt",
                    "family": "salicon",
                    "image_path": "corrupt.png",
                    "target_sal_path": "valid_sal.png",
                },
                {
                    "id": "extreme",
                    "family": "imp1k_webpages",
                    "image_path": "extreme.png",
                    "target_sal_path": "valid_sal.png",
                },
            ]

            clean, report = audit_chunk(records, base)
            self.assertEqual([r["id"] for r in clean], ["ok"])
            self.assertEqual(report["total"], 5)
            self.assertEqual(report["kept"], 1)
            self.assertEqual(report["dropped"], 4)
            self.assertEqual(report["reasons"]["flat_or_empty_heatmap"], 1)
            self.assertEqual(report["reasons"]["missing_image"], 1)
            self.assertEqual(report["reasons"]["corrupt_image"], 1)
            self.assertEqual(report["reasons"]["extreme_aspect_ratio"], 1)

    def test_render_audit_sheet_dimensions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            img_path = base / "sample.png"
            sal_path = base / "sample_sal.png"
            Image.new("RGB", (80, 60), (40, 120, 180)).save(img_path)
            arr = np.zeros((60, 80), dtype=np.uint8)
            arr[15:45, 25:55] = 255
            Image.fromarray(arr, mode="L").save(sal_path)

            recs = [
                {
                    "id": f"s{i}",
                    "family": "imp1k_ads",
                    "image_path": "sample.png",
                    "target_sal_path": "sample_sal.png",
                }
                for i in range(6)
            ]
            out_png = base / "sheet.png"
            cols, rows, tile = 4, 4, 224
            saved = render_audit_sheet(recs, base, out_png, cols=cols, rows=rows, tile=tile)
            self.assertEqual(saved, out_png)
            self.assertTrue(out_png.is_file())
            with Image.open(out_png) as sheet:
                self.assertEqual(sheet.size, (cols * tile, rows * (tile + 20)))


class TestCursorAndRollback(unittest.TestCase):
    def test_cursor_defaults_and_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cpath = Path(tmp) / "state" / "cursor.json"
            defaults = load_cursor(cpath)
            self.assertEqual(defaults["imp1k_offset"], 0)
            self.assertEqual(defaults["salicon_offset"], 0)
            self.assertEqual(defaults["ude_seed"], 1000)
            self.assertEqual(defaults["chunks_done"], 0)
            self.assertEqual(defaults["best_score"], -1e9)
            self.assertEqual(defaults["history"], [])

            defaults["imp1k_offset"] = 48
            defaults["salicon_offset"] = 96
            defaults["ude_seed"] = 1002
            defaults["chunks_done"] = 2
            defaults["best_score"] = 0.72
            defaults["history"].append({"chunk": 1, "accepted": True})
            save_cursor(cpath, defaults)

            reloaded = load_cursor(cpath)
            self.assertEqual(reloaded, defaults)

    def test_should_accept_update(self) -> None:
        self.assertTrue(should_accept_update(0.80, 0.85))
        self.assertTrue(should_accept_update(0.80, 0.795, tol=0.005))
        self.assertFalse(should_accept_update(0.80, 0.794, tol=0.005))
        self.assertTrue(should_accept_update(-1e9, 0.10))


if __name__ == "__main__":
    unittest.main()

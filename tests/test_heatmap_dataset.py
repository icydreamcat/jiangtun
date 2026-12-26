from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

ADAPTERS_DIR = Path(__file__).resolve().parents[1] / "adapters"
sys.path.insert(0, str(ADAPTERS_DIR))

from heatmap_dataset import (  # noqa: E402
    build_heatmap_dataset,
    pair_image_heatmap_dirs,
    split_train_val,
)


def _save_rgb(path: Path, size: tuple[int, int] = (32, 32), color: tuple[int, int, int] = (120, 130, 140)) -> None:
    Image.new("RGB", size, color).save(path)


def _save_gray(path: Path, size: tuple[int, int] = (32, 32), value: int = 200) -> None:
    Image.new("L", size, value).save(path)


class HeatmapDatasetTests(unittest.TestCase):
    def test_stem_pairing_and_deterministic_split(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images_dir = root / "raw_images"
            maps_dir = root / "raw_maps"
            out_dir = root / "out"
            images_dir.mkdir()
            maps_dir.mkdir()

            for i in range(6):
                img_ext = ".jpg" if i % 2 == 0 else ".png"
                _save_rgb(images_dir / f"sample_{i:02d}{img_ext}")
                _save_gray(maps_dir / f"sample_{i:02d}.png")

            # Unmatched files should be ignored.
            _save_rgb(images_dir / "only_image.png")
            _save_gray(maps_dir / "only_map.png")

            paired = pair_image_heatmap_dirs(images_dir, maps_dir, out_dir)
            self.assertEqual(len(paired), 6)
            for rec in paired:
                self.assertEqual(rec["stage"], "real")
                self.assertEqual(rec["family"], "human_saliency")
                self.assertEqual(rec["regions_gt"], [])
                self.assertNotIn("\\", rec["image_path"])
                self.assertNotIn("\\", rec["target_sal_path"])
                self.assertTrue((out_dir / rec["image_path"]).is_file())
                self.assertTrue((out_dir / rec["target_sal_path"]).is_file())

            tr_a, va_a = split_train_val(paired, val_ratio=0.33, seed=42)
            tr_b, va_b = split_train_val(paired, val_ratio=0.33, seed=42)
            self.assertEqual(tr_a, tr_b)
            self.assertEqual(va_a, va_b)
            self.assertEqual(len(tr_a) + len(va_a), 6)
            self.assertGreaterEqual(len(va_a), 1)
            self.assertGreaterEqual(len(tr_a), 1)

            summary = build_heatmap_dataset(
                out_dir=out_dir,
                images_dir=images_dir,
                maps_dir=maps_dir,
                val_ratio=0.33,
                seed=42,
            )
            self.assertEqual(summary["total"], 6)
            self.assertEqual(summary["train"], len(tr_a))
            self.assertEqual(summary["val"], len(va_a))

            train_lines = [
                json.loads(line)
                for line in (out_dir / "train.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            val_lines = [
                json.loads(line)
                for line in (out_dir / "val.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(train_lines, tr_a)
            self.assertEqual(val_lines, va_a)

    def test_limit_caps_paired_records(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images_dir = root / "images"
            maps_dir = root / "maps"
            out_dir = root / "out"
            images_dir.mkdir()
            maps_dir.mkdir()

            for i in range(5):
                _save_rgb(images_dir / f"img_{i}.png")
                _save_gray(maps_dir / f"img_{i}.png")

            paired = pair_image_heatmap_dirs(images_dir, maps_dir, out_dir, limit=3)
            self.assertEqual(len(paired), 3)


if __name__ == "__main__":
    unittest.main()

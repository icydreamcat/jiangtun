#!/usr/bin/env python3
"""Convert human eye-tracking / visual importance heatmap datasets to Jiangtun JSONL.

Supports local ``(images_dir, maps_dir)`` directory pairs (Imp1k, SALICON,
MIT1003, or custom) paired by filename stem, as well as optional HuggingFace
datasets via lazy-imported ``datasets``.

Output JSONL files (``train.jsonl`` and ``val.jsonl``) are directly consumable
by ``python/jiangtun/train.py --stage real``.
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from typing import Any

SUPPORTED_EXTS = (".png", ".jpg", ".jpeg", ".webp")

_HF_INSTALL_HINT = (
    "The HuggingFace 'datasets' package is required for --hf-dataset. Install it with:\n"
    "  pip install datasets pillow"
)


def _index_by_stem(directory: Path) -> dict[str, Path]:
    """Map lowercase filename stem to the first matching supported image path."""
    indexed: dict[str, Path] = {}
    if not directory.is_dir():
        return indexed
    for path in sorted(directory.iterdir()):
        if not path.is_file():
            continue
        if path.suffix.lower() not in SUPPORTED_EXTS:
            continue
        stem = path.stem
        indexed.setdefault(stem, path)
    return indexed


def _to_rel_posix(target: Path, base: Path) -> str:
    """Return a portable POSIX relative path from ``base`` to ``target``."""
    rel = os.path.relpath(str(target.resolve()), str(base.resolve()))
    return rel.replace("\\", "/")


def pair_image_heatmap_dirs(
    images_dir: Path,
    maps_dir: Path,
    out_dir: Path,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Pair image files and saliency heatmap files by filename stem."""
    images = _index_by_stem(Path(images_dir))
    maps = _index_by_stem(Path(maps_dir))
    common_stems = sorted(set(images.keys()) & set(maps.keys()))
    if limit is not None:
        if limit < 0:
            raise ValueError("limit must be non-negative")
        common_stems = common_stems[:limit]

    out_dir = Path(out_dir)
    records: list[dict[str, Any]] = []
    for stem in common_stems:
        img_rel = _to_rel_posix(images[stem], out_dir)
        map_rel = _to_rel_posix(maps[stem], out_dir)
        records.append(
            {
                "id": stem,
                "family": "human_saliency",
                "stage": "real",
                "pair_id": None,
                "variant": "single",
                "image_path": img_rel,
                "target_sal_path": map_rel,
                "regions_gt": [],
            }
        )
    return records


def split_train_val(
    records: list[dict[str, Any]],
    val_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically shuffle and split records into ``(train, val)``."""
    if not (0.0 <= val_ratio < 1.0):
        raise ValueError(f"val_ratio must be in [0.0, 1.0), got {val_ratio}")
    items = list(records)
    rng = random.Random(seed)
    rng.shuffle(items)
    if not items or val_ratio == 0.0:
        return items, []
    val_count = int(round(len(items) * val_ratio))
    if len(items) >= 2:
        val_count = max(1, min(len(items) - 1, val_count))
    else:
        val_count = 0
    val_records = items[:val_count]
    train_records = items[val_count:]
    return train_records, val_records


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, separators=(",", ":")) + "\n")


def _materialize_hf_dataset(
    dataset_name: str,
    out_dir: Path,
    limit: int | None = None,
) -> tuple[Path, Path]:
    """Lazy-import HuggingFace ``datasets`` and save image/map pairs to ``<out>``."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(_HF_INSTALL_HINT) from exc

    from PIL import Image

    images_dir = out_dir / "images"
    maps_dir = out_dir / "maps"
    images_dir.mkdir(parents=True, exist_ok=True)
    maps_dir.mkdir(parents=True, exist_ok=True)

    ds = load_dataset(dataset_name, split="train")
    image_keys = ("image", "img", "rgb")
    map_keys = ("saliency_map", "saliency", "heatmap", "map", "fixation_map", "label")

    count = 0
    for idx, row in enumerate(ds):
        if limit is not None and count >= limit:
            break
        img_obj = next((row[k] for k in image_keys if k in row and row[k] is not None), None)
        map_obj = next((row[k] for k in map_keys if k in row and row[k] is not None), None)
        if img_obj is None or map_obj is None:
            continue

        if not isinstance(img_obj, Image.Image):
            img_obj = Image.fromarray(img_obj)
        if not isinstance(map_obj, Image.Image):
            map_obj = Image.fromarray(map_obj)

        stem = f"hf_{idx:06d}"
        img_obj.convert("RGB").save(images_dir / f"{stem}.png")
        map_obj.convert("L").save(maps_dir / f"{stem}.png")
        count += 1

    return images_dir, maps_dir


def build_heatmap_dataset(
    out_dir: Path,
    images_dir: Path | None = None,
    maps_dir: Path | None = None,
    val_ratio: float = 0.15,
    seed: int = 42,
    limit: int | None = None,
    hf_dataset: str | None = None,
) -> dict[str, Any]:
    """Build ``train.jsonl`` and ``val.jsonl`` under ``out_dir`` and return summary counts."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if hf_dataset:
        resolved_images, resolved_maps = _materialize_hf_dataset(hf_dataset, out_dir, limit=limit)
    else:
        if images_dir is None or maps_dir is None:
            raise ValueError("Provide --images-dir and --maps-dir, or specify --hf-dataset")
        resolved_images = Path(images_dir)
        resolved_maps = Path(maps_dir)

    records = pair_image_heatmap_dirs(resolved_images, resolved_maps, out_dir, limit=limit)
    train_records, val_records = split_train_val(records, val_ratio=val_ratio, seed=seed)

    train_path = out_dir / "train.jsonl"
    val_path = out_dir / "val.jsonl"
    _write_jsonl(train_path, train_records)
    _write_jsonl(val_path, val_records)

    return {
        "total": len(records),
        "train": len(train_records),
        "val": len(val_records),
        "train_jsonl": str(train_path),
        "val_jsonl": str(val_path),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert human saliency heatmap datasets into Jiangtun Stage 3 JSONL"
    )
    parser.add_argument("--images-dir", type=str, default=None, help="Directory containing RGB images")
    parser.add_argument("--maps-dir", type=str, default=None, help="Directory containing grayscale heatmaps")
    parser.add_argument("--out", type=str, required=True, help="Output directory for train.jsonl and val.jsonl")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Validation split ratio (default: 0.15)")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic shuffle seed (default: 42)")
    parser.add_argument("--limit", type=int, default=None, help="Optional max number of paired samples")
    parser.add_argument(
        "--hf-dataset",
        type=str,
        default=None,
        help="Optional HuggingFace dataset name (e.g. TPagent/salicon); lazy-imports 'datasets'",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    summary = build_heatmap_dataset(
        out_dir=Path(args.out),
        images_dir=Path(args.images_dir) if args.images_dir else None,
        maps_dir=Path(args.maps_dir) if args.maps_dir else None,
        val_ratio=args.val_ratio,
        seed=args.seed,
        limit=args.limit,
        hf_dataset=args.hf_dataset,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

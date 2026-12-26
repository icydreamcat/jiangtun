#!/usr/bin/env python3
"""Jiangtun-Net v1 perceptual saliency trainer, evaluator, and ONNX exporter.

Pure-NumPy data loading, target rasterization, region pooling, pair grouping,
metrics aggregation, and ``onnxruntime`` CPU evaluation helpers are strictly
top-level and importable WITHOUT ``torch``.

PyTorch (``torch``) and ``onnx`` are lazy-imported inside model construction,
physics losses, training, and ONNX export functions only.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

DRIVER_TO_IDX: dict[str, int] = {"L": 0, "C": 1, "K": 2, "M": 3}
IDX_TO_DRIVER: tuple[str, str, str, str] = ("L", "C", "K", "M")

_INSTALL_HINT = (
    "PyTorch is required for training and ONNX export. Install dependencies with:\n"
    "  pip install -r requirements.txt"
)


def _require_torch() -> tuple[Any, Any, Any]:
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
    except ImportError as exc:
        raise RuntimeError(_INSTALL_HINT) from exc
    return torch, nn, F


# ---------------------------------------------------------------------------
# Pure-NumPy data loading, pair grouping, target rasterization & evaluation
# ---------------------------------------------------------------------------


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read UTF-8 JSONL file, skipping empty/whitespace-only lines."""
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            text = line.strip()
            if not text:
                continue
            records.append(json.loads(text))
    return records


def group_pairs(records: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Group records by ``pair_id``, ignoring ``None`` and sorting deterministically."""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        pid = rec.get("pair_id")
        if pid is None:
            continue
        groups[str(pid)].append(rec)
    return {
        pid: sorted(
            items,
            key=lambda r: (str(r.get("variant") or ""), str(r.get("id") or "")),
        )
        for pid, items in sorted(groups.items())
    }


def _bbox_to_grid_bounds(bbox: list[float] | tuple[float, ...], grid: int) -> tuple[int, int, int, int]:
    """Convert normalized [x, y, w, h] bbox to clamped [x0, x1, y0, y1] cell indices."""
    x, y, w, h = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
    x0 = max(0, min(grid - 1, int(math.floor(x * grid))))
    y0 = max(0, min(grid - 1, int(math.floor(y * grid))))
    x1 = max(x0 + 1, min(grid, int(math.ceil((x + w) * grid))))
    y1 = max(y0 + 1, min(grid, int(math.ceil((y + h) * grid))))
    return x0, x1, y0, y1


def rasterize_targets(
    record: dict[str, Any],
    grid: int = 32,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Rasterize ground-truth regions or a human saliency heatmap into a 32x32 target.

    If ``record["target_sal_path"]`` is present, the grayscale heatmap image is
    loaded relative to ``base_dir`` (falling back to ``record["_base_dir"]`` or
    ``Path(".")``), bilinear-resized to ``(grid, grid)``, clamped ``>= 0``, and
    normalized to sum ``1.0`` (falling back to uniform if sum ``<= 1e-8``).

    Expected ``record["regions_gt"]`` items:
        ``{"id": str, "bbox": [x, y, w, h], "rank": int, "driver": "L"|"C"|"K"|"M"}``
    where ``bbox`` is normalized to ``[0, 1]``.
    """
    regions_gt: list[dict[str, Any]] = list(record.get("regions_gt") or [])
    has_regions = bool(regions_gt)
    target_sal = np.zeros((grid, grid), dtype=np.float32)
    target_driver_mask = np.zeros((4, grid, grid), dtype=np.float32)
    target_dens = np.zeros((2,), dtype=np.float32)

    sal_rel = record.get("target_sal_path")
    has_external_sal = bool(sal_rel)
    if has_external_sal:
        from PIL import Image

        if base_dir is not None:
            root = Path(base_dir)
        elif record.get("_base_dir"):
            root = Path(str(record["_base_dir"]))
        else:
            root = Path(".")
        sal_path = root / str(sal_rel)
        with Image.open(sal_path) as img:
            gray = img.convert("L")
            if gray.size != (grid, grid):
                gray = gray.resize((grid, grid), Image.BILINEAR)
            arr = np.asarray(gray, dtype=np.float32)
        arr = np.maximum(arr, 0.0)
        sal_sum = float(arr.sum())
        if sal_sum > 1e-8:
            target_sal = (arr / np.float32(sal_sum)).astype(np.float32)
        else:
            target_sal = np.full((grid, grid), 1.0 / float(grid * grid), dtype=np.float32)

    if not regions_gt:
        if not has_external_sal:
            target_sal = np.full((grid, grid), 1.0 / float(grid * grid), dtype=np.float32)
        return {
            "target_sal": target_sal,
            "target_driver_mask": target_driver_mask,
            "target_dens": target_dens,
            "regions_gt": regions_gt,
            "has_regions": has_regions,
        }

    xs = (np.arange(grid, dtype=np.float32) + 0.5) / float(grid)
    ys = (np.arange(grid, dtype=np.float32) + 0.5) / float(grid)
    xx, yy = np.meshgrid(xs, ys)

    total_area = 0.0
    small_count = 0
    region_sal_acc = np.zeros((grid, grid), dtype=np.float32)
    for region in regions_gt:
        bbox = region.get("bbox", [0.0, 0.0, 0.0, 0.0])
        bx, by, bw, bh = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
        area = max(0.0, bw) * max(0.0, bh)
        total_area += area
        if area < 0.04:
            small_count += 1

        rank = float(region.get("rank", 0))
        weight = 1.0 / (1.0 + 0.85 * rank)

        x0, x1, y0, y1 = _bbox_to_grid_bounds(bbox, grid)
        inside = np.zeros((grid, grid), dtype=np.float32)
        inside[y0:y1, x0:x1] = 1.0

        cx = bx + 0.5 * bw
        cy = by + 0.5 * bh
        sx = max(bw * 0.45, 0.5 / float(grid))
        sy = max(bh * 0.45, 0.5 / float(grid))
        gauss = np.exp(-0.5 * (((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2)).astype(np.float32)

        # Smooth rank-weighted mask strictly anchored inside the bbox.
        region_sal = inside * (0.35 + 0.65 * gauss) * np.float32(weight)
        region_sal_acc = np.maximum(region_sal_acc, region_sal)

        driver = str(region.get("driver", ""))
        ch = DRIVER_TO_IDX.get(driver)
        if ch is not None:
            soft_occ = inside * (0.5 + 0.5 * gauss)
            target_driver_mask[ch] = np.maximum(target_driver_mask[ch], soft_occ)

    if not has_external_sal:
        sal_sum = float(region_sal_acc.sum())
        if sal_sum > 0.0:
            target_sal = (region_sal_acc / np.float32(sal_sum)).astype(np.float32)
        else:
            target_sal = np.full((grid, grid), 1.0 / float(grid * grid), dtype=np.float32)

    n_regions = len(regions_gt)
    info_density = float(np.clip(total_area, 0.0, 1.0))
    clutter = float(np.clip((max(0, n_regions - 1) + 0.5 * small_count) / 6.0, 0.0, 1.0))
    target_dens = np.array([info_density, clutter], dtype=np.float32)

    return {
        "target_sal": target_sal,
        "target_driver_mask": target_driver_mask,
        "target_dens": target_dens,
        "regions_gt": regions_gt,
        "has_regions": has_regions,
    }


def _squeeze_sal(sal: np.ndarray) -> np.ndarray:
    arr = np.asarray(sal, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(f"Expected saliency map shape (H, W) or (1, H, W), got {arr.shape}")
    return arr


def pool_region_scores(
    sal_32x32: np.ndarray,
    driver_maps_4x32x32: np.ndarray,
    regions_gt: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Pool mean+area-weighted saliency and dominant L/C/K/M driver per region bbox."""
    sal = _squeeze_sal(sal_32x32)
    drv = np.asarray(driver_maps_4x32x32, dtype=np.float32)
    if drv.ndim != 3 or drv.shape[0] != 4:
        raise ValueError(f"Expected driver maps shape (4, H, W), got {drv.shape}")

    grid_h, grid_w = sal.shape
    raw_items: list[dict[str, Any]] = []
    for region in regions_gt:
        rid = str(region["id"])
        bbox = region["bbox"]
        x0, x1, y0, y1 = _bbox_to_grid_bounds(bbox, grid_h)
        x0 = min(x0, grid_w - 1)
        x1 = max(x0 + 1, min(x1, grid_w))
        sal_patch = sal[y0:y1, x0:x1]
        mean_attn = float(sal_patch.mean())
        sum_attn = float(sal_patch.sum())
        # Blend mean intensity and integrated mass for stable area-aware ranking.
        weight = 0.5 * mean_attn + 0.5 * sum_attn

        drv_patch = drv[:, y0:y1, x0:x1]
        ch_sums = drv_patch.sum(axis=(1, 2))
        driver_idx = int(np.argmax(ch_sums))
        raw_items.append(
            {
                "id": rid,
                "weight": float(weight),
                "weight_pct": 0.0,
                "driver": IDX_TO_DRIVER[driver_idx],
            }
        )

    total_w = sum(max(0.0, item["weight"]) for item in raw_items)
    if total_w > 0.0:
        for item in raw_items:
            item["weight_pct"] = 100.0 * max(0.0, item["weight"]) / total_w
    elif raw_items:
        equal = 100.0 / float(len(raw_items))
        for item in raw_items:
            item["weight_pct"] = equal

    raw_items.sort(key=lambda item: (-item["weight"], item["id"]))
    return raw_items


def _compute_sal_kl_cc(pred_sal: np.ndarray, target_sal: np.ndarray) -> tuple[float, float]:
    """Compute KL divergence and Pearson CC between two 2D saliency maps."""
    eps = 1e-8
    p = np.maximum(_squeeze_sal(pred_sal).reshape(-1), 0.0).astype(np.float64)
    q = np.maximum(_squeeze_sal(target_sal).reshape(-1), 0.0).astype(np.float64)
    p_sum = float(p.sum())
    q_sum = float(q.sum())
    p = p / p_sum if p_sum > eps else np.full_like(p, 1.0 / float(p.size))
    q = q / q_sum if q_sum > eps else np.full_like(q, 1.0 / float(q.size))

    kl = float(np.sum(q * np.log((q + eps) / (p + eps))))

    p_c = p - p.mean()
    q_c = q - q.mean()
    denom = float(np.linalg.norm(p_c) * np.linalg.norm(q_c))
    cc = float(np.dot(p_c, q_c) / denom) if denom > eps else 0.0
    return kl, cc


def evaluate_predictions_batch(
    records: list[dict[str, Any]],
    sal_batch: np.ndarray,
    driver_batch: np.ndarray,
    target_sal_batch: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute top-1, order, driver accuracy, noise consistency, KL/CC, and per-family stats."""
    sals = np.asarray(sal_batch, dtype=np.float32)
    if sals.ndim == 4 and sals.shape[1] == 1:
        sals = sals[:, 0, :, :]
    drvs = np.asarray(driver_batch, dtype=np.float32)

    if len(records) != sals.shape[0] or len(records) != drvs.shape[0]:
        raise ValueError(
            f"Batch size mismatch: records={len(records)}, sal={sals.shape[0]}, driver={drvs.shape[0]}"
        )

    targets: np.ndarray | None = None
    if target_sal_batch is not None:
        targets = np.asarray(target_sal_batch, dtype=np.float32)
        if targets.ndim == 4 and targets.shape[1] == 1:
            targets = targets[:, 0, :, :]
        if targets.shape[0] != len(records):
            raise ValueError(
                f"Batch size mismatch for target_sal_batch: records={len(records)}, targets={targets.shape[0]}"
            )

    total = len(records)
    region_count = 0
    top1_hits = 0
    order_hits = 0
    driver_hits = 0
    driver_total = 0
    kl_sum = 0.0
    cc_sum = 0.0

    by_id: dict[str, dict[str, Any]] = {}
    family_stats: dict[str, dict[str, int]] = defaultdict(
        lambda: {"count": 0, "region_count": 0, "top1": 0, "order": 0, "driver_hits": 0, "driver_total": 0}
    )

    for idx, rec in enumerate(records):
        family = str(rec.get("family") or "unknown")
        regions_gt = list(rec.get("regions_gt") or [])
        expected = sorted(
            regions_gt,
            key=lambda r: (int(r.get("rank", 0)), str(r.get("id", ""))),
        )
        preds = pool_region_scores(sals[idx], drvs[idx], regions_gt)

        pred_ids = [p["id"] for p in preds]
        exp_ids = [str(e["id"]) for e in expected]
        gt = rec.get("gt") or {}
        exp_order = [str(eid) for eid in (gt.get("expected_order") or [])]

        t1 = 0
        ord_ok = 0
        rec_drv_hits = 0
        rec_drv_total = 0
        has_regions = bool(regions_gt)

        if has_regions:
            region_count += 1
            t1 = int(bool(pred_ids and exp_ids and pred_ids[0] == exp_ids[0]))
            if exp_order:
                if pred_ids[: len(exp_order)] == exp_order:
                    ord_ok = 1
                else:
                    positions = [pred_ids.index(eid) for eid in exp_order if eid in pred_ids]
                    ord_ok = int(len(positions) == len(exp_order) and positions == sorted(positions))
            else:
                ord_ok = int(pred_ids == exp_ids)

            pred_by_id = {p["id"]: p for p in preds}
            for e in expected:
                exp_drv = e.get("driver")
                if exp_drv in DRIVER_TO_IDX:
                    rec_drv_total += 1
                    if pred_by_id.get(str(e["id"]), {}).get("driver") == exp_drv:
                        rec_drv_hits += 1

            top1_hits += t1
            order_hits += ord_ok
            driver_hits += rec_drv_hits
            driver_total += rec_drv_total

        if targets is not None:
            kl_i, cc_i = _compute_sal_kl_cc(sals[idx], targets[idx])
            kl_sum += kl_i
            cc_sum += cc_i

        fs = family_stats[family]
        fs["count"] += 1
        if has_regions:
            fs["region_count"] += 1
            fs["top1"] += t1
            fs["order"] += ord_ok
            fs["driver_hits"] += rec_drv_hits
            fs["driver_total"] += rec_drv_total

        rec_key = str(rec.get("id", idx))
        by_id[rec_key] = {"pred_ids": pred_ids, "family": family}

    # Noise invariance consistency across paired records.
    paired = group_pairs(records)
    noise_pair_count = 0
    noise_consistent = 0
    for _pid, items in paired.items():
        if len(items) < 2:
            continue
        if str(items[0].get("family") or "") != "noise_invariance":
            continue
        noise_pair_count += 1
        id_a = str(items[0].get("id", ""))
        id_b = str(items[1].get("id", ""))
        if id_a in by_id and id_b in by_id:
            if by_id[id_a]["pred_ids"] == by_id[id_b]["pred_ids"]:
                noise_consistent += 1

    per_family = {
        fam: {
            "count": st["count"],
            "top1_acc": st["top1"] / st["region_count"] if st["region_count"] else 0.0,
            "order_acc": st["order"] / st["region_count"] if st["region_count"] else 0.0,
            "driver_acc": st["driver_hits"] / st["driver_total"] if st["driver_total"] else 0.0,
        }
        for fam, st in sorted(family_stats.items())
    }

    result: dict[str, Any] = {
        "count": total,
        "region_count": region_count,
        "top1_acc": top1_hits / region_count if region_count else 0.0,
        "order_acc": order_hits / region_count if region_count else 0.0,
        "driver_acc": driver_hits / driver_total if driver_total else 0.0,
        "noise_consistency": noise_consistent / noise_pair_count if noise_pair_count else 0.0,
        "noise_pair_count": noise_pair_count,
        "per_family": per_family,
    }
    if targets is not None:
        result["mean_kl"] = kl_sum / total if total else 0.0
        result["mean_cc"] = cc_sum / total if total else 0.0
    return result


def _load_rgb_tensor_np(image_path: Path, size: int = 256) -> np.ndarray:
    from PIL import Image

    with Image.open(image_path) as img:
        rgb = img.convert("RGB")
        if rgb.size != (size, size):
            rgb = rgb.resize((size, size), Image.BILINEAR)
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
    # HWC -> NCHW
    return np.transpose(arr, (2, 0, 1))[np.newaxis, :, :, :].astype(np.float32)


def evaluate_onnx(
    onnx_path: Path,
    val_jsonl: Path,
    base_dir: Path | None = None,
    grid: int = 32,
) -> dict[str, Any]:
    """Run CPU ``onnxruntime`` inference over a validation JSONL and score metrics."""
    import onnxruntime as ort

    onnx_path = Path(onnx_path)
    val_jsonl = Path(val_jsonl)
    root = Path(base_dir) if base_dir is not None else val_jsonl.parent
    records = load_jsonl(val_jsonl)
    if not records:
        return {
            "count": 0,
            "region_count": 0,
            "top1_acc": 0.0,
            "order_acc": 0.0,
            "driver_acc": 0.0,
            "noise_consistency": 0.0,
            "noise_pair_count": 0,
            "mean_kl": 0.0,
            "mean_cc": 0.0,
            "per_family": {},
            "avg_cpu_ms": 0.0,
            "onnx_path": str(onnx_path),
        }

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    inputs = session.get_inputs()
    input_name = inputs[0].name
    motion_name = inputs[1].name if len(inputs) > 1 else None
    out_names = [o.name for o in session.get_outputs()]

    sal_list: list[np.ndarray] = []
    drv_list: list[np.ndarray] = []
    tgt_sal_list: list[np.ndarray] = []
    timings_ms: list[float] = []

    for rec in records:
        rec_root = Path(str(rec["_base_dir"])) if rec.get("_base_dir") else root
        img_path = rec_root / str(rec["image_path"])
        rgb = _load_rgb_tensor_np(img_path, size=256)
        feed: dict[str, np.ndarray] = {input_name: rgb}
        if motion_name is not None:
            feed[motion_name] = np.zeros((1, 1, 256, 256), dtype=np.float32)

        t0 = time.perf_counter()
        outputs = session.run(None, feed)
        timings_ms.append((time.perf_counter() - t0) * 1000.0)

        out_map = dict(zip(out_names, outputs))
        sal = out_map.get("sal_probs", outputs[0])
        drv = out_map.get("driver_maps", outputs[1])

        sal_2d = _squeeze_sal(sal[0] if sal.ndim == 4 else sal)
        drv_3d = drv[0] if drv.ndim == 4 else drv
        tgt = rasterize_targets(rec, grid=sal_2d.shape[0], base_dir=rec_root)
        sal_list.append(sal_2d)
        drv_list.append(np.asarray(drv_3d, dtype=np.float32))
        tgt_sal_list.append(tgt["target_sal"])

    sal_batch = np.stack(sal_list, axis=0)
    drv_batch = np.stack(drv_list, axis=0)
    tgt_sal_batch = np.stack(tgt_sal_list, axis=0)
    metrics = evaluate_predictions_batch(records, sal_batch, drv_batch, target_sal_batch=tgt_sal_batch)
    metrics["avg_cpu_ms"] = float(sum(timings_ms) / len(timings_ms)) if timings_ms else 0.0
    metrics["onnx_path"] = str(onnx_path)
    return metrics


# ---------------------------------------------------------------------------
# PyTorch Jiangtun-Net model & 4 physics losses (lazy-imported torch)
# ---------------------------------------------------------------------------


def build_model(
    channels: tuple[int, int, int, int] = (32, 64, 128, 192),
    grid_dim: int = 96,
) -> Any:
    """Build the Jiangtun-Net PyTorch module (requires ``torch``)."""
    torch, nn, F = _require_torch()

    class BioRetinalPreprocessor(nn.Module):
        """Fixed differentiable opponent-color + motion retinal encoder."""

        def forward(self, rgb: Any, motion: Any | None = None) -> Any:
            r = rgb[:, 0:1]
            g = rgb[:, 1:2]
            b = rgb[:, 2:3]
            luma = 0.2126 * r + 0.7152 * g + 0.0722 * b
            rg = r - g
            by = b - 0.5 * (r + g)
            m = torch.zeros_like(luma) if motion is None else motion
            return torch.cat([luma, rg, by, m], dim=1)

    class ConvNeXtPicoBlock(nn.Module):
        """7x7 depthwise separable block with GroupNorm(1) + GELU."""

        def __init__(self, dim: int, expand_ratio: int = 3) -> None:
            super().__init__()
            hidden = dim * expand_ratio
            self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
            self.norm = nn.GroupNorm(1, dim)
            self.pw1 = nn.Conv2d(dim, hidden, kernel_size=1)
            self.act = nn.GELU()
            self.pw2 = nn.Conv2d(hidden, dim, kernel_size=1)

        def forward(self, x: Any) -> Any:
            residual = x
            x = self.dwconv(x)
            x = self.norm(x)
            x = self.pw1(x)
            x = self.act(x)
            x = self.pw2(x)
            return residual + x

    class SepConvBlock(nn.Module):
        def __init__(self, dim: int) -> None:
            super().__init__()
            self.dw = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim)
            self.pw = nn.Conv2d(dim, dim, kernel_size=1)
            self.norm = nn.GroupNorm(1, dim)
            self.act = nn.GELU()

        def forward(self, x: Any) -> Any:
            return self.act(self.norm(self.pw(self.dw(x))))

    class WeightedFuse2(nn.Module):
        def __init__(self, dim: int) -> None:
            super().__init__()
            self.weights = nn.Parameter(torch.ones(2, dtype=torch.float32))
            self.refine = SepConvBlock(dim)

        def forward(self, a: Any, b: Any) -> Any:
            w = F.relu(self.weights)
            w = w / (w.sum() + 1e-4)
            return self.refine(w[0] * a + w[1] * b)

    class BiFPNLite(nn.Module):
        """Top-down multi-scale fusion onto a unified 32x32 x grid_dim grid."""

        def __init__(self, in_chs: tuple[int, int, int, int], out_ch: int) -> None:
            super().__init__()
            self.lat0 = nn.Conv2d(in_chs[0], out_ch, kernel_size=1)
            self.lat1 = nn.Conv2d(in_chs[1], out_ch, kernel_size=1)
            self.lat2 = nn.Conv2d(in_chs[2], out_ch, kernel_size=1)
            self.lat3 = nn.Conv2d(in_chs[3], out_ch, kernel_size=1)
            self.fuse_23 = WeightedFuse2(out_ch)
            self.fuse_12 = WeightedFuse2(out_ch)
            self.fuse_01 = WeightedFuse2(out_ch)

        def forward(self, c0: Any, c1: Any, c2: Any, c3: Any) -> Any:
            # c0: 64x64, c1: 32x32, c2: 16x16, c3: 8x8
            p0 = self.lat0(c0)
            p1 = self.lat1(c1)
            p2 = self.lat2(c2)
            p3 = self.lat3(c3)

            p2 = self.fuse_23(p2, F.interpolate(p3, size=p2.shape[-2:], mode="bilinear", align_corners=False))
            p1 = self.fuse_12(p1, F.interpolate(p2, size=p1.shape[-2:], mode="bilinear", align_corners=False))
            p0_down = F.avg_pool2d(p0, kernel_size=2, stride=2)
            joint = self.fuse_01(p1, p0_down)
            return joint

    class JiangtunNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            c0, c1, c2, c3 = channels
            self.retina = BioRetinalPreprocessor()

            # Stage 0: stride 4 (256 -> 64)
            self.stem = nn.Sequential(
                nn.Conv2d(4, c0, kernel_size=4, stride=4),
                nn.GroupNorm(1, c0),
            )
            self.stage0 = nn.Sequential(ConvNeXtPicoBlock(c0))

            # Stage 1: stride 8 (64 -> 32)
            self.down1 = nn.Sequential(
                nn.GroupNorm(1, c0),
                nn.Conv2d(c0, c1, kernel_size=2, stride=2),
            )
            self.stage1 = nn.Sequential(ConvNeXtPicoBlock(c1), ConvNeXtPicoBlock(c1))

            # Stage 2: stride 16 (32 -> 16)
            self.down2 = nn.Sequential(
                nn.GroupNorm(1, c1),
                nn.Conv2d(c1, c2, kernel_size=2, stride=2),
            )
            self.stage2 = nn.Sequential(ConvNeXtPicoBlock(c2), ConvNeXtPicoBlock(c2))

            # Stage 3: stride 32 (16 -> 8)
            self.down3 = nn.Sequential(
                nn.GroupNorm(1, c2),
                nn.Conv2d(c2, c3, kernel_size=2, stride=2),
            )
            self.stage3 = nn.Sequential(ConvNeXtPicoBlock(c3))

            self.bifpn = BiFPNLite(channels, grid_dim)

            # Factorized readout heads on unified 32x32 perceptual grid.
            self.driver_head = nn.Sequential(
                nn.Conv2d(grid_dim, 48, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Conv2d(48, 4, kernel_size=1),
            )
            self.sal_head = nn.Sequential(
                nn.Conv2d(grid_dim + 4, 48, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Conv2d(48, 1, kernel_size=1),
            )
            self.dens_head = nn.Sequential(
                nn.Linear(grid_dim, 32),
                nn.GELU(),
                nn.Linear(32, 2),
                nn.Sigmoid(),
            )

        def forward(self, rgb: Any, motion: Any | None = None) -> dict[str, Any]:
            x = self.retina(rgb, motion)
            c0 = self.stage0(self.stem(x))
            c1 = self.stage1(self.down1(c0))
            c2 = self.stage2(self.down2(c1))
            c3 = self.stage3(self.down3(c2))

            # Exposed v1.5 ConvGRU hook: [B, 96, 32, 32]
            joint_feat = self.bifpn(c0, c1, c2, c3)

            driver_maps = F.softplus(self.driver_head(joint_feat))
            sal_logits = self.sal_head(torch.cat([joint_feat, driver_maps], dim=1))
            sal_flat = sal_logits.flatten(2)
            sal_probs = F.softmax(sal_flat, dim=-1).view_as(sal_logits)

            pooled = joint_feat.mean(dim=(-2, -1))
            dens_pred = self.dens_head(pooled)

            return {
                "sal_logits": sal_logits,
                "sal_probs": sal_probs,
                "driver_maps": driver_maps,
                "dens_pred": dens_pred,
                "joint_feat": joint_feat,
            }

    return JiangtunNet()


def kl_cc_loss(sal_logits: Any, target_sal: Any) -> Any:
    """KL divergence + (1 - Pearson CC) spatial saliency loss."""
    torch, _nn, F = _require_torch()
    if target_sal.ndim == 4:
        target = target_sal[:, 0]
    else:
        target = target_sal
    logits = sal_logits[:, 0] if sal_logits.ndim == 4 else sal_logits

    b = logits.shape[0]
    log_p = F.log_softmax(logits.reshape(b, -1), dim=-1)
    p = log_p.exp()
    q = target.reshape(b, -1).clamp(min=0.0)
    q = q / q.sum(dim=-1, keepdim=True).clamp(min=1e-8)

    kl = F.kl_div(log_p, q, reduction="batchmean")

    p_c = p - p.mean(dim=-1, keepdim=True)
    q_c = q - q.mean(dim=-1, keepdim=True)
    denom = (p_c.norm(dim=-1) * q_c.norm(dim=-1)).clamp(min=1e-6)
    cc = (p_c * q_c).sum(dim=-1) / denom
    return kl + (1.0 - cc.mean())


def pairwise_region_ranking_loss(
    p_sal: Any,
    regions_gt_batch: list[list[dict[str, Any]]],
    margin: float = 0.05,
) -> Any:
    """Margin ranking loss enforcing region rank ordering from pooled attention."""
    torch, _nn, F = _require_torch()
    maps = p_sal[:, 0] if p_sal.ndim == 4 else p_sal
    grid = maps.shape[-1]
    losses: list[Any] = []

    for b_idx, regions in enumerate(regions_gt_batch):
        if len(regions) < 2:
            continue
        scores: list[tuple[int, Any]] = []
        for reg in regions:
            x0, x1, y0, y1 = _bbox_to_grid_bounds(reg["bbox"], grid)
            patch = maps[b_idx, y0:y1, x0:x1]
            score = 0.5 * patch.mean() + 0.5 * patch.sum()
            scores.append((int(reg.get("rank", 0)), score))

        for i in range(len(scores)):
            for j in range(len(scores)):
                if scores[i][0] < scores[j][0]:
                    losses.append(F.relu(margin - (scores[i][1] - scores[j][1])))

    if not losses:
        return maps.sum() * 0.0
    return torch.stack(losses).mean()


def noise_invariance_kl_loss(p_sal_clean: Any, p_sal_noisy: Any) -> Any:
    """KL divergence enforcing clean/noisy spatial distribution consistency."""
    torch, _nn, F = _require_torch()
    eps = 1e-6
    pc = p_sal_clean.reshape(p_sal_clean.shape[0], -1).clamp(min=eps)
    pn = p_sal_noisy.reshape(p_sal_noisy.shape[0], -1).clamp(min=eps)
    pc = pc / pc.sum(dim=-1, keepdim=True)
    pn = pn / pn.sum(dim=-1, keepdim=True)
    return 0.5 * (
        F.kl_div(pn.log(), pc, reduction="batchmean")
        + F.kl_div(pc.log(), pn, reduction="batchmean")
    )


def driver_disentanglement_loss(driver_maps: Any, target_driver_mask: Any) -> Any:
    """Inverse-frequency normalized Smooth-L1 alignment across L/C/K/M channels."""
    torch, _nn, F = _require_torch()
    eps = 1e-6
    pred = driver_maps / (driver_maps.amax(dim=(-2, -1), keepdim=True) + eps)
    elem_loss = F.smooth_l1_loss(pred, target_driver_mask, reduction="none")
    pos_freq = (target_driver_mask > 0.05).float().mean(dim=(0, 2, 3))
    inv_weight = torch.where(
        pos_freq > 0.0,
        1.0 / (pos_freq + 1e-3),
        torch.ones_like(pos_freq),
    )
    inv_weight = inv_weight / inv_weight.mean().clamp(min=eps)
    ch_loss = elem_loss.mean(dim=(0, 2, 3))
    return (ch_loss * inv_weight).mean()


# ---------------------------------------------------------------------------
# Training, replay mixing, ONNX export & CLI
# ---------------------------------------------------------------------------


def _mix_replay_records(
    train_records: list[dict[str, Any]],
    replay_records: list[dict[str, Any]],
    replay_ratio: float,
    rng: random.Random,
) -> list[dict[str, Any]]:
    if not replay_records or replay_ratio <= 0.0:
        return list(train_records)
    target_replay = max(1, int(round(len(train_records) * replay_ratio)))
    sampled = [replay_records[rng.randrange(len(replay_records))] for _ in range(target_replay)]
    mixed = list(train_records) + sampled
    rng.shuffle(mixed)
    return mixed


def _load_batch_tensors(
    records: list[dict[str, Any]],
    base_dir: Path,
    torch: Any,
    device: Any,
    grid: int = 32,
) -> tuple[Any, Any, Any, Any, list[list[dict[str, Any]]]]:
    rgbs = []
    t_sals = []
    t_drvs = []
    t_dens = []
    regions_batch = []
    for rec in records:
        root = Path(str(rec["_base_dir"])) if rec.get("_base_dir") else base_dir
        img_path = root / str(rec["image_path"])
        rgbs.append(_load_rgb_tensor_np(img_path, size=256)[0])
        tgt = rasterize_targets(rec, grid=grid, base_dir=root)
        t_sals.append(tgt["target_sal"])
        t_drvs.append(tgt["target_driver_mask"])
        t_dens.append(tgt["target_dens"])
        regions_batch.append(tgt["regions_gt"])

    rgb_t = torch.from_numpy(np.stack(rgbs, axis=0)).to(device)
    sal_t = torch.from_numpy(np.stack(t_sals, axis=0)).to(device)
    drv_t = torch.from_numpy(np.stack(t_drvs, axis=0)).to(device)
    dens_t = torch.from_numpy(np.stack(t_dens, axis=0)).to(device)
    return rgb_t, sal_t, drv_t, dens_t, regions_batch


def _eval_model(
    model: Any,
    val_records: list[dict[str, Any]],
    base_dir: Path,
    batch_size: int,
    torch: Any,
    device: Any,
) -> dict[str, Any]:
    model.eval()
    sal_chunks: list[np.ndarray] = []
    drv_chunks: list[np.ndarray] = []
    tgt_sal_chunks: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(val_records), batch_size):
            batch = val_records[start : start + batch_size]
            rgb_t, sal_t, _, _, _ = _load_batch_tensors(batch, base_dir, torch, device)
            out = model(rgb_t)
            sal_chunks.append(out["sal_probs"].detach().cpu().numpy())
            drv_chunks.append(out["driver_maps"].detach().cpu().numpy())
            tgt_sal_chunks.append(sal_t.detach().cpu().numpy())
    if not sal_chunks:
        return evaluate_predictions_batch(
            [],
            np.zeros((0, 32, 32), dtype=np.float32),
            np.zeros((0, 4, 32, 32), dtype=np.float32),
            target_sal_batch=np.zeros((0, 32, 32), dtype=np.float32),
        )
    return evaluate_predictions_batch(
        val_records,
        np.concatenate(sal_chunks, axis=0),
        np.concatenate(drv_chunks, axis=0),
        target_sal_batch=np.concatenate(tgt_sal_chunks, axis=0),
    )


def _export_and_quantize_onnx(
    model: Any,
    out_dir: Path,
    quantize_int8: bool,
    torch: Any,
) -> Path:
    class _OnnxWrapper(torch.nn.Module):
        def __init__(self, inner: Any) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, rgb: Any) -> tuple[Any, Any, Any]:
            out = self.inner(rgb, None)
            return out["sal_probs"], out["driver_maps"], out["dens_pred"]

    wrapper = _OnnxWrapper(model).cpu().eval()
    dummy = torch.zeros(1, 3, 256, 256, dtype=torch.float32)
    onnx_path = out_dir / "jiangtun-v1.onnx"
    torch.onnx.export(
        wrapper,
        dummy,
        str(onnx_path),
        input_names=["rgb"],
        output_names=["sal_probs", "driver_maps", "dens_pred"],
        dynamic_axes={
            "rgb": {0: "batch"},
            "sal_probs": {0: "batch"},
            "driver_maps": {0: "batch"},
            "dens_pred": {0: "batch"},
        },
        opset_version=17,
        dynamo=False,
    )

    if quantize_int8:
        try:
            from onnxruntime.quantization import QuantType, quantize_dynamic

            int8_path = out_dir / "jiangtun-v1-int8.onnx"
            quantize_dynamic(str(onnx_path), str(int8_path), weight_type=QuantType.QUInt8)
        except Exception as exc:  # pragma: no cover - optional dependency behavior
            print(f"[warn] INT8 dynamic quantization skipped: {exc}")

    return onnx_path


def _train_cli(args: argparse.Namespace) -> None:
    torch, _nn, F = _require_torch()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(args.amp and device.type == "cuda")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_jsonl = Path(args.train_jsonl)
    val_jsonl = Path(args.val_jsonl)
    train_records = load_jsonl(train_jsonl)
    val_records = load_jsonl(val_jsonl)
    replay_records = load_jsonl(Path(args.replay_jsonl)) if args.replay_jsonl else []

    train_root = train_jsonl.parent
    val_root = val_jsonl.parent
    for rec in train_records:
        rec.setdefault("_base_dir", str(train_root))
    for rec in val_records:
        rec.setdefault("_base_dir", str(val_root))
    if args.replay_jsonl:
        replay_root = Path(args.replay_jsonl).parent
        for rec in replay_records:
            rec.setdefault("_base_dir", str(replay_root))

    model = build_model().to(device)
    if args.resume:
        ckpt = torch.load(str(Path(args.resume)), map_location=device)
        state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        model.load_state_dict(state, strict=True)
        # Stage 2 progressive curriculum: explicitly unfreeze the full backbone.
        for param in model.parameters():
            param.requires_grad = True

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    rng = random.Random(args.seed)

    best_score = -1.0
    best_path = out_dir / "best.pt"
    history: list[dict[str, Any]] = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        if args.stage in ("color", "real") and replay_records:
            epoch_records = _mix_replay_records(train_records, replay_records, args.replay_ratio, rng)
        else:
            epoch_records = list(train_records)
            rng.shuffle(epoch_records)

        # Build paired noise_invariance index for auxiliary consistency loss.
        noise_pairs = [
            items
            for items in group_pairs(epoch_records).values()
            if len(items) >= 2 and str(items[0].get("family") or "") == "noise_invariance"
        ]

        epoch_loss = 0.0
        steps = 0
        for start in range(0, len(epoch_records), args.batch_size):
            batch = epoch_records[start : start + args.batch_size]
            rgb_t, sal_t, drv_t, dens_t, regions_b = _load_batch_tensors(batch, train_root, torch, device)
            region_indices = [i for i, regs in enumerate(regions_b) if regs]

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                out = model(rgb_t)
                loss_sal = kl_cc_loss(out["sal_logits"], sal_t)
                if region_indices:
                    reg_idx_t = torch.tensor(region_indices, device=device, dtype=torch.long)
                    reg_sal_probs = out["sal_probs"].index_select(0, reg_idx_t)
                    reg_drv_maps = out["driver_maps"].index_select(0, reg_idx_t)
                    reg_drv_t = drv_t.index_select(0, reg_idx_t)
                    reg_dens_pred = out["dens_pred"].index_select(0, reg_idx_t)
                    reg_dens_t = dens_t.index_select(0, reg_idx_t)
                    reg_list = [regions_b[i] for i in region_indices]

                    loss_rank = pairwise_region_ranking_loss(reg_sal_probs, reg_list, margin=0.05)
                    loss_drv = driver_disentanglement_loss(reg_drv_maps, reg_drv_t)
                    loss_dens = F.mse_loss(reg_dens_pred, reg_dens_t)
                    loss = loss_sal + 0.5 * loss_rank + 0.5 * loss_drv + 0.2 * loss_dens
                else:
                    loss = loss_sal

                if noise_pairs:
                    pair = noise_pairs[steps % len(noise_pairs)]
                    rgb_a, _, _, _, _ = _load_batch_tensors([pair[0]], train_root, torch, device)
                    rgb_b, _, _, _, _ = _load_batch_tensors([pair[1]], train_root, torch, device)
                    out_a = model(rgb_a)
                    out_b = model(rgb_b)
                    loss = loss + 0.3 * noise_invariance_kl_loss(out_a["sal_probs"], out_b["sal_probs"])

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            epoch_loss += float(loss.detach().cpu().item())
            steps += 1

        val_metrics = _eval_model(model, val_records, val_root, args.batch_size, torch, device)
        if args.stage == "real" and val_metrics.get("region_count", 0) == 0:
            score = float(val_metrics.get("mean_cc", 0.0)) - 0.1 * float(val_metrics.get("mean_kl", 0.0))
        else:
            score = (
                0.40 * val_metrics["top1_acc"]
                + 0.30 * val_metrics["order_acc"]
                + 0.20 * val_metrics["driver_acc"]
                + 0.10 * val_metrics["noise_consistency"]
            )
        record = {
            "epoch": epoch,
            "train_loss": epoch_loss / max(1, steps),
            "val_score": score,
            **val_metrics,
        }
        history.append(record)
        print(
            f"[epoch {epoch:03d}/{args.epochs:03d}] loss={record['train_loss']:.4f} "
            f"top1={val_metrics['top1_acc']:.3f} order={val_metrics['order_acc']:.3f} "
            f"driver={val_metrics['driver_acc']:.3f} noise={val_metrics['noise_consistency']:.3f} "
            f"kl={val_metrics.get('mean_kl', 0.0):.4f} cc={val_metrics.get('mean_cc', 0.0):.3f}"
        )
        if score >= best_score:
            best_score = score
            torch.save({"model": model.state_dict(), "stage": args.stage, "epoch": epoch}, str(best_path))

    summary: dict[str, Any] = {
        "stage": args.stage,
        "best_score": best_score,
        "best_checkpoint": str(best_path),
        "history": history,
    }

    if args.export_onnx and best_path.exists():
        ckpt = torch.load(str(best_path), map_location="cpu")
        model.load_state_dict(ckpt["model"], strict=True)
        onnx_path = _export_and_quantize_onnx(model, out_dir, args.quantize_int8, torch)
        summary["onnx_eval"] = evaluate_onnx(onnx_path, val_jsonl, base_dir=val_root)

    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Jiangtun-Net trainer and ONNX evaluator")
    parser.add_argument("--stage", choices=("notan", "color", "real"), default="notan")
    parser.add_argument("--train-jsonl", type=str, default=None)
    parser.add_argument("--replay-jsonl", type=str, default=None)
    parser.add_argument("--replay-ratio", type=float, default=0.25)
    parser.add_argument("--val-jsonl", type=str, default=None)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--out-dir", type=str, default="out/jiangtun")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--export-onnx", action="store_true")
    parser.add_argument("--quantize-int8", action="store_true")
    parser.add_argument("--eval-onnx", type=str, default=None)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.eval_onnx:
        if not args.val_jsonl:
            parser.error("--eval-onnx requires --val-jsonl")
        metrics = evaluate_onnx(Path(args.eval_onnx), Path(args.val_jsonl))
        print(json.dumps(metrics, indent=2))
        return

    if not args.train_jsonl or not args.val_jsonl:
        parser.error("--train-jsonl and --val-jsonl are required unless --eval-onnx is specified")
    _train_cli(args)


if __name__ == "__main__":
    main()

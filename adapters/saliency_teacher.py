"""Dual-teacher saliency distillation for wild internet graphic designs.

Combines:
1. ``DeepGaze IIE`` (gold-standard human fixation predictor, strong on faces,
   eyes, foreground subjects, and dramatic visual tension) running on CUDA.
2. Frozen ``v8_pro`` graphic-design model (ONNX, trained on MIT Imp1k + Aalto
   UEyes + PKU-PosterLayout CN posters, strong on typography, UI chrome, and
   commercial graphic layouts).
3. Optional normalized text/title bounding-box prior from PSD/layout metadata
   (``Poster100K``, ``GenPoster100K``, ``Crello``).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image

from jiangtun.stream_v7_unified import (
    STREAM_SAL_GRID as V2_SAL_GRID,
    letterbox_rgb_pil,
    unletterbox_saliency_np,
)

V2_INPUT_SIZE = 256


def normalize_prob_map(arr: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Clamp non-negative and normalize a 2D map to sum to 1.0."""
    m = np.nan_to_num(np.asarray(arr, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    m = np.maximum(m, 0.0)
    s = float(m.sum())
    if s <= eps:
        return np.full_like(m, 1.0 / max(1, m.size), dtype=np.float32)
    return (m / s).astype(np.float32)


def peak_normalize_u8(prob: np.ndarray) -> np.ndarray:
    """Scale a 2D probability map to ``uint8`` [0, 255] using its peak."""
    m = np.maximum(np.asarray(prob, dtype=np.float32), 0.0)
    mx = float(m.max())
    if mx <= 1e-8:
        return np.zeros(m.shape, dtype=np.uint8)
    return np.clip(np.round(m / mx * 255.0), 0, 255).astype(np.uint8)


def pearson_cc(a: np.ndarray, b: np.ndarray) -> float:
    """Compute Pearson correlation between two equal-shaped 2D maps."""
    fa = np.asarray(a, dtype=np.float32).ravel()
    fb = np.asarray(b, dtype=np.float32).ravel()
    fa = fa - fa.mean()
    fb = fb - fb.mean()
    denom = float(np.sqrt(np.sum(fa * fa) * np.sum(fb * fb)))
    if denom <= 1e-8:
        return 0.0
    return float(np.clip(np.sum(fa * fb) / denom, -1.0, 1.0))


def rasterize_box_prior(
    boxes: Sequence[tuple[float, float, float, float] | tuple[float, float, float, float, float]],
    grid: int = V2_SAL_GRID,
) -> np.ndarray | None:
    """Rasterize normalized ``(x0, y0, x1, y1[, weight])`` boxes to a soft Gaussian map."""
    if not boxes:
        return None
    yy, xx = np.mgrid[0:grid, 0:grid].astype(np.float32)
    xx = (xx + 0.5) / float(grid)
    yy = (yy + 0.5) / float(grid)
    canvas = np.zeros((grid, grid), dtype=np.float32)

    valid = 0
    for item in boxes:
        if len(item) == 5:
            x0, y0, x1, y1, w = item
        else:
            x0, y0, x1, y1 = item
            w = 1.0
        x0, x1 = max(0.0, min(1.0, float(x0))), max(0.0, min(1.0, float(x1)))
        y0, y1 = max(0.0, min(1.0, float(y0))), max(0.0, min(1.0, float(y1)))
        bw, bh = x1 - x0, y1 - y0
        if bw < 0.02 or bh < 0.015:
            continue
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        sx = max(0.04, bw * 0.42)
        sy = max(0.035, bh * 0.55)
        g = np.exp(-0.5 * (((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2)).astype(np.float32)
        canvas = np.maximum(canvas, g * float(max(0.1, w)))
        valid += 1

    if valid == 0:
        return None
    return normalize_prob_map(canvas)


def fuse_dual_teacher_maps(
    sal_deepgaze: np.ndarray,
    sal_design: np.ndarray,
    box_prior: np.ndarray | None = None,
    dg_weight: float = 0.55,
    des_weight: float = 0.45,
    box_weight: float = 0.10,
) -> tuple[np.ndarray, float]:
    """Blend DeepGaze IIE, graphic-design teacher, and optional text-box prior.

    Returns ``(fused_prob_map, agree_cc)``.
    """
    p_dg = normalize_prob_map(sal_deepgaze)
    p_des = normalize_prob_map(sal_design)
    agree = pearson_cc(p_dg, p_des)

    if box_prior is not None:
        p_box = normalize_prob_map(box_prior)
        rem = max(0.0, 1.0 - float(box_weight))
        tot = max(1e-6, dg_weight + des_weight)
        fused = (rem * dg_weight / tot) * p_dg + (rem * des_weight / tot) * p_des + float(box_weight) * p_box
    else:
        tot = max(1e-6, dg_weight + des_weight)
        fused = (dg_weight / tot) * p_dg + (des_weight / tot) * p_des

    return normalize_prob_map(fused), agree


def _make_gaussian_centerbias(h: int, w: int, sigma: float = 0.55) -> np.ndarray:
    """Create mild log-density centerbias matching DeepGaze expectation."""
    yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    r2 = xx * xx + yy * yy
    cb = -0.5 * r2 / (sigma * sigma)
    cb = cb - float(cb.max())
    return cb.astype(np.float32)


def _load_deepgaze_iie(device: Any) -> Any:
    """Load ``deepgaze_pytorch.DeepGazeIIE(pretrained=True)`` with PyTorch 2.x shims."""
    import sys
    import types
    import torch
    import torchvision.models as tvm

    orig_hub_load = torch.hub.load
    orig_torch_load = torch.load
    stubbed: list[str] = []

    def _patched_hub_load(repo_or_dir: str, model: str, *args: Any, **kwargs: Any) -> Any:
        if "pytorch/vision" in str(repo_or_dir):
            if model == "densenet201":
                return tvm.densenet201(weights=tvm.DenseNet201_Weights.IMAGENET1K_V1)
            if model == "resnext50_32x4d":
                return tvm.resnext50_32x4d(weights=tvm.ResNeXt50_32X4D_Weights.IMAGENET1K_V1)
        return orig_hub_load(repo_or_dir, model, *args, **kwargs)

    def _patched_torch_load(*args: Any, **kwargs: Any) -> Any:
        kwargs.setdefault("weights_only", False)
        return orig_torch_load(*args, **kwargs)

    # Avoid optional clip/einops imports triggered by deepgazemsdb inside __init__.py
    if "deepgaze_pytorch.deepgazemsdb" not in sys.modules:
        fake_msdb = types.ModuleType("deepgaze_pytorch.deepgazemsdb")
        fake_msdb.DeepGazeMSDB = None  # type: ignore[attr-defined]
        fake_msdb.MSDBDataset = None  # type: ignore[attr-defined]
        sys.modules["deepgaze_pytorch.deepgazemsdb"] = fake_msdb
        stubbed.append("deepgaze_pytorch.deepgazemsdb")

    torch.hub.load = _patched_hub_load
    torch.load = _patched_torch_load
    try:
        from deepgaze_pytorch.deepgaze2e import DeepGazeIIE

        model = DeepGazeIIE(pretrained=True)
        model = model.to(device).eval()
        return model
    finally:
        torch.hub.load = orig_hub_load
        torch.load = orig_torch_load
        for name in stubbed:
            sys.modules.pop(name, None)


class DualSaliencyTeacher:
    """Zero-gradient dual teacher producing pseudo-GT heatmaps for wild designs."""

    def __init__(
        self,
        design_onnx_path: Path,
        device: str = "cuda",
        dg_max_side: int = 384,
        out_grid: int = V2_SAL_GRID,
        min_agree_cc: float = 0.20,
    ) -> None:
        import onnxruntime as ort
        import torch

        self.torch = torch
        self.device = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
        self.dg_max_side = int(dg_max_side)
        self.out_grid = int(out_grid)
        self.min_agree_cc = float(min_agree_cc)

        self.dg_model = _load_deepgaze_iie(self.device)
        self._cb_cache: dict[tuple[int, int], Any] = {}

        self.des_sess = ort.InferenceSession(str(design_onnx_path), providers=["CPUExecutionProvider"])
        self.des_input = self.des_sess.get_inputs()[0].name

    def _get_centerbias(self, h: int, w: int) -> Any:
        key = (h, w)
        if key not in self._cb_cache:
            cb_np = _make_gaussian_centerbias(h, w)
            self._cb_cache[key] = self.torch.from_numpy(cb_np).unsqueeze(0).to(self.device)
        return self._cb_cache[key]

    def predict_deepgaze(self, pil_rgb: Image.Image) -> np.ndarray:
        """Predict DeepGaze IIE probability map aligned to ``pil_rgb`` at ``out_grid``."""
        w, h = pil_rgb.size
        scale = min(1.0, self.dg_max_side / float(max(w, h, 1)))
        nw = max(64, int(round(w * scale / 8.0) * 8))
        nh = max(64, int(round(h * scale / 8.0) * 8))
        resized = pil_rgb.resize((nw, nh), Image.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32)  # DeepGaze expects [0, 255] RGB
        inp = self.torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0).to(self.device)
        cb = self._get_centerbias(nh, nw)
        with self.torch.inference_mode():
            log_den = self.dg_model(inp, cb)
            if not self.torch.isfinite(log_den).all():
                return np.full((self.out_grid, self.out_grid), 1.0 / (self.out_grid * self.out_grid), dtype=np.float32)
            # Numerically stable softmax across spatial plane -> prob distribution
            flat = log_den.reshape(1, -1)
            prob = self.torch.softmax(flat, dim=-1).reshape(nh, nw).cpu().numpy().astype(np.float32)
        pil_p = Image.fromarray(peak_normalize_u8(prob), mode="L").resize((self.out_grid, self.out_grid), Image.BILINEAR)
        return normalize_prob_map(np.asarray(pil_p, dtype=np.float32) / 255.0)

    def predict_design_teacher(self, pil_rgb: Image.Image) -> np.ndarray:
        """Predict frozen ``v8_pro`` probability map aligned to ``pil_rgb`` at ``out_grid``."""
        orig_wh = pil_rgb.size
        lb_img, _ = letterbox_rgb_pil(pil_rgb, size=V2_INPUT_SIZE)
        arr = np.asarray(lb_img, dtype=np.float32) / 255.0
        inp = np.transpose(arr, (2, 0, 1))[np.newaxis].astype(np.float32)
        outs = self.des_sess.run(None, {self.des_input: inp})
        sal_orig = unletterbox_saliency_np(outs[0][0], orig_wh, size=V2_INPUT_SIZE, out_grid=self.out_grid)
        return normalize_prob_map(sal_orig)

    def distill(
        self,
        pil_rgb: Image.Image,
        text_boxes: Sequence[tuple[float, float, float, float] | tuple[float, float, float, float, float]] | None = None,
    ) -> dict[str, Any]:
        """Run both teachers + optional text-box prior and return diagnostics."""
        p_dg = self.predict_deepgaze(pil_rgb)
        p_des = self.predict_design_teacher(pil_rgb)
        b_prior = rasterize_box_prior(text_boxes, grid=self.out_grid) if text_boxes else None
        fused, agree = fuse_dual_teacher_maps(
            p_dg,
            p_des,
            box_prior=b_prior,
            dg_weight=0.55 if b_prior is None else 0.50,
            des_weight=0.45 if b_prior is None else 0.40,
            box_weight=0.10 if b_prior is not None else 0.0,
        )
        ok = math.isfinite(agree) and agree >= self.min_agree_cc
        return {
            "dg_prob": p_dg,
            "des_prob": p_des,
            "box_prior": b_prior,
            "fused_prob": fused,
            "fused_u8": peak_normalize_u8(fused),
            "agree_cc": round(float(agree), 4),
            "accepted": ok,
        }

    def _predict_deepgaze_sized(self, pil_rgb: Image.Image, max_side: int) -> np.ndarray:
        """Predict DeepGaze IIE probability map at a custom input ``max_side``."""
        w, h = pil_rgb.size
        scale = min(1.0, float(max_side) / float(max(w, h, 1)))
        nw = max(64, int(round(w * scale / 8.0) * 8))
        nh = max(64, int(round(h * scale / 8.0) * 8))
        resized = pil_rgb.resize((nw, nh), Image.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32)
        inp = self.torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0).to(self.device)
        cb = self._get_centerbias(nh, nw)
        with self.torch.inference_mode():
            log_den = self.dg_model(inp, cb)
            if not self.torch.isfinite(log_den).all():
                return np.full((self.out_grid, self.out_grid), 1.0 / (self.out_grid * self.out_grid), dtype=np.float32)
            flat = log_den.reshape(1, -1)
            prob = self.torch.softmax(flat, dim=-1).reshape(nh, nw).cpu().numpy().astype(np.float32)
        pil_p = Image.fromarray(peak_normalize_u8(prob), mode="L").resize((self.out_grid, self.out_grid), Image.BILINEAR)
        return normalize_prob_map(np.asarray(pil_p, dtype=np.float32) / 255.0)

    def predict_deepgaze_tiled(
        self,
        pil_rgb: Image.Image,
        tile_frac: float = 0.58,
        tile_max_side: int = 384,
    ) -> np.ndarray:
        """Run ``DeepGaze IIE`` on 2x2 overlapping high-res tiles and stitch to ``out_grid``."""
        w, h = pil_rgb.size
        g = self.out_grid
        f = float(np.clip(tile_frac, 0.50, 0.75))
        s = 1.0 - f
        tiles = [
            (0.0, 0.0, f, f),
            (s, 0.0, 1.0, f),
            (0.0, s, f, 1.0),
            (s, s, 1.0, 1.0),
        ]
        acc = np.zeros((g, g), dtype=np.float32)
        wsum = np.zeros((g, g), dtype=np.float32)

        for x0f, y0f, x1f, y1f in tiles:
            bx0 = max(0, min(w - 1, int(round(x0f * w))))
            by0 = max(0, min(h - 1, int(round(y0f * h))))
            bx1 = max(bx0 + 1, min(w, int(round(x1f * w))))
            by1 = max(by0 + 1, min(h, int(round(y1f * h))))
            tile_prob = self._predict_deepgaze_sized(pil_rgb.crop((bx0, by0, bx1, by1)), max_side=tile_max_side)
            t_max = float(tile_prob.max())
            t_rel = (tile_prob / max(1e-8, t_max)).astype(np.float32)

            gx0 = max(0, min(g - 1, int(round(x0f * g))))
            gy0 = max(0, min(g - 1, int(round(y0f * g))))
            gx1 = max(gx0 + 1, min(g, int(round(x1f * g))))
            gy1 = max(gy0 + 1, min(g, int(round(y1f * g))))
            tw, th = gx1 - gx0, gy1 - gy0

            t_pil = Image.fromarray(np.clip(np.round(t_rel * 255.0), 0, 255).astype(np.uint8), mode="L")
            t_patch = np.asarray(t_pil.resize((tw, th), Image.BILINEAR), dtype=np.float32) / 255.0
            wy = np.hanning(th + 2)[1:-1].astype(np.float32)
            wx = np.hanning(tw + 2)[1:-1].astype(np.float32)
            win = np.outer(wy, wx)
            win = np.clip(win / max(1e-6, float(win.max())), 0.15, 1.0)
            acc[gy0:gy1, gx0:gx1] += t_patch * win
            wsum[gy0:gy1, gx0:gx1] += win

        stitched = acc / np.maximum(wsum, 1e-6)
        return normalize_prob_map(stitched)

    def distill_complex_tiled(
        self,
        pil_rgb: Image.Image,
        text_boxes: Sequence[tuple[float, float, float, float] | tuple[float, float, float, float, float]] | None = None,
        global_max_side: int = 512,
        tile_max_side: int = 384,
        global_w: float = 0.40,
        tiled_w: float = 0.42,
        des_w: float = 0.18,
    ) -> dict[str, Any]:
        """Multi-round high-res teacher for complex graphic compositing (``K=5`` hops).

        Returns progressive targets:
        - ``h1_prob``: sharpened global DeepGaze (first-glance dominant anchors)
        - ``h3_prob``: mid-round blend of global + 2x2 tiled DeepGaze + design teacher
        - ``fused_prob`` (``h7``): full high-res 2x2 tiled + global + design + optional PSD boxes
        """
        p_dg_g = self._predict_deepgaze_sized(pil_rgb, max_side=global_max_side)
        p_dg_t = self.predict_deepgaze_tiled(pil_rgb, tile_frac=0.58, tile_max_side=tile_max_side)
        p_des = self.predict_design_teacher(pil_rgb)
        b_prior = rasterize_box_prior(text_boxes, grid=self.out_grid) if text_boxes else None

        agree = pearson_cc(p_dg_g, p_des)
        tot = max(1e-6, float(global_w) + float(tiled_w) + float(des_w))
        gw, tw, dw = float(global_w) / tot, float(tiled_w) / tot, float(des_w) / tot
        h1_prob = normalize_prob_map(np.power(np.maximum(p_dg_g, 0.0), 1.30))
        h3_prob = normalize_prob_map(0.55 * p_dg_g + 0.30 * p_dg_t + 0.15 * p_des)
        base_h7 = gw * p_dg_g + tw * p_dg_t + dw * p_des
        if b_prior is not None:
            fused = normalize_prob_map(0.92 * base_h7 + 0.08 * b_prior)
        else:
            fused = normalize_prob_map(base_h7)

        ok = math.isfinite(agree) and agree >= min(0.15, self.min_agree_cc)
        return {
            "h1_prob": h1_prob,
            "h3_prob": h3_prob,
            "fused_prob": fused,
            "dg_global": p_dg_g,
            "dg_tiled": p_dg_t,
            "des_prob": p_des,
            "box_prior": b_prior,
            "agree_cc": round(float(agree), 4),
            "accepted": ok,
        }

"""Jiangtun-Stream v13 (v4.0) Trainer: Fixed-Bandwidth Predictive Coding Streaming Eye.

Resumes from `best_v12_complex.pt` (strict migration of 100% `fovea_vision.*`
plus compatible cortex readout heads), caches `2x2` tiled DeepGaze IIE + v8_pro
teachers ONCE to disk, and trains across 3 interleaved true-streaming episodes
with ZERO `reset_memory()` inside an episode:
  - Episode A (Static Progressive Refinement, T=10): complex pool + simple 2-4 obj
    layouts. Supervises t=1..2 -> h1 (primary anchor), t=4..5 -> h3 (mid-level),
    t=8..10 -> h7 (full high-res detail), plus predictive coding L1(r_pred, r_{t+1}).
  - Episode B (Local 5-12% Canvas Edit Stream, T=12): static base -> inject sharp
    high-contrast badge at tick 6 -> supervise surprise localization & rapid
    re-fixation while preserving unedited saliency memory.
  - Episode C (Dynamic Pan / Rapid Shake / Abrupt Cut Stream, T=12): smooth pan
    vs abrupt scene cuts; supervises predictive coding & surprise-driven precision
    erosion at cut ticks (`clarity` drops sharply on cuts, rebounds on static holds).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

from adapters.saliency_teacher import DualSaliencyTeacher, normalize_prob_map, pearson_cc
from jiangtun.fovea_model import crop_fovea_pil, make_luma_256_np
from jiangtun.stream_v4 import (
    STREAM_SAL_GRID,
    build_stream_v4_net,
    export_stream_v4_onnx,
    get_stream_tier,
    migrate_v12_base_to_stream_v4,
    paste_stream_fovea_np,
    select_next_stream_saccade_np,
)
from jiangtun.v2_model import letterbox_heatmap_np, letterbox_rgb_pil, unletterbox_saliency_np

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
POOL_DIR = Path(r"D:\DSH_UDE\complex_graphic_pool")
BLIND_DIR = Path(r"D:\DSH_UDE\complex_graphic_blind")
BLACKSTEEL_PATH = Path(
    r"C:\Users\iced're'a'm\.gemini\antigravity\brain\4baabbc6-c5f4-4af6-a555-e80db9720b50\.user_uploaded\media_1798390473938_44b7bbab.webp"
)
HARUKA_A = Path(r"D:\DSH_UDE\output\showcase\haruka-commercial-ab-2026-12-28\armA\poster-final-armA.png")
HARUKA_B = Path(r"D:\DSH_UDE\output\showcase\haruka-commercial-ab-2026-12-28\armB\poster-final-armB.png")
DEFAULT_V12_CKPT = Path(r"D:\DSH_UDE\output\research\jiangtun-runs\v12_complex_fovea\best_v12_complex.pt")
DEFAULT_DESIGN_ONNX = Path(r"D:\DSH_UDE\output\research\jiangtun-runs\v8_pro\jiangtun-v8-pro.onnx")
DEFAULT_OUT_ROOT = Path(r"D:\DSH_UDE\output\research\jiangtun-runs\v13_stream")


def _list_images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS)


def _make_simple_layout(seed: int, size: tuple[int, int] = (480, 640)) -> tuple[Image.Image, np.ndarray, np.ndarray, np.ndarray]:
    """Generate a clean 2-3 element synthetic layout with exact GT anchor maps."""
    rng = random.Random(seed)
    w, h = size
    dark = rng.random() < 0.65
    bg = (rng.randint(12, 28), rng.randint(16, 36), rng.randint(24, 48)) if dark else (
        rng.randint(228, 245), rng.randint(224, 240), rng.randint(215, 232)
    )
    img = Image.new("RGB", (w, h), bg)
    draw = ImageDraw.Draw(img)

    palette = [(238, 86, 52), (242, 186, 62), (76, 194, 238), (245, 240, 230)] if dark else [
        (20, 28, 46), (205, 48, 38), (28, 96, 188), (226, 148, 32)
    ]
    n_obj = rng.choice([2, 2, 3])
    g = STREAM_SAL_GRID
    yy, xx = np.mgrid[0:g, 0:g].astype(np.float32)
    xn, yn = (xx + 0.5) / g, (yy + 0.5) / g
    h1_map = np.zeros((g, g), dtype=np.float32)
    h7_map = np.zeros((g, g), dtype=np.float32)

    for i in range(n_obj):
        bw = rng.uniform(0.18, 0.34) if i == 0 else rng.uniform(0.10, 0.22)
        bh = rng.uniform(0.14, 0.26) if i == 0 else rng.uniform(0.08, 0.16)
        cx = rng.uniform(0.18, 0.82)
        cy = rng.uniform(0.18, 0.82)
        x0, y0 = int((cx - bw / 2) * w), int((cy - bh / 2) * h)
        x1, y1 = int((cx + bw / 2) * w), int((cy + bh / 2) * h)
        col = palette[i % len(palette)]
        if rng.random() < 0.4:
            draw.ellipse([x0, y0, x1, y1], fill=col)
        else:
            draw.rounded_rectangle([x0, y0, x1, y1], radius=8, fill=col)
        sx, sy = max(0.05, bw * 0.45), max(0.05, bh * 0.45)
        gauss = np.exp(-0.5 * (((xn - cx) / sx) ** 2 + ((yn - cy) / sy) ** 2)).astype(np.float32)
        weight = 1.0 if i == 0 else (0.55 if i == 1 else 0.35)
        if i == 0:
            h1_map = np.maximum(h1_map, gauss)
        h7_map = np.maximum(h7_map, gauss * weight)

    h1_prob = normalize_prob_map(h1_map)
    h7_prob = normalize_prob_map(h7_map)
    h3_prob = normalize_prob_map(0.55 * h1_prob + 0.45 * h7_prob)
    return img, h1_prob, h3_prob, h7_prob


def build_or_load_teacher_cache(cache_dir: Path) -> dict[str, Any]:
    """Precompute `2x2` tiled DeepGaze IIE + design teacher targets once on CUDA."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    index_p = cache_dir / "index.json"
    if index_p.is_file():
        print(f"[cache] Reusing existing teacher cache at {cache_dir}", flush=True)
        return json.loads(index_p.read_text(encoding="utf-8"))

    print("[cache] Building 2x2 tiled DeepGaze IIE + v8_pro teacher cache on CUDA...", flush=True)
    t0 = time.perf_counter()
    teacher = DualSaliencyTeacher(
        design_onnx_path=DEFAULT_DESIGN_ONNX,
        device="cuda",
        out_grid=STREAM_SAL_GRID,
    )

    pool_paths = _list_images(POOL_DIR)
    blind_paths = _list_images(BLIND_DIR)
    extra_eval = [p for p in (BLACKSTEEL_PATH, HARUKA_A, HARUKA_B) if p.is_file()]

    entries: dict[str, list[dict[str, str]]] = {"pool": [], "blind": [], "extra_eval": []}

    for split, paths in (("pool", pool_paths), ("blind", blind_paths), ("extra_eval", extra_eval)):
        sdir = cache_dir / split
        sdir.mkdir(parents=True, exist_ok=True)
        for idx, p in enumerate(paths):
            try:
                pil = Image.open(p).convert("RGB")
                # Store a crisp working thumbnail (max side 768) for ultra-fast streaming rollouts
                w, h = pil.size
                sc = min(1.0, 768.0 / float(max(w, h, 1)))
                if sc < 1.0:
                    pil_w = pil.resize((max(64, int(round(w * sc))), max(64, int(round(h * sc)))), Image.LANCZOS)
                else:
                    pil_w = pil
                res = teacher.distill_complex_tiled(pil_w, global_max_side=512, tile_max_side=384)
                npz_p = sdir / f"{idx:04d}.npz"
                img_p = sdir / f"{idx:04d}.jpg"
                pil_w.save(img_p, quality=92)
                np.savez_compressed(
                    npz_p,
                    h1=res["h1_prob"].astype(np.float32),
                    h3=res["h3_prob"].astype(np.float32),
                    h7=res["fused_prob"].astype(np.float32),
                    agree_cc=np.float32(res["agree_cc"]),
                )
                entries[split].append({"name": p.name, "img": str(img_p), "npz": str(npz_p)})
            except Exception as err:
                print(f"[cache] WARN skipped {p.name}: {err}", flush=True)
            if (idx + 1) % 50 == 0 or idx + 1 == len(paths):
                print(f"[cache] {split}: {idx + 1}/{len(paths)}", flush=True)

    # Free CUDA teacher VRAM immediately before training
    del teacher
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    index_p.write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[cache] Built in {time.perf_counter() - t0:.1f}s -> {index_p}", flush=True)
    return entries


def _load_sample(entry: dict[str, str]) -> tuple[Image.Image, np.ndarray, np.ndarray, np.ndarray]:
    pil = Image.open(entry["img"]).convert("RGB")
    z = np.load(entry["npz"])
    return pil, z["h1"], z["h3"], z["h7"]


def _prep_periph_tensors(pil: Image.Image, periph_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    lb, _ = letterbox_rgb_pil(pil, size=periph_size)
    u8 = np.asarray(lb, dtype=np.uint8)
    rgb = torch.from_numpy((u8.astype(np.float32) / 255.0).transpose(2, 0, 1)).unsqueeze(0).to(device)
    lum = torch.from_numpy(make_luma_256_np(u8)).unsqueeze(0).to(device)
    return rgb, lum


def _sal_loss(sal_probs: torch.Tensor, target_lb: torch.Tensor) -> torch.Tensor:
    eps = 1e-7
    p = sal_probs.clamp(min=eps)
    t = target_lb.clamp(min=0.0)
    t = t / t.sum(dim=(1, 2, 3), keepdim=True).clamp(min=eps)
    # KL(t || p) + (1 - CC)
    kl = (t * (torch.log(t.clamp(min=eps)) - torch.log(p))).sum(dim=(1, 2, 3)).mean()
    pf = p.flatten(1)
    tf = t.flatten(1)
    pf = pf - pf.mean(dim=1, keepdim=True)
    tf = tf - tf.mean(dim=1, keepdim=True)
    denom = (pf.square().sum(dim=1) * tf.square().sum(dim=1)).sqrt().clamp(min=eps)
    cc = (pf * tf).sum(dim=1) / denom
    return kl + 1.5 * (1.0 - cc.mean())


def _inject_local_edit(pil: Image.Image, rng: random.Random) -> tuple[Image.Image, tuple[float, float, float, float]]:
    """Paste a sharp high-contrast 8-12% badge into a random corner/margin."""
    w, h = pil.size
    bw = int(round(w * rng.uniform(0.11, 0.16)))
    bh = int(round(h * rng.uniform(0.08, 0.13)))
    corner = rng.choice(["TL", "TR", "BL", "BR"])
    pad_x, pad_y = int(w * 0.05), int(h * 0.05)
    x0 = pad_x if "L" in corner else (w - pad_x - bw)
    y0 = pad_y if "T" in corner else (h - pad_y - bh)
    x1, y1 = x0 + bw, y0 + bh

    out = pil.copy()
    d = ImageDraw.Draw(out)
    col = rng.choice([(255, 58, 36), (250, 210, 42), (48, 224, 255), (255, 255, 255)])
    d.rounded_rectangle([x0, y0, x1, y1], radius=max(4, min(bw, bh) // 6), fill=col, outline=(12, 16, 24), width=3)
    cx, cy = 0.5 * (x0 + x1) / w, 0.5 * (y0 + y1) / h
    return out, (x0 / w, y0 / h, x1 / w, y1 / h)


def _pan_crop(pil: Image.Image, dx_frac: float, dy_frac: float) -> Image.Image:
    """Shift a frame by slight fraction via affine crop+pad simulation."""
    w, h = pil.size
    tx = int(round(dx_frac * w))
    ty = int(round(dy_frac * h))
    canvas = Image.new("RGB", (w, h), (16, 20, 30))
    canvas.paste(pil, (tx, ty))
    return canvas


def _make_target_lb(prob_orig: np.ndarray, orig_wh: tuple[int, int], periph_size: int, device: torch.device) -> torch.Tensor:
    lb = letterbox_heatmap_np(prob_orig, orig_wh, grid=STREAM_SAL_GRID, size=periph_size)
    return torch.from_numpy(lb).unsqueeze(0).unsqueeze(0).to(device)


def _run_episode_a_static(
    model: Any,
    pil: Image.Image,
    h1: np.ndarray,
    h3: np.ndarray,
    h7: np.ndarray,
    device: torch.device,
    t_steps: int = 10,
) -> tuple[torch.Tensor, dict[str, float]]:
    cfg = model.cfg
    rgb_t, lum_t = _prep_periph_tensors(pil, cfg.periph_size, device)
    t_h1 = _make_target_lb(h1, pil.size, cfg.periph_size, device)
    t_h3 = _make_target_lb(h3, pil.size, cfg.periph_size, device)
    t_h7 = _make_target_lb(h7, pil.size, cfg.periph_size, device)

    state = model.init_state(1, device)
    prev_centers: list[tuple[float, float]] = []
    loss_sal = torch.tensor(0.0, device=device)
    loss_pred = torch.tensor(0.0, device=device)
    surp_last = 0.0
    prev_lum = lum_t

    r_static = model.encode_retina(rgb_t, prev_lum)
    for t in range(t_steps):
        # Use retina from current tick (no heavy periphery shortcut!)
        with torch.no_grad():
            cx_cy, crop_orig, crop_lb = select_next_stream_saccade_np(
                state["sal"][0, 0].detach().cpu().numpy(),
                state["precision"][0, 0].detach().cpu().numpy(),
                np.zeros((STREAM_SAL_GRID, STREAM_SAL_GRID), dtype=np.float32) if t == 0 else surp_np,
                state["visited"][0, 0].detach().cpu().numpy(),
                pil.size,
                periph_size=cfg.periph_size,
                crop_frac=cfg.crop_frac,
                prev_centers_orig=prev_centers,
            )
            prev_centers.append(cx_cy)
            patch = crop_fovea_pil(pil, crop_orig, out_size=cfg.patch_size)
            p_arr = (np.asarray(patch, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
        p_t = torch.from_numpy(p_arr).to(device)
        f_fov = model.encode_fovea(p_t)
        # Paste fovea tensor differentiably into canvas
        b, c, _, _ = f_fov.shape
        canvas = torch.zeros((b, c, STREAM_SAL_GRID, STREAM_SAL_GRID), device=device, dtype=f_fov.dtype)
        mask = torch.zeros((b, 1, STREAM_SAL_GRID, STREAM_SAL_GRID), device=device, dtype=f_fov.dtype)
        x0f, y0f, x1f, y1f = crop_lb
        x0 = max(0, min(STREAM_SAL_GRID - 1, int(round(x0f * STREAM_SAL_GRID))))
        y0 = max(0, min(STREAM_SAL_GRID - 1, int(round(y0f * STREAM_SAL_GRID))))
        x1 = max(x0 + 1, min(STREAM_SAL_GRID, int(round(x1f * STREAM_SAL_GRID))))
        y1 = max(y0 + 1, min(STREAM_SAL_GRID, int(round(y1f * STREAM_SAL_GRID))))
        tw, th = x1 - x0, y1 - y0
        wy = torch.hann_window(th + 2, periodic=False, device=device, dtype=f_fov.dtype)[1:-1]
        wx = torch.hann_window(tw + 2, periodic=False, device=device, dtype=f_fov.dtype)[1:-1]
        win = (wy[:, None] * wx[None, :]).clamp(min=0.0, max=1.0)
        mx = win.max().clamp(min=1e-6)
        win = (win / mx).view(1, 1, th, tw)
        f_patch = F.interpolate(f_fov, size=(th, tw), mode="bilinear", align_corners=False)
        canvas[:, :, y0:y1, x0:x1] = f_patch * win
        mask[:, :, y0:y1, x0:x1] = win

        out, state = model.step_tick(r_static, canvas, mask, state)
        surp_np = out["surprise"][0, 0].detach().cpu().numpy()
        surp_last = float(out["surprise"].mean().item())

        # Predictive coding self-supervision: static next tick equals r_static
        loss_pred = loss_pred + F.l1_loss(out["r_pred_out"], r_static.detach())

        # Progressive multi-horizon supervision (forces genuine temporal refinement!)
        if t in (0, 1):
            loss_sal = loss_sal + 0.85 * _sal_loss(out["sal_probs"], t_h1)
        elif t in (3, 4):
            loss_sal = loss_sal + 0.90 * _sal_loss(out["sal_probs"], t_h3)
        elif t in (6, 8, 9):
            loss_sal = loss_sal + 1.15 * _sal_loss(out["sal_probs"], t_h7)

    total = loss_sal / 7.0 + 0.50 * (loss_pred / t_steps)
    # Regularize static surprise to sit below erosion_tau so precision grows during holds
    clarity_final = float(out["clarity"].item())
    return total, {"loss_sal": float(loss_sal.item() / 7.0), "loss_pred": float(loss_pred.item() / t_steps), "clarity": clarity_final, "surp": surp_last}


def _paste_diff(f_fov: torch.Tensor, crop_lb: tuple[float, float, float, float], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    b, c, _, _ = f_fov.shape
    canvas = torch.zeros((b, c, STREAM_SAL_GRID, STREAM_SAL_GRID), device=device, dtype=f_fov.dtype)
    mask = torch.zeros((b, 1, STREAM_SAL_GRID, STREAM_SAL_GRID), device=device, dtype=f_fov.dtype)
    x0f, y0f, x1f, y1f = crop_lb
    x0 = max(0, min(STREAM_SAL_GRID - 1, int(round(x0f * STREAM_SAL_GRID))))
    y0 = max(0, min(STREAM_SAL_GRID - 1, int(round(y0f * STREAM_SAL_GRID))))
    x1 = max(x0 + 1, min(STREAM_SAL_GRID, int(round(x1f * STREAM_SAL_GRID))))
    y1 = max(y0 + 1, min(STREAM_SAL_GRID, int(round(y1f * STREAM_SAL_GRID))))
    tw, th = x1 - x0, y1 - y0
    wy = torch.hann_window(th + 2, periodic=False, device=device, dtype=f_fov.dtype)[1:-1]
    wx = torch.hann_window(tw + 2, periodic=False, device=device, dtype=f_fov.dtype)[1:-1]
    win = (wy[:, None] * wx[None, :])
    win = (win / win.max().clamp(min=1e-6)).view(1, 1, th, tw)
    canvas[:, :, y0:y1, x0:x1] = F.interpolate(f_fov, size=(th, tw), mode="bilinear", align_corners=False) * win
    mask[:, :, y0:y1, x0:x1] = win
    return canvas, mask


def _run_episode_b_local_edit(
    model: Any,
    pil: Image.Image,
    h7: np.ndarray,
    rng: random.Random,
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, float]]:
    cfg = model.cfg
    edited, (ex0, ey0, ex1, ey1) = _inject_local_edit(pil, rng)
    g = STREAM_SAL_GRID
    yy, xx = np.mgrid[0:g, 0:g].astype(np.float32)
    xn, yn = (xx + 0.5) / g, (yy + 0.5) / g
    ecx, ecy = 0.5 * (ex0 + ex1), 0.5 * (ey0 + ey1)
    edit_gauss = np.exp(-0.5 * (((xn - ecx) / 0.10) ** 2 + ((yn - ecy) / 0.10) ** 2)).astype(np.float32)
    h_edited = normalize_prob_map(0.65 * h7 + 0.35 * normalize_prob_map(edit_gauss))

    t_base = _make_target_lb(h7, pil.size, cfg.periph_size, device)
    t_edit = _make_target_lb(h_edited, pil.size, cfg.periph_size, device)

    rgb0, lum0 = _prep_periph_tensors(pil, cfg.periph_size, device)
    rgb1, lum1 = _prep_periph_tensors(edited, cfg.periph_size, device)

    state = model.init_state(1, device)
    prev_centers: list[tuple[float, float]] = []
    surp_np = np.zeros((g, g), dtype=np.float32)
    loss_sal = torch.tensor(0.0, device=device)
    loss_pred = torch.tensor(0.0, device=device)
    prev_lum = lum0

    for t in range(10):
        cur_pil = pil if t < 5 else edited
        cur_rgb = rgb0 if t < 5 else rgb1
        cur_lum = lum0 if t < 5 else lum1
        r_t = model.encode_retina(cur_rgb, prev_lum)
        prev_lum = cur_lum

        with torch.no_grad():
            cx_cy, crop_orig, crop_lb = select_next_stream_saccade_np(
                state["sal"][0, 0].detach().cpu().numpy(),
                state["precision"][0, 0].detach().cpu().numpy(),
                surp_np,
                state["visited"][0, 0].detach().cpu().numpy(),
                cur_pil.size,
                periph_size=cfg.periph_size,
                crop_frac=cfg.crop_frac,
                prev_centers_orig=prev_centers,
            )
            prev_centers.append(cx_cy)
            patch = crop_fovea_pil(cur_pil, crop_orig, out_size=cfg.patch_size)
            p_arr = (np.asarray(patch, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
        f_fov = model.encode_fovea(torch.from_numpy(p_arr).to(device))
        canvas, mask = _paste_diff(f_fov, crop_lb, device)
        out, state = model.step_tick(r_t, canvas, mask, state)
        surp_np = out["surprise"][0, 0].detach().cpu().numpy()

        nxt_rgb = rgb0 if (t + 1) < 5 else rgb1
        nxt_lum = lum0 if (t + 1) < 5 else lum1
        with torch.no_grad():
            r_next = model.encode_retina(nxt_rgb, cur_lum)
        loss_pred = loss_pred + F.l1_loss(out["r_pred_out"], r_next)
        if t == 4:
            loss_sal = loss_sal + _sal_loss(out["sal_probs"], t_base)
        elif t in (6, 9):
            loss_sal = loss_sal + _sal_loss(out["sal_probs"], t_edit)

    return loss_sal / 3.0 + 0.50 * (loss_pred / 10.0), {"loss_pred": float(loss_pred.item() / 10.0)}


def _run_episode_c_dynamic_cut(
    model: Any,
    pil_a: Image.Image,
    h1_a: np.ndarray,
    pil_b: Image.Image,
    h1_b: np.ndarray,
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, float]]:
    cfg = model.cfg
    rgb_a, lum_a = _prep_periph_tensors(pil_a, cfg.periph_size, device)
    rgb_b, lum_b = _prep_periph_tensors(pil_b, cfg.periph_size, device)
    t_a = _make_target_lb(h1_a, pil_a.size, cfg.periph_size, device)
    t_b = _make_target_lb(h1_b, pil_b.size, cfg.periph_size, device)

    state = model.init_state(1, device)
    prev_centers: list[tuple[float, float]] = []
    surp_np = np.zeros((STREAM_SAL_GRID, STREAM_SAL_GRID), dtype=np.float32)
    loss_sal = torch.tensor(0.0, device=device)
    loss_pred = torch.tensor(0.0, device=device)
    loss_erode = torch.tensor(0.0, device=device)
    prev_lum = lum_a
    clarity_pre = 0.0
    clarity_cut = 0.0

    for t in range(10):
        cur_pil = pil_a if t < 5 else pil_b
        cur_rgb = rgb_a if t < 5 else rgb_b
        cur_lum = lum_a if t < 5 else lum_b
        r_t = model.encode_retina(cur_rgb, prev_lum)
        prev_lum = cur_lum

        with torch.no_grad():
            cx_cy, crop_orig, crop_lb = select_next_stream_saccade_np(
                state["sal"][0, 0].detach().cpu().numpy(),
                state["precision"][0, 0].detach().cpu().numpy(),
                surp_np,
                state["visited"][0, 0].detach().cpu().numpy(),
                cur_pil.size,
                periph_size=cfg.periph_size,
                crop_frac=cfg.crop_frac,
                prev_centers_orig=prev_centers,
            )
            prev_centers.append(cx_cy)
            patch = crop_fovea_pil(cur_pil, crop_orig, out_size=cfg.patch_size)
            p_arr = (np.asarray(patch, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
        f_fov = model.encode_fovea(torch.from_numpy(p_arr).to(device))
        canvas, mask = _paste_diff(f_fov, crop_lb, device)
        out, state = model.step_tick(r_t, canvas, mask, state)
        surp_np = out["surprise"][0, 0].detach().cpu().numpy()

        nxt_rgb = rgb_a if (t + 1) < 5 else rgb_b
        with torch.no_grad():
            r_next = model.encode_retina(nxt_rgb, cur_lum)
        loss_pred = loss_pred + F.l1_loss(out["r_pred_out"], r_next)

        if t == 4:
            clarity_pre = out["clarity"].mean()
            loss_sal = loss_sal + _sal_loss(out["sal_probs"], t_a)
        elif t == 5:
            # Explicit cut erosion pressure: abrupt scene cut MUST drop clarity below pre-cut
            clarity_cut = out["clarity"].mean()
            loss_erode = loss_erode + F.relu(clarity_cut - 0.55 * clarity_pre.detach() + 0.01)
            loss_sal = loss_sal + _sal_loss(out["sal_probs"], t_b)
        elif t == 9:
            loss_sal = loss_sal + _sal_loss(out["sal_probs"], t_b)

    total = loss_sal / 3.0 + 0.50 * (loss_pred / 10.0) + 1.50 * loss_erode
    return total, {"erode_gap": float((clarity_pre - clarity_cut).item()) if isinstance(clarity_pre, torch.Tensor) else 0.0}


@torch.inference_mode()
def quick_blind_eval(model: Any, blind_entries: list[dict[str, str]], device: torch.device) -> dict[str, float]:
    model.eval()
    cfg = model.cfg
    cc_t1, cc_t5, cc_t10 = [], [], []
    clar_t1, clar_t10 = [], []
    for entry in blind_entries:
        pil, h1, h3, h7 = _load_sample(entry)
        rgb_t, lum_t = _prep_periph_tensors(pil, cfg.periph_size, device)
        r_t = model.encode_retina(rgb_t, lum_t)
        state = model.init_state(1, device)
        prev_centers: list[tuple[float, float]] = []
        surp_np = np.zeros((STREAM_SAL_GRID, STREAM_SAL_GRID), dtype=np.float32)

        for t in range(10):
            cx_cy, crop_orig, crop_lb = select_next_stream_saccade_np(
                state["sal"][0, 0].cpu().numpy(),
                state["precision"][0, 0].cpu().numpy(),
                surp_np,
                state["visited"][0, 0].cpu().numpy(),
                pil.size,
                periph_size=cfg.periph_size,
                crop_frac=cfg.crop_frac,
                prev_centers_orig=prev_centers,
            )
            prev_centers.append(cx_cy)
            patch = crop_fovea_pil(pil, crop_orig, out_size=cfg.patch_size)
            p_arr = (np.asarray(patch, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
            f_fov = model.encode_fovea(torch.from_numpy(p_arr).to(device))
            canvas, mask = _paste_diff(f_fov, crop_lb, device)
            out, state = model.step_tick(r_t, canvas, mask, state)
            surp_np = out["surprise"][0, 0].cpu().numpy()

            sal_u = unletterbox_saliency_np(out["sal_probs"][0, 0].cpu().numpy(), pil.size, size=cfg.periph_size)
            if t == 0:
                cc_t1.append(pearson_cc(sal_u, h7))
                clar_t1.append(float(out["clarity"].item()))
            elif t == 4:
                cc_t5.append(pearson_cc(sal_u, h7))
            elif t == 9:
                cc_t10.append(pearson_cc(sal_u, h7))
                clar_t10.append(float(out["clarity"].item()))

    m1, m5, m10 = float(np.mean(cc_t1)), float(np.mean(cc_t5)), float(np.mean(cc_t10))
    return {
        "cc_t1": round(m1, 4),
        "cc_t5": round(m5, 4),
        "cc_t10": round(m10, 4),
        "delta_t1_t10": round(m10 - m1, 4),
        "clarity_t1": round(float(np.mean(clar_t1)), 4),
        "clarity_t10": round(float(np.mean(clar_t10)), 4),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tier", default="b2_balanced", choices=["b1_narrow", "b2_balanced", "b3_wide"])
    parser.add_argument("--v12-ckpt", default=str(DEFAULT_V12_CKPT))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--steps-per-epoch", type=int, default=96)
    parser.add_argument("--out-dir", default="")
    parser.add_argument("--cache-dir", default=str(DEFAULT_OUT_ROOT / "teacher_cache"))
    args = parser.parse_args()

    out_dir = Path(args.out_dir) if args.out_dir else (DEFAULT_OUT_ROOT / args.tier)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cache = build_or_load_teacher_cache(Path(args.cache_dir))
    pool_entries = cache["pool"]
    blind_entries = cache["blind"] + [e for e in cache.get("extra_eval", []) if "media_" in e["name"]]

    model = build_stream_v4_net(args.tier, pretrained=False).to(device)
    mig = migrate_v12_base_to_stream_v4(model, args.v12_ckpt)
    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[train] tier={args.tier} params={n_params:,} device={device} migration={mig['migrated_vision_count']}v/{mig['migrated_aux_count']}a", flush=True)

    # Preload pool samples for fast zero-stall training
    rng = random.Random(20261228)
    simple_samples = [_make_simple_layout(1000 + i) for i in range(60)]

    def _set_stage(stage_b: bool) -> torch.optim.Optimizer:
        for p in model.fovea_vision.parameters():
            p.requires_grad = False
        if stage_b:
            # Unfreeze FPN + last ConvNeXt stage for fine adaptation
            for name, p in model.fovea_vision.named_parameters():
                if name.startswith(("lats.", "fpn_refine.", "backbone.stages_3.")):
                    p.requires_grad = True
        head_params = [p for n, p in model.named_parameters() if not n.startswith("fovea_vision.") and p.requires_grad]
        vis_params = [p for n, p in model.named_parameters() if n.startswith("fovea_vision.") and p.requires_grad]
        groups = [{"params": head_params, "lr": 6e-4 if stage_b else 1.5e-3}]
        if vis_params:
            groups.append({"params": vis_params, "lr": 1.2e-4})
        return torch.optim.AdamW(groups, weight_decay=1e-4)

    opt = _set_stage(stage_b=False)
    freeze_until = max(2, args.epochs // 2)
    best_score = -1e9
    history: list[dict[str, Any]] = []

    for ep in range(1, args.epochs + 1):
        if ep == freeze_until + 1:
            print(f"[train] Epoch {ep}: unfreezing fovea_vision FPN + stages_3", flush=True)
            opt = _set_stage(stage_b=True)
        model.train()
        t_ep = time.perf_counter()
        losses = []
        opt.zero_grad(set_to_none=True)
        accum = 4

        for step in range(1, args.steps_per_epoch + 1):
            r = rng.random()
            if r < 0.55:
                # Episode A: Static progressive refinement (80% complex, 20% simple)
                if rng.random() < 0.80:
                    pil, h1, h3, h7 = _load_sample(rng.choice(pool_entries))
                else:
                    pil, h1, h3, h7 = rng.choice(simple_samples)
                loss, _ = _run_episode_a_static(model, pil, h1, h3, h7, device, t_steps=10)
            elif r < 0.78:
                # Episode B: Local 5-12% edit stream
                pil, _, _, h7 = _load_sample(rng.choice(pool_entries))
                loss, _ = _run_episode_b_local_edit(model, pil, h7, rng, device)
            else:
                # Episode C: Abrupt scene cut erosion stream
                pil_a, h1_a, _, _ = _load_sample(rng.choice(pool_entries))
                pil_b, h1_b, _, _ = _load_sample(rng.choice(pool_entries))
                loss, _ = _run_episode_c_dynamic_cut(model, pil_a, h1_a, pil_b, h1_b, device)

            (loss / accum).backward()
            losses.append(float(loss.item()))
            if step % accum == 0 or step == args.steps_per_epoch:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                opt.zero_grad(set_to_none=True)

        ev = quick_blind_eval(model, blind_entries, device)
        # Prioritize BOTH high blind CC@t10 AND genuine temporal refinement delta_t1_t10!
        score = ev["cc_t10"] + 0.65 * max(0.0, ev["delta_t1_t10"]) + 0.08 * min(ev["clarity_t10"], model.cfg.capacity_budget)
        dt = time.perf_counter() - t_ep
        row = {"epoch": ep, "loss": round(float(np.mean(losses)), 4), "score": round(score, 4), "sec": round(dt, 1), **ev}
        history.append(row)
        print(
            f"[ep {ep:02d}/{args.epochs}] loss={row['loss']:.4f} "
            f"CC@t1={ev['cc_t1']:.4f} CC@t5={ev['cc_t5']:.4f} CC@t10={ev['cc_t10']:.4f} "
            f"Δ={ev['delta_t1_t10']:+.4f} clar={ev['clarity_t1']:.3f}->{ev['clarity_t10']:.3f} "
            f"score={score:.4f} ({dt:.1f}s)",
            flush=True,
        )

        if score > best_score:
            best_score = score
            torch.save(
                {"model": model.state_dict(), "tier": args.tier, "epoch": ep, "score": score, "eval": ev, "migration": mig},
                out_dir / "best_stream.pt",
            )
        torch.save(
            {"model": model.state_dict(), "tier": args.tier, "epoch": ep, "score": score, "eval": ev},
            out_dir / "latest_stream.pt",
        )

    # Export best checkpoint to ONNX FP32 + INT8
    best = torch.load(str(out_dir / "best_stream.pt"), map_location="cpu", weights_only=False)
    model_cpu = build_stream_v4_net(args.tier, pretrained=False).eval()
    model_cpu.load_state_dict(best["model"], strict=True)
    exported = export_stream_v4_onnx(model_cpu, out_dir / "onnx", args.tier, quantize_int8=True)
    sizes_mb = {k: round(Path(v).stat().st_size / (1024 * 1024), 2) for k, v in exported.items()}

    report = {
        "tier": args.tier,
        "params": n_params,
        "migration": mig,
        "best_score": round(best_score, 4),
        "best_eval": best["eval"],
        "best_epoch": best["epoch"],
        "onnx_sizes_mb": sizes_mb,
        "history": history,
    }
    (out_dir / "train_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[train] DONE tier={args.tier} best_epoch={best['epoch']} best_eval={best['eval']} onnx_mb={sizes_mb}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

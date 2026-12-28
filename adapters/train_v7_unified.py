"""Trainer for Jiangtun-Stream v7: Unified Spatiotemporal Field.

All prior hand-coded physics rules (shift alignment, erosion, cut takeover,
capacity conservation, epistemic gaze policy) are strictly TRAINING-TIME TEACHER
GUIDANCE here — NEVER inside `stream_v7_unified.py`.

Strict non-interrupted interleaved schedule (16 cycles x 6 episodes = 96 eps/ep):
  1. Dynamic: Real Bilibili Video Clip (12 frames uninterrupted)
  2. Static : Complex Design Progressive Refinement (10 frames uninterrupted)
  3. Dynamic: True-GT Smooth Camera Pan (12 frames uninterrupted)
  4. Static : Local 5-12% Edit Stream (10 frames uninterrupted)
  5. Dynamic: Real Bilibili Video Clip (12 frames uninterrupted)
  6. Dynamic: Abrupt Scene Cut A->B (10 frames uninterrupted)
No mid-episode interruptions; evaluation runs strictly at epoch boundaries.
"""

from __future__ import annotations

import argparse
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

from adapters.saliency_teacher import normalize_prob_map, pearson_cc
from jiangtun.stream_v7_unified import (
    FEEDBACK_CH,
    STREAM_SAL_GRID,
    V7_RET_SIZE,
    FieldFeedback,
    argmax_gaze_to_boxes_np,
    build_stream_v7_net,
    crop_fovea_pil,
    letterbox_heatmap_np,
    letterbox_rgb_pil,
    make_empty_field_feedback,
    make_feedback_from_out,
    migrate_v12_to_v7,
    unletterbox_saliency_np,
)

DEFAULT_V12_CKPT = Path(r"D:\DSH_UDE\output\research\jiangtun-runs\v12_complex_fovea\best_v12_complex.pt")
DEFAULT_STATIC_CACHE = Path(r"D:\DSH_UDE\output\research\jiangtun-runs\v13_stream\teacher_cache")
DEFAULT_BILI_CACHE = Path(r"D:\DSH_UDE\output\research\jiangtun-runs\v14_pipelined\bili_video_cache")
DEFAULT_V15_DIR = Path(r"D:\DSH_UDE\output\research\jiangtun-runs\v15_unified_field")
DEFAULT_PAN_CACHE = DEFAULT_V15_DIR / "pan_cache"
CAPACITY_B = 0.52


def _load_bili_clip(rec: dict[str, Any]) -> list[tuple[Image.Image, np.ndarray, float]]:
    out = []
    for f in rec["frames"]:
        with Image.open(f["img"]) as im:
            pil = im.convert("RGB").copy()
        z = np.load(f["npz"])
        out.append((pil, z["sal"].astype(np.float32), float(z["motion_mag"])))
    return out


def _load_sample(entry: dict[str, str]) -> tuple[Image.Image, np.ndarray, np.ndarray, np.ndarray]:
    pil = Image.open(entry["img"]).convert("RGB")
    z = np.load(entry["npz"])
    return pil, z["h1"], z["h3"], z["h7"]


def _make_simple_layout(seed: int, size: tuple[int, int] = (480, 640)) -> tuple[Image.Image, np.ndarray, np.ndarray, np.ndarray]:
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
        cx, cy = rng.uniform(0.18, 0.82), rng.uniform(0.18, 0.82)
        x0, y0 = int((cx - bw / 2) * w), int((cy - bh / 2) * h)
        x1, y1 = int((cx + bw / 2) * w), int((cy + bh / 2) * h)
        col = palette[i % len(palette)]
        if rng.random() < 0.4:
            draw.ellipse([x0, y0, x1, y1], fill=col)
        else:
            draw.rounded_rectangle([x0, y0, x1, y1], radius=8, fill=col)
        sx, sy = max(0.05, bw * 0.45), max(0.05, bh * 0.45)
        gauss = np.exp(-0.5 * (((xn - cx) / sx) ** 2 + ((yn - cy) / sy) ** 2)).astype(np.float32)
        if i == 0:
            h1_map = np.maximum(h1_map, gauss)
        h7_map = np.maximum(h7_map, gauss * (1.0 if i == 0 else (0.55 if i == 1 else 0.35)))
    h1_p = normalize_prob_map(h1_map)
    h7_p = normalize_prob_map(h7_map)
    return img, h1_p, normalize_prob_map(0.55 * h1_p + 0.45 * h7_p), h7_p


def _inject_local_edit(pil: Image.Image, rng: random.Random) -> tuple[Image.Image, tuple[float, float, float, float]]:
    w, h = pil.size
    bw = int(round(w * rng.uniform(0.11, 0.16)))
    bh = int(round(h * rng.uniform(0.08, 0.13)))
    corner = rng.choice(["TL", "TR", "BL", "BR"])
    px, py = int(w * 0.05), int(h * 0.05)
    x0 = px if "L" in corner else (w - px - bw)
    y0 = py if "T" in corner else (h - py - bh)
    x1, y1 = x0 + bw, y0 + bh
    out = pil.copy()
    col = rng.choice([(255, 58, 36), (250, 210, 42), (48, 224, 255), (255, 255, 255)])
    ImageDraw.Draw(out).rounded_rectangle([x0, y0, x1, y1], radius=max(4, min(bw, bh) // 6), fill=col, outline=(12, 16, 24), width=3)
    return out, (x0 / w, y0 / h, x1 / w, y1 / h)


def _make_target_lb(prob_orig: np.ndarray, orig_wh: tuple[int, int], periph_size: int, device: torch.device) -> torch.Tensor:
    lb = letterbox_heatmap_np(prob_orig, orig_wh, grid=STREAM_SAL_GRID, size=periph_size)
    return torch.from_numpy(lb).unsqueeze(0).unsqueeze(0).to(device)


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
    win = wy[:, None] * wx[None, :]
    win = (win / win.max().clamp(min=1e-6)).view(1, 1, th, tw)
    canvas[:, :, y0:y1, x0:x1] = F.interpolate(f_fov, size=(th, tw), mode="bilinear", align_corners=False) * win
    mask[:, :, y0:y1, x0:x1] = win
    return canvas, mask


def _sal_loss(sal_probs: torch.Tensor, target_lb: torch.Tensor) -> torch.Tensor:
    eps = 1e-7
    p = sal_probs.clamp(min=eps)
    t = target_lb.clamp(min=0.0)
    t = t / t.sum(dim=(1, 2, 3), keepdim=True).clamp(min=eps)
    kl = (t * (torch.log(t.clamp(min=eps)) - torch.log(p))).sum(dim=(1, 2, 3)).mean()
    pf = p.flatten(1)
    tf = t.flatten(1)
    pf = pf - pf.mean(dim=1, keepdim=True)
    tf = tf - tf.mean(dim=1, keepdim=True)
    denom = (pf.square().sum(dim=1) * tf.square().sum(dim=1)).sqrt().clamp(min=eps)
    cc = (pf * tf).sum(dim=1) / denom
    return kl + 1.5 * (1.0 - cc.mean())


def _prep_rgb_128(pil: Image.Image, device: torch.device) -> torch.Tensor:
    lb, _ = letterbox_rgb_pil(pil, size=V7_RET_SIZE)
    arr = (np.asarray(lb, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
    return torch.from_numpy(arr).to(device)


def _load_pan_clip(rec: dict[str, Any]) -> tuple[list[tuple[Image.Image, np.ndarray]], float, float]:
    frames = []
    for f in rec["frames"]:
        with Image.open(f["img"]) as im:
            pil = im.convert("RGB").copy()
        sal = np.load(f["npz"])["sal"].astype(np.float32)
        frames.append((pil, sal))
    return frames, float(rec["vx"]), float(rec["vy"])


# ---------------------------------------------------------------------------
# Training-Time Teacher Functions (NEVER used during inference!)
# ---------------------------------------------------------------------------


def _compute_static_flow_teacher(h1: np.ndarray, h7: np.ndarray, device: torch.device) -> torch.Tensor:
    """Smooth 2D unit direction field pointing from primary anchor h1 -> full design h7."""
    g = STREAM_SAL_GRID
    diff = (h7 - h1).astype(np.float32)
    # 5x5 box smoothing for clean reading-flow gradient
    d_t = torch.from_numpy(diff).view(1, 1, g, g).to(device)
    d_sm = F.avg_pool2d(F.pad(d_t, (2, 2, 2, 2), mode="replicate"), kernel_size=5, stride=1)
    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=device).view(1, 1, 3, 3) / 4.0
    ky = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], device=device).view(1, 1, 3, 3) / 4.0
    gx = F.conv2d(d_sm, kx, padding=1)
    gy = F.conv2d(d_sm, ky, padding=1)
    mag = torch.sqrt(gx * gx + gy * gy + 1e-6)
    ux = gx / mag
    uy = gy / mag
    sal_w = torch.from_numpy(h7.astype(np.float32)).view(1, 1, g, g).to(device)
    sal_w = (sal_w / sal_w.max().clamp(min=1e-6)).clamp(0.0, 1.0)
    return torch.cat([ux * sal_w, uy * sal_w], dim=1)


def _compute_constant_flow_teacher(vx: float, vy: float, device: torch.device) -> torch.Tensor:
    g = STREAM_SAL_GRID
    f = torch.zeros((1, 2, g, g), device=device)
    f[:, 0].fill_(float(vx))
    f[:, 1].fill_(float(vy))
    return f


def _compute_video_flow_teacher(sal_cur: np.ndarray, sal_next: np.ndarray, device: torch.device) -> torch.Tensor:
    """Coarse centroid-shift direction between frame t and t+1 saliency (teacher only!)."""
    g = STREAM_SAL_GRID
    yy, xx = np.mgrid[0:g, 0:g].astype(np.float32)
    c0x = float((sal_cur * xx).sum())
    c0y = float((sal_cur * yy).sum())
    c1x = float((sal_next * xx).sum())
    c1y = float((sal_next * yy).sum())
    dx, dy = c1x - c0x, c1y - c0y
    mag = math.hypot(dx, dy)
    if mag < 0.05:
        return torch.zeros((1, 2, g, g), device=device)
    scale = min(1.0, mag / 1.5)
    return _compute_constant_flow_teacher((dx / mag) * scale, (dy / mag) * scale, device)


def _flow_cosine_loss(pred_flow: torch.Tensor, gt_flow: torch.Tensor) -> torch.Tensor:
    pm = pred_flow.pow(2).sum(dim=1, keepdim=True).sqrt()
    gm = gt_flow.pow(2).sum(dim=1, keepdim=True).sqrt()
    active = (gm > 0.05).float()
    if active.sum() < 1.0:
        return pred_flow.pow(2).mean()
    cos = ((pred_flow * gt_flow).sum(dim=1, keepdim=True) / (pm * gm + 1e-6)).clamp(-1.0, 1.0)
    loss_dir = ((1.0 - cos) * active).sum() / active.sum().clamp(min=1.0)
    loss_l1 = F.l1_loss(pred_flow, gt_flow)
    return 0.6 * loss_dir + 0.4 * loss_l1


def _update_conf_teacher(conf_gt: torch.Tensor, fov_mask: torch.Tensor, reset_mask: torch.Tensor | None = None) -> torch.Tensor:
    if reset_mask is not None:
        c = conf_gt * (1.0 - reset_mask)
    else:
        c = conf_gt * 0.94
    c_raw = torch.clamp(c + 0.80 * fov_mask, 0.0, 1.0)
    c_mean = c_raw.mean(dim=(2, 3), keepdim=True)
    return c_raw * torch.clamp(CAPACITY_B / (c_mean + 1e-6), max=1.0)


def _make_gaze_teacher(sal_gt: torch.Tensor, conf_gt: torch.Tensor, novelty: torch.Tensor | None = None) -> torch.Tensor:
    s = sal_gt / sal_gt.amax(dim=(2, 3), keepdim=True).clamp(min=1e-6)
    if novelty is not None:
        s = s + 0.85 * novelty
    score = s * (1.0 - 0.80 * conf_gt).clamp(min=0.08)
    b, _, g, _ = score.shape
    return F.softmax((score * 5.0).view(b, 1, g * g), dim=-1).view(b, 1, g, g)


def _gaze_kl_loss(logits: torch.Tensor, target_probs: torch.Tensor) -> torch.Tensor:
    b, _, g, _ = logits.shape
    log_p = F.log_softmax(logits.view(b, 1, g * g), dim=-1).view(b, 1, g, g)
    t = target_probs.clamp(min=1e-7)
    t = t / t.sum(dim=(2, 3), keepdim=True).clamp(min=1e-7)
    return (t * (torch.log(t) - log_p)).sum(dim=(2, 3)).mean()


def _v7_step(
    model: Any,
    pil: Image.Image,
    h: torch.Tensor,
    fb: FieldFeedback,
    device: torch.device,
    fid: int,
    *,
    explore_eps: float = 0.0,
    gaze_teacher_override: torch.Tensor | None = None,
    rng: random.Random | None = None,
) -> tuple[dict[str, Any], torch.Tensor, FieldFeedback, torch.Tensor, torch.Tensor]:
    rgb_128 = _prep_rgb_128(pil, device)
    fb_t = torch.from_numpy(fb.feedback_map[None, ...].copy()).to(device)
    r_t, eye_gaze_logits = model.eye_scan(rgb_128, fb_t)

    with torch.no_grad():
        if explore_eps > 0.0 and gaze_teacher_override is not None and rng is not None and rng.random() < explore_eps:
            src_g = gaze_teacher_override[0, 0].detach().cpu().numpy()
        else:
            src_g = eye_gaze_logits[0, 0].detach().cpu().numpy()
        _, crop_orig, crop_lb = argmax_gaze_to_boxes_np(
            src_g, pil.size, ret_size=V7_RET_SIZE, crop_frac=model.cfg.crop_frac
        )
        patch = crop_fovea_pil(pil, crop_orig, out_size=model.cfg.patch_size)
        p_arr = (np.asarray(patch, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
    f_fov = model.encode_fovea(torch.from_numpy(p_arr).to(device))
    canvas, mask = _paste_diff(f_fov, crop_lb, device)
    out, h_next = model.brain_step(r_t, canvas, mask, h)
    fb_next = make_feedback_from_out(fid, out)
    return out, h_next, fb_next, eye_gaze_logits, mask


# ---------------------------------------------------------------------------
# 6 Complete Non-Interrupted Episodes
# ---------------------------------------------------------------------------


def _ep_bili(model: Any, clip: list[tuple[Image.Image, np.ndarray, float]], device: torch.device, explore_eps: float, rng: random.Random) -> torch.Tensor:
    h = model.init_brain_state(1, device)
    fb = make_empty_field_feedback(STREAM_SAL_GRID)
    conf_gt = torch.zeros((1, 1, STREAM_SAL_GRID, STREAM_SAL_GRID), device=device)
    loss = torch.tensor(0.0, device=device)
    n_sup = 0
    for t, (pil, gt_s, mm) in enumerate(clip):
        t_gt = _make_target_lb(gt_s, pil.size, V7_RET_SIZE, device)
        g_t = _make_gaze_teacher(t_gt, conf_gt)
        out, h, fb, eye_g, mask = _v7_step(model, pil, h, fb, device, t, explore_eps=explore_eps, gaze_teacher_override=g_t, rng=rng)
        conf_gt = _update_conf_teacher(conf_gt, mask)
        if t in (1, 3, 5, 7, 9, 11):
            loss = loss + _sal_loss(out["sal_probs"], t_gt)
            loss = loss + 0.25 * _gaze_kl_loss(eye_g, g_t)
            loss = loss + 0.20 * _gaze_kl_loss(out["next_gaze_logits"], g_t)
            loss = loss + 0.30 * F.mse_loss(out["conf_map"], conf_gt)
            if t < len(clip) - 1:
                f_gt = _compute_video_flow_teacher(gt_s, clip[t + 1][1], device)
                loss = loss + 0.25 * _flow_cosine_loss(out["flow_vec"], f_gt)
            n_sup += 1
    return loss / max(1, n_sup)


def _ep_static(model: Any, pil: Image.Image, h1: np.ndarray, h3: np.ndarray, h7: np.ndarray, device: torch.device, explore_eps: float, rng: random.Random) -> torch.Tensor:
    t_h1 = _make_target_lb(h1, pil.size, V7_RET_SIZE, device)
    t_h3 = _make_target_lb(h3, pil.size, V7_RET_SIZE, device)
    t_h7 = _make_target_lb(h7, pil.size, V7_RET_SIZE, device)
    f_static = _compute_static_flow_teacher(h1, h7, device)

    h = model.init_brain_state(1, device)
    fb = make_empty_field_feedback(STREAM_SAL_GRID)
    conf_gt = torch.zeros((1, 1, STREAM_SAL_GRID, STREAM_SAL_GRID), device=device)
    loss = torch.tensor(0.0, device=device)
    for t in range(10):
        t_cur = t_h1 if t < 2 else (t_h3 if t < 5 else t_h7)
        g_t = _make_gaze_teacher(t_cur, conf_gt)
        out, h, fb, eye_g, mask = _v7_step(model, pil, h, fb, device, t, explore_eps=explore_eps, gaze_teacher_override=g_t, rng=rng)
        conf_gt = _update_conf_teacher(conf_gt, mask)
        if t in (0, 1):
            loss = loss + 0.85 * _sal_loss(out["sal_probs"], t_h1)
        elif t in (3, 4):
            loss = loss + 0.90 * _sal_loss(out["sal_probs"], t_h3)
        elif t in (6, 8, 9):
            loss = loss + 1.30 * _sal_loss(out["sal_probs"], t_h7)
        if t in (1, 4, 7, 9):
            loss = loss + 0.30 * _flow_cosine_loss(out["flow_vec"], f_static)
            loss = loss + 0.25 * _gaze_kl_loss(eye_g, g_t)
            loss = loss + 0.20 * _gaze_kl_loss(out["next_gaze_logits"], g_t)
            loss = loss + 0.40 * F.mse_loss(out["conf_map"], conf_gt)
        if t >= 7:
            c_v = out["clarity"].mean()
            loss = loss + 0.35 * (F.relu(0.22 - c_v) + F.relu(c_v - 0.52))
    return loss / 7.0


def _ep_pan(model: Any, pan_clip: tuple[list[tuple[Image.Image, np.ndarray]], float, float], device: torch.device, explore_eps: float, rng: random.Random) -> torch.Tensor:
    frames, vx, vy = pan_clip
    f_gt = _compute_constant_flow_teacher(vx, vy, device)
    h = model.init_brain_state(1, device)
    fb = make_empty_field_feedback(STREAM_SAL_GRID)
    conf_gt = torch.zeros((1, 1, STREAM_SAL_GRID, STREAM_SAL_GRID), device=device)
    loss = torch.tensor(0.0, device=device)
    n_sup = 0
    for t, (pil, gt_s) in enumerate(frames):
        t_gt = _make_target_lb(gt_s, pil.size, V7_RET_SIZE, device)
        g_t = _make_gaze_teacher(t_gt, conf_gt)
        out, h, fb, eye_g, mask = _v7_step(model, pil, h, fb, device, t, explore_eps=explore_eps, gaze_teacher_override=g_t, rng=rng)
        conf_gt = _update_conf_teacher(conf_gt, mask)
        if t in (1, 3, 5, 7, 9, 11):
            loss = loss + _sal_loss(out["sal_probs"], t_gt)
            loss = loss + 0.45 * _flow_cosine_loss(out["flow_vec"], f_gt)
            loss = loss + 0.25 * _gaze_kl_loss(eye_g, g_t)
            loss = loss + 0.20 * _gaze_kl_loss(out["next_gaze_logits"], g_t)
            loss = loss + 0.30 * F.mse_loss(out["conf_map"], conf_gt)
            n_sup += 1
    return loss / max(1, n_sup)


def _ep_local_edit(model: Any, pil: Image.Image, h7: np.ndarray, rng: random.Random, device: torch.device, explore_eps: float) -> torch.Tensor:
    edited, (ex0, ey0, ex1, ey1) = _inject_local_edit(pil, rng)
    g = STREAM_SAL_GRID
    yy, xx = np.mgrid[0:g, 0:g].astype(np.float32)
    xn, yn = (xx + 0.5) / g, (yy + 0.5) / g
    ecx, ecy = 0.5 * (ex0 + ex1), 0.5 * (ey0 + ey1)
    eg = np.exp(-0.5 * (((xn - ecx) / 0.10) ** 2 + ((yn - ecy) / 0.10) ** 2)).astype(np.float32)
    h_ed = normalize_prob_map(0.65 * h7 + 0.35 * normalize_prob_map(eg))
    t_base = _make_target_lb(h7, pil.size, V7_RET_SIZE, device)
    t_edit = _make_target_lb(h_ed, pil.size, V7_RET_SIZE, device)
    nov_t = _make_target_lb(normalize_prob_map(eg), pil.size, V7_RET_SIZE, device)
    nov_t = nov_t / nov_t.amax(dim=(2, 3), keepdim=True).clamp(min=1e-6)
    edit_mask = (nov_t > 0.35).float()

    h = model.init_brain_state(1, device)
    fb = make_empty_field_feedback(g)
    conf_gt = torch.zeros((1, 1, g, g), device=device)
    loss = torch.tensor(0.0, device=device)
    for t in range(10):
        cur = pil if t < 5 else edited
        t_cur = t_base if t < 5 else t_edit
        nov = nov_t if t in (5, 6) else None
        g_t = _make_gaze_teacher(t_cur, conf_gt, novelty=nov)
        out, h, fb, eye_g, mask = _v7_step(model, cur, h, fb, device, t, explore_eps=explore_eps, gaze_teacher_override=g_t, rng=rng)
        conf_gt = _update_conf_teacher(conf_gt, mask, reset_mask=edit_mask if t == 5 else None)
        if t == 4:
            loss = loss + _sal_loss(out["sal_probs"], t_base)
            loss = loss + 0.40 * F.mse_loss(out["conf_map"], conf_gt)
        elif t in (5, 6, 8, 9):
            loss = loss + 1.25 * _sal_loss(out["sal_probs"], t_edit)
            loss = loss + 0.35 * _gaze_kl_loss(eye_g, g_t)
            loss = loss + 0.45 * F.mse_loss(out["conf_map"], conf_gt)
    return loss / 4.5


def _ep_abrupt_cut(
    model: Any,
    pil_a: Image.Image,
    h7_a: np.ndarray,
    pil_b: Image.Image,
    h1_b: np.ndarray,
    h7_b: np.ndarray,
    device: torch.device,
    explore_eps: float,
    rng: random.Random,
) -> torch.Tensor:
    t_a = _make_target_lb(h7_a, pil_a.size, V7_RET_SIZE, device)
    t_b_mix = 0.5 * _make_target_lb(h1_b, pil_b.size, V7_RET_SIZE, device) + 0.5 * _make_target_lb(h7_b, pil_b.size, V7_RET_SIZE, device)
    t_b7 = _make_target_lb(h7_b, pil_b.size, V7_RET_SIZE, device)

    h = model.init_brain_state(1, device)
    fb = make_empty_field_feedback(STREAM_SAL_GRID)
    conf_gt = torch.zeros((1, 1, STREAM_SAL_GRID, STREAM_SAL_GRID), device=device)
    ones = torch.ones_like(conf_gt)
    loss = torch.tensor(0.0, device=device)
    for t in range(10):
        cur = pil_a if t < 5 else pil_b
        t_cur = t_a if t < 5 else (t_b_mix if t == 5 else t_b7)
        g_t = _make_gaze_teacher(t_cur, torch.zeros_like(conf_gt) if t == 5 else conf_gt)
        out, h, fb, eye_g, mask = _v7_step(model, cur, h, fb, device, t, explore_eps=explore_eps, gaze_teacher_override=g_t, rng=rng)
        conf_gt = _update_conf_teacher(conf_gt, mask, reset_mask=ones if t == 5 else None)
        if t == 4:
            loss = loss + _sal_loss(out["sal_probs"], t_a)
            loss = loss + 0.45 * F.mse_loss(out["conf_map"], conf_gt)
        elif t == 5:
            # Teach instant clean takeover + natural clarity drop on cut!
            loss = loss + 1.55 * _sal_loss(out["sal_probs"], t_b_mix)
            loss = loss + 0.40 * _gaze_kl_loss(eye_g, g_t)
            loss = loss + 0.65 * F.mse_loss(out["conf_map"], conf_gt)
        elif t == 9:
            loss = loss + _sal_loss(out["sal_probs"], t_b7)
            loss = loss + 0.35 * F.mse_loss(out["conf_map"], conf_gt)
    return loss / 3.5


@torch.inference_mode()
def quick_eval_v7(
    model: Any,
    static_blind: list[tuple[Image.Image, np.ndarray, np.ndarray, np.ndarray]],
    pan_blind: list[tuple[list[tuple[Image.Image, np.ndarray]], float, float]],
    bili_blind: list[list[tuple[Image.Image, np.ndarray, float]]],
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    g = STREAM_SAL_GRID
    cc1, cc10, cl10 = [], [], []
    for pil, _, _, h7 in static_blind:
        h = model.init_brain_state(1, device)
        fb = make_empty_field_feedback(g)
        for t in range(10):
            out, h, fb, _, _ = _v7_step(model, pil, h, fb, device, t)
            if t in (0, 9):
                su = unletterbox_saliency_np(out["sal_probs"][0, 0].cpu().numpy(), pil.size, size=V7_RET_SIZE)
                if t == 0:
                    cc1.append(pearson_cc(su, h7))
                else:
                    cc10.append(pearson_cc(su, h7))
                    cl10.append(float(out["clarity"].item()))

    pan_ccs, pan_fcos = [], []
    for frames, vx, vy in pan_blind:
        h = model.init_brain_state(1, device)
        fb = make_empty_field_feedback(g)
        seq, fseq = [], []
        for t, (pil, gt_s) in enumerate(frames):
            out, h, fb, _, _ = _v7_step(model, pil, h, fb, device, t)
            su = unletterbox_saliency_np(out["sal_probs"][0, 0].cpu().numpy(), pil.size, size=V7_RET_SIZE)
            seq.append(pearson_cc(su, gt_s))
            if t >= 1:
                fv = out["flow_vec"][0].mean(dim=(1, 2)).cpu().numpy()
                mag = max(1e-6, math.hypot(float(fv[0]), float(fv[1])))
                fseq.append((float(fv[0]) * vx + float(fv[1]) * vy) / mag)
        pan_ccs.append(float(np.mean(seq)))
        pan_fcos.append(float(np.mean(fseq)))

    bili_ccs = []
    for clip in bili_blind:
        h = model.init_brain_state(1, device)
        fb = make_empty_field_feedback(g)
        seq = []
        for t, (pil, gt_s, _) in enumerate(clip):
            out, h, fb, _, _ = _v7_step(model, pil, h, fb, device, t)
            su = unletterbox_saliency_np(out["sal_probs"][0, 0].cpu().numpy(), pil.size, size=V7_RET_SIZE)
            seq.append(pearson_cc(su, gt_s))
        bili_ccs.append(float(np.mean(seq)))

    m1, m10 = float(np.mean(cc1)), float(np.mean(cc10))
    return {
        "s1_t1": round(m1, 4),
        "s1_t10": round(m10, 4),
        "s1_delta": round(m10 - m1, 4),
        "s1_clar": round(float(np.mean(cl10)), 4),
        "pan_cc": round(float(np.mean(pan_ccs)), 4),
        "pan_fcos": round(float(np.mean(pan_fcos)), 4),
        "bili_cc": round(float(np.mean(bili_ccs)), 4),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v12-ckpt", default=str(DEFAULT_V12_CKPT))
    parser.add_argument("--static-cache", default=str(DEFAULT_STATIC_CACHE))
    parser.add_argument("--pan-cache", default=str(DEFAULT_PAN_CACHE))
    parser.add_argument("--bili-cache", default=str(DEFAULT_BILI_CACHE))
    parser.add_argument("--out-dir", default=str(DEFAULT_V15_DIR))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--cycles-per-epoch", type=int, default=16)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    sc = json.loads((Path(args.static_cache) / "index.json").read_text(encoding="utf-8"))
    pool_entries = sc["pool"]
    static_blind = [_load_sample(e) for e in (sc["blind"] + [x for x in sc.get("extra_eval", []) if "media_" in x["name"]])]
    simple_samples = [_make_simple_layout(4000 + i) for i in range(48)]

    pc = json.loads((Path(args.pan_cache) / "index.json").read_text(encoding="utf-8"))
    pan_train = pc["train"]
    pan_blind = [_load_pan_clip(r) for r in pc["blind"]]

    bc = json.loads((Path(args.bili_cache) / "index.json").read_text(encoding="utf-8"))
    bili_train = bc["train"]
    bili_blind = [_load_bili_clip(r) for r in bc["blind"]]

    print(
        f"[v7_train] static_pool={len(pool_entries)} pan_train={len(pan_train)} pan_blind={len(pan_blind)} "
        f"bili_train={len(bili_train)} bili_blind={len(bili_blind)}",
        flush=True,
    )

    model = build_stream_v7_net("b2_balanced", pretrained=False).to(device)
    mig = migrate_v12_to_v7(model, args.v12_ckpt)
    model = model.to(device)
    print(f"[v7_train] device={device} migrated={mig['migrated_vision_count']}v/{mig['migrated_aux_count']}a", flush=True)

    def _make_opt(unfreeze_vis: bool) -> torch.optim.Optimizer:
        for p in model.fovea_vision.parameters():
            p.requires_grad = False
        if unfreeze_vis:
            for name, p in model.fovea_vision.named_parameters():
                if name.startswith(("lats.", "fpn_refine.", "backbone.stages_3.")):
                    p.requires_grad = True
        head_p = [p for n, p in model.named_parameters() if not n.startswith("fovea_vision.") and p.requires_grad]
        vis_p = [p for n, p in model.named_parameters() if n.startswith("fovea_vision.") and p.requires_grad]
        groups = [{"params": head_p, "lr": 5e-4 if unfreeze_vis else 1.5e-3}]
        if vis_p:
            groups.append({"params": vis_p, "lr": 1.2e-4})
        return torch.optim.AdamW(groups, weight_decay=1e-4)

    opt = _make_opt(unfreeze_vis=False)
    rng = random.Random(20261231)
    best_score = -1e9
    history: list[dict[str, Any]] = []

    for ep in range(1, args.epochs + 1):
        if ep == 5:
            print("[v7_train] Epoch 5: unfreezing fovea_vision FPN + stages_3", flush=True)
            opt = _make_opt(unfreeze_vis=True)
        # Guided-exploration schedule: gradually anneal teacher gaze guidance -> pure model gaze!
        explore_eps = max(0.0, 0.55 * (1.0 - (ep - 1) / max(1, args.epochs - 2)))
        model.train()
        t_ep = time.perf_counter()
        losses = []
        opt.zero_grad(set_to_none=True)
        accum = 6  # one complete 6-episode interleaved cycle per optimizer step!

        for _ in range(args.cycles_per_epoch):
            # Strict alternating Dynamic <-> Static order, EVERY episode completes uninterrupted
            # 1) Dynamic: Real Bilibili Video Clip
            l1 = _ep_bili(model, _load_bili_clip(rng.choice(bili_train)), device, explore_eps, rng)
            (l1 / accum).backward(); losses.append(float(l1.item()))

            # 2) Static: Complex Design Progressive Refinement
            if rng.random() < 0.85:
                pil, h1, h3, h7 = _load_sample(rng.choice(pool_entries))
            else:
                pil, h1, h3, h7 = rng.choice(simple_samples)
            l2 = _ep_static(model, pil, h1, h3, h7, device, explore_eps, rng)
            (l2 / accum).backward(); losses.append(float(l2.item()))

            # 3) Dynamic: True-GT Smooth Camera Pan
            l3 = _ep_pan(model, _load_pan_clip(rng.choice(pan_train)), device, explore_eps, rng)
            (l3 / accum).backward(); losses.append(float(l3.item()))

            # 4) Static: Local 5-12% Edit Stream
            pil_e, _, _, h7_e = _load_sample(rng.choice(pool_entries))
            l4 = _ep_local_edit(model, pil_e, h7_e, rng, device, explore_eps)
            (l4 / accum).backward(); losses.append(float(l4.item()))

            # 5) Dynamic: Real Bilibili Video Clip
            l5 = _ep_bili(model, _load_bili_clip(rng.choice(bili_train)), device, explore_eps, rng)
            (l5 / accum).backward(); losses.append(float(l5.item()))

            # 6) Dynamic: Abrupt Scene Cut A->B
            pil_a, _, _, h7_a = _load_sample(rng.choice(pool_entries))
            pil_b, h1_b, _, h7_b = _load_sample(rng.choice(pool_entries))
            l6 = _ep_abrupt_cut(model, pil_a, h7_a, pil_b, h1_b, h7_b, device, explore_eps, rng)
            (l6 / accum).backward(); losses.append(float(l6.item()))

            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            opt.zero_grad(set_to_none=True)

        # Clean epoch-boundary evaluation only
        ev = quick_eval_v7(model, static_blind, pan_blind, bili_blind, device)
        score = ev["s1_t10"] + 0.35 * max(0.0, ev["s1_delta"]) + 0.70 * ev["pan_cc"] + 0.25 * max(0.0, ev["pan_fcos"]) + 0.70 * ev["bili_cc"]
        dt = time.perf_counter() - t_ep
        row = {"epoch": ep, "eps": round(explore_eps, 2), "loss": round(float(np.mean(losses)), 4), "score": round(score, 4), "sec": round(dt, 1), **ev}
        history.append(row)
        print(
            f"[v7 ep {ep:02d}/{args.epochs} eps={explore_eps:.2f}] loss={row['loss']:.4f} "
            f"S1={ev['s1_t1']:.4f}->{ev['s1_t10']:.4f}(Δ{ev['s1_delta']:+.4f}) "
            f"Pan={ev['pan_cc']:.4f}(fcos={ev['pan_fcos']:+.3f}) Bili={ev['bili_cc']:.4f} "
            f"clar={ev['s1_clar']:.3f} score={score:.4f} ({dt:.1f}s)",
            flush=True,
        )
        if score > best_score:
            best_score = score
            torch.save(
                {"model": model.state_dict(), "tier": "b2_balanced", "epoch": ep, "score": score, "eval": ev, "migration": mig},
                out_dir / "best_v7_unified.pt",
            )

    (out_dir / "v7_train_history.json").write_text(json.dumps({"best_score": round(best_score, 4), "history": history}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[v7_train] DONE best_score={best_score:.4f} -> {out_dir / 'best_v7_unified.pt'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

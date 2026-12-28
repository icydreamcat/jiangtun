"""4-Suite Quantitative A/B Benchmark: Residual-First (v4) vs Perceive-First (v5).

Evaluates across identical Blind16 (15 complex blind + Blacksteel) samples:
  1. Static Refinement (T=12): CC@t1, CC@t5, CC@t10, ΔCC(t1->t10), clarity@t10.
  2. Smooth Camera Pan Tracking (T=12, NO black borders): 0.80x0.80 sliding
     viewport across (x: 0.00->0.20, y: 0.05->0.15) with bilinearly aligned GT
     saliency map h7. Measures pan_CC_t1, pan_CC_mean, pan_CC_min, pan_CC_late,
     pan_clarity_mean.
  3. Abrupt Scene Cut & Secondary Collapse ("二次回落") Audit (12 pairs, T=12):
     Ticks 0..4 Scene A -> Tick 5 abrupt cut to Scene B (t=5..11). Compares
     `cut_t5_CC` against `fresh_B_t1_CC` (`secondary_drop = cut_t5_CC - fresh_B_t1_CC`).
  4. Local 5-12% Edit Localization (12 images, T=12, edit injected at t=6):
     mean_surprise_ratio, mean_ticks_to_fixate_edit, hit_within_2_ticks_rate,
     post_edit_CC vs h_edited.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from adapters.saliency_teacher import normalize_prob_map, pearson_cc
from adapters.train_v13_stream import (
    DEFAULT_OUT_ROOT,
    _inject_local_edit,
    _load_sample,
    _paste_diff,
    _prep_periph_tensors,
)
from jiangtun.fovea_model import crop_fovea_pil
from jiangtun.stream_v4 import (
    STREAM_SAL_GRID,
    build_stream_v4_net,
    select_next_stream_saccade_np,
)
from jiangtun.stream_v5 import build_stream_v5_net, migrate_v4_to_v5
from jiangtun.v2_model import unletterbox_saliency_np

DEFAULT_V4_CKPT = DEFAULT_OUT_ROOT / "b2_balanced" / "best_stream.pt"
DEFAULT_CACHE_DIR = DEFAULT_OUT_ROOT / "teacher_cache"
DEFAULT_AB_DIR = Path(r"D:\DSH_UDE\output\research\jiangtun-runs\v13_perceive_first")


def _load_font(size: int) -> Any:
    for p in ("C:/Windows/Fonts/msyhbd.ttc", "C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/arial.ttf"):
        if Path(p).is_file():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def _encode_retina_any(model: Any, is_v5: bool, rgb_t: torch.Tensor, prev_lum: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if is_v5:
        return model.encode_retina_spatial(rgb_t), prev_lum
    # v4 computes frame-diff inside retina
    r, g, b = rgb_t[:, 0:1], rgb_t[:, 1:2], rgb_t[:, 2:3]
    cur_lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return model.encode_retina(rgb_t, prev_lum), cur_lum


def _slide_viewport(pil: Image.Image, prob: np.ndarray, x0f: float, y0f: float, wf: float = 0.80, hf: float = 0.80) -> tuple[Image.Image, np.ndarray]:
    """Crop aligned 0.80x0.80 viewport from image and GT saliency map (no black borders)."""
    w, h = pil.size
    x0 = max(0, min(w - 16, int(round(x0f * w))))
    y0 = max(0, min(h - 16, int(round(y0f * h))))
    x1 = max(x0 + 16, min(w, int(round((x0f + wf) * w))))
    y1 = max(y0 + 16, min(h, int(round((y0f + hf) * h))))
    img_c = pil.crop((x0, y0, x1, y1))

    gh, gw = prob.shape
    px0 = max(0.0, min(gw - 1.0, x0f * gw))
    py0 = max(0.0, min(gh - 1.0, y0f * gh))
    px1 = max(px0 + 1.0, min(float(gw), (x0f + wf) * gw))
    py1 = max(py0 + 1.0, min(float(gh), (y0f + hf) * gh))
    p_pil = Image.fromarray(np.asarray(prob, dtype=np.float32), mode="F").crop((px0, py0, px1, py1)).resize((gw, gh), Image.BILINEAR)
    p_arr = normalize_prob_map(np.maximum(np.asarray(p_pil, dtype=np.float32), 0.0))
    return img_c, p_arr


@torch.inference_mode()
def run_all_4_suites(model: Any, is_v5: bool, samples: list[tuple[Image.Image, np.ndarray, np.ndarray, np.ndarray]], device: torch.device) -> dict[str, Any]:
    model.eval()
    cfg = model.cfg

    # --- Suite 1: Static Refinement (Blind16, T=12) ---
    s1_ccs, s1_clars = [], []
    for pil, h1, h3, h7 in samples:
        rgb_t, lum_t = _prep_periph_tensors(pil, cfg.periph_size, device)
        r_t, _ = _encode_retina_any(model, is_v5, rgb_t, lum_t)
        state = model.init_state(1, device)
        prev_centers: list[tuple[float, float]] = []
        surp_np = np.zeros((STREAM_SAL_GRID, STREAM_SAL_GRID), dtype=np.float32)
        c_seq, cl_seq = [], []
        for t in range(12):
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
            c_seq.append(pearson_cc(sal_u, h7))
            cl_seq.append(float(out["clarity"].item()))
        s1_ccs.append(c_seq)
        s1_clars.append(cl_seq)

    s1_cc_curve = [round(float(x), 4) for x in np.mean(s1_ccs, axis=0)]
    s1_clar_curve = [round(float(x), 4) for x in np.mean(s1_clars, axis=0)]
    suite1 = {
        "cc_curve": s1_cc_curve,
        "clarity_curve": s1_clar_curve,
        "cc_t1": s1_cc_curve[0],
        "cc_t5": s1_cc_curve[4],
        "cc_t10": s1_cc_curve[9],
        "delta_t1_t10": round(s1_cc_curve[9] - s1_cc_curve[0], 4),
        "clarity_t10": s1_clar_curve[9],
    }

    # --- Suite 2: Smooth Camera Pan Tracking (Blind16, T=12, NO black borders) ---
    s2_ccs, s2_clars, s2_surps = [], [], []
    for pil, h1, h3, h7 in samples:
        state = model.init_state(1, device)
        prev_centers = []
        surp_np = np.zeros((STREAM_SAL_GRID, STREAM_SAL_GRID), dtype=np.float32)
        c_seq, cl_seq, sp_seq = [], [], []
        first_c, _ = _slide_viewport(pil, h7, 0.0, 0.05)
        _, prev_lum = _prep_periph_tensors(first_c, cfg.periph_size, device)
        for t in range(12):
            frac = t / 11.0
            x0f = 0.20 * frac
            y0f = 0.05 + 0.10 * frac
            cur, gt_c = _slide_viewport(pil, h7, x0f, y0f)
            rgb_t, _ = _prep_periph_tensors(cur, cfg.periph_size, device)
            r_t, prev_lum = _encode_retina_any(model, is_v5, rgb_t, prev_lum)
            cx_cy, crop_orig, crop_lb = select_next_stream_saccade_np(
                state["sal"][0, 0].cpu().numpy(),
                state["precision"][0, 0].cpu().numpy(),
                surp_np,
                state["visited"][0, 0].cpu().numpy(),
                cur.size,
                periph_size=cfg.periph_size,
                crop_frac=cfg.crop_frac,
                prev_centers_orig=prev_centers,
            )
            prev_centers.append(cx_cy)
            patch = crop_fovea_pil(cur, crop_orig, out_size=cfg.patch_size)
            p_arr = (np.asarray(patch, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
            f_fov = model.encode_fovea(torch.from_numpy(p_arr).to(device))
            canvas, mask = _paste_diff(f_fov, crop_lb, device)
            out, state = model.step_tick(r_t, canvas, mask, state)
            surp_np = out["surprise"][0, 0].cpu().numpy()
            sal_u = unletterbox_saliency_np(out["sal_probs"][0, 0].cpu().numpy(), cur.size, size=cfg.periph_size)
            c_seq.append(pearson_cc(sal_u, gt_c))
            cl_seq.append(float(out["clarity"].item()))
            sp_seq.append(float(out["surprise"].mean().item()))
        s2_ccs.append(c_seq)
        s2_clars.append(cl_seq)
        s2_surps.append(sp_seq)

    s2_cc_curve = [round(float(x), 4) for x in np.mean(s2_ccs, axis=0)]
    s2_clar_curve = [round(float(x), 4) for x in np.mean(s2_clars, axis=0)]
    s2_surp_curve = [round(float(x), 4) for x in np.mean(s2_surps, axis=0)]
    suite2 = {
        "cc_curve": s2_cc_curve,
        "clarity_curve": s2_clar_curve,
        "surprise_curve": s2_surp_curve,
        "pan_cc_t1": s2_cc_curve[0],
        "pan_cc_mean": round(float(np.mean(s2_cc_curve)), 4),
        "pan_cc_min": round(float(np.min(s2_cc_curve)), 4),
        "pan_cc_late": round(float(np.mean(s2_cc_curve[7:])), 4),
        "pan_clarity_mean": round(float(np.mean(s2_clar_curve)), 4),
    }

    # --- Suite 3: Abrupt Scene Cut & Secondary Collapse ("二次回落") Audit ---
    n_pairs = min(12, len(samples))
    s3_ccs, s3_clars, s3_fresh_b = [], [], []
    for i in range(n_pairs):
        pil_a, _, _, h7_a = samples[i]
        pil_b, _, _, h7_b = samples[(i + 1) % len(samples)]

        # Fresh Scene B t=0 baseline (what a clean first-frame perception gets)
        rgb_b0, lum_b0 = _prep_periph_tensors(pil_b, cfg.periph_size, device)
        r_b0, _ = _encode_retina_any(model, is_v5, rgb_b0, lum_b0)
        st_b = model.init_state(1, device)
        cx_cy, crop_orig, crop_lb = select_next_stream_saccade_np(
            st_b["sal"][0, 0].cpu().numpy(),
            st_b["precision"][0, 0].cpu().numpy(),
            np.zeros((STREAM_SAL_GRID, STREAM_SAL_GRID), dtype=np.float32),
            st_b["visited"][0, 0].cpu().numpy(),
            pil_b.size,
            periph_size=cfg.periph_size,
            crop_frac=cfg.crop_frac,
        )
        patch_b0 = crop_fovea_pil(pil_b, crop_orig, out_size=cfg.patch_size)
        pb_arr = (np.asarray(patch_b0, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
        fb0 = model.encode_fovea(torch.from_numpy(pb_arr).to(device))
        cb0, mb0 = _paste_diff(fb0, crop_lb, device)
        out_b0, _ = model.step_tick(r_b0, cb0, mb0, st_b)
        sal_b0 = unletterbox_saliency_np(out_b0["sal_probs"][0, 0].cpu().numpy(), pil_b.size, size=cfg.periph_size)
        s3_fresh_b.append(pearson_cc(sal_b0, h7_b))

        # Stream: t=0..4 Scene A -> t=5..11 Scene B
        state = model.init_state(1, device)
        prev_centers = []
        surp_np = np.zeros((STREAM_SAL_GRID, STREAM_SAL_GRID), dtype=np.float32)
        _, prev_lum = _prep_periph_tensors(pil_a, cfg.periph_size, device)
        c_seq, cl_seq = [], []
        for t in range(12):
            cur, gt_c = (pil_a, h7_a) if t < 5 else (pil_b, h7_b)
            rgb_t, _ = _prep_periph_tensors(cur, cfg.periph_size, device)
            r_t, prev_lum = _encode_retina_any(model, is_v5, rgb_t, prev_lum)
            cx_cy, crop_orig, crop_lb = select_next_stream_saccade_np(
                state["sal"][0, 0].cpu().numpy(),
                state["precision"][0, 0].cpu().numpy(),
                surp_np,
                state["visited"][0, 0].cpu().numpy(),
                cur.size,
                periph_size=cfg.periph_size,
                crop_frac=cfg.crop_frac,
                prev_centers_orig=prev_centers,
            )
            prev_centers.append(cx_cy)
            patch = crop_fovea_pil(cur, crop_orig, out_size=cfg.patch_size)
            p_arr = (np.asarray(patch, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
            f_fov = model.encode_fovea(torch.from_numpy(p_arr).to(device))
            canvas, mask = _paste_diff(f_fov, crop_lb, device)
            out, state = model.step_tick(r_t, canvas, mask, state)
            surp_np = out["surprise"][0, 0].cpu().numpy()
            sal_u = unletterbox_saliency_np(out["sal_probs"][0, 0].cpu().numpy(), cur.size, size=cfg.periph_size)
            c_seq.append(pearson_cc(sal_u, gt_c))
            cl_seq.append(float(out["clarity"].item()))
        s3_ccs.append(c_seq)
        s3_clars.append(cl_seq)

    s3_cc_curve = [round(float(x), 4) for x in np.mean(s3_ccs, axis=0)]
    s3_clar_curve = [round(float(x), 4) for x in np.mean(s3_clars, axis=0)]
    fresh_b_mean = round(float(np.mean(s3_fresh_b)), 4)
    suite3 = {
        "cc_curve": s3_cc_curve,
        "clarity_curve": s3_clar_curve,
        "fresh_B_t1_cc": fresh_b_mean,
        "cut_t5_cc": s3_cc_curve[5],
        "cut_t6_cc": s3_cc_curve[6],
        "cut_t7_cc": s3_cc_curve[7],
        "secondary_drop": round(s3_cc_curve[5] - fresh_b_mean, 4),
        "pre_cut_clarity": s3_clar_curve[4],
        "post_cut_clarity": s3_clar_curve[5],
    }

    # --- Suite 4: Local 5-12% Edit Localization (12 images, edit at t=6) ---
    rng = random.Random(42)
    ratios, fix_ticks, post_ccs = [], [], []
    g = STREAM_SAL_GRID
    yy, xx = np.mgrid[0:g, 0:g].astype(np.float32)
    xn, yn = (xx + 0.5) / g, (yy + 0.5) / g
    for i in range(min(12, len(samples))):
        pil, _, _, h7 = samples[i]
        edited, (ex0, ey0, ex1, ey1) = _inject_local_edit(pil, rng)
        ecx, ecy = 0.5 * (ex0 + ex1), 0.5 * (ey0 + ey1)
        edit_gauss = np.exp(-0.5 * (((xn - ecx) / 0.10) ** 2 + ((yn - ecy) / 0.10) ** 2)).astype(np.float32)
        h_edited = normalize_prob_map(0.65 * h7 + 0.35 * normalize_prob_map(edit_gauss))

        rgb0, lum0 = _prep_periph_tensors(pil, cfg.periph_size, device)
        rgb1, _ = _prep_periph_tensors(edited, cfg.periph_size, device)
        state = model.init_state(1, device)
        prev_centers = []
        surp_np = np.zeros((g, g), dtype=np.float32)
        prev_lum = lum0
        found_tick = None
        last_cc = 0.0
        for t in range(12):
            cur = pil if t < 6 else edited
            c_rgb = rgb0 if t < 6 else rgb1
            r_t, prev_lum = _encode_retina_any(model, is_v5, c_rgb, prev_lum)
            cx_cy, crop_orig, crop_lb = select_next_stream_saccade_np(
                state["sal"][0, 0].cpu().numpy(),
                state["precision"][0, 0].cpu().numpy(),
                surp_np,
                state["visited"][0, 0].cpu().numpy(),
                cur.size,
                periph_size=cfg.periph_size,
                crop_frac=cfg.crop_frac,
                prev_centers_orig=prev_centers,
            )
            prev_centers.append(cx_cy)
            if t >= 6 and found_tick is None:
                cx, cy = cx_cy
                if (ex0 - 0.08) <= cx <= (ex1 + 0.08) and (ey0 - 0.08) <= cy <= (ey1 + 0.08):
                    found_tick = t - 5
            patch = crop_fovea_pil(cur, crop_orig, out_size=cfg.patch_size)
            p_arr = (np.asarray(patch, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
            f_fov = model.encode_fovea(torch.from_numpy(p_arr).to(device))
            canvas, mask = _paste_diff(f_fov, crop_lb, device)
            out, state = model.step_tick(r_t, canvas, mask, state)
            surp_np = out["surprise"][0, 0].cpu().numpy()
            if t == 6:
                s_u = unletterbox_saliency_np(surp_np, cur.size, size=cfg.periph_size)
                gg = s_u.shape[0]
                ix0, ix1 = max(0, int(ex0 * gg)), min(gg, max(1, int(np.ceil(ex1 * gg))))
                iy0, iy1 = max(0, int(ey0 * gg)), min(gg, max(1, int(np.ceil(ey1 * gg))))
                m_box = np.zeros_like(s_u, dtype=bool)
                m_box[iy0:iy1, ix0:ix1] = True
                edit_s = float(s_u[m_box].mean()) if m_box.any() else 0.0
                other_s = float(s_u[~m_box].mean()) if (~m_box).any() else 1e-6
                ratios.append(edit_s / max(1e-6, other_s))
            if t == 11:
                sal_u = unletterbox_saliency_np(out["sal_probs"][0, 0].cpu().numpy(), cur.size, size=cfg.periph_size)
                last_cc = pearson_cc(sal_u, h_edited)
        fix_ticks.append(found_tick if found_tick is not None else 7)
        post_ccs.append(last_cc)

    suite4 = {
        "mean_surprise_ratio": round(float(np.mean(ratios)), 3),
        "mean_ticks_to_fixate_edit": round(float(np.mean(fix_ticks)), 2),
        "hit_within_2_ticks_rate": round(float(np.mean([1.0 if f <= 2 else 0.0 for f in fix_ticks])), 3),
        "post_edit_cc": round(float(np.mean(post_ccs)), 4),
    }

    return {"suite1_static": suite1, "suite2_pan": suite2, "suite3_cut": suite3, "suite4_edit": suite4}


def _draw_panel(
    canvas: Image.Image,
    box: tuple[int, int, int, int],
    title: str,
    series: list[tuple[str, list[float], tuple[int, int, int]]],
    vline: int | None = None,
    hline: tuple[str, float, tuple[int, int, int]] | None = None,
) -> None:
    d = ImageDraw.Draw(canvas)
    x0, y0, x1, y1 = box
    d.rounded_rectangle([x0, y0, x1, y1], radius=8, fill=(20, 27, 41), outline=(46, 58, 82), width=1)
    ft = _load_font(15)
    fs = _load_font(12)
    d.text((x0 + 14, y0 + 10), title, fill=(244, 236, 226), font=ft)

    px0, py0, px1, py1 = x0 + 54, y0 + 40, x1 - 18, y1 - 38
    pw, ph = max(1, px1 - px0), max(1, py1 - py0)
    vals = [v for _, s, _ in series for v in s]
    if hline is not None:
        vals.append(hline[1])
    lo = min(vals) - 0.06 * max(1e-4, max(vals) - min(vals))
    hi = max(vals) + 0.08 * max(1e-4, max(vals) - min(vals))
    if hi <= lo + 1e-6:
        hi = lo + 1.0

    for k in range(5):
        fy = k / 4.0
        gy = int(py0 + fy * ph)
        d.line([(px0, gy), (px1, gy)], fill=(38, 48, 68), width=1)
        val = hi - fy * (hi - lo)
        d.text((x0 + 6, gy - 7), f"{val:.3f}", fill=(160, 174, 192), font=fs)

    if vline is not None:
        vx = int(px0 + (vline / 11.0) * pw)
        for y in range(py0, py1, 8):
            d.line([(vx, y), (vx, min(py1, y + 4))], fill=(239, 68, 68), width=2)
        d.text((vx + 4, py0 + 2), f"CUT t={vline + 1}", fill=(248, 113, 113), font=fs)

    if hline is not None:
        hy = int(py0 + ((hi - hline[1]) / (hi - lo)) * ph)
        for x in range(px0, px1, 10):
            d.line([(x, hy), (min(px1, x + 5), hy)], fill=hline[2], width=2)
        d.text((px1 - 125, max(py0, hy - 16)), hline[0], fill=hline[2], font=fs)

    for _, s, col in series:
        n = len(s)
        pts = [(px0 + (i / max(1, n - 1)) * pw, py0 + ((hi - v) / (hi - lo)) * ph) for i, v in enumerate(s)]
        for i in range(len(pts) - 1):
            d.line([pts[i], pts[i + 1]], fill=col, width=3)
        for px, py in pts:
            d.ellipse([px - 3.5, py - 3.5, px + 3.5, py + 3.5], fill=col)

    lx = x0 + 14
    ly = y1 - 24
    for label, _, col in series:
        d.rectangle([lx, ly + 3, lx + 12, ly + 11], fill=col)
        d.text((lx + 16, ly), label, fill=(216, 224, 236), font=fs)
        lx += int(max(120, len(label) * 8.0 + 34))


def render_ab_chart(results: dict[str, dict[str, Any]], out_path: Path) -> None:
    colors = {
        "v4_residual_first": (245, 158, 11),
        "v5_zeroshot": (96, 165, 250),
        "v5_retrained": (52, 211, 153),
    }
    labels = {
        "v4_residual_first": "v4 残差先行",
        "v5_zeroshot": "v5 零样本翻转",
        "v5_retrained": "v5 复训后",
    }
    names = list(results.keys())
    w, h = 1360, 820
    canvas = Image.new("RGB", (w, h), (13, 18, 28))
    d = ImageDraw.Draw(canvas)
    d.text((28, 18), "Jiangtun v13 顺序对照实验: Residual-First (v4) vs Perceive-First (v5)", fill=(244, 236, 226), font=_load_font(22))
    d.text((28, 50), "Blind16 (15 complex blind + Blacksteel) · 4 Suites: Static / Smooth Pan / Abrupt Cut (二次回落) / Local Edit", fill=(160, 174, 192), font=_load_font(13))

    _draw_panel(
        canvas,
        (24, 84, 672, 434),
        "Suite 1: Static Refinement CC (t1 -> t12)",
        [(labels.get(n, n), results[n]["suite1_static"]["cc_curve"], colors.get(n, (200, 200, 200))) for n in names],
    )
    _draw_panel(
        canvas,
        (688, 84, 1336, 434),
        "Suite 2: Smooth Camera Pan Tracking CC (0.80x viewport)",
        [(labels.get(n, n), results[n]["suite2_pan"]["cc_curve"], colors.get(n, (200, 200, 200))) for n in names],
    )
    ref_n = names[-1]
    _draw_panel(
        canvas,
        (24, 450, 672, 800),
        "Suite 3: Abrupt Cut A->B at t=6 (vs Fresh B t1 floor)",
        [(labels.get(n, n), results[n]["suite3_cut"]["cc_curve"], colors.get(n, (200, 200, 200))) for n in names],
        vline=5,
        hline=("Fresh B t1 floor", results[ref_n]["suite3_cut"]["fresh_B_t1_cc"], (248, 113, 113)),
    )
    _draw_panel(
        canvas,
        (688, 450, 1336, 800),
        "Suite 3: Bandwidth / Clarity Evolution Across Cut",
        [(labels.get(n, n), results[n]["suite3_cut"]["clarity_curve"], colors.get(n, (200, 200, 200))) for n in names],
        vline=5,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def _print_table(results: dict[str, dict[str, Any]]) -> None:
    print("\n=== 4-Suite A/B Summary ===")
    for name, r in results.items():
        s1, s2, s3, s4 = r["suite1_static"], r["suite2_pan"], r["suite3_cut"], r["suite4_edit"]
        print(
            f"[{name}]\n"
            f"  S1 Static : CC@t1={s1['cc_t1']:.4f} CC@t5={s1['cc_t5']:.4f} CC@t10={s1['cc_t10']:.4f} Δ={s1['delta_t1_t10']:+.4f} clar@t10={s1['clarity_t10']:.4f}\n"
            f"  S2 Pan    : CC@t1={s2['pan_cc_t1']:.4f} mean={s2['pan_cc_mean']:.4f} min={s2['pan_cc_min']:.4f} late={s2['pan_cc_late']:.4f} clar={s2['pan_clarity_mean']:.4f}\n"
            f"  S3 Cut    : freshB={s3['fresh_B_t1_cc']:.4f} cut@t5={s3['cut_t5_cc']:.4f} cut@t6={s3['cut_t6_cc']:.4f} drop={s3['secondary_drop']:+.4f} clar={s3['pre_cut_clarity']:.4f}->{s3['post_cut_clarity']:.4f}\n"
            f"  S4 Edit   : ratio={s4['mean_surprise_ratio']:.3f}x fix_ticks={s4['mean_ticks_to_fixate_edit']:.2f} hit<=2t={s4['hit_within_2_ticks_rate']:.3f} postCC={s4['post_edit_cc']:.4f}"
        )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v4-ckpt", default=str(DEFAULT_V4_CKPT))
    parser.add_argument("--v5-ckpt", default="")
    parser.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    parser.add_argument("--out-dir", default=str(DEFAULT_AB_DIR))
    parser.add_argument("--mode", default="zeroshot", choices=["zeroshot", "full"])
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cache = json.loads((Path(args.cache_dir) / "index.json").read_text(encoding="utf-8"))
    blind_entries = cache["blind"] + [e for e in cache.get("extra_eval", []) if "media_" in e["name"]]
    samples = [_load_sample(e) for e in blind_entries]
    print(f"[ab] Loaded {len(samples)} Blind samples on {device}", flush=True)

    results: dict[str, dict[str, Any]] = {}

    # 1) Baseline: v4 residual-first
    raw_v4 = torch.load(args.v4_ckpt, map_location="cpu", weights_only=False)
    m_v4 = build_stream_v4_net("b2_balanced", pretrained=False).to(device)
    m_v4.load_state_dict(raw_v4["model"], strict=True)
    print("[ab] Running v4_residual_first ...", flush=True)
    results["v4_residual_first"] = run_all_4_suites(m_v4, False, samples, device)
    del m_v4

    # 2) Zero-shot order flip: v5 perceive-first with exact v4 weights
    m_v5z = build_stream_v5_net("b2_balanced", pretrained=False).to(device)
    mig = migrate_v4_to_v5(m_v5z, args.v4_ckpt)
    m_v5z = m_v5z.to(device)
    print(f"[ab] Running v5_zeroshot (migrated {mig['loaded_keys']}/{mig['total_v5_keys']} keys) ...", flush=True)
    results["v5_zeroshot"] = run_all_4_suites(m_v5z, True, samples, device)
    del m_v5z

    # 3) Optional retrained v5 checkpoint
    if args.v5_ckpt and Path(args.v5_ckpt).is_file():
        raw_v5 = torch.load(args.v5_ckpt, map_location="cpu", weights_only=False)
        m_v5r = build_stream_v5_net("b2_balanced", pretrained=False).to(device)
        m_v5r.load_state_dict(raw_v5["model"], strict=True)
        print(f"[ab] Running v5_retrained from {args.v5_ckpt} ...", flush=True)
        results["v5_retrained"] = run_all_4_suites(m_v5r, True, samples, device)
        del m_v5r

    _print_table(results)

    out_name = "full_ab.json" if "v5_retrained" in results else "zeroshot_ab.json"
    (out_dir / out_name).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    chart_p = out_dir / "perceive_first_ab_comparison.png"
    render_ab_chart(results, chart_p)
    print(f"[ab] Saved {out_dir / out_name} and {chart_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

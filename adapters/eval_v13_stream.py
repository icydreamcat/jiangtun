"""3-Suite Hard Verification & Pareto Bandwidth Evaluator for Jiangtun-Stream v13.

Evaluates one or more trained `stream_v4` tiers (`b1_narrow`, `b2_balanced`, `b3_wide`):
  - Suite 1 (Complexity Divergence): Simple 2-3 obj layouts (16) vs Golden Blind 16
    (15 complex blind + Blacksteel) + Haruka Arm A & B. Measures CC(t) at
    t = 1..12, `ΔCC(t1->t10)`, and ticks-to-90%-convergence!
  - Suite 2 (Dynamic Bandwidth Cap): 12-tick continuous streams under `Static`,
    `Slow Pan`, and `Rapid Cut (every 2 ticks)`. Measures `clarity (precision)`
    and verifies global cuts trigger genuine bandwidth erosion!
  - Suite 3 (Local 5-12% Edit Memory Retention): 6 static ticks -> inject sharp
    badge at tick 6 -> 6 more ticks. Measures `surprise_ratio (edit / unedited)`
    and `ticks_to_fixate_edit`!
  - ONNX Runtime CPU Latency (`ms/tick`, FP32 & INT8) and model size (`MB`).
  - Renders `v13_stream_curves_and_saccades.png`, `v13_dynamic_and_local_edit.png`,
    and `v13_bandwidth_pareto.png`.
"""

from __future__ import annotations

import argparse
import json
import random
import time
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
    _make_simple_layout,
    _pan_crop,
    _paste_diff,
    _prep_periph_tensors,
)
from jiangtun.fovea_model import crop_fovea_pil, make_luma_256_np
from jiangtun.stream_v4 import (
    STREAM_SAL_GRID,
    build_stream_v4_net,
    get_stream_tier,
    paste_stream_fovea_np,
    select_next_stream_saccade_np,
)
from jiangtun.v2_model import letterbox_rgb_pil, unletterbox_saliency_np


def _load_font(size: int) -> Any:
    for p in ("C:/Windows/Fonts/msyhbd.ttc", "C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/arial.ttf"):
        if Path(p).is_file():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def _heatmap_overlay(base_rgb: Image.Image, prob: np.ndarray, alpha: float = 0.55) -> Image.Image:
    w, h = base_rgb.size
    m = np.maximum(np.asarray(prob, dtype=np.float32), 0.0)
    mx = float(m.max())
    norm = (m / mx) if mx > 1e-8 else np.zeros_like(m)
    hm = np.asarray(Image.fromarray(np.clip(norm * 255.0, 0, 255).astype(np.uint8), mode="L").resize((w, h), Image.BILINEAR), dtype=np.float32) / 255.0
    r = np.clip(1.5 - np.abs(4.0 * hm - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * hm - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * hm - 1.0), 0.0, 1.0)
    cmap = np.stack([r, g, b], axis=-1) * 255.0
    base = np.asarray(base_rgb, dtype=np.float32)
    mask = (hm[..., None] ** 0.7) * alpha
    return Image.fromarray(np.clip(base * (1.0 - mask) + cmap * mask, 0, 255).astype(np.uint8), mode="RGB")


@torch.inference_mode()
def run_static_stream(model: Any, pil: Image.Image, target: np.ndarray, device: torch.device, n_ticks: int = 12) -> dict[str, Any]:
    cfg = model.cfg
    rgb_t, lum_t = _prep_periph_tensors(pil, cfg.periph_size, device)
    r_t = model.encode_retina(rgb_t, lum_t)
    state = model.init_state(1, device)
    prev_centers: list[tuple[float, float]] = []
    surp_np = np.zeros((STREAM_SAL_GRID, STREAM_SAL_GRID), dtype=np.float32)
    ccs, clars, snaps = [], [], {}

    for t in range(n_ticks):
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
        ccs.append(pearson_cc(sal_u, target))
        clars.append(float(out["clarity"].item()))
        if t in (0, 2, 4, 9, 11):
            snaps[t + 1] = sal_u

    mx_cc = max(ccs)
    conv_tick = next((i + 1 for i, c in enumerate(ccs) if c >= 0.90 * mx_cc), n_ticks)
    return {"ccs": ccs, "clars": clars, "conv_tick": conv_tick, "hops": prev_centers, "snaps": snaps}


@torch.inference_mode()
def run_dynamic_suite(model: Any, samples: list[tuple[Image.Image, np.ndarray, np.ndarray, np.ndarray]], device: torch.device) -> dict[str, Any]:
    cfg = model.cfg
    modes = ("static", "slow_pan", "rapid_cut")
    curves: dict[str, list[list[float]]] = {m: [] for m in modes}
    surp_curves: dict[str, list[list[float]]] = {m: [] for m in modes}

    for idx in range(min(12, len(samples))):
        pil_a = samples[idx][0]
        pil_b = samples[(idx + 1) % len(samples)][0]
        for mode in modes:
            state = model.init_state(1, device)
            prev_centers: list[tuple[float, float]] = []
            surp_np = np.zeros((STREAM_SAL_GRID, STREAM_SAL_GRID), dtype=np.float32)
            _, prev_lum = _prep_periph_tensors(pil_a, cfg.periph_size, device)
            cl_seq, sp_seq = [], []
            for t in range(12):
                if mode == "static":
                    cur = pil_a
                elif mode == "slow_pan":
                    cur = _pan_crop(pil_a, 0.015 * t, 0.0)
                else:
                    cur = pil_a if (t % 2 == 0) else pil_b
                rgb_t, lum_t = _prep_periph_tensors(cur, cfg.periph_size, device)
                r_t = model.encode_retina(rgb_t, prev_lum)
                prev_lum = lum_t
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
                cl_seq.append(float(out["clarity"].item()))
                sp_seq.append(float(out["surprise"].mean().item()))
            curves[mode].append(cl_seq)
            surp_curves[mode].append(sp_seq)

    return {
        "clarity_curves": {m: [round(float(x), 4) for x in np.mean(curves[m], axis=0)] for m in modes},
        "surprise_curves": {m: [round(float(x), 4) for x in np.mean(surp_curves[m], axis=0)] for m in modes},
        "static_late_clarity": round(float(np.mean([c[-1] for c in curves["static"]])), 4),
        "pan_late_clarity": round(float(np.mean([c[-1] for c in curves["slow_pan"]])), 4),
        "cut_late_clarity": round(float(np.mean([c[-1] for c in curves["rapid_cut"]])), 4),
    }


@torch.inference_mode()
def run_local_edit_suite(model: Any, samples: list[tuple[Image.Image, np.ndarray, np.ndarray, np.ndarray]], device: torch.device) -> dict[str, Any]:
    cfg = model.cfg
    rng = random.Random(42)
    ratios = []
    fix_ticks = []
    example: dict[str, Any] = {}

    for idx in range(min(12, len(samples))):
        pil = samples[idx][0]
        edited, (ex0, ey0, ex1, ey1) = _inject_local_edit(pil, rng)
        rgb0, lum0 = _prep_periph_tensors(pil, cfg.periph_size, device)
        rgb1, lum1 = _prep_periph_tensors(edited, cfg.periph_size, device)
        state = model.init_state(1, device)
        prev_centers: list[tuple[float, float]] = []
        surp_np = np.zeros((STREAM_SAL_GRID, STREAM_SAL_GRID), dtype=np.float32)
        prev_lum = lum0
        found_tick = None

        for t in range(12):
            cur = pil if t < 6 else edited
            c_rgb, c_lum = (rgb0, lum0) if t < 6 else (rgb1, lum1)
            r_t = model.encode_retina(c_rgb, prev_lum)
            prev_lum = c_lum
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
                g = s_u.shape[0]
                ix0, ix1 = max(0, int(ex0 * g)), min(g, max(1, int(np.ceil(ex1 * g))))
                iy0, iy1 = max(0, int(ey0 * g)), min(g, max(1, int(np.ceil(ey1 * g))))
                m_box = np.zeros_like(s_u, dtype=bool)
                m_box[iy0:iy1, ix0:ix1] = True
                edit_s = float(s_u[m_box].mean()) if m_box.any() else 0.0
                other_s = float(s_u[~m_box].mean()) if (~m_box).any() else 1e-6
                ratios.append(edit_s / max(1e-6, other_s))
                if idx == 0:
                    example = {"base": pil, "edited": edited, "surp_t6": s_u, "box": (ex0, ey0, ex1, ey1)}

        fix_ticks.append(found_tick if found_tick is not None else 7)

    return {
        "mean_surprise_ratio": round(float(np.mean(ratios)), 3),
        "mean_ticks_to_fixate_edit": round(float(np.mean(fix_ticks)), 2),
        "hit_within_2_ticks_rate": round(float(np.mean([1.0 if f <= 2 else 0.0 for f in fix_ticks])), 3),
        "_example": example,
    }


def benchmark_onnx_cpu(onnx_dir: Path, tier: str, n_iters: int = 20) -> dict[str, Any]:
    import onnxruntime as ort

    cfg = get_stream_tier(tier)
    out: dict[str, Any] = {}
    for prec, suffix in (("fp32", ""), ("int8", "-int8")):
        p_ret = onnx_dir / f"jiangtun-stream-retina{suffix}.onnx"
        p_pat = onnx_dir / f"jiangtun-stream-patch{suffix}.onnx"
        p_tick = onnx_dir / f"jiangtun-stream-tick{suffix}.onnx"
        if not (p_ret.is_file() and p_pat.is_file() and p_tick.is_file()):
            continue
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        s_ret = ort.InferenceSession(str(p_ret), opts, providers=["CPUExecutionProvider"])
        s_pat = ort.InferenceSession(str(p_pat), opts, providers=["CPUExecutionProvider"])
        s_tick = ort.InferenceSession(str(p_tick), opts, providers=["CPUExecutionProvider"])

        rgb = np.zeros((1, 3, cfg.periph_size, cfg.periph_size), dtype=np.float32)
        lum = np.zeros((1, 1, cfg.periph_size, cfg.periph_size), dtype=np.float32)
        fov = np.zeros((1, 3, cfg.patch_size, cfg.patch_size), dtype=np.float32)
        g = STREAM_SAL_GRID
        h_in = np.zeros((1, cfg.cortex_dim, g, g), dtype=np.float32)
        p_in = np.zeros((1, 1, g, g), dtype=np.float32)
        rp_in = np.zeros((1, 96, g, g), dtype=np.float32)
        r_pred = np.zeros((1, cfg.ret_dim, g, g), dtype=np.float32)
        v_in = np.zeros((1, 1, g, g), dtype=np.float32)
        ps_in = np.full((1, 1, g, g), 1.0 / (g * g), dtype=np.float32)
        m_in = np.zeros((1, 1, g, g), dtype=np.float32)

        # Warmup
        (r_t,) = s_ret.run(None, {"rgb_80": rgb, "prev_luma_80": lum})
        (ff,) = s_pat.run(None, {"fov_rgb": fov})
        s_tick.run(None, {"r_t": r_t, "f_fov_canvas": rp_in, "fov_mask": m_in, "h_in": h_in, "precision_in": p_in, "r_pred_in": r_pred, "visited_in": v_in, "prev_sal": ps_in})

        t0 = time.perf_counter()
        for _ in range(n_iters):
            (r_t,) = s_ret.run(None, {"rgb_80": rgb, "prev_luma_80": lum})
            (ff,) = s_pat.run(None, {"fov_rgb": fov})
            c_np, m_np = paste_stream_fovea_np(ff, [(0.3, 0.3, 0.56, 0.56)], grid=g)
            s_tick.run(None, {"r_t": r_t, "f_fov_canvas": c_np, "fov_mask": m_np, "h_in": h_in, "precision_in": p_in, "r_pred_in": r_pred, "visited_in": v_in, "prev_sal": ps_in})
        ms = (time.perf_counter() - t0) * 1000.0 / n_iters
        mb = (p_ret.stat().st_size + p_pat.stat().st_size + p_tick.stat().st_size) / (1024 * 1024)
        out[prec] = {"ms_per_tick": round(ms, 2), "total_mb": round(mb, 2)}
    return out


def _draw_line_chart(
    canvas: Image.Image,
    box: tuple[int, int, int, int],
    title: str,
    series: list[tuple[str, list[float], tuple[int, int, int]]],
    y_min: float | None = None,
    y_max: float | None = None,
) -> None:
    d = ImageDraw.Draw(canvas)
    x0, y0, x1, y1 = box
    d.rounded_rectangle([x0, y0, x1, y1], radius=8, fill=(20, 27, 41), outline=(46, 58, 82), width=1)
    ft = _load_font(16); fs = _load_font(12)
    d.text((x0 + 14, y0 + 10), title, fill=(244, 236, 226), font=ft)

    px0, py0, px1, py1 = x0 + 52, y0 + 42, x1 - 18, y1 - 38
    pw, ph = max(1, px1 - px0), max(1, py1 - py0)
    vals = [v for _, s, _ in series for v in s]
    lo = y_min if y_min is not None else (min(vals) - 0.05 * max(1e-4, max(vals) - min(vals)))
    hi = y_max if y_max is not None else (max(vals) + 0.08 * max(1e-4, max(vals) - min(vals)))
    if hi <= lo + 1e-6:
        hi = lo + 1.0

    for k in range(5):
        fy = k / 4.0
        gy = int(py0 + fy * ph)
        d.line([(px0, gy), (px1, gy)], fill=(38, 48, 68), width=1)
        val = hi - fy * (hi - lo)
        d.text((x0 + 6, gy - 7), f"{val:.2f}", fill=(160, 174, 192), font=fs)

    for label, s, col in series:
        n = len(s)
        pts = []
        for i, v in enumerate(s):
            fx = i / max(1, n - 1)
            fy = (hi - v) / (hi - lo)
            pts.append((px0 + fx * pw, py0 + fy * ph))
        for i in range(len(pts) - 1):
            d.line([pts[i], pts[i + 1]], fill=col, width=3)
        for px, py in pts:
            d.ellipse([px - 4, py - 4, px + 4, py + 4], fill=col)

    lx = x0 + 14
    ly = y1 - 24
    for label, _, col in series:
        d.rectangle([lx, ly + 3, lx + 12, ly + 11], fill=col)
        d.text((lx + 16, ly), label, fill=(210, 220, 232), font=fs)
        lx += int(max(95, len(label) * 7.2 + 28))


def _draw_bar_chart(
    canvas: Image.Image,
    box: tuple[int, int, int, int],
    title: str,
    labels: list[str],
    groups: list[tuple[str, list[float], tuple[int, int, int]]],
) -> None:
    d = ImageDraw.Draw(canvas)
    x0, y0, x1, y1 = box
    d.rounded_rectangle([x0, y0, x1, y1], radius=8, fill=(20, 27, 41), outline=(46, 58, 82), width=1)
    ft = _load_font(16); fs = _load_font(12)
    d.text((x0 + 14, y0 + 10), title, fill=(244, 236, 226), font=ft)

    px0, py0, px1, py1 = x0 + 52, y0 + 44, x1 - 18, y1 - 52
    pw, ph = max(1, px1 - px0), max(1, py1 - py0)
    hi = max([v for _, vs, _ in groups for v in vs] + [0.01]) * 1.18
    for k in range(5):
        fy = k / 4.0
        gy = int(py0 + fy * ph)
        d.line([(px0, gy), (px1, gy)], fill=(38, 48, 68), width=1)
        d.text((x0 + 6, gy - 7), f"{hi * (1 - fy):.2f}", fill=(160, 174, 192), font=fs)

    n = max(1, len(labels))
    m = max(1, len(groups))
    gw = pw / n
    bw = (gw * 0.72) / m
    for i, lbl in enumerate(labels):
        cx = px0 + (i + 0.5) * gw
        for j, (_, vs, col) in enumerate(groups):
            v = vs[i]
            bh = (v / hi) * ph
            bx0 = cx - (m * bw) / 2 + j * bw
            bx1 = bx0 + bw - 3
            by0 = py1 - bh
            d.rectangle([bx0, by0, bx1, py1], fill=col)
            d.text((bx0 + 2, by0 - 15), f"{v:.2f}" if hi < 5 else f"{v:.1f}", fill=(225, 232, 240), font=fs)
        d.text((cx - len(lbl) * 3.5, py1 + 6), lbl, fill=(210, 220, 232), font=fs)

    lx = x0 + 14
    ly = y1 - 24
    for name, _, col in groups:
        d.rectangle([lx, ly + 3, lx + 12, ly + 11], fill=col)
        d.text((lx + 16, ly), name, fill=(210, 220, 232), font=fs)
        lx += int(max(100, len(name) * 7.5 + 30))


def render_curves_and_saccades(rep: dict[str, Any], bs_pil: Image.Image, bs_res: dict[str, Any], out_path: Path) -> None:
    cw, ch = 460, 320
    pad = 20
    sheet = Image.new("RGB", (cw * 3 + pad * 4, ch + 400 + pad * 3), (14, 19, 30))
    d = ImageDraw.Draw(sheet)
    ft = _load_font(16)

    _draw_line_chart(
        sheet, (pad, pad, pad + cw, pad + ch),
        f"{rep['tier']} · Complexity Divergence CC(t)",
        [
            (f"Simple ({rep['suite1']['simple_conv_tick']:.1f}t)", rep["suite1"]["simple_cc_curve"], (82, 209, 160)),
            (f"Complex16 ({rep['suite1']['complex_conv_tick']:.1f}t)", rep["suite1"]["complex_cc_curve"], (242, 139, 80)),
        ],
    )
    _draw_line_chart(
        sheet, (pad * 2 + cw, pad, pad * 2 + cw * 2, pad + ch),
        "Dynamic Bandwidth Cap: Clarity(t)",
        [
            ("Static", rep["suite2"]["clarity_curves"]["static"], (82, 209, 160)),
            ("SlowPan", rep["suite2"]["clarity_curves"]["slow_pan"], (229, 180, 83)),
            ("RapidCut", rep["suite2"]["clarity_curves"]["rapid_cut"], (240, 86, 74)),
        ],
    )
    _draw_line_chart(
        sheet, (pad * 3 + cw * 2, pad, pad * 3 + cw * 3, pad + ch),
        "Predictive Coding Surprise(t)",
        [
            ("Static", rep["suite2"]["surprise_curves"]["static"], (82, 209, 160)),
            ("SlowPan", rep["suite2"]["surprise_curves"]["slow_pan"], (229, 180, 83)),
            ("RapidCut", rep["suite2"]["surprise_curves"]["rapid_cut"], (240, 86, 74)),
        ],
    )

    y_img = pad * 2 + ch + 30
    for ci, tk in enumerate((1, 5, 12)):
        ov = _heatmap_overlay(bs_pil.resize((360, 360), Image.LANCZOS), bs_res["snaps"][tk])
        od = ImageDraw.Draw(ov)
        pts = [(x * 360, y * 360) for x, y in bs_res["hops"][:tk]]
        for j in range(len(pts) - 1):
            od.line([pts[j], pts[j + 1]], fill=(255, 255, 255), width=2)
        for j, (px, py) in enumerate(pts):
            r = 8
            od.ellipse([px - r, py - r, px + r, py + r], fill=(20, 28, 48), outline=(255, 230, 120), width=2)
        x0 = pad + ci * (cw + pad) + (cw - 360) // 2
        d.text((x0, y_img - 26), f"Blacksteel @ tick {tk}  (CC={bs_res['ccs'][tk - 1]:.3f})", fill=(244, 236, 226), font=ft)
        sheet.paste(ov, (x0, y_img))

    sheet.save(out_path)


def render_local_edit_sheet(ex: dict[str, Any], metrics: dict[str, Any], out_path: Path) -> None:
    if not ex:
        return
    cw, ch = 380, 480
    sheet = Image.new("RGB", (cw * 3 + 48, ch + 80), (14, 19, 30))
    d = ImageDraw.Draw(sheet)
    ft = _load_font(18); fs = _load_font(14)
    d.text((16, 12), f"Local 5-12% Edit Surprise Test  |  ratio={metrics['mean_surprise_ratio']:.2f}x  |  fixate={metrics['mean_ticks_to_fixate_edit']:.2f}t", fill=(244, 236, 226), font=ft)
    base = ex["base"].resize((cw, ch), Image.LANCZOS)
    edited = ex["edited"].resize((cw, ch), Image.LANCZOS)
    ov = _heatmap_overlay(edited, ex["surp_t6"], alpha=0.65)
    for i, (im, lbl) in enumerate([(base, "Before Edit (t=0..5)"), (edited, "Injected Edit (t=6)"), (ov, "Predictive Surprise |r_t - r_pred|")]):
        x0 = 16 + i * (cw + 8)
        sheet.paste(im, (x0, 52))
        d.text((x0 + 8, 56), lbl, fill=(255, 240, 210), font=fs)
    sheet.save(out_path)


def render_pareto_sheet(all_reps: list[dict[str, Any]], out_path: Path) -> None:
    cw, ch = 460, 340
    pad = 20
    sheet = Image.new("RGB", (cw * 3 + pad * 4, ch + pad * 2), (14, 19, 30))
    names = [r["tier"] for r in all_reps]
    lat_fp32 = [r["onnx_bench"].get("fp32", {}).get("ms_per_tick", 0.0) for r in all_reps]
    lat_int8 = [r["onnx_bench"].get("int8", {}).get("ms_per_tick", 0.0) for r in all_reps]
    cc10 = [r["suite1"]["complex_cc_t10"] for r in all_reps]
    dcc = [r["suite1"]["complex_delta_t1_t10"] for r in all_reps]
    st_cl = [r["suite2"]["static_late_clarity"] for r in all_reps]
    cut_cl = [r["suite2"]["cut_late_clarity"] for r in all_reps]

    _draw_bar_chart(sheet, (pad, pad, pad + cw, pad + ch), "CPU Latency per Tick (ms)", names, [("FP32", lat_fp32, (90, 156, 248)), ("INT8", lat_int8, (82, 209, 160))])
    _draw_bar_chart(sheet, (pad * 2 + cw, pad, pad * 2 + cw * 2, pad + ch), "Blind16 Quality & ΔCC(t1→t10)", names, [("CC@t10", cc10, (242, 139, 80)), ("ΔCC", dcc, (229, 180, 83))])
    _draw_bar_chart(sheet, (pad * 3 + cw * 2, pad, pad * 3 + cw * 3, pad + ch), "Dynamic Bandwidth Clarity", names, [("Static", st_cl, (82, 209, 160)), ("RapidCut", cut_cl, (240, 86, 74))])
    sheet.save(out_path)


def eval_one_tier(tier: str, cache: dict[str, Any], run_dir: Path, device: torch.device) -> dict[str, Any]:
    ckpt_p = run_dir / "best_stream.pt"
    ckpt = torch.load(str(ckpt_p), map_location="cpu", weights_only=False)
    model = build_stream_v4_net(tier, pretrained=False).to(device).eval()
    model.load_state_dict(ckpt["model"], strict=True)

    blind_entries = cache["blind"] + [e for e in cache.get("extra_eval", []) if "media_" in e["name"]]
    complex_samples = [_load_sample(e) for e in blind_entries]
    simple_samples = [_make_simple_layout(9000 + i) for i in range(16)]

    c_curves, c_conv = [], []
    s_curves, s_conv = [], []
    bs_res = None
    bs_pil = None

    for e, (pil, h1, h3, h7) in zip(blind_entries, complex_samples):
        r = run_static_stream(model, pil, h7, device, n_ticks=12)
        c_curves.append(r["ccs"])
        c_conv.append(r["conv_tick"])
        if "media_" in e["name"]:
            bs_res, bs_pil = r, pil

    for pil, h1, h3, h7 in simple_samples:
        r = run_static_stream(model, pil, h7, device, n_ticks=12)
        s_curves.append(r["ccs"])
        s_conv.append(r["conv_tick"])

    c_mean = [round(float(x), 4) for x in np.mean(c_curves, axis=0)]
    s_mean = [round(float(x), 4) for x in np.mean(s_curves, axis=0)]

    s2 = run_dynamic_suite(model, complex_samples, device)
    s3 = run_local_edit_suite(model, complex_samples, device)
    ex = s3.pop("_example", {})
    onnx_bench = benchmark_onnx_cpu(run_dir / "onnx", tier)

    rep = {
        "tier": tier,
        "params": sum(p.numel() for p in model.parameters()),
        "suite1": {
            "complex_cc_curve": c_mean,
            "simple_cc_curve": s_mean,
            "complex_cc_t1": c_mean[0],
            "complex_cc_t5": c_mean[4],
            "complex_cc_t10": c_mean[9],
            "complex_delta_t1_t10": round(c_mean[9] - c_mean[0], 4),
            "simple_conv_tick": round(float(np.mean(s_conv)), 2),
            "complex_conv_tick": round(float(np.mean(c_conv)), 2),
        },
        "suite2": s2,
        "suite3": s3,
        "onnx_bench": onnx_bench,
    }
    (run_dir / "eval_v13_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")

    if bs_pil is not None and bs_res is not None:
        render_curves_and_saccades(rep, bs_pil, bs_res, run_dir / "v13_stream_curves_and_saccades.png")
    render_local_edit_sheet(ex, s3, run_dir / "v13_dynamic_and_local_edit.png")
    print(f"[eval] {tier}: CC@t1={c_mean[0]:.4f}->t10={c_mean[9]:.4f} (Δ={c_mean[9]-c_mean[0]:+.4f}) "
          f"conv S={rep['suite1']['simple_conv_tick']}t C={rep['suite1']['complex_conv_tick']}t "
          f"clar static={s2['static_late_clarity']:.3f} cut={s2['cut_late_clarity']:.3f} "
          f"edit_ratio={s3['mean_surprise_ratio']:.2f}x onnx={onnx_bench}", flush=True)
    return rep


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tiers", default="b2_balanced")
    parser.add_argument("--cache-dir", default=str(DEFAULT_OUT_ROOT / "teacher_cache"))
    args = parser.parse_args()

    cache = json.loads((Path(args.cache_dir) / "index.json").read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tiers = [t.strip() for t in args.tiers.split(",") if t.strip()]
    reps = [eval_one_tier(t, cache, DEFAULT_OUT_ROOT / t, device) for t in tiers]
    if len(reps) > 1:
        render_pareto_sheet(reps, DEFAULT_OUT_ROOT / "v13_bandwidth_pareto.png")
    (DEFAULT_OUT_ROOT / "pareto_summary.json").write_text(json.dumps(reps, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

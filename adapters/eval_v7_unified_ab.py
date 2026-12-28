"""5-Suite 4-Model Head-to-Head Evaluation: v4 vs v5 vs v6 vs v7_unified.

Uses the REPAIRED True-GT Pan cache for Suite 2 (no cropped-centerbias bug!),
adds directional trend alignment (`flow_cos`) for v7 on both static & pan,
and benchmarks v7's true 2-thread CPU pipeline throughput.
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
from PIL import Image, ImageDraw, ImageFont

from adapters.eval_perceive_first_ab import DEFAULT_AB_DIR, DEFAULT_CACHE_DIR, DEFAULT_V4_CKPT
from adapters.eval_v6_pipelined_ab import DEFAULT_V5_CKPT, DEFAULT_V6_CKPT, _load_font, run_v4v5_bili
from adapters.saliency_teacher import normalize_prob_map, pearson_cc
from adapters.train_v13_stream import _inject_local_edit, _load_sample, _paste_diff, _prep_periph_tensors
from adapters.train_v6_pipelined import DEFAULT_BILI_CACHE, _load_bili_clip, _pipe_step
from adapters.train_v7_unified import (
    DEFAULT_PAN_CACHE,
    DEFAULT_V15_DIR,
    _compute_static_flow_teacher,
    _load_pan_clip,
    _v7_step,
)
from jiangtun.fovea_model import crop_fovea_pil
from jiangtun.stream_v4 import STREAM_SAL_GRID, build_stream_v4_net, select_next_stream_saccade_np
from jiangtun.stream_v5 import build_stream_v5_net
from jiangtun.stream_v6 import V6_RET_SIZE, build_stream_v6_net, make_empty_feedback
from jiangtun.stream_v7_unified import (
    V7_RET_SIZE,
    PipelinedUnifiedRuntime,
    build_stream_v7_net,
    make_empty_field_feedback,
)
from jiangtun.v2_model import unletterbox_saliency_np

DEFAULT_V7_CKPT = DEFAULT_V15_DIR / "best_v7_unified.pt"


@torch.inference_mode()
def run_v4v5_true_pan(model: Any, is_v5: bool, pan_blind: list[tuple[list[tuple[Image.Image, np.ndarray]], float, float]], device: torch.device) -> dict[str, Any]:
    cfg = model.cfg
    g = STREAM_SAL_GRID
    p_ccs, p_clars = [], []
    for frames, _, _ in pan_blind:
        state = model.init_state(1, device)
        pc: list[tuple[float, float]] = []
        surp_np = np.zeros((g, g), dtype=np.float32)
        _, prev_lum = _prep_periph_tensors(frames[0][0], cfg.periph_size, device)
        cs, cls = [], []
        for t, (pil, gt_s) in enumerate(frames):
            rgb_t, lum_t = _prep_periph_tensors(pil, cfg.periph_size, device)
            r_t = model.encode_retina_spatial(rgb_t) if is_v5 else model.encode_retina(rgb_t, prev_lum)
            prev_lum = lum_t
            cx_cy, crop_orig, crop_lb = select_next_stream_saccade_np(
                state["sal"][0, 0].cpu().numpy(), state["precision"][0, 0].cpu().numpy(), surp_np, state["visited"][0, 0].cpu().numpy(),
                pil.size, periph_size=cfg.periph_size, crop_frac=cfg.crop_frac, prev_centers_orig=pc,
            )
            pc.append(cx_cy)
            patch = crop_fovea_pil(pil, crop_orig, out_size=cfg.patch_size)
            p_arr = (np.asarray(patch, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
            f_fov = model.encode_fovea(torch.from_numpy(p_arr).to(device))
            canvas, mask = _paste_diff(f_fov, crop_lb, device)
            out, state = model.step_tick(r_t, canvas, mask, state)
            surp_np = out["surprise"][0, 0].cpu().numpy()
            su = unletterbox_saliency_np(out["sal_probs"][0, 0].cpu().numpy(), pil.size, size=cfg.periph_size)
            cs.append(pearson_cc(su, gt_s))
            cls.append(float(out["clarity"].item()))
        p_ccs.append(cs); p_clars.append(cls)
    c = [round(float(x), 4) for x in np.mean(p_ccs, axis=0)]
    return {"cc_curve": c, "pan_cc_mean": round(float(np.mean(c)), 4), "pan_cc_min": round(float(np.min(c)), 4), "pan_cc_late": round(float(np.mean(c[7:])), 4), "pan_clarity_mean": round(float(np.mean(p_clars)), 4), "pan_flow_cos": None}


@torch.inference_mode()
def run_v6_true_pan(model: Any, pan_blind: list[tuple[list[tuple[Image.Image, np.ndarray]], float, float]], device: torch.device) -> dict[str, Any]:
    g = STREAM_SAL_GRID
    p_ccs, p_clars = [], []
    for frames, _, _ in pan_blind:
        es, bs, fb = model.init_eye_state(1, device), model.init_brain_state(1, device), make_empty_feedback(g)
        pc: list[tuple[float, float]] = []
        cs, cls = [], []
        for t, (pil, gt_s) in enumerate(frames):
            _, bo, es, bs, fb = _pipe_step(model, pil, es, bs, fb, pc, device, t)
            su = unletterbox_saliency_np(bo["sal_probs"][0, 0].cpu().numpy(), pil.size, size=V6_RET_SIZE)
            cs.append(pearson_cc(su, gt_s))
            cls.append(float(bo["clarity"].item()))
        p_ccs.append(cs); p_clars.append(cls)
    c = [round(float(x), 4) for x in np.mean(p_ccs, axis=0)]
    return {"cc_curve": c, "pan_cc_mean": round(float(np.mean(c)), 4), "pan_cc_min": round(float(np.min(c)), 4), "pan_cc_late": round(float(np.mean(c[7:])), 4), "pan_clarity_mean": round(float(np.mean(p_clars)), 4), "pan_flow_cos": None}


@torch.inference_mode()
def run_v7_all_5_suites(
    model: Any,
    static_samples: list[tuple[Image.Image, np.ndarray, np.ndarray, np.ndarray]],
    pan_blind: list[tuple[list[tuple[Image.Image, np.ndarray]], float, float]],
    bili_blind: list[list[tuple[Image.Image, np.ndarray, float]]],
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    g = STREAM_SAL_GRID

    # Suite 1: Static + static flow cosine
    s1_ccs, s1_clars, s1_fcos = [], [], []
    for pil, h1, _, h7 in static_samples:
        h = model.init_brain_state(1, device)
        fb = make_empty_field_feedback(g)
        cs, cls = [], []
        f_gt = _compute_static_flow_teacher(h1, h7, device)
        for t in range(12):
            out, h, fb, _, _ = _v7_step(model, pil, h, fb, device, t)
            su = unletterbox_saliency_np(out["sal_probs"][0, 0].cpu().numpy(), pil.size, size=V7_RET_SIZE)
            cs.append(pearson_cc(su, h7))
            cls.append(float(out["clarity"].item()))
            if t == 9:
                pf = out["flow_vec"]
                pm = pf.pow(2).sum(1, keepdim=True).sqrt()
                gm = f_gt.pow(2).sum(1, keepdim=True).sqrt()
                mask = (gm > 0.1).float()
                if mask.sum() > 1:
                    cos = ((pf * f_gt).sum(1, keepdim=True) / (pm * gm + 1e-6)).clamp(-1, 1)
                    s1_fcos.append(float((cos * mask).sum() / mask.sum()))
        s1_ccs.append(cs); s1_clars.append(cls)
    s1_c = [round(float(x), 4) for x in np.mean(s1_ccs, axis=0)]
    s1_cl = [round(float(x), 4) for x in np.mean(s1_clars, axis=0)]
    suite1 = {"cc_curve": s1_c, "clarity_curve": s1_cl, "cc_t1": s1_c[0], "cc_t5": s1_c[4], "cc_t10": s1_c[9], "delta_t1_t10": round(s1_c[9] - s1_c[0], 4), "clarity_t10": s1_cl[9], "static_flow_cos": round(float(np.mean(s1_fcos)), 4) if s1_fcos else 0.0}

    # Suite 2: True-GT Smooth Camera Pan + dynamic flow cosine
    s2_ccs, s2_clars, s2_fcos = [], [], []
    for frames, vx, vy in pan_blind:
        h = model.init_brain_state(1, device)
        fb = make_empty_field_feedback(g)
        cs, cls = [], []
        for t, (pil, gt_s) in enumerate(frames):
            out, h, fb, _, _ = _v7_step(model, pil, h, fb, device, t)
            su = unletterbox_saliency_np(out["sal_probs"][0, 0].cpu().numpy(), pil.size, size=V7_RET_SIZE)
            cs.append(pearson_cc(su, gt_s))
            cls.append(float(out["clarity"].item()))
            if t >= 1:
                fv = out["flow_vec"][0].mean(dim=(1, 2)).cpu().numpy()
                mag = max(1e-6, math.hypot(float(fv[0]), float(fv[1])))
                s2_fcos.append((float(fv[0]) * vx + float(fv[1]) * vy) / mag)
        s2_ccs.append(cs); s2_clars.append(cls)
    s2_c = [round(float(x), 4) for x in np.mean(s2_ccs, axis=0)]
    suite2 = {"cc_curve": s2_c, "pan_cc_mean": round(float(np.mean(s2_c)), 4), "pan_cc_min": round(float(np.min(s2_c)), 4), "pan_cc_late": round(float(np.mean(s2_c[7:])), 4), "pan_clarity_mean": round(float(np.mean(s2_clars)), 4), "pan_flow_cos": round(float(np.mean(s2_fcos)), 4)}

    # Suite 3: Abrupt Cut
    n_pairs = min(12, len(static_samples))
    s3_ccs, s3_clars, s3_fresh = [], [], []
    for i in range(n_pairs):
        pil_a, _, _, h7_a = static_samples[i]
        pil_b, _, _, h7_b = static_samples[(i + 1) % len(static_samples)]
        out0, _, _, _, _ = _v7_step(model, pil_b, model.init_brain_state(1, device), make_empty_field_feedback(g), device, 0)
        s3_fresh.append(pearson_cc(unletterbox_saliency_np(out0["sal_probs"][0, 0].cpu().numpy(), pil_b.size, size=V7_RET_SIZE), h7_b))

        h, fb = model.init_brain_state(1, device), make_empty_field_feedback(g)
        cs, cls = [], []
        for t in range(12):
            cur, gt_c = (pil_a, h7_a) if t < 5 else (pil_b, h7_b)
            out, h, fb, _, _ = _v7_step(model, cur, h, fb, device, t)
            cs.append(pearson_cc(unletterbox_saliency_np(out["sal_probs"][0, 0].cpu().numpy(), cur.size, size=V7_RET_SIZE), gt_c))
            cls.append(float(out["clarity"].item()))
        s3_ccs.append(cs); s3_clars.append(cls)
    s3_c = [round(float(x), 4) for x in np.mean(s3_ccs, axis=0)]
    s3_cl = [round(float(x), 4) for x in np.mean(s3_clars, axis=0)]
    fb_m = round(float(np.mean(s3_fresh)), 4)
    suite3 = {"cc_curve": s3_c, "clarity_curve": s3_cl, "fresh_B_t1_cc": fb_m, "cut_t5_cc": s3_c[5], "secondary_drop": round(s3_c[5] - fb_m, 4), "pre_cut_clarity": s3_cl[4], "post_cut_clarity": s3_cl[5]}

    # Suite 4: Local Edit
    rng = random.Random(42)
    fix_ticks, post_ccs, drop_ratios = [], [], []
    yy, xx = np.mgrid[0:g, 0:g].astype(np.float32)
    xn, yn = (xx + 0.5) / g, (yy + 0.5) / g
    for i in range(min(12, len(static_samples))):
        pil, _, _, h7 = static_samples[i]
        edited, (ex0, ey0, ex1, ey1) = _inject_local_edit(pil, rng)
        ecx, ecy = 0.5 * (ex0 + ex1), 0.5 * (ey0 + ey1)
        eg = np.exp(-0.5 * (((xn - ecx) / 0.10) ** 2 + ((yn - ecy) / 0.10) ** 2)).astype(np.float32)
        h_ed = normalize_prob_map(0.65 * h7 + 0.35 * normalize_prob_map(eg))
        h, fb = model.init_brain_state(1, device), make_empty_field_feedback(g)
        found = None
        conf_pre = None
        last_cc = 0.0
        for t in range(12):
            cur = pil if t < 6 else edited
            out, h, fb, eye_g, _ = _v7_step(model, cur, h, fb, device, t)
            if t == 5:
                conf_pre = unletterbox_saliency_np(out["conf_map"][0, 0].cpu().numpy(), cur.size, size=V7_RET_SIZE)
            if t == 6 and conf_pre is not None:
                conf_post = unletterbox_saliency_np(out["conf_map"][0, 0].cpu().numpy(), cur.size, size=V7_RET_SIZE)
                drop = np.maximum(0.0, conf_pre - conf_post)
                gg = drop.shape[0]
                ix0, ix1 = max(0, int(ex0 * gg)), min(gg, max(1, int(np.ceil(ex1 * gg))))
                iy0, iy1 = max(0, int(ey0 * gg)), min(gg, max(1, int(np.ceil(ey1 * gg))))
                mb = np.zeros_like(drop, dtype=bool); mb[iy0:iy1, ix0:ix1] = True
                drop_ratios.append(float(drop[mb].mean()) / max(1e-6, float(drop[~mb].mean())))
            if t >= 6 and found is None:
                from jiangtun.stream_v7_unified import argmax_gaze_to_boxes_np
                (cx, cy), _, _ = argmax_gaze_to_boxes_np(eye_g[0, 0].cpu().numpy(), cur.size, ret_size=V7_RET_SIZE, crop_frac=model.cfg.crop_frac)
                if (ex0 - 0.10) <= cx <= (ex1 + 0.10) and (ey0 - 0.10) <= cy <= (ey1 + 0.10):
                    found = t - 5
            if t == 11:
                last_cc = pearson_cc(unletterbox_saliency_np(out["sal_probs"][0, 0].cpu().numpy(), cur.size, size=V7_RET_SIZE), h_ed)
        fix_ticks.append(found if found is not None else 7)
        post_ccs.append(last_cc)
    suite4 = {"conf_drop_ratio": round(float(np.mean(drop_ratios)), 3), "mean_ticks_to_fixate_edit": round(float(np.mean(fix_ticks)), 2), "hit_within_2_ticks_rate": round(float(np.mean([1.0 if f <= 2 else 0.0 for f in fix_ticks])), 3), "post_edit_cc": round(float(np.mean(post_ccs)), 4)}

    # Suite 5: Real Bilibili Blind Video
    b_ccs, b_clars, all_f = [], [], []
    for clip in bili_blind:
        h, fb = model.init_brain_state(1, device), make_empty_field_feedback(g)
        cs, cls = [], []
        for t, (pil, gt_s, mm) in enumerate(clip):
            out, h, fb, _, _ = _v7_step(model, pil, h, fb, device, t)
            cc = pearson_cc(unletterbox_saliency_np(out["sal_probs"][0, 0].cpu().numpy(), pil.size, size=V7_RET_SIZE), gt_s)
            cs.append(cc); cls.append(float(out["clarity"].item()))
            all_f.append((mm, cc))
        b_ccs.append(cs); b_clars.append(cls)
    all_f.sort(key=lambda x: x[0], reverse=True)
    top30 = all_f[: max(1, int(0.30 * len(all_f)))]
    bc = [round(float(x), 4) for x in np.mean(b_ccs, axis=0)]
    suite5 = {"cc_curve": bc, "bili_cc_mean": round(float(np.mean(bc)), 4), "bili_cc_min": round(float(np.min(bc)), 4), "bili_high_motion_cc": round(float(np.mean([c for _, c in top30])), 4), "bili_clarity_mean": round(float(np.mean(b_clars)), 4)}
    return {"suite1_static": suite1, "suite2_pan": suite2, "suite3_cut": suite3, "suite4_edit": suite4, "suite5_bili": suite5}


def bench_v7_cpu(model: Any, frames: list[Image.Image]) -> dict[str, float]:
    m_cpu = model.cpu().eval()
    with torch.inference_mode():
        h, fb = m_cpu.init_brain_state(1, "cpu"), make_empty_field_feedback(STREAM_SAL_GRID)
        _v7_step(m_cpu, frames[0], h, fb, "cpu", 0)
        t0 = time.perf_counter()
        h, fb = m_cpu.init_brain_state(1, "cpu"), make_empty_field_feedback(STREAM_SAL_GRID)
        for i, pil in enumerate(frames):
            _, h, fb, _, _ = _v7_step(m_cpu, pil, h, fb, "cpu", i)
        seq_ms = (time.perf_counter() - t0) * 1000.0 / len(frames)
    rt = PipelinedUnifiedRuntime(m_cpu, device="cpu", max_queue=2)
    _, pipe_ms = rt.run_stream(frames)
    return {"sequential_ms_per_frame": round(seq_ms, 2), "pipelined_2thread_ms_per_frame": round(pipe_ms, 2), "speedup": round(seq_ms / max(1e-3, pipe_ms), 2)}


def _draw_panel(canvas: Image.Image, box: tuple[int, int, int, int], title: str, series: list[tuple[str, list[float], tuple[int, int, int]]], vline: int | None = None) -> None:
    d = ImageDraw.Draw(canvas)
    x0, y0, x1, y1 = box
    d.rounded_rectangle([x0, y0, x1, y1], radius=8, fill=(20, 27, 41), outline=(46, 58, 82), width=1)
    d.text((x0 + 12, y0 + 9), title, fill=(244, 236, 226), font=_load_font(14))
    fs = _load_font(11)
    px0, py0, px1, py1 = x0 + 50, y0 + 36, x1 - 16, y1 - 34
    pw, ph = max(1, px1 - px0), max(1, py1 - py0)
    vals = [v for _, s, _ in series for v in s]
    lo = min(vals) - 0.06 * max(1e-4, max(vals) - min(vals))
    hi = max(vals) + 0.08 * max(1e-4, max(vals) - min(vals))
    if hi <= lo + 1e-6:
        hi = lo + 1.0
    for k in range(5):
        fy = k / 4.0
        gy = int(py0 + fy * ph)
        d.line([(px0, gy), (px1, gy)], fill=(38, 48, 68), width=1)
        d.text((x0 + 6, gy - 6), f"{hi - fy * (hi - lo):.3f}", fill=(160, 174, 192), font=fs)
    if vline is not None:
        vx = int(px0 + (vline / 11.0) * pw)
        for y in range(py0, py1, 8):
            d.line([(vx, y), (vx, min(py1, y + 4))], fill=(239, 68, 68), width=2)
    for _, s, col in series:
        n = len(s)
        pts = [(px0 + (i / max(1, n - 1)) * pw, py0 + ((hi - v) / (hi - lo)) * ph) for i, v in enumerate(s)]
        for i in range(len(pts) - 1):
            d.line([pts[i], pts[i + 1]], fill=col, width=3)
        for px, py in pts:
            d.ellipse([px - 3, py - 3, px + 3, py + 3], fill=col)
    lx = x0 + 12; ly = y1 - 22
    for label, _, col in series:
        d.rectangle([lx, ly + 3, lx + 11, ly + 10], fill=col)
        d.text((lx + 15, ly), label, fill=(216, 224, 236), font=fs)
        lx += int(max(72, len(label) * 8.0 + 26))


def render_4model_chart(results: dict[str, Any], bench: dict[str, float], out_path: Path) -> None:
    cols = {"v4": (245, 158, 11), "v5": (96, 165, 250), "v6": (192, 132, 252), "v7": (52, 211, 153)}
    lbls = {"v4": "v4", "v5": "v5", "v6": "v6", "v7": "v7 统一场"}
    keys = ["v4", "v5", "v6", "v7"]
    w, h = 1520, 820
    canvas = Image.new("RGB", (w, h), (13, 18, 28))
    d = ImageDraw.Draw(canvas)
    d.text((24, 16), "Jiangtun v15 4-Model Comparison: v4 vs v5 vs v6 vs v7 (Unified Spatiotemporal Field)", fill=(244, 236, 226), font=_load_font(21))
    d.text((24, 46), f"Repaired True-GT Pan + Zero Hand-Coded Rules · v7 CPU Pipeline: seq={bench['sequential_ms_per_frame']}ms -> pipe={bench['pipelined_2thread_ms_per_frame']}ms ({bench['speedup']}x)", fill=(160, 174, 192), font=_load_font(13))

    pw, ph = 482, 344
    _draw_panel(canvas, (20, 78, 20 + pw, 78 + ph), "S1: Static Refinement CC (Blind16)", [(lbls[k], results[k]["suite1_static"]["cc_curve"], cols[k]) for k in keys])
    _draw_panel(canvas, (518, 78, 518 + pw, 78 + ph), "S2: REPAIRED True-GT Pan CC (12x12f)", [(lbls[k], results[k]["suite2_pan"]["cc_curve"], cols[k]) for k in keys])
    _draw_panel(canvas, (1016, 78, 1016 + pw, 78 + ph), "S5: Real Bilibili Blind Video CC (12x12f)", [(lbls[k], results[k]["suite5_bili"]["cc_curve"], cols[k]) for k in keys])
    _draw_panel(canvas, (20, 444, 20 + pw, 444 + ph), "S3: Abrupt Cut A->B at t=6", [(lbls[k], results[k]["suite3_cut"]["cc_curve"], cols[k]) for k in keys], vline=5)
    _draw_panel(canvas, (518, 444, 518 + pw, 444 + ph), "S3: Learned Confidence / Clarity Across Cut", [(lbls[k], results[k]["suite3_cut"]["clarity_curve"], cols[k]) for k in keys], vline=5)

    bx0, by0, bx1, by1 = 1016, 444, 1016 + pw, 444 + ph
    d.rounded_rectangle([bx0, by0, bx1, by1], radius=8, fill=(20, 27, 41), outline=(46, 58, 82), width=1)
    d.text((bx0 + 14, by0 + 10), "Key Metrics Summary (4 Models)", fill=(244, 236, 226), font=_load_font(14))
    y = by0 + 46; ft = _load_font(12)
    for k in keys:
        r = results[k]
        s1, s2, s3, s5 = r["suite1_static"], r["suite2_pan"], r["suite3_cut"], r["suite5_bili"]
        d.text((bx0 + 14, y), f"{lbls[k]}  S1:{s1['cc_t10']:.3f}  Pan:{s2['pan_cc_mean']:.3f}  Cut:{s3['cut_t5_cc']:.3f}  Bili:{s5['bili_cc_mean']:.3f}", fill=cols[k], font=_load_font(13))
        if k == "v7":
            d.text((bx0 + 14, y + 22), f"  FlowCos: static={s1['static_flow_cos']:+.3f}  pan={s2['pan_flow_cos']:+.3f}  hiMot={s5['bili_high_motion_cc']:.3f}", fill=(216, 224, 236), font=ft)
            d.text((bx0 + 14, y + 40), f"  Clarity(pre->post): {s3['pre_cut_clarity']:.3f}->{s3['post_cut_clarity']:.3f}  postEditCC={r['suite4_edit']['post_edit_cc']:.3f}", fill=(190, 204, 220), font=ft)
            y += 72
        else:
            d.text((bx0 + 14, y + 21), f"  hiMot={s5['bili_high_motion_cc']:.3f}  clar({s3['pre_cut_clarity']:.3f}->{s3['post_cut_clarity']:.3f})  postEditCC={r['suite4_edit']['post_edit_cc']:.3f}", fill=(190, 204, 220), font=ft)
            y += 58
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v7-ckpt", default=str(DEFAULT_V7_CKPT))
    parser.add_argument("--out-dir", default=str(DEFAULT_V15_DIR))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sc = json.loads((DEFAULT_CACHE_DIR / "index.json").read_text(encoding="utf-8"))
    static_samples = [_load_sample(e) for e in (sc["blind"] + [x for x in sc.get("extra_eval", []) if "media_" in x["name"]])]
    pc = json.loads((DEFAULT_PAN_CACHE / "index.json").read_text(encoding="utf-8"))
    pan_blind = [_load_pan_clip(r) for r in pc["blind"]]
    bc = json.loads((DEFAULT_BILI_CACHE / "index.json").read_text(encoding="utf-8"))
    bili_blind = [_load_bili_clip(r) for r in bc["blind"]]

    # Load previous v4, v5, v6 reports for S1/S3/S4/S5 and run REPAIRED True-GT Pan on all 4!
    v6_rep = json.loads(Path(r"D:\DSH_UDE\output\research\jiangtun-runs\v14_pipelined\v6_5suite_ab.json").read_text(encoding="utf-8"))["results"]
    results: dict[str, Any] = {k: dict(v6_rep[k]) for k in ("v4", "v5", "v6")}

    m4 = build_stream_v4_net("b2_balanced", pretrained=False).to(device)
    m4.load_state_dict(torch.load(str(DEFAULT_V4_CKPT), map_location="cpu", weights_only=False)["model"], strict=True)
    results["v4"]["suite2_pan"] = run_v4v5_true_pan(m4, False, pan_blind, device)
    del m4

    m5 = build_stream_v5_net("b2_balanced", pretrained=False).to(device)
    m5.load_state_dict(torch.load(str(DEFAULT_V5_CKPT), map_location="cpu", weights_only=False)["model"], strict=True)
    results["v5"]["suite2_pan"] = run_v4v5_true_pan(m5, True, pan_blind, device)
    del m5

    m6 = build_stream_v6_net("b2_balanced", pretrained=False).to(device)
    m6.load_state_dict(torch.load(str(DEFAULT_V6_CKPT), map_location="cpu", weights_only=False)["model"], strict=True)
    results["v6"]["suite2_pan"] = run_v6_true_pan(m6, pan_blind, device)
    del m6

    m7 = build_stream_v7_net("b2_balanced", pretrained=False).to(device)
    m7.load_state_dict(torch.load(args.v7_ckpt, map_location="cpu", weights_only=False)["model"], strict=True)
    results["v7"] = run_v7_all_5_suites(m7, static_samples, pan_blind, bili_blind, device)

    bench_frames = [f[0] for f in bili_blind[0]] + [f[0] for f in bili_blind[1][:8]]
    bench = bench_v7_cpu(m7, bench_frames[:20])

    print("\n=== 4-Model 5-Suite Summary (REPAIRED True-GT Pan) ===")
    for k in ("v4", "v5", "v6", "v7"):
        r = results[k]
        s1, s2, s3, s4, s5 = r["suite1_static"], r["suite2_pan"], r["suite3_cut"], r["suite4_edit"], r["suite5_bili"]
        print(
            f"[{k}]\n"
            f"  S1 Static : {s1['cc_t1']:.4f}->{s1['cc_t10']:.4f} (Δ{s1['delta_t1_t10']:+.4f}) clar={s1['clarity_t10']:.4f} fcos={s1.get('static_flow_cos')}\n"
            f"  S2 TruePan: mean={s2['pan_cc_mean']:.4f} min={s2['pan_cc_min']:.4f} late={s2['pan_cc_late']:.4f} fcos={s2.get('pan_flow_cos')}\n"
            f"  S3 Cut    : freshB={s3['fresh_B_t1_cc']:.4f} cut@t5={s3['cut_t5_cc']:.4f} (drop={s3['secondary_drop']:+.4f}) clar={s3['pre_cut_clarity']:.4f}->{s3['post_cut_clarity']:.4f}\n"
            f"  S4 Edit   : fix={s4['mean_ticks_to_fixate_edit']:.2f}t hit<=2t={s4['hit_within_2_ticks_rate']:.3f} postCC={s4['post_edit_cc']:.4f}\n"
            f"  S5 Bili   : mean={s5['bili_cc_mean']:.4f} min={s5['bili_cc_min']:.4f} hi_mot={s5['bili_high_motion_cc']:.4f} clar={s5['bili_clarity_mean']:.4f}"
        )
    print(f"[v7_pipeline_cpu] {bench}")

    report = {"results": results, "v7_pipeline_cpu_bench": bench}
    (out_dir / "v7_4model_5suite_ab.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    render_4model_chart(results, bench, out_dir / "v7_unified_5suite_ab.png")
    print(f"[eval7] Saved {out_dir / 'v7_4model_5suite_ab.json'} and {out_dir / 'v7_unified_5suite_ab.png'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

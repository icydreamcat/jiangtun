"""5-Suite Head-to-Head Evaluation + 2-Thread Concurrency Bench: v4 vs v5 vs v6."""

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

from adapters.eval_perceive_first_ab import (
    DEFAULT_AB_DIR,
    DEFAULT_CACHE_DIR,
    DEFAULT_V4_CKPT,
    _slide_viewport,
    run_all_4_suites,
)
from adapters.saliency_teacher import normalize_prob_map, pearson_cc
from adapters.train_v13_stream import _inject_local_edit, _load_sample, _paste_diff, _prep_periph_tensors
from adapters.train_v6_pipelined import (
    DEFAULT_BILI_CACHE,
    DEFAULT_V14_DIR,
    _load_bili_clip,
    _pipe_step,
)
from jiangtun.fovea_model import crop_fovea_pil
from jiangtun.stream_v4 import STREAM_SAL_GRID, build_stream_v4_net, select_next_stream_saccade_np
from jiangtun.stream_v5 import build_stream_v5_net
from jiangtun.stream_v6 import (
    V6_RET_SIZE,
    PipelinedJiangtunRuntime,
    build_stream_v6_net,
    make_empty_feedback,
)
from jiangtun.v2_model import unletterbox_saliency_np

DEFAULT_V5_CKPT = DEFAULT_AB_DIR / "best_v5_perceive_first.pt"
DEFAULT_V6_CKPT = DEFAULT_V14_DIR / "best_v6_pipelined.pt"


def _load_font(size: int) -> Any:
    for p in ("C:/Windows/Fonts/msyhbd.ttc", "C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/arial.ttf"):
        if Path(p).is_file():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


@torch.inference_mode()
def run_v6_all_5_suites(
    model: Any,
    static_samples: list[tuple[Image.Image, np.ndarray, np.ndarray, np.ndarray]],
    bili_blind: list[list[tuple[Image.Image, np.ndarray, float]]],
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    g = STREAM_SAL_GRID

    # Suite 1: Static
    s1_ccs, s1_clars = [], []
    for pil, _, _, h7 in static_samples:
        eye_s = model.init_eye_state(1, device)
        brain_s = model.init_brain_state(1, device)
        fb = make_empty_feedback(g)
        pc: list[tuple[float, float]] = []
        cs, cls = [], []
        for t in range(12):
            _, bo, eye_s, brain_s, fb = _pipe_step(model, pil, eye_s, brain_s, fb, pc, device, t)
            su = unletterbox_saliency_np(bo["sal_probs"][0, 0].cpu().numpy(), pil.size, size=V6_RET_SIZE)
            cs.append(pearson_cc(su, h7))
            cls.append(float(bo["clarity"].item()))
        s1_ccs.append(cs); s1_clars.append(cls)
    s1_c = [round(float(x), 4) for x in np.mean(s1_ccs, axis=0)]
    s1_cl = [round(float(x), 4) for x in np.mean(s1_clars, axis=0)]
    suite1 = {"cc_curve": s1_c, "clarity_curve": s1_cl, "cc_t1": s1_c[0], "cc_t5": s1_c[4], "cc_t10": s1_c[9], "delta_t1_t10": round(s1_c[9] - s1_c[0], 4), "clarity_t10": s1_cl[9]}

    # Suite 2: Smooth Pan
    s2_ccs, s2_clars = [], []
    for pil, _, _, h7 in static_samples:
        eye_s = model.init_eye_state(1, device)
        brain_s = model.init_brain_state(1, device)
        fb = make_empty_feedback(g)
        pc = []
        cs, cls = [], []
        for t in range(12):
            frac = t / 11.0
            cur, gt_c = _slide_viewport(pil, h7, 0.20 * frac, 0.05 + 0.10 * frac)
            _, bo, eye_s, brain_s, fb = _pipe_step(model, cur, eye_s, brain_s, fb, pc, device, t)
            su = unletterbox_saliency_np(bo["sal_probs"][0, 0].cpu().numpy(), cur.size, size=V6_RET_SIZE)
            cs.append(pearson_cc(su, gt_c))
            cls.append(float(bo["clarity"].item()))
        s2_ccs.append(cs); s2_clars.append(cls)
    s2_c = [round(float(x), 4) for x in np.mean(s2_ccs, axis=0)]
    s2_cl = [round(float(x), 4) for x in np.mean(s2_clars, axis=0)]
    suite2 = {"cc_curve": s2_c, "clarity_curve": s2_cl, "pan_cc_t1": s2_c[0], "pan_cc_mean": round(float(np.mean(s2_c)), 4), "pan_cc_min": round(float(np.min(s2_c)), 4), "pan_cc_late": round(float(np.mean(s2_c[7:])), 4), "pan_clarity_mean": round(float(np.mean(s2_cl)), 4)}

    # Suite 3: Abrupt Cut
    n_pairs = min(12, len(static_samples))
    s3_ccs, s3_clars, s3_fresh = [], [], []
    for i in range(n_pairs):
        pil_a, _, _, h7_a = static_samples[i]
        pil_b, _, _, h7_b = static_samples[(i + 1) % len(static_samples)]
        # Fresh B t=0
        es0, bs0, fb0 = model.init_eye_state(1, device), model.init_brain_state(1, device), make_empty_feedback(g)
        _, bo0, _, _, _ = _pipe_step(model, pil_b, es0, bs0, fb0, [], device, 0)
        sb0 = unletterbox_saliency_np(bo0["sal_probs"][0, 0].cpu().numpy(), pil_b.size, size=V6_RET_SIZE)
        s3_fresh.append(pearson_cc(sb0, h7_b))

        eye_s, brain_s, fb = model.init_eye_state(1, device), model.init_brain_state(1, device), make_empty_feedback(g)
        pc = []
        cs, cls = [], []
        for t in range(12):
            cur, gt_c = (pil_a, h7_a) if t < 5 else (pil_b, h7_b)
            _, bo, eye_s, brain_s, fb = _pipe_step(model, cur, eye_s, brain_s, fb, pc, device, t)
            su = unletterbox_saliency_np(bo["sal_probs"][0, 0].cpu().numpy(), cur.size, size=V6_RET_SIZE)
            cs.append(pearson_cc(su, gt_c))
            cls.append(float(bo["clarity"].item()))
        s3_ccs.append(cs); s3_clars.append(cls)
    s3_c = [round(float(x), 4) for x in np.mean(s3_ccs, axis=0)]
    s3_cl = [round(float(x), 4) for x in np.mean(s3_clars, axis=0)]
    fb_m = round(float(np.mean(s3_fresh)), 4)
    suite3 = {"cc_curve": s3_c, "clarity_curve": s3_cl, "fresh_B_t1_cc": fb_m, "cut_t5_cc": s3_c[5], "cut_t6_cc": s3_c[6], "cut_t7_cc": s3_c[7], "secondary_drop": round(s3_c[5] - fb_m, 4), "pre_cut_clarity": s3_cl[4], "post_cut_clarity": s3_cl[5]}

    # Suite 4: Local Edit
    rng = random.Random(42)
    ratios, fix_ticks, post_ccs = [], [], []
    yy, xx = np.mgrid[0:g, 0:g].astype(np.float32)
    xn, yn = (xx + 0.5) / g, (yy + 0.5) / g
    for i in range(min(12, len(static_samples))):
        pil, _, _, h7 = static_samples[i]
        edited, (ex0, ey0, ex1, ey1) = _inject_local_edit(pil, rng)
        ecx, ecy = 0.5 * (ex0 + ex1), 0.5 * (ey0 + ey1)
        eg = np.exp(-0.5 * (((xn - ecx) / 0.10) ** 2 + ((yn - ecy) / 0.10) ** 2)).astype(np.float32)
        h_ed = normalize_prob_map(0.65 * h7 + 0.35 * normalize_prob_map(eg))
        eye_s, brain_s, fb = model.init_eye_state(1, device), model.init_brain_state(1, device), make_empty_feedback(g)
        pc = []
        found = None
        last_cc = 0.0
        for t in range(12):
            cur = pil if t < 6 else edited
            eo, bo, eye_s, brain_s, fb = _pipe_step(model, cur, eye_s, brain_s, fb, pc, device, t)
            if t >= 6 and found is None:
                cx, cy = eo["gaze"]
                if (ex0 - 0.08) <= cx <= (ex1 + 0.08) and (ey0 - 0.08) <= cy <= (ey1 + 0.08):
                    found = t - 5
            if t == 6:
                su_d = unletterbox_saliency_np(bo["surprise"][0, 0].cpu().numpy(), cur.size, size=V6_RET_SIZE)
                gg = su_d.shape[0]
                ix0, ix1 = max(0, int(ex0 * gg)), min(gg, max(1, int(np.ceil(ex1 * gg))))
                iy0, iy1 = max(0, int(ey0 * gg)), min(gg, max(1, int(np.ceil(ey1 * gg))))
                mb = np.zeros_like(su_d, dtype=bool); mb[iy0:iy1, ix0:ix1] = True
                ratios.append(float(su_d[mb].mean()) / max(1e-6, float(su_d[~mb].mean())))
            if t == 11:
                su = unletterbox_saliency_np(bo["sal_probs"][0, 0].cpu().numpy(), cur.size, size=V6_RET_SIZE)
                last_cc = pearson_cc(su, h_ed)
        fix_ticks.append(found if found is not None else 7)
        post_ccs.append(last_cc)
    suite4 = {"mean_surprise_ratio": round(float(np.mean(ratios)), 3), "mean_ticks_to_fixate_edit": round(float(np.mean(fix_ticks)), 2), "hit_within_2_ticks_rate": round(float(np.mean([1.0 if f <= 2 else 0.0 for f in fix_ticks])), 3), "post_edit_cc": round(float(np.mean(post_ccs)), 4)}

    # Suite 5: Real Bilibili Blind Video Clips
    b_ccs, b_refs, b_clars, all_f = [], [], [], []
    for clip in bili_blind:
        eye_s, brain_s, fb = model.init_eye_state(1, device), model.init_brain_state(1, device), make_empty_feedback(g)
        pc = []
        cs, rs, cls = [], [], []
        for t, (pil, gt_s, mm) in enumerate(clip):
            eo, bo, eye_s, brain_s, fb = _pipe_step(model, pil, eye_s, brain_s, fb, pc, device, t)
            su = unletterbox_saliency_np(bo["sal_probs"][0, 0].cpu().numpy(), pil.size, size=V6_RET_SIZE)
            ru = unletterbox_saliency_np(eo["reflex_probs"][0, 0].cpu().numpy(), pil.size, size=V6_RET_SIZE)
            cc = pearson_cc(su, gt_s)
            cs.append(cc); rs.append(pearson_cc(ru, gt_s)); cls.append(float(bo["clarity"].item()))
            all_f.append((mm, cc))
        b_ccs.append(cs); b_refs.append(rs); b_clars.append(cls)
    all_f.sort(key=lambda x: x[0], reverse=True)
    top30 = all_f[: max(1, int(0.30 * len(all_f)))]
    bc = [round(float(x), 4) for x in np.mean(b_ccs, axis=0)]
    suite5 = {
        "cc_curve": bc,
        "bili_cc_mean": round(float(np.mean(bc)), 4),
        "bili_cc_min": round(float(np.min(bc)), 4),
        "bili_high_motion_cc": round(float(np.mean([c for _, c in top30])), 4),
        "bili_reflex_cc": round(float(np.mean(b_refs)), 4),
        "bili_clarity_mean": round(float(np.mean(b_clars)), 4),
    }
    return {"suite1_static": suite1, "suite2_pan": suite2, "suite3_cut": suite3, "suite4_edit": suite4, "suite5_bili": suite5}


@torch.inference_mode()
def run_v4v5_bili(model: Any, is_v5: bool, bili_blind: list[list[tuple[Image.Image, np.ndarray, float]]], device: torch.device) -> dict[str, Any]:
    model.eval()
    cfg = model.cfg
    g = STREAM_SAL_GRID
    b_ccs, b_clars, all_f = [], [], []
    for clip in bili_blind:
        state = model.init_state(1, device)
        pc: list[tuple[float, float]] = []
        surp_np = np.zeros((g, g), dtype=np.float32)
        _, prev_lum = _prep_periph_tensors(clip[0][0], cfg.periph_size, device)
        cs, cls = [], []
        for t, (pil, gt_s, mm) in enumerate(clip):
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
            cc = pearson_cc(su, gt_s)
            cs.append(cc); cls.append(float(out["clarity"].item()))
            all_f.append((mm, cc))
        b_ccs.append(cs); b_clars.append(cls)
    all_f.sort(key=lambda x: x[0], reverse=True)
    top30 = all_f[: max(1, int(0.30 * len(all_f)))]
    bc = [round(float(x), 4) for x in np.mean(b_ccs, axis=0)]
    return {
        "cc_curve": bc,
        "bili_cc_mean": round(float(np.mean(bc)), 4),
        "bili_cc_min": round(float(np.min(bc)), 4),
        "bili_high_motion_cc": round(float(np.mean([c for _, c in top30])), 4),
        "bili_reflex_cc": None,
        "bili_clarity_mean": round(float(np.mean(b_clars)), 4),
    }


def benchmark_pipeline_cpu(model_v6: Any, frames: list[Image.Image]) -> dict[str, float]:
    m_cpu = model_v6.cpu().eval()
    # Sequential baseline
    with torch.inference_mode():
        es, bs, fb = m_cpu.init_eye_state(1, "cpu"), m_cpu.init_brain_state(1, "cpu"), make_empty_feedback(STREAM_SAL_GRID)
        pc: list[tuple[float, float]] = []
        _pipe_step(m_cpu, frames[0], es, bs, fb, [], "cpu", 0)
        t0 = time.perf_counter()
        es, bs, fb = m_cpu.init_eye_state(1, "cpu"), m_cpu.init_brain_state(1, "cpu"), make_empty_feedback(STREAM_SAL_GRID)
        for i, pil in enumerate(frames):
            _, _, es, bs, fb = _pipe_step(m_cpu, pil, es, bs, fb, pc, "cpu", i)
        seq_ms = (time.perf_counter() - t0) * 1000.0 / len(frames)

    rt = PipelinedJiangtunRuntime(m_cpu, device="cpu", max_queue=2)
    _, pipe_ms = rt.run_stream(frames)
    return {
        "sequential_ms_per_frame": round(seq_ms, 2),
        "pipelined_2thread_ms_per_frame": round(pipe_ms, 2),
        "speedup": round(seq_ms / max(1e-3, pipe_ms), 2),
    }


def _draw_panel(canvas: Image.Image, box: tuple[int, int, int, int], title: str, series: list[tuple[str, list[float], tuple[int, int, int]]], vline: int | None = None, hline: tuple[str, float, tuple[int, int, int]] | None = None) -> None:
    d = ImageDraw.Draw(canvas)
    x0, y0, x1, y1 = box
    d.rounded_rectangle([x0, y0, x1, y1], radius=8, fill=(20, 27, 41), outline=(46, 58, 82), width=1)
    d.text((x0 + 12, y0 + 9), title, fill=(244, 236, 226), font=_load_font(14))
    fs = _load_font(11)
    px0, py0, px1, py1 = x0 + 50, y0 + 36, x1 - 16, y1 - 34
    pw, ph = max(1, px1 - px0), max(1, py1 - py0)
    vals = [v for _, s, _ in series for v in s]
    if hline:
        vals.append(hline[1])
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
    if hline is not None:
        hy = int(py0 + ((hi - hline[1]) / (hi - lo)) * ph)
        for x in range(px0, px1, 10):
            d.line([(x, hy), (min(px1, x + 5), hy)], fill=hline[2], width=2)
        d.text((px1 - 115, max(py0, hy - 15)), hline[0], fill=hline[2], font=fs)
    for _, s, col in series:
        n = len(s)
        pts = [(px0 + (i / max(1, n - 1)) * pw, py0 + ((hi - v) / (hi - lo)) * ph) for i, v in enumerate(s)]
        for i in range(len(pts) - 1):
            d.line([pts[i], pts[i + 1]], fill=col, width=3)
        for px, py in pts:
            d.ellipse([px - 3, py - 3, px + 3, py + 3], fill=col)
    lx = x0 + 12
    ly = y1 - 22
    for label, _, col in series:
        d.rectangle([lx, ly + 3, lx + 11, ly + 10], fill=col)
        d.text((lx + 15, ly), label, fill=(216, 224, 236), font=fs)
        lx += int(max(105, len(label) * 7.8 + 28))


def render_6panel(results: dict[str, Any], pipe_bench: dict[str, float], out_path: Path) -> None:
    cols = {"v4": (245, 158, 11), "v5": (96, 165, 250), "v6": (52, 211, 153)}
    lbls = {"v4": "v4 残差先行", "v5": "v5 先感知后思考", "v6": "v6 双线程流水线+B站"}
    keys = ["v4", "v5", "v6"]
    w, h = 1520, 820
    canvas = Image.new("RGB", (w, h), (13, 18, 28))
    d = ImageDraw.Draw(canvas)
    d.text((24, 16), "Jiangtun v14 5-Suite Comparison: v4 vs v5 vs v6 (Pipelined Eye/Brain + Bilibili Video)", fill=(244, 236, 226), font=_load_font(21))
    d.text((24, 46), f"2-Thread CPU Pipeline Bench: seq={pipe_bench['sequential_ms_per_frame']}ms -> pipe={pipe_bench['pipelined_2thread_ms_per_frame']}ms ({pipe_bench['speedup']}x)", fill=(160, 174, 192), font=_load_font(13))

    pw, ph = 482, 344
    _draw_panel(canvas, (20, 78, 20 + pw, 78 + ph), "S1: Static Refinement CC (Blind16)", [(lbls[k], results[k]["suite1_static"]["cc_curve"], cols[k]) for k in keys])
    _draw_panel(canvas, (518, 78, 518 + pw, 78 + ph), "S2: Smooth Camera Pan CC (0.80x)", [(lbls[k], results[k]["suite2_pan"]["cc_curve"], cols[k]) for k in keys])
    _draw_panel(canvas, (1016, 78, 1016 + pw, 78 + ph), "S5: Real Bilibili Blind Video CC (12x12f)", [(lbls[k], results[k]["suite5_bili"]["cc_curve"], cols[k]) for k in keys])
    _draw_panel(canvas, (20, 444, 20 + pw, 444 + ph), "S3: Abrupt Cut A->B at t=6", [(lbls[k], results[k]["suite3_cut"]["cc_curve"], cols[k]) for k in keys], vline=5, hline=("v6 Fresh B t1", results["v6"]["suite3_cut"]["fresh_B_t1_cc"], (248, 113, 113)))
    _draw_panel(canvas, (518, 444, 518 + pw, 444 + ph), "S3: Bandwidth / Clarity Across Cut", [(lbls[k], results[k]["suite3_cut"]["clarity_curve"], cols[k]) for k in keys], vline=5)

    # Panel 6: Summary Bar Box (Edit hit rate + Bili high-motion CC)
    bx0, by0, bx1, by1 = 1016, 444, 1016 + pw, 444 + ph
    d.rounded_rectangle([bx0, by0, bx1, by1], radius=8, fill=(20, 27, 41), outline=(46, 58, 82), width=1)
    d.text((bx0 + 14, by0 + 10), "S4 Local Edit & S5 High-Motion Summary", fill=(244, 236, 226), font=_load_font(14))
    y = by0 + 54
    ft = _load_font(13)
    for k in keys:
        r = results[k]
        s4, s5 = r["suite4_edit"], r["suite5_bili"]
        d.text((bx0 + 18, y), f"{lbls[k]}", fill=cols[k], font=_load_font(15))
        d.text((bx0 + 18, y + 24), f"Edit ratio={s4['mean_surprise_ratio']}x  hit<=2t={s4['hit_within_2_ticks_rate']*100:.0f}%  postCC={s4['post_edit_cc']:.3f}", fill=(216, 224, 236), font=ft)
        d.text((bx0 + 18, y + 46), f"Bili mean={s5['bili_cc_mean']:.4f}  hi-mot={s5['bili_high_motion_cc']:.4f}  clar={s5['bili_clarity_mean']:.3f}", fill=(190, 204, 220), font=ft)
        y += 90

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v4-ckpt", default=str(DEFAULT_V4_CKPT))
    parser.add_argument("--v5-ckpt", default=str(DEFAULT_V5_CKPT))
    parser.add_argument("--v6-ckpt", default=str(DEFAULT_V6_CKPT))
    parser.add_argument("--static-cache", default=str(DEFAULT_CACHE_DIR))
    parser.add_argument("--bili-cache", default=str(DEFAULT_BILI_CACHE))
    parser.add_argument("--out-dir", default=str(DEFAULT_V14_DIR))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sc = json.loads((Path(args.static_cache) / "index.json").read_text(encoding="utf-8"))
    static_samples = [_load_sample(e) for e in (sc["blind"] + [x for x in sc.get("extra_eval", []) if "media_" in x["name"]])]
    bc = json.loads((Path(args.bili_cache) / "index.json").read_text(encoding="utf-8"))
    bili_blind = [_load_bili_clip(r) for r in bc["blind"]]
    print(f"[eval5] static_blind={len(static_samples)} bili_blind={len(bili_blind)} device={device}", flush=True)

    results: dict[str, Any] = {}

    m4 = build_stream_v4_net("b2_balanced", pretrained=False).to(device)
    m4.load_state_dict(torch.load(args.v4_ckpt, map_location="cpu", weights_only=False)["model"], strict=True)
    r4 = run_all_4_suites(m4, False, static_samples, device)
    r4["suite5_bili"] = run_v4v5_bili(m4, False, bili_blind, device)
    results["v4"] = r4
    del m4

    m5 = build_stream_v5_net("b2_balanced", pretrained=False).to(device)
    m5.load_state_dict(torch.load(args.v5_ckpt, map_location="cpu", weights_only=False)["model"], strict=True)
    r5 = run_all_4_suites(m5, True, static_samples, device)
    r5["suite5_bili"] = run_v4v5_bili(m5, True, bili_blind, device)
    results["v5"] = r5
    del m5

    m6 = build_stream_v6_net("b2_balanced", pretrained=False).to(device)
    m6.load_state_dict(torch.load(args.v6_ckpt, map_location="cpu", weights_only=False)["model"], strict=True)
    results["v6"] = run_v6_all_5_suites(m6, static_samples, bili_blind, device)

    bench_frames = [f[0] for f in bili_blind[0]] + [f[0] for f in bili_blind[1][:8]]
    pipe_bench = benchmark_pipeline_cpu(m6, bench_frames[:20])

    print("\n=== 5-Suite Head-to-Head Summary ===")
    for k in ("v4", "v5", "v6"):
        r = results[k]
        s1, s2, s3, s4, s5 = r["suite1_static"], r["suite2_pan"], r["suite3_cut"], r["suite4_edit"], r["suite5_bili"]
        print(
            f"[{k}]\n"
            f"  S1 Static : {s1['cc_t1']:.4f}->{s1['cc_t10']:.4f} (Δ{s1['delta_t1_t10']:+.4f}) clar={s1['clarity_t10']:.4f}\n"
            f"  S2 Pan    : mean={s2['pan_cc_mean']:.4f} min={s2['pan_cc_min']:.4f} late={s2['pan_cc_late']:.4f}\n"
            f"  S3 Cut    : freshB={s3['fresh_B_t1_cc']:.4f} cut@t5={s3['cut_t5_cc']:.4f} (drop={s3['secondary_drop']:+.4f}) clar={s3['pre_cut_clarity']:.4f}->{s3['post_cut_clarity']:.4f}\n"
            f"  S4 Edit   : ratio={s4['mean_surprise_ratio']:.3f}x fix={s4['mean_ticks_to_fixate_edit']:.2f}t hit<=2t={s4['hit_within_2_ticks_rate']:.3f} postCC={s4['post_edit_cc']:.4f}\n"
            f"  S5 Bili   : mean={s5['bili_cc_mean']:.4f} min={s5['bili_cc_min']:.4f} hi_mot={s5['bili_high_motion_cc']:.4f} ref={s5['bili_reflex_cc']} clar={s5['bili_clarity_mean']:.4f}"
        )
    print(f"[pipeline_cpu] {pipe_bench}")

    report = {"results": results, "pipeline_cpu_bench": pipe_bench}
    (out_dir / "v6_5suite_ab.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    render_6panel(results, pipe_bench, out_dir / "v6_pipelined_5suite_ab.png")
    print(f"[eval5] Saved {out_dir / 'v6_5suite_ab.json'} and {out_dir / 'v6_pipelined_5suite_ab.png'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

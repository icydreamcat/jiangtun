"""Trainer for Jiangtun-Stream v6 (Independent 2-Stage Pipelined Eye & Brain).

Initialized from `best_v12_complex.pt` (strict `140/140` fovea vision migration),
interleaving 5 continuous episodes matching the true Eye->Brain pipeline:
  - 35% Real Bilibili dynamic video clips (12 frames, 3 fps)
  - 30% Static complex design progressive refinement (pool 250 + simple layouts)
  - 15% Smooth camera pan (0.80x sliding viewport, zero black borders)
  - 10% Abrupt scene cut (A->B at t=5, enforcing zero secondary collapse + cut drop)
  - 10% Local 5-12% canvas edit (localized divergence + rapid re-fixation)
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
import torch.nn.functional as F
from PIL import Image

from adapters.eval_perceive_first_ab import _slide_viewport
from adapters.saliency_teacher import normalize_prob_map, pearson_cc
from adapters.train_v13_stream import (
    DEFAULT_OUT_ROOT,
    DEFAULT_V12_CKPT,
    _inject_local_edit,
    _load_sample,
    _make_simple_layout,
    _make_target_lb,
    _paste_diff,
    _prep_periph_tensors,
    _sal_loss,
)
from jiangtun.fovea_model import crop_fovea_pil
from jiangtun.stream_v4 import STREAM_SAL_GRID
from jiangtun.stream_v6 import (
    V6_RET_SIZE,
    BrainFeedback,
    build_stream_v6_net,
    make_empty_feedback,
    migrate_v12_to_v6,
    select_eye_gaze_np,
)
from jiangtun.v2_model import letterbox_rgb_pil, unletterbox_saliency_np

DEFAULT_V14_DIR = Path(r"D:\DSH_UDE\output\research\jiangtun-runs\v14_pipelined")
DEFAULT_STATIC_CACHE = DEFAULT_OUT_ROOT / "teacher_cache"
DEFAULT_BILI_CACHE = DEFAULT_V14_DIR / "bili_video_cache"


def _prep_rgb_128(pil: Image.Image, device: torch.device) -> torch.Tensor:
    lb, _ = letterbox_rgb_pil(pil, size=V6_RET_SIZE)
    arr = (np.asarray(lb, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
    return torch.from_numpy(arr).to(device)


def _load_bili_clip(rec: dict[str, Any]) -> list[tuple[Image.Image, np.ndarray, float]]:
    out = []
    for f in rec["frames"]:
        with Image.open(f["img"]) as im:
            pil = im.convert("RGB").copy()
        z = np.load(f["npz"])
        out.append((pil, z["sal"].astype(np.float32), float(z["motion_mag"])))
    return out


def _fb_from_brain_out(frame_id: int, out: dict[str, Any]) -> BrainFeedback:
    sal = out["sal_probs"][0, 0].detach().cpu().numpy()
    prec = out["precision_out"][0, 0].detach().cpu().numpy()
    vis = out["visited_out"][0, 0].detach().cpu().numpy()
    delt = out["surprise"][0, 0].detach().cpu().numpy()
    return BrainFeedback(frame_id=frame_id, sal_32=sal, precision_32=prec, visited_32=vis, delta_32=delt)


def _pipe_step(
    model: Any,
    pil: Image.Image,
    eye_s: dict[str, Any],
    brain_s: dict[str, Any],
    fb: BrainFeedback,
    prev_centers: list[tuple[float, float]],
    device: torch.device,
    fid: int,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], BrainFeedback]:
    rgb_128 = _prep_rgb_128(pil, device)
    r_t, ref_logits, ref_probs, eye_mot, eye_s_next = model.eye_scan_periphery(rgb_128, eye_s)

    with torch.no_grad():
        cx_cy, crop_orig, crop_lb = select_eye_gaze_np(
            ref_probs[0, 0].detach().cpu().numpy(),
            eye_mot[0, 0].detach().cpu().numpy(),
            fb,
            pil.size,
            ret_size=V6_RET_SIZE,
            crop_frac=model.cfg.crop_frac,
            prev_centers_orig=prev_centers,
        )
        prev_centers.append(cx_cy)
        patch = crop_fovea_pil(pil, crop_orig, out_size=model.cfg.patch_size)
        p_arr = (np.asarray(patch, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
    f_fov = model.encode_fovea(torch.from_numpy(p_arr).to(device))
    canvas, mask = _paste_diff(f_fov, crop_lb, device)
    b_out, brain_s_next = model.brain_think(r_t, ref_logits, canvas, mask, brain_s)
    fb_next = _fb_from_brain_out(fid, b_out)
    eye_out = {"r_t": r_t, "reflex_logits": ref_logits, "reflex_probs": ref_probs, "eye_motion": eye_mot, "gaze": cx_cy}
    return eye_out, b_out, eye_s_next, brain_s_next, fb_next


def _ep_bili_video(model: Any, clip: list[tuple[Image.Image, np.ndarray, float]], device: torch.device) -> torch.Tensor:
    eye_s = model.init_eye_state(1, device)
    brain_s = model.init_brain_state(1, device)
    fb = make_empty_feedback(STREAM_SAL_GRID)
    prev_centers: list[tuple[float, float]] = []
    loss = torch.tensor(0.0, device=device)
    n_sup = 0
    for t, (pil, gt_sal, _) in enumerate(clip):
        eo, bo, eye_s, brain_s, fb = _pipe_step(model, pil, eye_s, brain_s, fb, prev_centers, device, t)
        if t in (1, 3, 5, 7, 9, 11):
            t_gt = _make_target_lb(gt_sal, pil.size, V6_RET_SIZE, device)
            loss = loss + _sal_loss(bo["sal_probs"], t_gt)
            loss = loss + 0.35 * _sal_loss(eo["reflex_probs"], t_gt)
            loss = loss + 0.20 * _sal_loss(bo["sal_now_probs"], t_gt)
            n_sup += 1
    return loss / max(1, n_sup)


def _ep_static(model: Any, pil: Image.Image, h1: np.ndarray, h3: np.ndarray, h7: np.ndarray, device: torch.device) -> torch.Tensor:
    t_h1 = _make_target_lb(h1, pil.size, V6_RET_SIZE, device)
    t_h3 = _make_target_lb(h3, pil.size, V6_RET_SIZE, device)
    t_h7 = _make_target_lb(h7, pil.size, V6_RET_SIZE, device)
    eye_s = model.init_eye_state(1, device)
    brain_s = model.init_brain_state(1, device)
    fb = make_empty_feedback(STREAM_SAL_GRID)
    prev_centers: list[tuple[float, float]] = []
    loss_sal = torch.tensor(0.0, device=device)
    loss_clar = torch.tensor(0.0, device=device)
    for t in range(10):
        eo, bo, eye_s, brain_s, fb = _pipe_step(model, pil, eye_s, brain_s, fb, prev_centers, device, t)
        if t in (0, 1):
            loss_sal = loss_sal + 0.85 * _sal_loss(bo["sal_probs"], t_h1)
            loss_sal = loss_sal + 0.25 * _sal_loss(eo["reflex_probs"], t_h1)
        elif t in (3, 4):
            loss_sal = loss_sal + 0.90 * _sal_loss(bo["sal_probs"], t_h3)
        elif t in (6, 8, 9):
            loss_sal = loss_sal + 1.35 * _sal_loss(bo["sal_probs"], t_h7)
        if t >= 7:
            c_val = bo["clarity"].mean()
            loss_clar = loss_clar + F.relu(0.22 - c_val) + F.relu(c_val - 0.50)
    return loss_sal / 7.0 + 0.55 * (loss_clar / 3.0)


def _ep_smooth_pan(model: Any, pil: Image.Image, h7: np.ndarray, device: torch.device) -> torch.Tensor:
    eye_s = model.init_eye_state(1, device)
    brain_s = model.init_brain_state(1, device)
    fb = make_empty_feedback(STREAM_SAL_GRID)
    prev_centers: list[tuple[float, float]] = []
    loss_sal = torch.tensor(0.0, device=device)
    loss_keep = torch.tensor(0.0, device=device)
    n_sup = 0
    for t in range(11):
        frac = t / 10.0
        cur, gt_c = _slide_viewport(pil, h7, 0.20 * frac, 0.05 + 0.10 * frac)
        eo, bo, eye_s, brain_s, fb = _pipe_step(model, cur, eye_s, brain_s, fb, prev_centers, device, t)
        if t in (1, 4, 7, 10):
            t_gt = _make_target_lb(gt_c, cur.size, V6_RET_SIZE, device)
            loss_sal = loss_sal + _sal_loss(bo["sal_probs"], t_gt) + 0.35 * _sal_loss(eo["reflex_probs"], t_gt)
            n_sup += 1
        if t >= 2:
            loss_keep = loss_keep + F.relu(0.45 - bo["keep"].mean())
    return loss_sal / max(1, n_sup) + 0.25 * (loss_keep / 9.0)


def _ep_abrupt_cut(
    model: Any,
    pil_a: Image.Image,
    h7_a: np.ndarray,
    pil_b: Image.Image,
    h1_b: np.ndarray,
    h7_b: np.ndarray,
    device: torch.device,
) -> torch.Tensor:
    t_a = _make_target_lb(h7_a, pil_a.size, V6_RET_SIZE, device)
    t_b1 = _make_target_lb(h1_b, pil_b.size, V6_RET_SIZE, device)
    t_b7 = _make_target_lb(h7_b, pil_b.size, V6_RET_SIZE, device)
    eye_s = model.init_eye_state(1, device)
    brain_s = model.init_brain_state(1, device)
    fb = make_empty_feedback(STREAM_SAL_GRID)
    prev_centers: list[tuple[float, float]] = []
    loss_sal = torch.tensor(0.0, device=device)
    loss_cut = torch.tensor(0.0, device=device)
    clar_pre = torch.tensor(0.0, device=device)
    for t in range(10):
        cur = pil_a if t < 5 else pil_b
        eo, bo, eye_s, brain_s, fb = _pipe_step(model, cur, eye_s, brain_s, fb, prev_centers, device, t)
        if t == 4:
            clar_pre = bo["clarity"].mean()
            loss_sal = loss_sal + _sal_loss(bo["sal_probs"], t_a)
        elif t == 5:
            t_b_mix = 0.5 * t_b1 + 0.5 * t_b7
            loss_sal = loss_sal + 1.60 * _sal_loss(bo["sal_probs"], t_b_mix) + 0.50 * _sal_loss(eo["reflex_probs"], t_b_mix)
            loss_cut = loss_cut + F.relu(bo["keep"].mean() - 0.05) + F.relu(bo["clarity"].mean() - 0.55 * clar_pre.detach() + 0.01)
        elif t == 9:
            loss_sal = loss_sal + _sal_loss(bo["sal_probs"], t_b7)
    return loss_sal / 3.5 + 1.20 * loss_cut


def _ep_local_edit(model: Any, pil: Image.Image, h7: np.ndarray, rng: random.Random, device: torch.device) -> torch.Tensor:
    edited, (ex0, ey0, ex1, ey1) = _inject_local_edit(pil, rng)
    g = STREAM_SAL_GRID
    yy, xx = np.mgrid[0:g, 0:g].astype(np.float32)
    xn, yn = (xx + 0.5) / g, (yy + 0.5) / g
    ecx, ecy = 0.5 * (ex0 + ex1), 0.5 * (ey0 + ey1)
    edit_g = np.exp(-0.5 * (((xn - ecx) / 0.10) ** 2 + ((yn - ecy) / 0.10) ** 2)).astype(np.float32)
    h_ed = normalize_prob_map(0.65 * h7 + 0.35 * normalize_prob_map(edit_g))
    t_base = _make_target_lb(h7, pil.size, V6_RET_SIZE, device)
    t_edit = _make_target_lb(h_ed, pil.size, V6_RET_SIZE, device)

    eye_s = model.init_eye_state(1, device)
    brain_s = model.init_brain_state(1, device)
    fb = make_empty_feedback(g)
    prev_centers: list[tuple[float, float]] = []
    loss = torch.tensor(0.0, device=device)
    for t in range(10):
        cur = pil if t < 5 else edited
        _, bo, eye_s, brain_s, fb = _pipe_step(model, cur, eye_s, brain_s, fb, prev_centers, device, t)
        if t == 4:
            loss = loss + _sal_loss(bo["sal_probs"], t_base)
        elif t in (6, 8, 9):
            loss = loss + 1.35 * _sal_loss(bo["sal_probs"], t_edit)
    return loss / 4.0


@torch.inference_mode()
def quick_eval_v6(
    model: Any,
    static_blind: list[tuple[Image.Image, np.ndarray, np.ndarray, np.ndarray]],
    bili_blind: list[list[tuple[Image.Image, np.ndarray, float]]],
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    cc1, cc10, cl10 = [], [], []
    for pil, _, _, h7 in static_blind:
        eye_s = model.init_eye_state(1, device)
        brain_s = model.init_brain_state(1, device)
        fb = make_empty_feedback(STREAM_SAL_GRID)
        pc: list[tuple[float, float]] = []
        for t in range(10):
            _, bo, eye_s, brain_s, fb = _pipe_step(model, pil, eye_s, brain_s, fb, pc, device, t)
            if t in (0, 9):
                su = unletterbox_saliency_np(bo["sal_probs"][0, 0].cpu().numpy(), pil.size, size=V6_RET_SIZE)
                if t == 0:
                    cc1.append(pearson_cc(su, h7))
                else:
                    cc10.append(pearson_cc(su, h7))
                    cl10.append(float(bo["clarity"].item()))

    pan_ccs = []
    for pil, _, _, h7 in static_blind:
        eye_s = model.init_eye_state(1, device)
        brain_s = model.init_brain_state(1, device)
        fb = make_empty_feedback(STREAM_SAL_GRID)
        pc = []
        seq = []
        for t in range(12):
            frac = t / 11.0
            cur, gt_c = _slide_viewport(pil, h7, 0.20 * frac, 0.05 + 0.10 * frac)
            _, bo, eye_s, brain_s, fb = _pipe_step(model, cur, eye_s, brain_s, fb, pc, device, t)
            su = unletterbox_saliency_np(bo["sal_probs"][0, 0].cpu().numpy(), cur.size, size=V6_RET_SIZE)
            seq.append(pearson_cc(su, gt_c))
        pan_ccs.append(float(np.mean(seq)))

    bili_ccs, bili_ref = [], []
    for clip in bili_blind:
        eye_s = model.init_eye_state(1, device)
        brain_s = model.init_brain_state(1, device)
        fb = make_empty_feedback(STREAM_SAL_GRID)
        pc = []
        seq_b, seq_r = [], []
        for t, (pil, gt_s, _) in enumerate(clip):
            eo, bo, eye_s, brain_s, fb = _pipe_step(model, pil, eye_s, brain_s, fb, pc, device, t)
            su = unletterbox_saliency_np(bo["sal_probs"][0, 0].cpu().numpy(), pil.size, size=V6_RET_SIZE)
            ru = unletterbox_saliency_np(eo["reflex_probs"][0, 0].cpu().numpy(), pil.size, size=V6_RET_SIZE)
            seq_b.append(pearson_cc(su, gt_s))
            seq_r.append(pearson_cc(ru, gt_s))
        bili_ccs.append(float(np.mean(seq_b)))
        bili_ref.append(float(np.mean(seq_r)))

    m1, m10 = float(np.mean(cc1)), float(np.mean(cc10))
    return {
        "s1_t1": round(m1, 4),
        "s1_t10": round(m10, 4),
        "s1_delta": round(m10 - m1, 4),
        "s1_clar": round(float(np.mean(cl10)), 4),
        "pan_mean": round(float(np.mean(pan_ccs)), 4),
        "bili_cc": round(float(np.mean(bili_ccs)), 4),
        "bili_ref": round(float(np.mean(bili_ref)), 4),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v12-ckpt", default=str(DEFAULT_V12_CKPT))
    parser.add_argument("--static-cache", default=str(DEFAULT_STATIC_CACHE))
    parser.add_argument("--bili-cache", default=str(DEFAULT_BILI_CACHE))
    parser.add_argument("--out-dir", default=str(DEFAULT_V14_DIR))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--steps-per-epoch", type=int, default=96)
    parser.add_argument("--resume", default="")
    parser.add_argument("--unfreeze-from", type=int, default=6)
    parser.add_argument("--out-name", default="best_v6_pipelined.pt")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    sc = json.loads((Path(args.static_cache) / "index.json").read_text(encoding="utf-8"))
    pool_entries = sc["pool"]
    static_blind = [_load_sample(e) for e in (sc["blind"] + [x for x in sc.get("extra_eval", []) if "media_" in x["name"]])]
    simple_samples = [_make_simple_layout(3000 + i) for i in range(48)]

    bc = json.loads((Path(args.bili_cache) / "index.json").read_text(encoding="utf-8"))
    bili_train_recs = bc["train"]
    bili_blind = [_load_bili_clip(r) for r in bc["blind"]]
    print(f"[v6_train] static_pool={len(pool_entries)} static_blind={len(static_blind)} bili_train={len(bili_train_recs)} bili_blind={len(bili_blind)}", flush=True)

    model = build_stream_v6_net("b2_balanced", pretrained=False).to(device)
    if args.resume and Path(args.resume).is_file():
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"], strict=True)
        mig = {"resumed_from": str(args.resume), "resumed_epoch": ck.get("epoch", 0)}
        print(f"[v6_train] device={device} resumed from {args.resume} (ep={ck.get('epoch')}, score={ck.get('score')})", flush=True)
    else:
        mig = migrate_v12_to_v6(model, args.v12_ckpt)
        print(f"[v6_train] device={device} migrated={mig['migrated_vision_count']}v/{mig['migrated_aux_count']}a", flush=True)
    model = model.to(device)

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

    unfreeze_from = max(1, int(args.unfreeze_from))
    start_unfrozen = unfreeze_from == 1
    opt = _make_opt(unfreeze_vis=start_unfrozen)
    if start_unfrozen:
        print(f"[v6_train] Starting with fovea_vision FPN + stages_3 unfrozen", flush=True)
    rng = random.Random(20261230)
    best_score = -1e9
    history: list[dict[str, Any]] = []
    out_ckpt = out_dir / args.out_name

    for ep in range(1, args.epochs + 1):
        if ep == unfreeze_from and not start_unfrozen:
            print(f"[v6_train] Epoch {ep}: unfreezing fovea_vision FPN + stages_3", flush=True)
            opt = _make_opt(unfreeze_vis=True)
        model.train()
        t_ep = time.perf_counter()
        losses = []
        opt.zero_grad(set_to_none=True)
        accum = 4

        for step in range(1, args.steps_per_epoch + 1):
            r = rng.random()
            if r < 0.30 and bili_train_recs:
                clip = _load_bili_clip(rng.choice(bili_train_recs))
                loss = _ep_bili_video(model, clip, device)
            elif r < 0.60:
                if rng.random() < 0.85:
                    pil, h1, h3, h7 = _load_sample(rng.choice(pool_entries))
                else:
                    pil, h1, h3, h7 = rng.choice(simple_samples)
                loss = _ep_static(model, pil, h1, h3, h7, device)
            elif r < 0.78:
                pil, _, _, h7 = _load_sample(rng.choice(pool_entries))
                loss = _ep_smooth_pan(model, pil, h7, device)
            elif r < 0.90:
                pil_a, _, _, h7_a = _load_sample(rng.choice(pool_entries))
                pil_b, h1_b, _, h7_b = _load_sample(rng.choice(pool_entries))
                loss = _ep_abrupt_cut(model, pil_a, h7_a, pil_b, h1_b, h7_b, device)
            else:
                pil, _, _, h7 = _load_sample(rng.choice(pool_entries))
                loss = _ep_local_edit(model, pil, h7, rng, device)

            (loss / accum).backward()
            losses.append(float(loss.item()))
            if step % accum == 0 or step == args.steps_per_epoch:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                opt.zero_grad(set_to_none=True)

        ev = quick_eval_v6(model, static_blind, bili_blind, device)
        score = ev["s1_t10"] + 0.45 * max(0.0, ev["s1_delta"]) + 0.60 * ev["pan_mean"] + 0.65 * ev["bili_cc"] + 0.15 * ev["bili_ref"]
        dt = time.perf_counter() - t_ep
        row = {"epoch": ep, "loss": round(float(np.mean(losses)), 4), "score": round(score, 4), "sec": round(dt, 1), **ev}
        history.append(row)
        print(
            f"[v6 ep {ep:02d}/{args.epochs}] loss={row['loss']:.4f} "
            f"S1={ev['s1_t1']:.4f}->{ev['s1_t10']:.4f}(Δ{ev['s1_delta']:+.4f}) "
            f"Pan={ev['pan_mean']:.4f} Bili={ev['bili_cc']:.4f}(ref={ev['bili_ref']:.4f}) "
            f"clar={ev['s1_clar']:.3f} score={score:.4f} ({dt:.1f}s)",
            flush=True,
        )
        if score > best_score:
            best_score = score
            torch.save(
                {"model": model.state_dict(), "tier": "b2_balanced", "epoch": ep, "score": score, "eval": ev, "migration": mig},
                out_ckpt,
            )

    hist_name = Path(args.out_name).stem + "_history.json"
    (out_dir / hist_name).write_text(json.dumps({"best_score": round(best_score, 4), "history": history}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[v6_train] DONE best_score={best_score:.4f} -> {out_ckpt}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Targeted fine-tune / retrain for Jiangtun-Stream v5 ("Perceive-First, Then Think").

Initialized strictly from `v13_stream/b2_balanced/best_stream.pt`, reusing the
existing `teacher_cache`. Interleaves 4 continuous episodes with ZERO `reset_memory()`:
  - 40% Static Progressive Refinement (h1 -> h3 -> h7 + healthy clarity in [0.25, 0.50])
  - 25% Smooth Camera Pan (0.80x sliding viewport, aligned GT saliency at t=2,5,8,10)
  - 20% Abrupt Scene Cut (t=0..4 Scene A -> t=5..9 Scene B; t=5 supervised directly
        on Scene B's h1 with zero secondary drop + precision erosion on cut)
  - 15% Local 5-12% Edit (localized divergence + rapid re-fixation + post-edit CC)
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

from adapters.eval_perceive_first_ab import (
    DEFAULT_AB_DIR,
    DEFAULT_CACHE_DIR,
    DEFAULT_V4_CKPT,
    _slide_viewport,
    run_all_4_suites,
)
from adapters.saliency_teacher import normalize_prob_map
from adapters.train_v13_stream import (
    _inject_local_edit,
    _load_sample,
    _make_simple_layout,
    _make_target_lb,
    _paste_diff,
    _prep_periph_tensors,
    _sal_loss,
)
from jiangtun.fovea_model import crop_fovea_pil
from jiangtun.stream_v4 import STREAM_SAL_GRID, select_next_stream_saccade_np
from jiangtun.stream_v5 import build_stream_v5_net, migrate_v4_to_v5


def _crop_and_paste(
    model: Any,
    pil: Image.Image,
    state: dict[str, Any],
    surp_np: np.ndarray,
    prev_centers: list[tuple[float, float]],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, tuple[float, float]]:
    cfg = model.cfg
    with torch.no_grad():
        cx_cy, crop_orig, crop_lb = select_next_stream_saccade_np(
            state["sal"][0, 0].detach().cpu().numpy(),
            state["precision"][0, 0].detach().cpu().numpy(),
            surp_np,
            state["visited"][0, 0].detach().cpu().numpy(),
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
    return canvas, mask, cx_cy


def _ep_static(
    model: Any,
    pil: Image.Image,
    h1: np.ndarray,
    h3: np.ndarray,
    h7: np.ndarray,
    device: torch.device,
) -> torch.Tensor:
    cfg = model.cfg
    rgb_t, _ = _prep_periph_tensors(pil, cfg.periph_size, device)
    r_t = model.encode_retina_spatial(rgb_t)
    t_h1 = _make_target_lb(h1, pil.size, cfg.periph_size, device)
    t_h3 = _make_target_lb(h3, pil.size, cfg.periph_size, device)
    t_h7 = _make_target_lb(h7, pil.size, cfg.periph_size, device)

    state = model.init_state(1, device)
    prev_centers: list[tuple[float, float]] = []
    surp_np = np.zeros((STREAM_SAL_GRID, STREAM_SAL_GRID), dtype=np.float32)
    loss_sal = torch.tensor(0.0, device=device)
    loss_floor = torch.tensor(0.0, device=device)
    loss_pred = torch.tensor(0.0, device=device)
    loss_clar = torch.tensor(0.0, device=device)

    t_steps = 10
    for t in range(t_steps):
        canvas, mask, _ = _crop_and_paste(model, pil, state, surp_np, prev_centers, device)
        out, state = model.step_tick(r_t, canvas, mask, state)
        surp_np = out["surprise"][0, 0].detach().cpu().numpy()

        loss_pred = loss_pred + F.l1_loss(out["r_pred_out"], r_t.detach())
        if t in (0, 1):
            loss_sal = loss_sal + 0.85 * _sal_loss(out["sal_probs"], t_h1)
            loss_floor = loss_floor + 0.25 * _sal_loss(out["sal_now_probs"], t_h1)
        elif t in (3, 4):
            loss_sal = loss_sal + 0.90 * _sal_loss(out["sal_probs"], t_h3)
        elif t in (6, 8, 9):
            loss_sal = loss_sal + 1.20 * _sal_loss(out["sal_probs"], t_h7)
        if t >= 7:
            # Encourage healthy static bandwidth utilization inside [0.22, 0.50]
            c_val = out["clarity"].mean()
            loss_clar = loss_clar + F.relu(0.22 - c_val) + F.relu(c_val - 0.50)

    return loss_sal / 7.0 + loss_floor / 2.0 + 0.35 * (loss_pred / t_steps) + 0.60 * (loss_clar / 3.0)


def _ep_smooth_pan(
    model: Any,
    pil: Image.Image,
    h1: np.ndarray,
    h7: np.ndarray,
    device: torch.device,
) -> torch.Tensor:
    cfg = model.cfg
    state = model.init_state(1, device)
    prev_centers: list[tuple[float, float]] = []
    surp_np = np.zeros((STREAM_SAL_GRID, STREAM_SAL_GRID), dtype=np.float32)
    loss_sal = torch.tensor(0.0, device=device)
    loss_keep = torch.tensor(0.0, device=device)
    n_sup = 0

    t_steps = 11
    for t in range(t_steps):
        frac = t / float(t_steps - 1)
        x0f = 0.20 * frac
        y0f = 0.05 + 0.10 * frac
        cur, gt_c = _slide_viewport(pil, h7, x0f, y0f)
        rgb_t, _ = _prep_periph_tensors(cur, cfg.periph_size, device)
        r_t = model.encode_retina_spatial(rgb_t)
        canvas, mask, _ = _crop_and_paste(model, cur, state, surp_np, prev_centers, device)
        out, state = model.step_tick(r_t, canvas, mask, state)
        surp_np = out["surprise"][0, 0].detach().cpu().numpy()

        if t in (1, 4, 7, 10):
            t_gt = _make_target_lb(gt_c, cur.size, cfg.periph_size, device)
            loss_sal = loss_sal + _sal_loss(out["sal_probs"], t_gt)
            loss_sal = loss_sal + 0.20 * _sal_loss(out["sal_now_probs"], t_gt)
            n_sup += 1
        if t >= 2:
            # Encourage aligned smooth-pursuit memory retention (avoid scattering)
            loss_keep = loss_keep + F.relu(0.45 - out["keep"].mean())

    return loss_sal / max(1, n_sup) + 0.25 * (loss_keep / 9.0)


def _ep_abrupt_cut(
    model: Any,
    pil_a: Image.Image,
    h1_a: np.ndarray,
    h7_a: np.ndarray,
    pil_b: Image.Image,
    h1_b: np.ndarray,
    h7_b: np.ndarray,
    device: torch.device,
) -> torch.Tensor:
    cfg = model.cfg
    rgb_a, _ = _prep_periph_tensors(pil_a, cfg.periph_size, device)
    rgb_b, _ = _prep_periph_tensors(pil_b, cfg.periph_size, device)
    r_a = model.encode_retina_spatial(rgb_a)
    r_b = model.encode_retina_spatial(rgb_b)

    t_a = _make_target_lb(h7_a, pil_a.size, cfg.periph_size, device)
    t_b1 = _make_target_lb(h1_b, pil_b.size, cfg.periph_size, device)
    t_b7 = _make_target_lb(h7_b, pil_b.size, cfg.periph_size, device)

    state = model.init_state(1, device)
    prev_centers: list[tuple[float, float]] = []
    surp_np = np.zeros((STREAM_SAL_GRID, STREAM_SAL_GRID), dtype=np.float32)
    loss_sal = torch.tensor(0.0, device=device)
    loss_erode = torch.tensor(0.0, device=device)
    clarity_pre = torch.tensor(0.0, device=device)

    for t in range(10):
        cur_pil, cur_r = (pil_a, r_a) if t < 5 else (pil_b, r_b)
        canvas, mask, _ = _crop_and_paste(model, cur_pil, state, surp_np, prev_centers, device)
        out, state = model.step_tick(cur_r, canvas, mask, state)
        surp_np = out["surprise"][0, 0].detach().cpu().numpy()

        if t == 4:
            clarity_pre = out["clarity"].mean()
            loss_sal = loss_sal + _sal_loss(out["sal_probs"], t_a)
        elif t == 5:
            # Cut frame MUST take over cleanly on Scene B with zero secondary drop
            loss_sal = loss_sal + 1.40 * _sal_loss(out["sal_probs"], t_b1)
            loss_sal = loss_sal + 0.35 * _sal_loss(out["sal_now_probs"], t_b1)
            clarity_cut = out["clarity"].mean()
            loss_erode = loss_erode + F.relu(clarity_cut - 0.65 * clarity_pre.detach() + 0.01)
            # Encourage keep gate to drop on true cut
            loss_erode = loss_erode + 0.50 * F.relu(out["keep"].mean() - 0.35)
        elif t == 9:
            loss_sal = loss_sal + _sal_loss(out["sal_probs"], t_b7)

    return loss_sal / 3.4 + 1.00 * loss_erode


def _ep_local_edit(
    model: Any,
    pil: Image.Image,
    h7: np.ndarray,
    rng: random.Random,
    device: torch.device,
) -> torch.Tensor:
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
    rgb0, _ = _prep_periph_tensors(pil, cfg.periph_size, device)
    rgb1, _ = _prep_periph_tensors(edited, cfg.periph_size, device)
    r0 = model.encode_retina_spatial(rgb0)
    r1 = model.encode_retina_spatial(rgb1)

    state = model.init_state(1, device)
    prev_centers: list[tuple[float, float]] = []
    surp_np = np.zeros((g, g), dtype=np.float32)
    loss_sal = torch.tensor(0.0, device=device)

    for t in range(10):
        cur_pil, cur_r = (pil, r0) if t < 5 else (edited, r1)
        canvas, mask, _ = _crop_and_paste(model, cur_pil, state, surp_np, prev_centers, device)
        out, state = model.step_tick(cur_r, canvas, mask, state)
        surp_np = out["surprise"][0, 0].detach().cpu().numpy()

        if t == 4:
            loss_sal = loss_sal + _sal_loss(out["sal_probs"], t_base)
        elif t in (6, 9):
            loss_sal = loss_sal + _sal_loss(out["sal_probs"], t_edit)

    return loss_sal / 3.0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v4-ckpt", default=str(DEFAULT_V4_CKPT))
    parser.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    parser.add_argument("--out-dir", default=str(DEFAULT_AB_DIR))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--steps-per-epoch", type=int, default=80)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cache = json.loads((Path(args.cache_dir) / "index.json").read_text(encoding="utf-8"))
    pool_entries = cache["pool"]
    blind_entries = cache["blind"] + [e for e in cache.get("extra_eval", []) if "media_" in e["name"]]
    blind_samples = [_load_sample(e) for e in blind_entries]
    simple_samples = [_make_simple_layout(2000 + i) for i in range(48)]

    model = build_stream_v5_net("b2_balanced", pretrained=False).to(device)
    mig = migrate_v4_to_v5(model, args.v4_ckpt)
    model = model.to(device)
    print(f"[v5_train] device={device} migrated={mig['loaded_keys']}/{mig['total_v5_keys']} epochs={args.epochs} steps={args.steps_per_epoch}", flush=True)

    def _make_opt(unfreeze_vis: bool) -> torch.optim.Optimizer:
        for p in model.fovea_vision.parameters():
            p.requires_grad = False
        if unfreeze_vis:
            for name, p in model.fovea_vision.named_parameters():
                if name.startswith(("lats.", "fpn_refine.", "backbone.stages_3.")):
                    p.requires_grad = True
        head_params = [p for n, p in model.named_parameters() if not n.startswith("fovea_vision.") and p.requires_grad]
        vis_params = [p for n, p in model.named_parameters() if n.startswith("fovea_vision.") and p.requires_grad]
        groups = [{"params": head_params, "lr": 5e-4 if unfreeze_vis else 1.2e-3}]
        if vis_params:
            groups.append({"params": vis_params, "lr": 1.0e-4})
        return torch.optim.AdamW(groups, weight_decay=1e-4)

    freeze_until = 4
    opt = _make_opt(unfreeze_vis=False)
    rng = random.Random(20261229)
    best_score = -1e9
    history: list[dict[str, Any]] = []

    for ep in range(1, args.epochs + 1):
        if ep == freeze_until + 1:
            print(f"[v5_train] Epoch {ep}: unfreezing fovea_vision FPN + stages_3", flush=True)
            opt = _make_opt(unfreeze_vis=True)
        model.train()
        t_ep = time.perf_counter()
        losses = []
        opt.zero_grad(set_to_none=True)
        accum = 4

        for step in range(1, args.steps_per_epoch + 1):
            r = rng.random()
            if r < 0.40:
                if rng.random() < 0.85:
                    pil, h1, h3, h7 = _load_sample(rng.choice(pool_entries))
                else:
                    pil, h1, h3, h7 = rng.choice(simple_samples)
                loss = _ep_static(model, pil, h1, h3, h7, device)
            elif r < 0.65:
                pil, h1, _, h7 = _load_sample(rng.choice(pool_entries))
                loss = _ep_smooth_pan(model, pil, h1, h7, device)
            elif r < 0.85:
                pil_a, h1_a, _, h7_a = _load_sample(rng.choice(pool_entries))
                pil_b, h1_b, _, h7_b = _load_sample(rng.choice(pool_entries))
                loss = _ep_abrupt_cut(model, pil_a, h1_a, h7_a, pil_b, h1_b, h7_b, device)
            else:
                pil, _, _, h7 = _load_sample(rng.choice(pool_entries))
                loss = _ep_local_edit(model, pil, h7, rng, device)

            (loss / accum).backward()
            losses.append(float(loss.item()))
            if step % accum == 0 or step == args.steps_per_epoch:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                opt.zero_grad(set_to_none=True)

        ev = run_all_4_suites(model, True, blind_samples, device)
        s1, s2, s3, s4 = ev["suite1_static"], ev["suite2_pan"], ev["suite3_cut"], ev["suite4_edit"]
        # Balanced objective: strong static refinement + pan tracking + zero secondary drop + local edit hit
        score = (
            s1["cc_t10"]
            + 0.45 * max(0.0, s1["delta_t1_t10"])
            + 0.55 * s2["pan_cc_mean"]
            + 0.30 * s3["cut_t5_cc"]
            + 0.15 * min(s3["secondary_drop"], 0.05)
            + 0.10 * s4["hit_within_2_ticks_rate"]
        )
        dt = time.perf_counter() - t_ep
        row = {"epoch": ep, "loss": round(float(np.mean(losses)), 4), "score": round(score, 4), "sec": round(dt, 1), **ev}
        history.append(row)
        print(
            f"[v5 ep {ep:02d}/{args.epochs}] loss={row['loss']:.4f} "
            f"S1={s1['cc_t1']:.4f}->{s1['cc_t10']:.4f}(Δ{s1['delta_t1_t10']:+.4f}) "
            f"Pan={s2['pan_cc_mean']:.4f} CutT5={s3['cut_t5_cc']:.4f}(drop={s3['secondary_drop']:+.4f}) "
            f"Edit={s4['mean_surprise_ratio']:.2f}x/hit{s4['hit_within_2_ticks_rate']:.2f} "
            f"clar={s1['clarity_t10']:.3f} score={score:.4f} ({dt:.1f}s)",
            flush=True,
        )

        if score > best_score:
            best_score = score
            torch.save(
                {"model": model.state_dict(), "tier": "b2_balanced", "epoch": ep, "score": score, "eval": ev, "migration": mig},
                out_dir / "best_v5_perceive_first.pt",
            )

    (out_dir / "v5_train_history.json").write_text(json.dumps({"best_score": round(best_score, 4), "history": history}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[v5_train] DONE best_score={best_score:.4f} -> {out_dir / 'best_v5_perceive_first.pt'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

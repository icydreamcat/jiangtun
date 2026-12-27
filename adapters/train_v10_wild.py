"""Jiangtun v10_wild: Dual-Teacher Distilled Wild Video Thumbnails, Portfolios
& Complex Layered Graphic Compositing (Zero-Disk Streaming).

Modes:
- ``--audit-wild <out.png>``: Fetch 3 samples from each of the 5 wild internet
  sources, run ``DualSaliencyTeacher`` (DeepGaze IIE + frozen ``v8_pro`` + real
  text/title boxes), and save a 4-column visual audit sheet.
- ``--train``: Resume ``convnext_pico`` from ``v9_apex/best.pt`` (no SALICON),
  streaming wild internet covers + MIT Imp1k + Aalto UEyes 1s/3s/7s + PKU CN
  posters + live UDE graphic anchors + notan/color replay.
- ``--eval-wild``: Evaluate multiple ONNX generations against DeepGaze IIE on
  strictly unseen wild holdout offsets across all 5 sources and save a visual
  comparison sheet.
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import statistics
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from adapters.graphic_design_scenes import GraphicMcpClient, build_doc_on_mcp, generate_graphic_specs
from adapters.human_graphic_train import _overlay_heatmap, compute_saliency_metrics
from adapters.saliency_teacher import DualSaliencyTeacher, normalize_prob_map
from adapters.stream_sources import Imp1kStreamSource, PkuPosterStreamSource, UEyesStreamSource, audit_chunk
from adapters.studio_textures import _load_cjk_pil_font
from adapters.train_v8_pro import (
    _eval_foundation_v2,
    _eval_human_v2,
    _load_replay_batch_v2,
    _nss_top_peak_loss,
)
from adapters.wild_sources import (
    BehanceShowcaseStreamSource,
    CrelloStreamSource,
    GenPosterStreamSource,
    Poster100KStreamSource,
    YouTubeThumbStreamSource,
)
from jiangtun import train as jt_train
from jiangtun.v2_model import (
    V2_INPUT_SIZE,
    V2_SAL_GRID,
    build_model_v2,
    compute_physics_targets_np,
    export_onnx_v2_pro,
    letterbox_bbox_norm,
    letterbox_heatmap_np,
    letterbox_rgb_pil,
    unletterbox_saliency_np,
)


def _fetch_all_wild_sources(
    sources: dict[str, Any],
    counts: dict[str, int],
    offsets: dict[str, int],
    out_dir: Path,
) -> list[dict[str, Any]]:
    all_recs: list[dict[str, Any]] = []
    for name, src in sources.items():
        n = int(counts.get(name, 0))
        if n <= 0:
            continue
        off = int(offsets.get(name, 0))
        try:
            got = src.fetch_chunk(off, n, out_dir)
            print(f"[wild] {name:<12} offset={off:<6} req={n:<3} got={len(got)}", flush=True)
            all_recs.extend(got)
        except Exception as err:
            print(f"[wild] {name} failed: {err}", flush=True)
    return all_recs


def _build_wild_sources() -> dict[str, Any]:
    return {
        "youtube": YouTubeThumbStreamSource(),
        "behance": BehanceShowcaseStreamSource(),
        "poster100k": Poster100KStreamSource(),
        "genposter": GenPosterStreamSource(),
        "crello": CrelloStreamSource(),
    }


def _draw_boxes(pil_rgb: Image.Image, boxes: list[Any], tw: int) -> Image.Image:
    im = pil_rgb.resize((tw, tw), Image.BILINEAR).copy()
    if boxes:
        dr = ImageDraw.Draw(im)
        for item in boxes:
            x0, y0, x1, y1 = item[:4]
            dr.rectangle([x0 * tw, y0 * tw, x1 * tw, y1 * tw], outline=(0, 255, 180), width=2)
    return im


def run_audit_wild(out_png: Path, design_teacher_onnx: Path, per_source: int = 3) -> dict[str, Any]:
    teacher = DualSaliencyTeacher(design_teacher_onnx, device="cuda")
    sources = _build_wild_sources()
    counts = {k: per_source for k in sources}
    offsets = {"youtube": 500, "behance": 0, "poster100k": 100, "genposter": 200, "crello": 100}

    rows: list[tuple[dict[str, Any], Image.Image, dict[str, Any]]] = []
    with tempfile.TemporaryDirectory(prefix="jt_wild_audit_") as tmp:
        td = Path(tmp)
        recs = _fetch_all_wild_sources(sources, counts, offsets, td)
        for rec in recs:
            with Image.open(td / rec["image_path"]) as im:
                pil_rgb = im.convert("RGB").copy()
            res = teacher.distill(pil_rgb, text_boxes=rec.get("text_boxes") or None)
            rows.append((rec, pil_rgb, res))

    if not rows:
        raise RuntimeError("No wild samples fetched for audit!")

    tw, lh = 196, 22
    cols = ["Original (+boxes)", "DeepGaze IIE", "v8_pro Teacher", "Fused Dual Target"]
    sheet = Image.new("RGB", (4 * tw, len(rows) * (tw + lh) + 28), (14, 16, 22))
    dr = ImageDraw.Draw(sheet)
    fnt = _load_cjk_pil_font(12)
    for ci, cl in enumerate(cols):
        dr.text((ci * tw + 8, 6), cl, fill=(235, 240, 248), font=fnt)

    stats: dict[str, list[float]] = defaultdict(list)
    for ri, (rec, pil_rgb, res) in enumerate(rows):
        oy = 28 + ri * (tw + lh)
        dr.rectangle([0, oy, 4 * tw, oy + lh], fill=(24, 28, 38))
        tag = "OK" if res["accepted"] else "DROP"
        dr.text((8, oy + 4), f"{rec['family']} / {rec['id']}  cc={res['agree_cc']:.3f} [{tag}]", fill=(210, 220, 232), font=fnt)
        sheet.paste(_draw_boxes(pil_rgb, rec.get("text_boxes") or [], tw), (0, oy + lh))
        sheet.paste(_overlay_heatmap(pil_rgb, res["dg_prob"], tw), (tw, oy + lh))
        sheet.paste(_overlay_heatmap(pil_rgb, res["des_prob"], tw), (2 * tw, oy + lh))
        sheet.paste(_overlay_heatmap(pil_rgb, res["fused_prob"], tw), (3 * tw, oy + lh))
        stats[rec["family"]].append(res["agree_cc"])

    out_png.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_png)
    summary = {fam: {"n": len(v), "mean_agree_cc": round(statistics.mean(v), 4)} for fam, v in sorted(stats.items())}
    print(f"[audit-wild] Saved {out_png} ({len(rows)} rows): {summary}", flush=True)
    return summary


def _cc_loss_torch(pred_prob: Any, target_prob: Any, torch: Any) -> Any:
    b = pred_prob.shape[0]
    p = pred_prob.view(b, -1)
    q = target_prob.view(b, -1)
    p = p - p.mean(dim=-1, keepdim=True)
    q = q - q.mean(dim=-1, keepdim=True)
    num = (p * q).sum(dim=-1)
    den = (p.pow(2).sum(dim=-1) * q.pow(2).sum(dim=-1)).clamp(min=1e-8).sqrt()
    return (1.0 - num / den).mean()


def _prepare_sample_item(
    pil_rgb: Image.Image,
    sal_orig_32: np.ndarray,
    *,
    is_wild: bool = False,
    h1s_orig: np.ndarray | None = None,
    h7s_orig: np.ndarray | None = None,
) -> dict[str, Any]:
    """Letterbox image + target saliency map(s) to 384x384 / 32x32 physics tensors."""
    orig_wh = pil_rgb.size
    lb_img, _ = letterbox_rgb_pil(pil_rgb, size=V2_INPUT_SIZE)
    rgb_u8 = np.asarray(lb_img, dtype=np.uint8)
    rgb_chw = np.transpose(rgb_u8.astype(np.float32) / 255.0, (2, 0, 1))
    phys = compute_physics_targets_np(rgb_u8, orig_wh, grid=V2_SAL_GRID, size=V2_INPUT_SIZE)

    def _lb_prob(m: np.ndarray) -> np.ndarray:
        mx = float(m.max())
        norm = np.clip(m / max(1e-8, mx), 0.0, 1.0).astype(np.float32)
        lb = letterbox_heatmap_np(norm, orig_wh, grid=V2_SAL_GRID, size=V2_INPUT_SIZE)
        return normalize_prob_map(lb)

    sal_lb = _lb_prob(sal_orig_32)
    h1_lb = _lb_prob(h1s_orig) if h1s_orig is not None else None
    h7_lb = _lb_prob(h7s_orig) if h7s_orig is not None else None

    return {
        "rgb": rgb_chw,
        "sal": sal_lb,
        "has_horizons": (h1_lb is not None and h7_lb is not None and not is_wild),
        "h1": h1_lb,
        "h3": sal_lb,
        "h7": h7_lb,
        "driver_prior": phys["driver_prior"],
        "dens": phys["dens_target"],
        "active_mask": phys["active_mask"],
        "is_wild": is_wild,
    }


def _collect_ude_anchors(ude_exe: Path, count: int, seed: int, ude_dir: Path) -> list[dict[str, Any]]:
    """Render live graphic design anchors via `ude.exe` into `ude_dir`."""
    ude_specs = generate_graphic_specs(count=int(count), seed=int(seed))
    ude_recs: list[dict[str, Any]] = []
    with GraphicMcpClient(ude_exe, ude_dir) as client:
        for spec in ude_specs:
            build_doc_on_mcp(client, spec)
            rel = f"images/{spec['id']}.png"
            client.call_tool("render_export", {"format": "png", "path": rel})
            rec = dict(spec)
            rec["image_path"] = rel
            rec["_base_dir"] = str(ude_dir)
            ude_recs.append(rec)
    return ude_recs


def _train_step_group(
    torch: Any,
    F: Any,
    model: Any,
    items: list[dict[str, Any]],
    device: Any,
    *,
    nss_weight: float,
    loss_scale: float,
    sal_weight: float = 1.0,
    drv_weight: float = 0.28,
    dens_weight: float = 0.22,
    hor_weight: float = 0.45,
) -> float:
    if not items:
        return 0.0
    rgb_b = torch.from_numpy(np.stack([x["rgb"] for x in items], axis=0)).to(device)
    sal_b = torch.from_numpy(np.stack([x["sal"] for x in items], axis=0)).unsqueeze(1).to(device)
    drv_b = torch.from_numpy(np.stack([x["driver_prior"] for x in items], axis=0)).to(device)
    dens_b = torch.from_numpy(np.stack([x["dens"] for x in items], axis=0)).to(device)
    mask_b = torch.from_numpy(np.stack([x["active_mask"] for x in items], axis=0)).unsqueeze(1).to(device)

    out = model(rgb_b)
    sal_logits = out["sal_logits"]
    sal_probs = out["sal_probs"]
    b, _, g, _ = sal_logits.shape
    log_p = F.log_softmax(sal_logits.view(b, g * g), dim=-1)
    q_flat = sal_b.view(b, g * g)
    kl = -(q_flat * log_p).sum(dim=-1).mean()
    loss_sal = kl + 0.55 * _cc_loss_torch(sal_probs, sal_b, torch)
    if nss_weight > 0.0:
        loss_sal = loss_sal + nss_weight * _nss_top_peak_loss(sal_logits, sal_b, torch)

    d_log = torch.log(out["driver_maps"].clamp(min=1e-6))
    l_dp = F.kl_div(d_log, drv_b, reduction="batchmean") / float(V2_SAL_GRID * V2_SAL_GRID)
    loss_dens = F.mse_loss(out["dens_pred"], dens_b)
    loss = sal_weight * loss_sal + drv_weight * l_dp + dens_weight * loss_dens

    hor_idx = [i for i, x in enumerate(items) if x["has_horizons"]]
    if hor_idx:
        hl = out["sal_horizons_logits"][hor_idx]
        h_tgt = np.stack([np.stack([items[i]["h1"], items[i]["h3"], items[i]["h7"]], axis=0) for i in hor_idx], axis=0)
        ht = torch.from_numpy(h_tgt).to(device)
        bh, ch, gh, _ = hl.shape
        lp_h = F.log_softmax(hl.view(bh * ch, gh * gh), dim=-1)
        tp_h = ht.view(bh * ch, gh * gh)
        loss = loss + hor_weight * (-(tp_h * lp_h).sum(dim=-1).mean())

    (loss * float(loss_scale)).backward()
    return float(loss.detach().cpu().item())


def _train_step_replay(
    torch: Any,
    F: Any,
    model: Any,
    batch_tuple: tuple[Any, Any, Any, Any, list[Any]],
    loss_scale: float,
    *,
    with_ranking: bool = False,
) -> float:
    r_rgb, r_sal, r_drv, r_dens, r_regs = batch_tuple
    out = model(r_rgb)
    if with_ranking:
        loss = float(loss_scale) * (
            jt_train.kl_cc_loss(out["sal_logits"], r_sal)
            + 0.45 * jt_train.pairwise_region_ranking_loss(out["sal_probs"], r_regs, margin=0.05)
            + 0.85 * jt_train.driver_disentanglement_loss(out["driver_maps"], r_drv)
            + 0.25 * F.mse_loss(out["dens_pred"], r_dens)
        )
    else:
        loss = float(loss_scale) * (
            jt_train.kl_cc_loss(out["sal_logits"], r_sal)
            + 1.0 * jt_train.driver_disentanglement_loss(out["driver_maps"], r_drv)
            + 0.30 * F.mse_loss(out["dens_pred"], r_dens)
        )
    loss.backward()
    return float(loss.detach().cpu().item())


def run_train_v10(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    random.seed(int(args.seed))
    np.random.seed(int(args.seed))
    torch.manual_seed(int(args.seed))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    teacher = DualSaliencyTeacher(Path(args.design_teacher_onnx), device=str(device), min_agree_cc=float(args.min_agree_cc))

    model = build_model_v2(backbone_name=args.backbone, pretrained=True)
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        state = (ckpt.get("model_state") or ckpt.get("model") or ckpt) if isinstance(ckpt, dict) else ckpt
        model.load_state_dict(state, strict=True)
        print(f"[v10] Resumed weights from {args.resume}", flush=True)
    model = model.to(device)

    backbone_params = list(model.backbone.parameters())
    bb_ids = {id(p) for p in backbone_params}
    head_params = [p for p in model.parameters() if id(p) not in bb_ids]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": float(args.backbone_lr)},
            {"params": head_params, "lr": float(args.head_lr)},
        ],
        weight_decay=1e-4,
    )
    total_chunks = int(args.chunks)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, total_chunks * int(args.epochs_per_chunk)), eta_min=1e-6
    )

    color_replay_path = Path(args.replay_jsonl) if args.replay_jsonl else None
    notan_replay_path = Path(args.replay_notan_jsonl) if args.replay_notan_jsonl else None
    color_replay_recs = jt_train.load_jsonl(color_replay_path) if color_replay_path and color_replay_path.is_file() else []
    notan_replay_recs = jt_train.load_jsonl(notan_replay_path) if notan_replay_path and notan_replay_path.is_file() else []
    notan_val_path = Path(args.eval_notan_val) if args.eval_notan_val else None
    color_val_path = Path(args.eval_color_val) if args.eval_color_val else None

    imp_src = Imp1kStreamSource()
    uey_train_src = UEyesStreamSource(split="Train", window="3s", multi_horizon=True)
    uey_val_src = UEyesStreamSource(split="Test", window="3s", multi_horizon=True)
    pku_src = PkuPosterStreamSource()
    wild_sources = _build_wild_sources()

    history: list[dict[str, Any]] = []
    best_val_cc = -1.0
    total_wild = 0
    total_real = 0

    try:
        with tempfile.TemporaryDirectory(prefix="jt_v10_val_") as val_tmp:
            val_dir = Path(val_tmp)
            val_imp, _ = audit_chunk(imp_src.fetch_chunk(int(args.val_imp1k_offset), int(args.val_imp1k_count), val_dir), val_dir)
            val_uey, _ = audit_chunk(uey_val_src.fetch_chunk(int(args.val_ueyes_offset), int(args.val_ueyes_count), val_dir), val_dir)
            human_val_recs = val_imp + val_uey
            print(f"[v10] Preloaded human_val n={len(human_val_recs)} (Imp1k={len(val_imp)}, UEyes={len(val_uey)})", flush=True)

            ude_dir = val_dir / "ude_anchors"
            ude_dir.mkdir(parents=True, exist_ok=True)
            ude_recs: list[dict[str, Any]] = []
            if args.ude and int(args.ude_replay_count) > 0:
                ude_recs = _collect_ude_anchors(Path(args.ude), int(args.ude_replay_count), int(args.seed) + 77, ude_dir)
                print(f"[v10] Collected {len(ude_recs)} live UDE graphic anchors", flush=True)

            for ch in range(total_chunks):
                with tempfile.TemporaryDirectory(prefix=f"jt_v10_c{ch + 1}_") as tmp:
                    td = Path(tmp)
                    wild_counts = {
                        "youtube": int(args.yt_per_chunk),
                        "behance": int(args.behance_per_chunk),
                        "poster100k": int(args.p100k_per_chunk),
                        "genposter": int(args.genposter_per_chunk),
                        "crello": int(args.crello_per_chunk),
                    }
                    wild_offsets = {
                        "youtube": int(args.yt_offset) + ch * int(args.yt_per_chunk),
                        "behance": ch * int(args.behance_per_chunk),
                        "poster100k": int(args.p100k_offset) + ch * int(args.p100k_per_chunk),
                        "genposter": int(args.genposter_offset) + ch * int(args.genposter_per_chunk),
                        "crello": int(args.crello_offset) + ch * int(args.crello_per_chunk),
                    }
                    wild_recs = _fetch_all_wild_sources(wild_sources, wild_counts, wild_offsets, td)

                    wild_items: list[dict[str, Any]] = []
                    dropped = 0
                    agree_list: list[float] = []
                    for rec in wild_recs:
                        with Image.open(td / rec["image_path"]) as im:
                            pil_rgb = im.convert("RGB").copy()
                        res = teacher.distill(pil_rgb, text_boxes=rec.get("text_boxes") or None)
                        agree_list.append(res["agree_cc"])
                        if not res["accepted"]:
                            dropped += 1
                            continue
                        wild_items.append(_prepare_sample_item(pil_rgb, res["fused_prob"], is_wild=True))
                    mean_agree = round(statistics.mean(agree_list), 4) if agree_list else 0.0
                    print(
                        f"[v10] Chunk {ch + 1}/{total_chunks} wild distilled: accepted={len(wild_items)} dropped={dropped} mean_agree_cc={mean_agree}",
                        flush=True,
                    )

                    imp_clean, _ = audit_chunk(
                        imp_src.fetch_chunk(int(args.imp1k_offset) + ch * int(args.imp1k_per_chunk), int(args.imp1k_per_chunk), td), td
                    )
                    uey_clean, _ = audit_chunk(
                        uey_train_src.fetch_chunk(int(args.ueyes_offset) + ch * int(args.ueyes_per_chunk), int(args.ueyes_per_chunk), td), td
                    )
                    pku_clean, _ = audit_chunk(
                        pku_src.fetch_chunk(int(args.pku_offset) + ch * int(args.pku_per_chunk), int(args.pku_per_chunk), td), td
                    )
                    real_items: list[dict[str, Any]] = []
                    for rec in imp_clean + uey_clean + pku_clean:
                        with Image.open(td / rec["image_path"]) as im:
                            pil_rgb = im.convert("RGB").copy()
                        with Image.open(td / rec["target_sal_path"]) as sm:
                            sal_arr = np.asarray(sm.convert("L").resize((V2_SAL_GRID, V2_SAL_GRID), Image.BILINEAR), dtype=np.float32) / 255.0
                        h1_arr = h7_arr = None
                        if rec.get("target_sal_1s_path") and rec.get("target_sal_7s_path"):
                            with Image.open(td / rec["target_sal_1s_path"]) as f1:
                                h1_arr = np.asarray(f1.convert("L").resize((V2_SAL_GRID, V2_SAL_GRID), Image.BILINEAR), dtype=np.float32) / 255.0
                            with Image.open(td / rec["target_sal_7s_path"]) as f7:
                                h7_arr = np.asarray(f7.convert("L").resize((V2_SAL_GRID, V2_SAL_GRID), Image.BILINEAR), dtype=np.float32) / 255.0
                        real_items.append(_prepare_sample_item(pil_rgb, sal_arr, is_wild=False, h1s_orig=h1_arr, h7s_orig=h7_arr))

                torch.cuda.empty_cache()
                total_wild += len(wild_items)
                total_real += len(real_items)
                rng = random.Random(int(args.seed) + ch * 101)
                bs = max(2, int(args.batch_size))
                steps_per_epoch = max(1, (len(real_items) + len(wild_items)) // bs)

                model.train()
                losses: list[float] = []
                for _ep in range(int(args.epochs_per_chunk)):
                    rng.shuffle(real_items)
                    rng.shuffle(wild_items)
                    for st in range(steps_per_epoch):
                        optimizer.zero_grad(set_to_none=True)
                        step_loss = 0.0
                        n_r = max(1, bs // 2)
                        n_w = max(1, bs // 2)
                        b_r = [real_items[(st * n_r + i) % len(real_items)] for i in range(n_r)] if real_items else []
                        b_w = [wild_items[(st * n_w + i) % len(wild_items)] for i in range(n_w)] if wild_items else []
                        if b_r:
                            step_loss += _train_step_group(
                                torch, F, model, b_r, device, nss_weight=float(args.nss_weight), loss_scale=0.55, sal_weight=1.0, drv_weight=0.28, dens_weight=0.22, hor_weight=0.45
                            )
                        if b_w:
                            step_loss += _train_step_group(
                                torch, F, model, b_w, device, nss_weight=float(args.nss_weight), loss_scale=0.45, sal_weight=0.85, drv_weight=0.22, dens_weight=0.18, hor_weight=0.0
                            )
                        if color_replay_recs and color_replay_path:
                            b_col = _load_replay_batch_v2(rng.sample(color_replay_recs, min(4, len(color_replay_recs))), color_replay_path.parent, jt_train, torch, device)
                            step_loss += _train_step_replay(torch, F, model, b_col, loss_scale=0.45, with_ranking=False)
                        if notan_replay_recs and notan_replay_path:
                            b_not = _load_replay_batch_v2(rng.sample(notan_replay_recs, min(4, len(notan_replay_recs))), notan_replay_path.parent, jt_train, torch, device)
                            step_loss += _train_step_replay(torch, F, model, b_not, loss_scale=0.35, with_ranking=False)
                        if ude_recs:
                            b_ude = _load_replay_batch_v2(rng.sample(ude_recs, min(4, len(ude_recs))), ude_dir, jt_train, torch, device)
                            step_loss += _train_step_replay(torch, F, model, b_ude, loss_scale=0.35, with_ranking=True)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                        optimizer.step()
                        losses.append(step_loss)
                    scheduler.step()

                model.eval()
                hval = _eval_human_v2(model, human_val_recs, val_dir, torch, device)
                nval = _eval_foundation_v2(model, notan_val_path, torch, device) if notan_val_path else {"n": 0, "top1": 1.0, "order": 1.0, "driver": 1.0}
                cval = _eval_foundation_v2(model, color_val_path, torch, device) if color_val_path else {"n": 0, "top1": 1.0, "order": 1.0, "driver": 1.0}
                mean_loss = round(statistics.mean(losses), 4) if losses else 0.0

                history.append(
                    {
                        "chunk": ch + 1,
                        "wild": len(wild_items),
                        "wild_dropped": dropped,
                        "wild_agree_cc": mean_agree,
                        "real": len(real_items),
                        "imp1k": len(imp_clean),
                        "ueyes": len(uey_clean),
                        "pku_cn": len(pku_clean),
                        "mean_loss": mean_loss,
                        "human_val": hval,
                        "notan_val": nval,
                        "color_val": cval,
                    }
                )
                print(
                    f"[v10] Chunk {ch + 1}/{total_chunks} loss={mean_loss:.4f} "
                    f"human_cc={hval['cc']:.4f} top_hit={hval['top_hit']:.4f} h_cc={hval.get('h_cc')} "
                    f"notan={nval['top1']:.3f}/{nval['driver']:.3f} color={cval['top1']:.3f}/{cval['driver']:.3f}",
                    flush=True,
                )

                ckpt_payload = {
                    "stage": args.stage_label,
                    "backbone": args.backbone,
                    "chunk": ch + 1,
                    "model": model.state_dict(),
                    "val_cc": hval["cc"],
                    "human_val": hval,
                }
                torch.save(ckpt_payload, out_dir / "latest.pt")
                gate_ok = nval["top1"] >= 0.95 and cval["driver"] >= 0.80
                if gate_ok and hval["cc"] > best_val_cc:
                    best_val_cc = hval["cc"]
                    torch.save(ckpt_payload, out_dir / "best.pt")
                    print(f"[v10] NEW BEST best.pt val_cc={best_val_cc:.4f}", flush=True)

                (out_dir / "metrics.json").write_text(
                    json.dumps(
                        {
                            "stage": args.stage_label,
                            "backbone": args.backbone,
                            "total_wild_samples": total_wild,
                            "total_real_samples": total_real,
                            "best_val_cc": best_val_cc if best_val_cc > 0 else None,
                            "history": history,
                        },
                        indent=2,
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
                gc.collect()
    finally:
        imp_src.close()
        uey_train_src.close()
        uey_val_src.close()
        pku_src.close()

    src_pt = out_dir / "best.pt" if (out_dir / "best.pt").is_file() else out_dir / "latest.pt"
    ckpt = torch.load(src_pt, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt.get("model") or ckpt.get("model_state") or ckpt)
    onnx_path = out_dir / args.onnx_name
    export_onnx_v2_pro(model, onnx_path, input_size=V2_INPUT_SIZE)
    print(f"[v10] Exported {onnx_path} from {src_pt.name} (best_val_cc={best_val_cc:.4f})", flush=True)
    return {"onnx_path": str(onnx_path), "best_val_cc": best_val_cc, "total_wild": total_wild, "total_real": total_real}


def run_eval_wild(args: argparse.Namespace) -> dict[str, Any]:
    import onnxruntime as ort

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    teacher = DualSaliencyTeacher(Path(args.design_teacher_onnx), device="cuda")
    specs: list[tuple[str, Path]] = []
    for raw in args.models:
        lbl, p = raw.split("=", 1)
        specs.append((lbl.strip(), Path(p.strip())))
    sessions = {lbl: ort.InferenceSession(str(p), providers=["CPUExecutionProvider"]) for lbl, p in specs}

    sources = _build_wild_sources()
    counts = {"youtube": 4, "behance": 4, "poster100k": 4, "genposter": 4, "crello": 4}
    offsets = {"youtube": 20000, "behance": 20, "poster100k": 5000, "genposter": 50000, "crello": 15000}

    scores: dict[str, list[dict[str, float]]] = {lbl: [] for lbl in sessions}
    by_fam: dict[str, dict[str, list[float]]] = {lbl: defaultdict(list) for lbl in sessions}
    picked: list[tuple[dict[str, Any], Image.Image, np.ndarray, dict[str, np.ndarray]]] = []
    seen_fam: set[str] = set()

    with tempfile.TemporaryDirectory(prefix="jt_wild_eval_") as tmp:
        td = Path(tmp)
        recs = _fetch_all_wild_sources(sources, counts, offsets, td)
        print(f"[eval-wild] Loaded {len(recs)} strictly unseen wild designs", flush=True)
        for rec in recs:
            with Image.open(td / rec["image_path"]) as im:
                pil_rgb = im.convert("RGB").copy()
            orig_wh = pil_rgb.size
            dg_prob = teacher.predict_deepgaze(pil_rgb)
            lb_img, _ = letterbox_rgb_pil(pil_rgb, size=V2_INPUT_SIZE)
            inp = np.transpose(np.asarray(lb_img, dtype=np.float32) / 255.0, (2, 0, 1))[np.newaxis].astype(np.float32)
            pm: dict[str, np.ndarray] = {}
            for lbl, sess in sessions.items():
                outs = sess.run(None, {sess.get_inputs()[0].name: inp})
                sal = unletterbox_saliency_np(outs[0][0], orig_wh, size=V2_INPUT_SIZE, out_grid=V2_SAL_GRID)
                m = compute_saliency_metrics(sal, dg_prob)
                scores[lbl].append(m)
                by_fam[lbl][rec["family"]].append(m["cc"])
                pm[lbl] = sal
            if rec["family"] not in seen_fam:
                seen_fam.add(rec["family"])
                picked.append((rec, pil_rgb, dg_prob, pm))
            elif len(picked) < 10:
                picked.append((rec, pil_rgb, dg_prob, pm))

    report: dict[str, Any] = {"models": {}}
    for lbl in sessions:
        items = scores[lbl]
        if not items:
            continue
        agg = {
            "n": len(items),
            "cc_vs_dg": round(statistics.mean(m["cc"] for m in items), 4),
            "kl_vs_dg": round(statistics.mean(m["kl"] for m in items), 4),
            "sim_vs_dg": round(statistics.mean(m["sim"] for m in items), 4),
            "top_hit": round(statistics.mean(m["top_hit"] for m in items), 4),
            "families": {f: round(statistics.mean(v), 4) for f, v in sorted(by_fam[lbl].items())},
        }
        report["models"][lbl] = agg
        print(
            f"[eval-wild] {lbl:<12} CC={agg['cc_vs_dg']:.4f} KL={agg['kl_vs_dg']:.4f} SIM={agg['sim_vs_dg']:.4f} TopHit={agg['top_hit']:.4f}",
            flush=True,
        )

    cmp_labels = [l for l, _ in specs][-2:]
    if picked and cmp_labels:
        tw, lh = 196, 22
        cols = ["Original", "DeepGaze IIE", *cmp_labels]
        sh = Image.new("RGB", (len(cols) * tw, len(picked) * (tw + lh) + 28), (14, 16, 22))
        dr = ImageDraw.Draw(sh)
        fnt = _load_cjk_pil_font(12)
        for ci, cl in enumerate(cols):
            dr.text((ci * tw + 8, 6), cl, fill=(235, 240, 248), font=fnt)
        for ri, (rec, pil_rgb, dg_prob, pm) in enumerate(picked):
            oy = 28 + ri * (tw + lh)
            dr.rectangle([0, oy, len(cols) * tw, oy + lh], fill=(24, 28, 38))
            dr.text((8, oy + 4), f"{rec['family']} / {rec['id']}", fill=(210, 220, 232), font=fnt)
            sh.paste(pil_rgb.resize((tw, tw), Image.BILINEAR), (0, oy + lh))
            sh.paste(_overlay_heatmap(pil_rgb, dg_prob, tw), (tw, oy + lh))
            for ci, cl in enumerate(cmp_labels):
                sh.paste(_overlay_heatmap(pil_rgb, pm[cl], tw), ((2 + ci) * tw, oy + lh))
        sh.save(out_dir / "v10_wild_unseen_audit.png")

    (out_dir / "v10_wild_eval.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Jiangtun v10_wild dual-teacher streaming pipeline")
    parser.add_argument("--audit-wild", type=str, default=None)
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--eval-wild", action="store_true")

    parser.add_argument("--design-teacher-onnx", type=str, required=True)
    parser.add_argument("--min-agree-cc", type=float, default=0.20)
    parser.add_argument("--backbone", type=str, default="convnext_pico")
    parser.add_argument("--stage-label", type=str, default="v10_wild")
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--nss-weight", type=float, default=0.15)
    parser.add_argument("--chunks", type=int, default=8)
    parser.add_argument("--epochs-per-chunk", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--backbone-lr", type=float, default=2.5e-5)
    parser.add_argument("--head-lr", type=float, default=1.0e-4)
    parser.add_argument("--seed", type=int, default=101)

    parser.add_argument("--yt-offset", type=int, default=0)
    parser.add_argument("--yt-per-chunk", type=int, default=50)
    parser.add_argument("--behance-per-chunk", type=int, default=24)
    parser.add_argument("--p100k-offset", type=int, default=0)
    parser.add_argument("--p100k-per-chunk", type=int, default=40)
    parser.add_argument("--genposter-offset", type=int, default=0)
    parser.add_argument("--genposter-per-chunk", type=int, default=40)
    parser.add_argument("--crello-offset", type=int, default=0)
    parser.add_argument("--crello-per-chunk", type=int, default=30)

    parser.add_argument("--imp1k-offset", type=int, default=0)
    parser.add_argument("--imp1k-per-chunk", type=int, default=60)
    parser.add_argument("--ueyes-offset", type=int, default=0)
    parser.add_argument("--ueyes-per-chunk", type=int, default=100)
    parser.add_argument("--pku-offset", type=int, default=0)
    parser.add_argument("--pku-per-chunk", type=int, default=60)

    parser.add_argument("--ude", type=str, default=None)
    parser.add_argument("--ude-replay-count", type=int, default=120)
    parser.add_argument("--replay-jsonl", type=str, default=None)
    parser.add_argument("--replay-notan-jsonl", type=str, default=None)
    parser.add_argument("--eval-notan-val", type=str, default=None)
    parser.add_argument("--eval-color-val", type=str, default=None)
    parser.add_argument("--val-imp1k-offset", type=int, default=840)
    parser.add_argument("--val-imp1k-count", type=int, default=30)
    parser.add_argument("--val-ueyes-offset", type=int, default=40)
    parser.add_argument("--val-ueyes-count", type=int, default=40)

    parser.add_argument("--output-dir", type=str, default="out/v10_wild")
    parser.add_argument("--onnx-name", type=str, default="jiangtun-v10-wild.onnx")
    parser.add_argument("--models", nargs="+", default=[])
    args = parser.parse_args(argv)

    if args.audit_wild:
        run_audit_wild(Path(args.audit_wild), Path(args.design_teacher_onnx))
        return 0
    if args.train:
        run_train_v10(args)
        return 0
    if args.eval_wild:
        run_eval_wild(args)
        return 0
    parser.error("Specify one of --audit-wild, --train, or --eval-wild")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

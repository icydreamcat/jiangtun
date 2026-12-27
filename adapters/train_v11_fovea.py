"""Jiangtun-Fovea (v3) trainer & evaluator: Static self-bootstrapping + Real Video Streaming.

Modes:
- ``--train-static``: Stage A — 6 zero-disk chunks training ``PeripheralEncoder``
  (`256x256`) + ``FoveaEncoder`` (`192x192` full-res ROI crops) + ``CortexCore``
  with progressive causal BPTT (`t=0 -> t=1(1s) -> t=2(3s) -> t=3(7s)`).
- ``--eval-bootstrap``: Measures exact `t = 0, 1, 2, 3, 4` self-bootstrapping
  curve on 70 unseen human designs, 8 unseen PKU CN posters, and renders
  ``v11_fovea_saccades_audit.png`` with numbered saccade boxes.
- ``--train-video``: Stage B — resumes from ``best_static.pt`` and trains
  continuous streaming BPTT on real human eye-tracked ``SalTempto`` 1080p MP4s,
  ``Pexels`` HD MP4s (motion-boosted dual teacher), and live ``ude.exe``
  motion-graphics clips with exact ``M`` (Motion) driver GT + static replay.
- ``--eval-video``: Evaluates held-out ``SalTempto`` Validation split (10 real
  1080p videos) comparing stateless ``v10_wild`` vs streaming ``v11_fovea`` and
  renders ``v11_video_stream_audit.png``.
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
from adapters.train_v8_pro import _nss_top_peak_loss
from adapters.video_sources import (
    PexelsVideoStreamSource,
    SalTemptoVideoSource,
    compute_motion_energy_map,
    generate_ude_motion_clips,
)
from adapters.wild_sources import (
    BehanceShowcaseStreamSource,
    CrelloStreamSource,
    GenPosterStreamSource,
    Poster100KStreamSource,
    YouTubeThumbStreamSource,
)
from jiangtun import train as jt_train
from jiangtun.fovea_model import (
    CORTEX_DIM,
    FOVEA_SIZE,
    PERIPH_DIM,
    PERIPH_SIZE,
    SAL_GRID,
    build_fovea_net,
    crop_fovea_pil,
    export_fovea_onnx,
    make_luma_256_np,
    paste_fovea_tensor,
    select_next_saccade_np,
)
from jiangtun.v2_model import (
    compute_physics_targets_np,
    letterbox_bbox_norm,
    letterbox_heatmap_np,
    letterbox_rgb_pil,
    unletterbox_saliency_np,
)


def _cc_loss_torch(pred_prob: Any, target_prob: Any, torch: Any) -> Any:
    b = pred_prob.shape[0]
    p = pred_prob.view(b, -1)
    q = target_prob.view(b, -1)
    p = p - p.mean(dim=-1, keepdim=True)
    q = q - q.mean(dim=-1, keepdim=True)
    num = (p * q).sum(dim=-1)
    den = (p.pow(2).sum(dim=-1) * q.pow(2).sum(dim=-1)).clamp(min=1e-8).sqrt()
    return (1.0 - num / den).mean()


def _sal_loss_fn(sal_logits: Any, sal_probs: Any, tgt_prob: Any, torch: Any, F: Any, nss_w: float = 0.12) -> Any:
    b, _, g, _ = sal_logits.shape
    lp = F.log_softmax(sal_logits.view(b, g * g), dim=-1)
    qf = tgt_prob.view(b, g * g)
    kl = -(qf * lp).sum(dim=-1).mean()
    loss = kl + 0.55 * _cc_loss_torch(sal_probs, tgt_prob, torch)
    if nss_w > 0.0:
        loss = loss + nss_w * _nss_top_peak_loss(sal_logits, tgt_prob, torch)
    return loss


def _prepare_static_item(
    pil_rgb: Image.Image,
    sal_orig_32: np.ndarray,
    *,
    h1s_orig: np.ndarray | None = None,
    h7s_orig: np.ndarray | None = None,
    regions_gt: list[dict[str, Any]] | None = None,
    driver_mask_gt: np.ndarray | None = None,
) -> dict[str, Any]:
    orig_wh = pil_rgb.size
    lb_img, _ = letterbox_rgb_pil(pil_rgb, size=PERIPH_SIZE)
    rgb_u8 = np.asarray(lb_img, dtype=np.uint8)
    rgb_chw = np.transpose(rgb_u8.astype(np.float32) / 255.0, (2, 0, 1))
    luma_256 = make_luma_256_np(rgb_u8)
    phys = compute_physics_targets_np(rgb_u8, orig_wh, grid=SAL_GRID, size=PERIPH_SIZE)

    def _lb_prob(m: np.ndarray) -> np.ndarray:
        mx = float(m.max())
        norm = np.clip(m / max(1e-8, mx), 0.0, 1.0).astype(np.float32)
        return normalize_prob_map(letterbox_heatmap_np(norm, orig_wh, grid=SAL_GRID, size=PERIPH_SIZE))

    sal_lb = _lb_prob(sal_orig_32)
    h1_lb = _lb_prob(h1s_orig) if h1s_orig is not None else sal_lb
    h7_lb = _lb_prob(h7s_orig) if h7s_orig is not None else sal_lb

    lb_regs = None
    if regions_gt is not None:
        lb_regs = []
        for reg in regions_gt:
            nr = dict(reg)
            nr["bbox"] = letterbox_bbox_norm(reg["bbox"], orig_wh, size=PERIPH_SIZE)
            lb_regs.append(nr)

    return {
        "pil_rgb": pil_rgb,  # kept in RAM for true full-resolution foveal crops!
        "orig_wh": orig_wh,
        "rgb": rgb_chw,
        "luma": luma_256,
        "sal": sal_lb,
        "h1": h1_lb,
        "h3": sal_lb,
        "h7": h7_lb,
        "has_horizons": (h1s_orig is not None and h7s_orig is not None),
        "driver_prior": driver_mask_gt if driver_mask_gt is not None else phys["driver_prior"],
        "is_gt_driver": driver_mask_gt is not None,
        "dens": phys["dens_target"],
        "regions_gt": lb_regs,
    }


def _rollout_static_steps(
    model: Any,
    items: list[dict[str, Any]],
    device: Any,
    torch: Any,
    *,
    num_saccades: int = 3,
    train_mode: bool = True,
) -> tuple[list[dict[str, Any]], list[list[tuple[float, float, float, float]]]]:
    """Run ``t=0`` (periph glance) + ``num_saccades`` full-res foveal hops."""
    b = len(items)
    rgb_b = torch.from_numpy(np.stack([x["rgb"] for x in items], axis=0)).to(device)
    lum_b = torch.from_numpy(np.stack([x["luma"] for x in items], axis=0)).to(device)

    fp, rp = model.encode_periph(rgb_b, lum_b)  # static: prev_luma == cur_luma (dL == 0)
    h, vis, prev_sal = model.init_state(b, device)
    zero_fov = torch.zeros((b, PERIPH_DIM, SAL_GRID, SAL_GRID), device=device)
    zero_msk = torch.zeros((b, 1, SAL_GRID, SAL_GRID), device=device)

    outs: list[dict[str, Any]] = []
    boxes_per_step: list[list[tuple[float, float, float, float]]] = []

    out0 = model.cortex(fp, rp, zero_fov, zero_msk, h, vis, prev_sal)
    outs.append(out0)
    h, vis, prev_sal = out0["h_out"], out0["visited_out"], out0["sal_probs"]

    for _hop in range(num_saccades):
        sal_np = prev_sal.detach().cpu().numpy()
        vis_np = vis.detach().cpu().numpy()
        fov_imgs = []
        orig_boxes = []
        lb_boxes = []
        for i, it in enumerate(items):
            _, c_orig, c_lb = select_next_saccade_np(sal_np[i, 0], vis_np[i, 0], it["orig_wh"], size=PERIPH_SIZE)
            fov_pil = crop_fovea_pil(it["pil_rgb"], c_orig, out_size=FOVEA_SIZE)
            fov_imgs.append(np.transpose(np.asarray(fov_pil, dtype=np.float32) / 255.0, (2, 0, 1)))
            orig_boxes.append(c_orig)
            lb_boxes.append(c_lb)
        fov_t = torch.from_numpy(np.stack(fov_imgs, axis=0)).to(device)
        f_fov = model.encode_fovea(fov_t)
        canvas, msk = paste_fovea_tensor(f_fov, lb_boxes, grid=SAL_GRID, torch_mod=torch)
        out_k = model.cortex(fp, rp, canvas, msk, h, vis, prev_sal)
        outs.append(out_k)
        boxes_per_step.append(orig_boxes)
        h, vis, prev_sal = out_k["h_out"], out_k["visited_out"], out_k["sal_probs"]

    return outs, boxes_per_step


def _step_static_group(
    model: Any,
    items: list[dict[str, Any]],
    device: Any,
    torch: Any,
    F: Any,
    *,
    nss_w: float,
    loss_scale: float,
    num_saccades: int = 3,
    with_ranking: bool = False,
) -> float:
    if not items:
        return 0.0
    outs, _ = _rollout_static_steps(model, items, device, torch, num_saccades=num_saccades, train_mode=True)
    sal_b = torch.from_numpy(np.stack([x["sal"] for x in items], axis=0)).unsqueeze(1).to(device)
    h1_b = torch.from_numpy(np.stack([x["h1"] for x in items], axis=0)).unsqueeze(1).to(device)
    h7_b = torch.from_numpy(np.stack([x["h7"] for x in items], axis=0)).unsqueeze(1).to(device)
    drv_b = torch.from_numpy(np.stack([x["driver_prior"] for x in items], axis=0)).to(device)
    dens_b = torch.from_numpy(np.stack([x["dens"] for x in items], axis=0)).to(device)

    # Progressive causal supervision: t=0(0.25) < t=1(0.55) < t=2(0.85) < t=3(1.20)
    step_weights = [0.25, 0.55, 0.85, 1.20]
    total_sal = torch.tensor(0.0, device=device)
    step_losses = []
    for ti, out_t in enumerate(outs):
        w = step_weights[min(ti, len(step_weights) - 1)]
        if ti in (0, 1):
            tgt = h1_b
        elif ti == 2:
            tgt = sal_b
        else:
            tgt = h7_b
        lt = _sal_loss_fn(out_t["sal_logits"], out_t["sal_probs"], tgt, torch, F, nss_w=nss_w)
        step_losses.append(lt)
        total_sal = total_sal + w * lt
    total_sal = total_sal / sum(step_weights[: len(outs)])
    # Explicit monotonic refinement bonus so t=3 beats t=0 on static refinement
    if len(step_losses) >= 4 and not any(x["has_horizons"] for x in items):
        total_sal = total_sal + 0.15 * F.relu(step_losses[-1] - step_losses[0] + 0.01)

    # Driver & density supervised on converged steps t=2,3
    final_out = outs[-1]
    if items[0]["is_gt_driver"]:
        l_drv = jt_train.driver_disentanglement_loss(final_out["driver_maps"], drv_b)
    else:
        d_log = torch.log(final_out["driver_maps"].clamp(min=1e-6))
        l_drv = F.kl_div(d_log, drv_b, reduction="batchmean") / float(SAL_GRID * SAL_GRID)
    l_dens = F.mse_loss(final_out["dens_pred"], dens_b)
    loss = total_sal + (0.65 if items[0]["is_gt_driver"] else 0.25) * l_drv + 0.25 * l_dens

    if with_ranking and all(x["regions_gt"] for x in items):
        reg_lists = [x["regions_gt"] for x in items]
        loss = loss + 0.45 * jt_train.pairwise_region_ranking_loss(final_out["sal_probs"], reg_lists, margin=0.05)

    (loss * float(loss_scale)).backward()
    return float(loss.detach().cpu().item())


def _load_replay_static_items(records: list[dict[str, Any]], root: Path) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for rec in records:
        rec_root = Path(str(rec["_base_dir"])) if rec.get("_base_dir") else root
        with Image.open(rec_root / rec["image_path"]) as im:
            pil_rgb = im.convert("RGB").copy()
        tgt = jt_train.rasterize_targets(rec, grid=SAL_GRID, base_dir=rec_root)
        sal = tgt["target_sal"]
        if sal.ndim == 3:
            sal = sal[0]
        items.append(
            _prepare_static_item(
                pil_rgb,
                sal,
                regions_gt=list(rec.get("regions_gt") or []),
                driver_mask_gt=tgt["target_driver_mask"],
            )
        )
    return items


def _eval_bootstrap_core(
    model: Any,
    val_items: list[dict[str, Any]],
    device: Any,
    torch: Any,
    *,
    max_saccades: int = 4,
) -> dict[str, Any]:
    model.eval()
    per_t: dict[int, list[dict[str, float]]] = defaultdict(list)
    causal_t: dict[str, list[float]] = {"t1_vs_1s": [], "t2_vs_3s": [], "t3_vs_7s": []}
    with torch.no_grad():
        for i in range(0, len(val_items), 8):
            chunk = val_items[i : i + 8]
            outs, _ = _rollout_static_steps(model, chunk, device, torch, num_saccades=max_saccades, train_mode=False)
            for ti, out_t in enumerate(outs):
                probs = out_t["sal_probs"][:, 0].detach().cpu().numpy()
                for bi, it in enumerate(chunk):
                    sal_orig = unletterbox_saliency_np(probs[bi], it["orig_wh"], size=PERIPH_SIZE, out_grid=SAL_GRID)
                    per_t[ti].append(compute_saliency_metrics(sal_orig, it["gt_sal_3s"]))
                    if it.get("gt_sal_1s") is not None and ti == 1:
                        causal_t["t1_vs_1s"].append(compute_saliency_metrics(sal_orig, it["gt_sal_1s"])["cc"])
                    if ti == 2 and it.get("gt_sal_1s") is not None:
                        causal_t["t2_vs_3s"].append(compute_saliency_metrics(sal_orig, it["gt_sal_3s"])["cc"])
                    if it.get("gt_sal_7s") is not None and ti == 3:
                        causal_t["t3_vs_7s"].append(compute_saliency_metrics(sal_orig, it["gt_sal_7s"])["cc"])
    curve = {
        f"t{ti}": {
            "cc": round(statistics.mean(m["cc"] for m in ml), 4),
            "kl": round(statistics.mean(m["kl"] for m in ml), 4),
            "sim": round(statistics.mean(m["sim"] for m in ml), 4),
            "top_hit": round(statistics.mean(m["top_hit"] for m in ml), 4),
        }
        for ti, ml in sorted(per_t.items())
    }
    causal = {k: round(statistics.mean(v), 4) for k, v in causal_t.items() if v}
    return {"curve": curve, "causal_ueyes": causal}


def _load_human_eval_items(
    imp_src: Imp1kStreamSource,
    uey_src: UEyesStreamSource,
    imp_off: int,
    imp_cnt: int,
    uey_off: int,
    uey_cnt: int,
    root: Path,
) -> list[dict[str, Any]]:
    imp_c, _ = audit_chunk(imp_src.fetch_chunk(imp_off, imp_cnt, root), root)
    uey_c, _ = audit_chunk(uey_src.fetch_chunk(uey_off, uey_cnt, root), root)
    out: list[dict[str, Any]] = []
    for rec in imp_c + uey_c:
        with Image.open(root / rec["image_path"]) as im:
            pil_rgb = im.convert("RGB").copy()
        with Image.open(root / rec["target_sal_path"]) as sm:
            g3 = np.asarray(sm.convert("L").resize((SAL_GRID, SAL_GRID), Image.BILINEAR), dtype=np.float32) / 255.0
        g1 = g7 = None
        if rec.get("target_sal_1s_path") and rec.get("target_sal_7s_path"):
            with Image.open(root / rec["target_sal_1s_path"]) as f1:
                g1 = np.asarray(f1.convert("L").resize((SAL_GRID, SAL_GRID), Image.BILINEAR), dtype=np.float32) / 255.0
            with Image.open(root / rec["target_sal_7s_path"]) as f7:
                g7 = np.asarray(f7.convert("L").resize((SAL_GRID, SAL_GRID), Image.BILINEAR), dtype=np.float32) / 255.0
        item = _prepare_static_item(pil_rgb, g3, h1s_orig=g1, h7s_orig=g7)
        item["id"] = rec["id"]
        item["family"] = rec["family"]
        item["gt_sal_3s"] = g3
        item["gt_sal_1s"] = g1
        item["gt_sal_7s"] = g7
        out.append(item)
    return out


def _draw_saccades(pil_rgb: Image.Image, boxes: list[tuple[float, float, float, float]], tw: int) -> Image.Image:
    im = pil_rgb.resize((tw, tw), Image.BILINEAR).copy()
    dr = ImageDraw.Draw(im)
    colors = [(0, 240, 255), (255, 220, 40), (255, 70, 90)]
    for i, b in enumerate(boxes[:3]):
        col = colors[i % len(colors)]
        dr.rectangle([b[0] * tw, b[1] * tw, b[2] * tw, b[3] * tw], outline=col, width=2)
        dr.text((b[0] * tw + 4, b[1] * tw + 2), f"{i + 1}", fill=col)
    return im


def run_train_static(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    random.seed(int(args.seed))
    np.random.seed(int(args.seed))
    torch.manual_seed(int(args.seed))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    teacher = DualSaliencyTeacher(Path(args.design_teacher_onnx), device=str(device), min_agree_cc=0.20)
    model = build_fovea_net(backbone_name="convnext_atto", pretrained=True).to(device)

    bb_params = list(model.vision.backbone.parameters())
    bb_ids = {id(p) for p in bb_params}
    head_params = [p for p in model.parameters() if id(p) not in bb_ids]
    optimizer = torch.optim.AdamW(
        [
            {"params": bb_params, "lr": float(args.backbone_lr)},
            {"params": head_params, "lr": float(args.head_lr)},
        ],
        weight_decay=1e-4,
    )
    chunks = int(args.chunks)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, chunks * int(args.epochs_per_chunk)), eta_min=1e-5)

    color_recs = jt_train.load_jsonl(Path(args.replay_jsonl)) if args.replay_jsonl else []
    notan_recs = jt_train.load_jsonl(Path(args.replay_notan_jsonl)) if args.replay_notan_jsonl else []
    color_root = Path(args.replay_jsonl).parent if args.replay_jsonl else Path(".")
    notan_root = Path(args.replay_notan_jsonl).parent if args.replay_notan_jsonl else Path(".")

    imp_src = Imp1kStreamSource()
    uey_tr = UEyesStreamSource(split="Train", window="3s", multi_horizon=True)
    uey_val = UEyesStreamSource(split="Test", window="3s", multi_horizon=True)
    pku_src = PkuPosterStreamSource()
    wild_srcs = {
        "youtube": YouTubeThumbStreamSource(),
        "behance": BehanceShowcaseStreamSource(),
        "poster100k": Poster100KStreamSource(),
        "genposter": GenPosterStreamSource(),
        "crello": CrelloStreamSource(),
    }

    best_cc = -1.0
    history: list[dict[str, Any]] = []

    try:
        with tempfile.TemporaryDirectory(prefix="jt_v11_val_") as vtmp:
            val_dir = Path(vtmp)
            val_items = _load_human_eval_items(imp_src, uey_val, 840, 30, 40, 40, val_dir)
            print(f"[v11-static] Loaded human_val n={len(val_items)}", flush=True)

            ude_dir = val_dir / "ude"
            ude_dir.mkdir(parents=True, exist_ok=True)
            ude_recs: list[dict[str, Any]] = []
            if args.ude:
                specs = generate_graphic_specs(count=int(args.ude_replay_count), seed=int(args.seed) + 33)
                with GraphicMcpClient(Path(args.ude), ude_dir) as client:
                    for sp in specs:
                        build_doc_on_mcp(client, sp)
                        rel = f"images/{sp['id']}.png"
                        client.call_tool("render_export", {"format": "png", "path": rel})
                        r = dict(sp)
                        r["image_path"] = rel
                        r["_base_dir"] = str(ude_dir)
                        ude_recs.append(r)
                print(f"[v11-static] Rendered {len(ude_recs)} live UDE graphic anchors", flush=True)

            for ch in range(chunks):
                with tempfile.TemporaryDirectory(prefix=f"jt_v11_c{ch + 1}_") as tmp:
                    td = Path(tmp)
                    real_items: list[dict[str, Any]] = []
                    imp_c, _ = audit_chunk(imp_src.fetch_chunk(ch * 60, 60, td), td)
                    uey_c, _ = audit_chunk(uey_tr.fetch_chunk(ch * 100, 100, td), td)
                    pku_c, _ = audit_chunk(pku_src.fetch_chunk(ch * 60, 60, td), td)
                    for rec in imp_c + uey_c + pku_c:
                        with Image.open(td / rec["image_path"]) as im:
                            pil_rgb = im.convert("RGB").copy()
                        with Image.open(td / rec["target_sal_path"]) as sm:
                            g3 = np.asarray(sm.convert("L").resize((SAL_GRID, SAL_GRID), Image.BILINEAR), dtype=np.float32) / 255.0
                        g1 = g7 = None
                        if rec.get("target_sal_1s_path") and rec.get("target_sal_7s_path"):
                            with Image.open(td / rec["target_sal_1s_path"]) as f1:
                                g1 = np.asarray(f1.convert("L").resize((SAL_GRID, SAL_GRID), Image.BILINEAR), dtype=np.float32) / 255.0
                            with Image.open(td / rec["target_sal_7s_path"]) as f7:
                                g7 = np.asarray(f7.convert("L").resize((SAL_GRID, SAL_GRID), Image.BILINEAR), dtype=np.float32) / 255.0
                        real_items.append(_prepare_static_item(pil_rgb, g3, h1s_orig=g1, h7s_orig=g7))

                    wild_items: list[dict[str, Any]] = []
                    w_cfg = [("youtube", 35, ch * 35), ("behance", 20, ch * 20), ("poster100k", 30, ch * 30), ("genposter", 30, ch * 30), ("crello", 25, ch * 25)]
                    for name, cnt, off in w_cfg:
                        try:
                            recs = wild_srcs[name].fetch_chunk(off, cnt, td)
                        except Exception:
                            recs = []
                        for rec in recs:
                            with Image.open(td / rec["image_path"]) as im:
                                pil_rgb = im.convert("RGB").copy()
                            res = teacher.distill(pil_rgb, text_boxes=rec.get("text_boxes") or None)
                            if not res["accepted"]:
                                continue
                            wild_items.append(_prepare_static_item(pil_rgb, res["fused_prob"]))
                    print(f"[v11-static] Chunk {ch + 1}/{chunks}: real={len(real_items)} wild={len(wild_items)}", flush=True)

                torch.cuda.empty_cache()
                rng = random.Random(int(args.seed) + ch * 131)
                bs = int(args.batch_size)
                steps = max(1, (len(real_items) + len(wild_items)) // bs)
                model.train()
                losses: list[float] = []
                for _ep in range(int(args.epochs_per_chunk)):
                    rng.shuffle(real_items)
                    rng.shuffle(wild_items)
                    for st in range(steps):
                        optimizer.zero_grad(set_to_none=True)
                        sl = 0.0
                        n_r = max(2, bs // 2)
                        n_w = max(2, bs // 2)
                        if real_items:
                            br = [real_items[(st * n_r + i) % len(real_items)] for i in range(n_r)]
                            sl += _step_static_group(model, br, device, torch, F, nss_w=0.12, loss_scale=0.60, num_saccades=3)
                        if wild_items:
                            bw = [wild_items[(st * n_w + i) % len(wild_items)] for i in range(n_w)]
                            sl += _step_static_group(model, bw, device, torch, F, nss_w=0.10, loss_scale=0.45, num_saccades=3)
                        if color_recs:
                            bc = _load_replay_static_items(rng.sample(color_recs, min(4, len(color_recs))), color_root)
                            sl += _step_static_group(model, bc, device, torch, F, nss_w=0.0, loss_scale=0.40, num_saccades=2)
                        if notan_recs:
                            bn = _load_replay_static_items(rng.sample(notan_recs, min(4, len(notan_recs))), notan_root)
                            sl += _step_static_group(model, bn, device, torch, F, nss_w=0.0, loss_scale=0.35, num_saccades=2)
                        if ude_recs:
                            bu = _load_replay_static_items(rng.sample(ude_recs, min(4, len(ude_recs))), ude_dir)
                            sl += _step_static_group(model, bu, device, torch, F, nss_w=0.0, loss_scale=0.40, num_saccades=2, with_ranking=True)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                        optimizer.step()
                        losses.append(sl)
                    scheduler.step()

                ev = _eval_bootstrap_core(model, val_items, device, torch, max_saccades=3)
                t0_cc = ev["curve"]["t0"]["cc"]
                t3_cc = ev["curve"]["t3"]["cc"]
                ml = round(statistics.mean(losses), 4) if losses else 0.0
                print(
                    f"[v11-static] Chunk {ch + 1}/{chunks} loss={ml:.4f} "
                    f"t0={t0_cc:.4f} -> t1={ev['curve']['t1']['cc']:.4f} -> t2={ev['curve']['t2']['cc']:.4f} -> t3={t3_cc:.4f} "
                    f"hit3={ev['curve']['t3']['top_hit']:.4f} causal={ev['causal_ueyes']}",
                    flush=True,
                )
                history.append({"chunk": ch + 1, "loss": ml, "eval": ev})
                ckpt = {"model": model.state_dict(), "chunk": ch + 1, "t3_cc": t3_cc, "eval": ev}
                torch.save(ckpt, out_dir / "latest_static.pt")
                if t3_cc > best_cc:
                    best_cc = t3_cc
                    torch.save(ckpt, out_dir / "best_static.pt")
                    print(f"[v11-static] NEW BEST best_static.pt t3_cc={best_cc:.4f}", flush=True)
                (out_dir / "static_metrics.json").write_text(json.dumps({"best_t3_cc": best_cc, "history": history}, indent=2), encoding="utf-8")
                gc.collect()
    finally:
        imp_src.close()
        uey_tr.close()
        uey_val.close()
        pku_src.close()

    return {"best_t3_cc": best_cc}


def run_eval_bootstrap(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = build_fovea_net(backbone_name="convnext_atto", pretrained=False)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt.get("model") or ckpt)
    model = model.to(device).eval()

    imp_src = Imp1kStreamSource()
    uey_src = UEyesStreamSource(split="Test", window="3s", multi_horizon=True)
    pku_src = PkuPosterStreamSource()
    try:
        with tempfile.TemporaryDirectory(prefix="jt_v11_boot_") as td_s:
            td = Path(td_s)
            human_items = _load_human_eval_items(imp_src, uey_src, 880, 30, 0, 40, td)
            res = _eval_bootstrap_core(model, human_items, device, torch, max_saccades=4)
            print(f"[eval-bootstrap] Human 70 curve (t0..t4): {res['curve']}", flush=True)
            print(f"[eval-bootstrap] UEyes causal: {res['causal_ueyes']}", flush=True)

            pku_c, _ = audit_chunk(pku_src.fetch_chunk(5000, 8, td), td)
            pku_items = []
            for rec in pku_c:
                with Image.open(td / rec["image_path"]) as im:
                    pil_rgb = im.convert("RGB").copy()
                with Image.open(td / rec["target_sal_path"]) as sm:
                    gt = np.asarray(sm.convert("L").resize((SAL_GRID, SAL_GRID), Image.BILINEAR), dtype=np.float32) / 255.0
                it = _prepare_static_item(pil_rgb, gt)
                it["gt_sal_3s"] = gt
                pku_items.append(it)
            pku_res = _eval_bootstrap_core(model, pku_items, device, torch, max_saccades=3)
            print(f"[eval-bootstrap] PKU CN (n={len(pku_items)}) t3: {pku_res['curve']['t3']}", flush=True)

            # Render visual saccade sheet (8 diverse families)
            seen, picked = set(), []
            for it in human_items:
                if it["family"] not in seen and len(picked) < 8:
                    seen.add(it["family"])
                    picked.append(it)
            with torch.no_grad():
                outs, boxes_list = _rollout_static_steps(model, picked, device, torch, num_saccades=3, train_mode=False)
            tw, lh = 196, 22
            cols = ["Original + Saccades", "Human GT", "t=0 (Periph)", "t=1 (1st Fovea)", "t=3 (3rd Fovea)"]
            sh = Image.new("RGB", (5 * tw, len(picked) * (tw + lh) + 28), (14, 16, 22))
            dr = ImageDraw.Draw(sh)
            fnt = _load_cjk_pil_font(12)
            for ci, cl in enumerate(cols):
                dr.text((ci * tw + 8, 6), cl, fill=(235, 240, 248), font=fnt)
            for ri, it in enumerate(picked):
                oy = 28 + ri * (tw + lh)
                dr.rectangle([0, oy, 5 * tw, oy + lh], fill=(24, 28, 38))
                dr.text((8, oy + 4), f"{it['family']} / {it['id']}", fill=(210, 220, 232), font=fnt)
                b_for_i = [boxes_list[k][ri] for k in range(3)]
                s0 = unletterbox_saliency_np(outs[0]["sal_probs"][ri, 0].cpu().numpy(), it["orig_wh"], size=PERIPH_SIZE, out_grid=SAL_GRID)
                s1 = unletterbox_saliency_np(outs[1]["sal_probs"][ri, 0].cpu().numpy(), it["orig_wh"], size=PERIPH_SIZE, out_grid=SAL_GRID)
                s3 = unletterbox_saliency_np(outs[3]["sal_probs"][ri, 0].cpu().numpy(), it["orig_wh"], size=PERIPH_SIZE, out_grid=SAL_GRID)
                sh.paste(_draw_saccades(it["pil_rgb"], b_for_i, tw), (0, oy + lh))
                sh.paste(_overlay_heatmap(it["pil_rgb"], it["gt_sal_3s"], tw), (tw, oy + lh))
                sh.paste(_overlay_heatmap(it["pil_rgb"], s0, tw), (2 * tw, oy + lh))
                sh.paste(_overlay_heatmap(it["pil_rgb"], s1, tw), (3 * tw, oy + lh))
                sh.paste(_overlay_heatmap(it["pil_rgb"], s3, tw), (4 * tw, oy + lh))
            sh.save(out_dir / "v11_fovea_saccades_audit.png")
    finally:
        imp_src.close()
        uey_src.close()
        pku_src.close()

    report = {"human_70": res, "pku_cn": pku_res}
    (out_dir / "bootstrap_eval.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _run_video_clip_bptt(
    model: Any,
    frames_data: list[dict[str, Any]],
    device: Any,
    torch: Any,
    F: Any,
    *,
    loss_scale: float,
    train_mode: bool = True,
) -> tuple[float, list[np.ndarray], list[tuple[float, float, float, float]]]:
    """Stream a clip frame-by-frame carrying ``(h, visited, prev_luma)``."""
    h, vis, prev_sal = model.init_state(1, device)
    prev_luma = None
    total_loss = torch.tensor(0.0, device=device)
    preds: list[np.ndarray] = []
    boxes: list[tuple[float, float, float, float]] = []

    for fi, fd in enumerate(frames_data):
        rgb_t = torch.from_numpy(fd["rgb"][None]).to(device)
        lum_t = torch.from_numpy(fd["luma"][None]).to(device)
        if prev_luma is None or fd.get("is_cut"):
            prev_luma = lum_t
            if fd.get("is_cut"):
                h, vis, prev_sal = model.init_state(1, device)
        else:
            # Decay IOR softly across video time
            vis = vis * 0.65

        fp, rp = model.encode_periph(rgb_t, prev_luma)
        # 1 foveal saccade per video frame
        sal_np = prev_sal.detach().cpu().numpy()
        vis_np = vis.detach().cpu().numpy()
        _, c_orig, c_lb = select_next_saccade_np(sal_np[0, 0], vis_np[0, 0], fd["orig_wh"], size=PERIPH_SIZE)
        fov_pil = crop_fovea_pil(fd["pil_rgb"], c_orig, out_size=FOVEA_SIZE)
        fov_t = torch.from_numpy(np.transpose(np.asarray(fov_pil, dtype=np.float32) / 255.0, (2, 0, 1))[None]).to(device)
        f_fov = model.encode_fovea(fov_t)
        canvas, msk = paste_fovea_tensor(f_fov, [c_lb], grid=SAL_GRID, torch_mod=torch)
        out = model.cortex(fp, rp, canvas, msk, h, vis, prev_sal)

        if train_mode and fd.get("target_sal") is not None:
            tgt = torch.from_numpy(fd["target_sal"][None, None]).to(device)
            l_f = _sal_loss_fn(out["sal_logits"], out["sal_probs"], tgt, torch, F, nss_w=0.10)
            if fd.get("driver_gt") is not None:
                drv_t = torch.from_numpy(fd["driver_gt"][None]).to(device)
                l_f = l_f + 0.55 * jt_train.driver_disentanglement_loss(out["driver_maps"], drv_t)
            total_loss = total_loss + l_f

        sal_orig = unletterbox_saliency_np(out["sal_probs"][0, 0].detach().cpu().numpy(), fd["orig_wh"], size=PERIPH_SIZE, out_grid=SAL_GRID)
        preds.append(sal_orig)
        boxes.append(c_orig)
        h, vis, prev_sal = out["h_out"], out["visited_out"], out["sal_probs"]
        prev_luma = lum_t

    lv = float((total_loss / max(1, len(frames_data))).detach().cpu().item())
    if train_mode and total_loss.requires_grad:
        ((total_loss / max(1, len(frames_data))) * float(loss_scale)).backward()
    return lv, preds, boxes


def run_train_video(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    random.seed(int(args.seed))
    np.random.seed(int(args.seed))
    torch.manual_seed(int(args.seed))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    teacher = DualSaliencyTeacher(Path(args.design_teacher_onnx), device=str(device), min_agree_cc=0.15)
    model = build_fovea_net(backbone_name="convnext_atto", pretrained=False)
    ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt.get("model") or ckpt)
    model = model.to(device)
    print(f"[v11-video] Resumed from {args.resume}", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=float(args.video_lr), weight_decay=1e-4)
    chunks = int(args.video_chunks)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, chunks), eta_min=1e-5)

    sal_tr = SalTemptoVideoSource(split="train")
    sal_ids = sal_tr.video_ids()
    pexels = PexelsVideoStreamSource()
    pexels_names = pexels.mp4_names()
    imp_src = Imp1kStreamSource()
    uey_val = UEyesStreamSource(split="Test", window="3s", multi_horizon=True)

    color_recs = jt_train.load_jsonl(Path(args.replay_jsonl)) if args.replay_jsonl else []
    color_root = Path(args.replay_jsonl).parent if args.replay_jsonl else Path(".")
    notan_recs = jt_train.load_jsonl(Path(args.replay_notan_jsonl)) if args.replay_notan_jsonl else []
    notan_root = Path(args.replay_notan_jsonl).parent if args.replay_notan_jsonl else Path(".")

    try:
        with tempfile.TemporaryDirectory(prefix="jt_v11_vval_") as vtmp:
            vtmp_dir = Path(vtmp)
            val_items = _load_human_eval_items(imp_src, uey_val, 840, 20, 40, 24, vtmp_dir)
            ude_dir = vtmp_dir / "ude_static"
            ude_dir.mkdir(parents=True, exist_ok=True)
            ude_recs: list[dict[str, Any]] = []
            if args.ude:
                specs = generate_graphic_specs(count=60, seed=int(args.seed) + 99)
                with GraphicMcpClient(Path(args.ude), ude_dir) as client:
                    for sp in specs:
                        build_doc_on_mcp(client, sp)
                        rel = f"images/{sp['id']}.png"
                        client.call_tool("render_export", {"format": "png", "path": rel})
                        r = dict(sp)
                        r["image_path"] = rel
                        r["_base_dir"] = str(ude_dir)
                        ude_recs.append(r)
                print(f"[v11-video] Rendered {len(ude_recs)} static UDE anchor replays", flush=True)

            for ch in range(chunks):
                clips_data: list[list[dict[str, Any]]] = []
                with tempfile.TemporaryDirectory(prefix=f"jt_v11_vc{ch + 1}_") as tmp:
                    td = Path(tmp)
                    # 1) Real human eye-tracked SalTempto videos
                    s_off = (ch * 8) % max(1, len(sal_ids))
                    for vid in sal_ids[s_off : s_off + 8]:
                        recs = sal_tr.fetch_clip(vid, td, num_frames=6, fps=2.0)
                        if len(recs) < 3:
                            continue
                        f_list = []
                        for r in recs:
                            with Image.open(r["image_path"]) as im:
                                pil = im.convert("RGB").copy()
                            it = _prepare_static_item(pil, r["gt_sal"])
                            it["target_sal"] = it["sal"]
                            it["driver_gt"] = None
                            f_list.append(it)
                        clips_data.append(f_list)

                    # 2) Real HD Pexels videos distilled with DualTeacher + motion boost
                    if pexels_names:
                        p_off = (ch * 5) % len(pexels_names)
                        for mp4 in pexels_names[p_off : p_off + 5]:
                            recs = pexels.fetch_clip(mp4, td, num_frames=6, fps=2.0)
                            if len(recs) < 3:
                                continue
                            f_list = []
                            prev_arr = None
                            for r in recs:
                                with Image.open(r["image_path"]) as im:
                                    pil = im.convert("RGB").copy()
                                arr = np.asarray(pil, dtype=np.uint8)
                                td_res = teacher.distill(pil)
                                target = td_res["fused_prob"]
                                if prev_arr is not None:
                                    m_prob, mean_dl = compute_motion_energy_map(prev_arr, arr, grid=SAL_GRID)
                                    if mean_dl > 0.015:
                                        target = normalize_prob_map(0.75 * target + 0.25 * m_prob)
                                it = _prepare_static_item(pil, target)
                                it["target_sal"] = it["sal"]
                                it["driver_gt"] = None
                                it["is_cut"] = (prev_arr is not None and mean_dl > 0.22)
                                f_list.append(it)
                                prev_arr = arr
                            clips_data.append(f_list)

                    # 3) Live UDE motion-graphics clips with exact M driver GT + hard cuts
                    if args.ude:
                        mclips = generate_ude_motion_clips(Path(args.ude), td / "ude_m", num_clips=8, frames_per_clip=6, seed=int(args.seed) + ch * 17)
                        for mc in mclips:
                            f_list = []
                            for fr in mc:
                                with Image.open(fr["image_path"]) as im:
                                    pil = im.convert("RGB").copy()
                                sp = dict(fr["spec"])
                                sp["image_path"] = str(fr["image_path"])
                                lb_regs = []
                                for reg in sp.get("regions_gt") or []:
                                    nr = dict(reg)
                                    nr["bbox"] = letterbox_bbox_norm(reg["bbox"], pil.size, size=PERIPH_SIZE)
                                    lb_regs.append(nr)
                                sp["regions_gt"] = lb_regs
                                tgt = jt_train.rasterize_targets(sp, grid=SAL_GRID, base_dir=Path("."))
                                sal = tgt["target_sal"][0] if tgt["target_sal"].ndim == 3 else tgt["target_sal"]
                                it = _prepare_static_item(pil, sal, driver_mask_gt=tgt["target_driver_mask"])
                                it["target_sal"] = it["sal"]
                                it["driver_gt"] = tgt["target_driver_mask"]
                                it["is_cut"] = bool(fr.get("is_cut"))
                                f_list.append(it)
                            clips_data.append(f_list)

                print(f"[v11-video] Chunk {ch + 1}/{chunks}: loaded {len(clips_data)} streaming video clips", flush=True)
                random.shuffle(clips_data)
                model.train()
                losses: list[float] = []
                for clip in clips_data:
                    optimizer.zero_grad(set_to_none=True)
                    lv, _, _ = _run_video_clip_bptt(model, clip, device, torch, F, loss_scale=0.80, train_mode=True)
                    if color_recs:
                        bc = _load_replay_static_items(random.sample(color_recs, min(3, len(color_recs))), color_root)
                        lv += _step_static_group(model, bc, device, torch, F, nss_w=0.0, loss_scale=0.35, num_saccades=2)
                    if notan_recs:
                        bn = _load_replay_static_items(random.sample(notan_recs, min(3, len(notan_recs))), notan_root)
                        lv += _step_static_group(model, bn, device, torch, F, nss_w=0.0, loss_scale=0.30, num_saccades=2)
                    if ude_recs:
                        bu = _load_replay_static_items(random.sample(ude_recs, min(3, len(ude_recs))), ude_dir)
                        lv += _step_static_group(model, bu, device, torch, F, nss_w=0.0, loss_scale=0.35, num_saccades=2, with_ranking=True)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    optimizer.step()
                    losses.append(lv)
                scheduler.step()

                ev = _eval_bootstrap_core(model, val_items, device, torch, max_saccades=3)
                ml = round(statistics.mean(losses), 4) if losses else 0.0
                print(
                    f"[v11-video] Chunk {ch + 1}/{chunks} loss={ml:.4f} static_check t0={ev['curve']['t0']['cc']:.4f} -> t3={ev['curve']['t3']['cc']:.4f}",
                    flush=True,
                )
                torch.save({"model": model.state_dict(), "chunk": ch + 1, "static_eval": ev}, out_dir / "latest_video.pt")
                torch.cuda.empty_cache()
                gc.collect()
    finally:
        imp_src.close()
        uey_val.close()

    exported = export_fovea_onnx(model, out_dir, quantize_int8=True)
    print(f"[v11-video] Exported ONNX graphs: {exported}", flush=True)
    return exported


def run_eval_video(args: argparse.Namespace) -> dict[str, Any]:
    import onnxruntime as ort
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = build_fovea_net(backbone_name="convnext_atto", pretrained=False)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt.get("model") or ckpt)
    model = model.to(device).eval()

    v10_sess = ort.InferenceSession(args.compare_onnx, providers=["CPUExecutionProvider"]) if args.compare_onnx else None
    val_src = SalTemptoVideoSource(split="val")
    vids = val_src.video_ids()[:6]

    fovea_m, static_m = [], []
    audit_rows = []
    with tempfile.TemporaryDirectory(prefix="jt_v11_veval_") as tmp:
        td = Path(tmp)
        for vid in vids:
            recs = val_src.fetch_clip(vid, td, num_frames=6, fps=2.0)
            if len(recs) < 3:
                continue
            f_data = []
            for r in recs:
                with Image.open(r["image_path"]) as im:
                    pil = im.convert("RGB").copy()
                it = _prepare_static_item(pil, r["gt_sal"])
                it["gt_sal"] = r["gt_sal"]
                f_data.append(it)
            with torch.no_grad():
                _, preds, boxes = _run_video_clip_bptt(model, f_data, device, torch, torch.nn.functional, loss_scale=1.0, train_mode=False)
            for i, fd in enumerate(f_data):
                fovea_m.append(compute_saliency_metrics(preds[i], fd["gt_sal"]))
                s_pred = None
                if v10_sess is not None:
                    lb, _ = letterbox_rgb_pil(fd["pil_rgb"], size=384)
                    inp = np.transpose(np.asarray(lb, dtype=np.float32) / 255.0, (2, 0, 1))[None].astype(np.float32)
                    outs = v10_sess.run(None, {v10_sess.get_inputs()[0].name: inp})
                    s_pred = unletterbox_saliency_np(outs[0][0], fd["orig_wh"], size=384, out_grid=SAL_GRID)
                    static_m.append(compute_saliency_metrics(s_pred, fd["gt_sal"]))
                if not audit_rows and len(f_data) >= 6:
                    audit_rows = [(f_data[k]["pil_rgb"], f_data[k]["gt_sal"], preds[k], boxes[k]) for k in range(6)]

    def _agg(ml: list[dict[str, float]]) -> dict[str, float]:
        if not ml:
            return {}
        return {
            "n": len(ml),
            "cc": round(statistics.mean(m["cc"] for m in ml), 4),
            "kl": round(statistics.mean(m["kl"] for m in ml), 4),
            "sim": round(statistics.mean(m["sim"] for m in ml), 4),
            "top_hit": round(statistics.mean(m["top_hit"] for m in ml), 4),
        }

    report = {"v11_fovea_stream": _agg(fovea_m), "v10_wild_static": _agg(static_m)}
    print(f"[eval-video] SalTempto Val: {report}", flush=True)

    if audit_rows:
        tw, lh = 196, 22
        sh = Image.new("RGB", (3 * tw, len(audit_rows) * (tw + lh) + 28), (14, 16, 22))
        dr = ImageDraw.Draw(sh)
        fnt = _load_cjk_pil_font(12)
        for ci, cl in enumerate(["Video Frame (+Fovea)", "Human Video Gaze GT", "v11_fovea Streaming"]):
            dr.text((ci * tw + 8, 6), cl, fill=(235, 240, 248), font=fnt)
        for ri, (pil, gt, pr, bx) in enumerate(audit_rows):
            oy = 28 + ri * (tw + lh)
            dr.rectangle([0, oy, 3 * tw, oy + lh], fill=(24, 28, 38))
            dr.text((8, oy + 4), f"Frame {ri + 1} / {vids[0]}", fill=(210, 220, 232), font=fnt)
            sh.paste(_draw_saccades(pil, [bx], tw), (0, oy + lh))
            sh.paste(_overlay_heatmap(pil, gt, tw), (tw, oy + lh))
            sh.paste(_overlay_heatmap(pil, pr, tw), (2 * tw, oy + lh))
        sh.save(out_dir / "v11_video_stream_audit.png")

    (out_dir / "video_eval.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Jiangtun-Fovea (v3) trainer & evaluator")
    parser.add_argument("--train-static", action="store_true")
    parser.add_argument("--eval-bootstrap", action="store_true")
    parser.add_argument("--train-video", action="store_true")
    parser.add_argument("--eval-video", action="store_true")

    parser.add_argument("--design-teacher-onnx", type=str, default=None)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--compare-onnx", type=str, default=None)
    parser.add_argument("--chunks", type=int, default=6)
    parser.add_argument("--video-chunks", type=int, default=6)
    parser.add_argument("--epochs-per-chunk", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--backbone-lr", type=float, default=1.0e-4)
    parser.add_argument("--head-lr", type=float, default=3.5e-4)
    parser.add_argument("--video-lr", type=float, default=6.0e-5)
    parser.add_argument("--seed", type=int, default=303)
    parser.add_argument("--ude", type=str, default=None)
    parser.add_argument("--ude-replay-count", type=int, default=120)
    parser.add_argument("--replay-jsonl", type=str, default=None)
    parser.add_argument("--replay-notan-jsonl", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default="out/v11_fovea")
    args = parser.parse_args(argv)

    if args.train_static:
        run_train_static(args)
        return 0
    if args.eval_bootstrap:
        run_eval_bootstrap(args)
        return 0
    if args.train_video:
        run_train_video(args)
        return 0
    if args.eval_video:
        run_eval_video(args)
        return 0
    parser.error("Specify one of --train-static, --eval-bootstrap, --train-video, or --eval-video")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

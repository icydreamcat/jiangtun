"""Jiangtun v12_complex_fovea: Continual 5-hop training on complex graphic compositing.

Resumes from ``v11_fovea/latest_video.pt`` (`strict=True`), keeps the 3.62M
weight-shared biomimetic architecture intact, and upgrades:
1. High-resolution ``2x2`` overlapping tiled ``DeepGaze IIE`` + design teacher.
2. Tighter foveal optical zoom (``FOVEA_CROP_FRAC = 0.30``) + spatial repulsion IOR.
3. ``K = 5`` progressive foveal hops (``t=0..5``) with explicit monotonic refinement.
4. Purity-gated complex graphic compositing streams (V&A Museum Posters,
   CreativePSD ``total_layers >= 18``, PosterTerritory, PeopleOfPrint /
   Abduzeedo / Mindsparkle, plus optional hot-pluggable ``LocalComplexFolderSource``).
5. Human anchor replay (Imp1k / UEyes 1s/3s/7s / PKU CN) + real video replay
   (SalTempto 1080p + live ``ude.exe`` motion clips with exact ``M`` driver GT).
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import statistics
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from adapters.complex_sources import (
    EditorialGraphicWebSource,
    HardMinedWildGraphicSource,
    LocalComplexFolderSource,
    PosterTerritorySource,
    VaMuseumPosterSource,
    score_complex_graphic_purity,
)
from adapters.graphic_design_scenes import GraphicMcpClient, build_doc_on_mcp, generate_graphic_specs
from adapters.human_graphic_train import _overlay_heatmap, compute_saliency_metrics
from adapters.saliency_teacher import DualSaliencyTeacher, normalize_prob_map
from adapters.stream_sources import Imp1kStreamSource, PkuPosterStreamSource, UEyesStreamSource, audit_chunk
from adapters.studio_textures import _load_cjk_pil_font
from adapters.train_v11_fovea import (
    _load_human_eval_items,
    _prepare_static_item,
    _run_video_clip_bptt,
    _sal_loss_fn,
)
from adapters.video_sources import SalTemptoVideoSource, generate_ude_motion_clips
from jiangtun import train as jt_train
from jiangtun.fovea_model import (
    FOVEA_CROP_FRAC,
    FOVEA_IOR_STRENGTH,
    FOVEA_REPULSION_SIGMA,
    FOVEA_SIZE,
    PERIPH_DIM,
    PERIPH_SIZE,
    SAL_GRID,
    build_fovea_net,
    crop_fovea_pil,
    export_fovea_onnx,
    paste_fovea_tensor,
    select_next_saccade_np,
)
from jiangtun.v2_model import (
    V2_INPUT_SIZE,
    letterbox_bbox_norm,
    letterbox_rgb_pil,
    unletterbox_saliency_np,
)


def _rollout_5hop(
    model: Any,
    items: list[dict[str, Any]],
    device: Any,
    torch: Any,
    *,
    num_saccades: int = 5,
    crop_frac: float = FOVEA_CROP_FRAC,
    ior_strength: float = FOVEA_IOR_STRENGTH,
    use_repulsion: bool = True,
) -> tuple[list[dict[str, Any]], list[list[tuple[float, float]]], list[list[tuple[float, float, float, float]]]]:
    """Run ``t=0`` peripheral glance + ``num_saccades`` full-res foveal hops with anti-loop IOR."""
    b = len(items)
    rgb_b = torch.from_numpy(np.stack([x["rgb"] for x in items], axis=0)).to(device)
    lum_b = torch.from_numpy(np.stack([x["luma"] for x in items], axis=0)).to(device)

    fp, rp = model.encode_periph(rgb_b, lum_b)
    h, vis, prev_sal = model.init_state(b, device)
    zero_fov = torch.zeros((b, PERIPH_DIM, SAL_GRID, SAL_GRID), device=device)
    zero_msk = torch.zeros((b, 1, SAL_GRID, SAL_GRID), device=device)

    outs: list[dict[str, Any]] = []
    centers_per_item: list[list[tuple[float, float]]] = [[] for _ in range(b)]
    boxes_per_item: list[list[tuple[float, float, float, float]]] = [[] for _ in range(b)]

    out0 = model.cortex(fp, rp, zero_fov, zero_msk, h, vis, prev_sal)
    outs.append(out0)
    h, vis, prev_sal = out0["h_out"], out0["visited_out"], out0["sal_probs"]

    for _hop in range(num_saccades):
        sal_np = prev_sal.detach().cpu().numpy()
        vis_np = vis.detach().cpu().numpy()
        fov_imgs = []
        lb_boxes = []
        for i, it in enumerate(items):
            prev_c = centers_per_item[i] if use_repulsion else None
            c_pt, c_orig, c_lb = select_next_saccade_np(
                sal_np[i, 0],
                vis_np[i, 0],
                it["orig_wh"],
                size=PERIPH_SIZE,
                crop_frac=crop_frac,
                ior_strength=ior_strength,
                prev_centers_orig=prev_c,
                repulsion_sigma=FOVEA_REPULSION_SIGMA,
            )
            centers_per_item[i].append(c_pt)
            boxes_per_item[i].append(c_orig)
            fov_pil = crop_fovea_pil(it["pil_rgb"], c_orig, out_size=FOVEA_SIZE)
            fov_imgs.append(np.transpose(np.asarray(fov_pil, dtype=np.float32) / 255.0, (2, 0, 1)))
            lb_boxes.append(c_lb)
        fov_t = torch.from_numpy(np.stack(fov_imgs, axis=0)).to(device)
        f_fov = model.encode_fovea(fov_t)
        canvas, msk = paste_fovea_tensor(f_fov, lb_boxes, grid=SAL_GRID, torch_mod=torch)
        out_k = model.cortex(fp, rp, canvas, msk, h, vis, prev_sal)
        outs.append(out_k)
        h, vis, prev_sal = out_k["h_out"], out_k["visited_out"], out_k["sal_probs"]

    return outs, centers_per_item, boxes_per_item


def _step_complex_group(
    model: Any,
    items: list[dict[str, Any]],
    device: Any,
    torch: Any,
    F: Any,
    *,
    num_saccades: int = 5,
    nss_w: float = 0.14,
    loss_scale: float = 1.0,
) -> float:
    if not items:
        return 0.0
    outs, _, _ = _rollout_5hop(model, items, device, torch, num_saccades=num_saccades, use_repulsion=True)
    h1_b = torch.from_numpy(np.stack([x["h1"] for x in items], axis=0)).unsqueeze(1).to(device)
    h3_b = torch.from_numpy(np.stack([x["h3"] for x in items], axis=0)).unsqueeze(1).to(device)
    h7_b = torch.from_numpy(np.stack([x["h7"] for x in items], axis=0)).unsqueeze(1).to(device)
    drv_b = torch.from_numpy(np.stack([x["driver_prior"] for x in items], axis=0)).to(device)
    dens_b = torch.from_numpy(np.stack([x["dens"] for x in items], axis=0)).to(device)

    step_weights = [0.20, 0.40, 0.65, 0.90, 1.15, 1.40]
    total_sal = torch.tensor(0.0, device=device)
    for ti, out_t in enumerate(outs):
        w = step_weights[min(ti, len(step_weights) - 1)]
        if ti in (0, 1):
            tgt = h1_b
        elif ti in (2, 3):
            tgt = h3_b
        else:
            tgt = h7_b
        total_sal = total_sal + w * _sal_loss_fn(out_t["sal_logits"], out_t["sal_probs"], tgt, torch, F, nss_w=nss_w)
    total_sal = total_sal / sum(step_weights[: len(outs)])

    # Monotonic refinement bonus measured directly against the SAME full h7 target
    if len(outs) >= 6:
        l_h7_t0 = _sal_loss_fn(outs[0]["sal_logits"], outs[0]["sal_probs"], h7_b, torch, F, nss_w=0.0)
        l_h7_t2 = _sal_loss_fn(outs[2]["sal_logits"], outs[2]["sal_probs"], h7_b, torch, F, nss_w=0.0)
        l_h7_t5 = _sal_loss_fn(outs[-1]["sal_logits"], outs[-1]["sal_probs"], h7_b, torch, F, nss_w=0.0)
        total_sal = total_sal + 0.18 * F.relu(l_h7_t5 - l_h7_t0 + 0.015) + 0.10 * F.relu(l_h7_t5 - l_h7_t2 + 0.008)

    final_out = outs[-1]
    d_log = torch.log(final_out["driver_maps"].clamp(min=1e-6))
    l_drv = F.kl_div(d_log, drv_b, reduction="batchmean") / float(SAL_GRID * SAL_GRID)
    l_dens = F.mse_loss(final_out["dens_pred"], dens_b)
    loss = (total_sal + 0.22 * l_drv + 0.20 * l_dens) * float(loss_scale)
    loss.backward()
    return float(loss.detach().cpu().item())


def _eval_curve(
    model: Any,
    items: list[dict[str, Any]],
    device: Any,
    torch: Any,
    *,
    gt_key: str = "gt_sal_3s",
    max_saccades: int = 5,
    crop_frac: float = FOVEA_CROP_FRAC,
    use_repulsion: bool = True,
) -> dict[str, Any]:
    if not items:
        return {"n": 0, "curve": {}}
    model.eval()
    steps: dict[int, list[dict[str, float]]] = {t: [] for t in range(max_saccades + 1)}
    causal_ueyes: dict[str, list[float]] = {"1s": [], "3s": [], "7s": []}
    with torch.inference_mode():
        for i in range(0, len(items), 8):
            batch = items[i : i + 8]
            outs, _, _ = _rollout_5hop(
                model,
                batch,
                device,
                torch,
                num_saccades=max_saccades,
                crop_frac=crop_frac,
                use_repulsion=use_repulsion,
            )
            for bi, it in enumerate(batch):
                gt = it[gt_key]
                for t, out_t in enumerate(outs):
                    sp = unletterbox_saliency_np(
                        out_t["sal_probs"][bi, 0].cpu().numpy(),
                        it["orig_wh"],
                        size=PERIPH_SIZE,
                        out_grid=SAL_GRID,
                    )
                    steps[t].append(compute_saliency_metrics(sp, gt))
                if it.get("has_horizons") and it.get("gt_1s") is not None and it.get("gt_7s") is not None:
                    s_1 = unletterbox_saliency_np(outs[1]["sal_probs"][bi, 0].cpu().numpy(), it["orig_wh"], size=PERIPH_SIZE, out_grid=SAL_GRID)
                    s_3 = unletterbox_saliency_np(outs[min(2, len(outs) - 1)]["sal_probs"][bi, 0].cpu().numpy(), it["orig_wh"], size=PERIPH_SIZE, out_grid=SAL_GRID)
                    s_7 = unletterbox_saliency_np(outs[-1]["sal_probs"][bi, 0].cpu().numpy(), it["orig_wh"], size=PERIPH_SIZE, out_grid=SAL_GRID)
                    causal_ueyes["1s"].append(compute_saliency_metrics(s_1, it["gt_1s"])["cc"])
                    causal_ueyes["3s"].append(compute_saliency_metrics(s_3, it["gt_sal_3s"])["cc"])
                    causal_ueyes["7s"].append(compute_saliency_metrics(s_7, it["gt_7s"])["cc"])
    curve = {}
    for t, ms in steps.items():
        curve[f"t{t}"] = {
            "cc": round(statistics.mean(m["cc"] for m in ms), 4),
            "kl": round(statistics.mean(m["kl"] for m in ms), 4),
            "top_hit": round(statistics.mean(m["top_hit"] for m in ms), 4),
        }
    res: dict[str, Any] = {"n": len(items), "curve": curve}
    if causal_ueyes["1s"]:
        res["causal_ueyes"] = {k: round(statistics.mean(v), 4) for k, v in causal_ueyes.items() if v}
    return res


def _draw_numbered_saccades(
    pil_rgb: Image.Image,
    boxes: list[tuple[float, float, float, float]],
    tile_size: int = 240,
) -> Image.Image:
    im = pil_rgb.copy().convert("RGB").resize((tile_size, tile_size), Image.Resampling.BILINEAR)
    dr = ImageDraw.Draw(im)
    fnt = _load_cjk_pil_font(12)
    colors = [
        (255, 80, 80),
        (255, 200, 40),
        (60, 235, 130),
        (60, 200, 255),
        (220, 110, 255),
        (255, 140, 60),
    ]
    pts = []
    for k, (x0, y0, x1, y1) in enumerate(boxes):
        col = colors[k % len(colors)]
        rx0, ry0 = int(x0 * tile_size), int(y0 * tile_size)
        rx1, ry1 = int(x1 * tile_size), int(y1 * tile_size)
        cx, cy = (rx0 + rx1) // 2, (ry0 + ry1) // 2
        pts.append((cx, cy))
        dr.rectangle([rx0, ry0, rx1, ry1], outline=col, width=2)
        dr.ellipse([cx - 8, cy - 8, cx + 8, cy + 8], fill=col)
        dr.text((cx - 4, cy - 7), str(k + 1), fill=(10, 10, 12), font=fnt)
    for i in range(1, len(pts)):
        dr.line([pts[i - 1], pts[i]], fill=(245, 245, 245), width=2)
    return im


def _run_v10_single_on_pil(sess: Any, in_name: str, pil_rgb: Image.Image) -> np.ndarray:
    orig_wh = pil_rgb.size
    lb_img, _ = letterbox_rgb_pil(pil_rgb, size=V2_INPUT_SIZE)
    arr = np.asarray(lb_img, dtype=np.float32) / 255.0
    inp = np.transpose(arr, (2, 0, 1))[np.newaxis].astype(np.float32)
    outs = sess.run(None, {in_name: inp})
    return normalize_prob_map(unletterbox_saliency_np(outs[0][0], orig_wh, size=V2_INPUT_SIZE, out_grid=SAL_GRID))


def _load_complex_val_items(
    teacher: DualSaliencyTeacher,
    n_va: int = 8,
    n_wild_hard: int = 8,
    n_pt: int = 4,
    n_ed: int = 4,
) -> list[dict[str, Any]]:
    raw: list[dict[str, Any]] = []
    raw.extend(VaMuseumPosterSource(split="val", seed=99).next_batch(n_va))
    hm_val = HardMinedWildGraphicSource(split="val", seed=99)
    try:
        raw.extend(hm_val.next_batch(n_wild_hard))
    finally:
        hm_val.close()
    raw.extend(PosterTerritorySource(split="val", seed=99).next_batch(n_pt))
    raw.extend(EditorialGraphicWebSource(split="val", seed=99).next_batch(n_ed))
    items: list[dict[str, Any]] = []
    for r in raw:
        td = teacher.distill_complex_tiled(r["pil_rgb"], text_boxes=r.get("boxes"))
        it = _prepare_static_item(r["pil_rgb"], td["h3_prob"], h1s_orig=td["h1_prob"], h7s_orig=td["fused_prob"])
        it["source"] = r["source"]
        it["id"] = r["id"]
        it["gt_sal_3s"] = td["fused_prob"]  # evaluate against full high-res 2x2 tiled teacher!
        it["purity"] = r.get("purity", {})
        items.append(it)
    return items


def _eval_sal_tempto_video(
    model: Any,
    v10_sess: Any,
    v10_in: str,
    device: Any,
    torch: Any,
    F: Any,
    max_videos: int = 6,
) -> dict[str, Any]:
    sal_val = SalTemptoVideoSource(split="val")
    vids = sal_val.video_ids()[:max_videos]
    f_ms: list[dict[str, float]] = []
    v10_ms: list[dict[str, float]] = []
    model.eval()
    with tempfile.TemporaryDirectory(prefix="jt_v12_sval_") as tmp:
        td = Path(tmp)
        for vid in vids:
            recs = sal_val.fetch_clip(vid, td, num_frames=6, fps=2.0)
            if len(recs) < 3:
                continue
            clip = []
            for r in recs:
                with Image.open(r["image_path"]) as im:
                    pil = im.convert("RGB").copy()
                it = _prepare_static_item(pil, r["gt_sal"])
                it["target_sal"] = it["sal"]
                it["gt_sal_raw"] = r["gt_sal"]
                it["driver_gt"] = None
                clip.append(it)
            with torch.inference_mode():
                _, preds, _ = _run_video_clip_bptt(model, clip, device, torch, F, loss_scale=0.0, train_mode=False)
            for it, pr in zip(clip, preds):
                f_ms.append(compute_saliency_metrics(pr, it["gt_sal_raw"]))
                p10 = _run_v10_single_on_pil(v10_sess, v10_in, it["pil_rgb"])
                v10_ms.append(compute_saliency_metrics(p10, it["gt_sal_raw"]))
    if not f_ms:
        return {"frames": 0}
    return {
        "frames": len(f_ms),
        "v12_fovea": {k: round(statistics.mean(m[k] for m in f_ms), 4) for k in ("cc", "kl", "top_hit")},
        "v10_wild": {k: round(statistics.mean(m[k] for m in v10_ms), 4) for k in ("cc", "kl", "top_hit")},
    }


def _collect_complex_chunk(
    va_src: VaMuseumPosterSource,
    wild_hard_src: HardMinedWildGraphicSource,
    pt_src: PosterTerritorySource,
    ed_src: EditorialGraphicWebSource,
    local_src: LocalComplexFolderSource,
    teacher: DualSaliencyTeacher,
    counts: tuple[int, int, int, int, int],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    n_va, n_wh, n_pt, n_ed, n_loc = counts
    raw: list[dict[str, Any]] = []
    stats: dict[str, int] = {}
    for label, src, k in (
        ("va_museum", va_src, n_va),
        ("wild_hard", wild_hard_src, n_wh),
        ("poster_territory", pt_src, n_pt),
        ("editorial", ed_src, n_ed),
        ("local_pool", local_src, n_loc),
    ):
        if k <= 0:
            stats[label] = 0
            continue
        batch = src.next_batch(k)
        stats[label] = len(batch)
        raw.extend(batch)

    prepared: list[dict[str, Any]] = []
    for r in raw:
        td = teacher.distill_complex_tiled(r["pil_rgb"], text_boxes=r.get("boxes"))
        if not td["accepted"] and not str(r["source"]).startswith("local_"):
            continue
        it = _prepare_static_item(r["pil_rgb"], td["h3_prob"], h1s_orig=td["h1_prob"], h7s_orig=td["fused_prob"])
        it["source"] = r["source"]
        it["id"] = r["id"]
        prepared.append(it)
    stats["distilled_ok"] = len(prepared)
    return prepared, stats


def run_train_complex(args: argparse.Namespace) -> dict[str, Any]:
    import onnxruntime as ort
    import torch
    import torch.nn.functional as F

    random.seed(int(args.seed))
    np.random.seed(int(args.seed))
    torch.manual_seed(int(args.seed))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    teacher = DualSaliencyTeacher(Path(args.design_teacher_onnx), device=str(device), dg_max_side=512, min_agree_cc=0.15)
    v10_sess = ort.InferenceSession(str(args.design_teacher_onnx), providers=["CPUExecutionProvider"])
    v10_in = v10_sess.get_inputs()[0].name

    model = build_fovea_net(backbone_name="convnext_atto", pretrained=False)
    ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt.get("model") or ckpt, strict=True)
    model = model.to(device)
    print(f"[v12] Resumed strictly from {args.resume} (crop_frac={FOVEA_CROP_FRAC}, ior={FOVEA_IOR_STRENGTH})", flush=True)

    backbone_params, head_params = [], []
    for name, p in model.named_parameters():
        if "vision.backbone" in name:
            backbone_params.append(p)
        else:
            head_params.append(p)
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": float(args.backbone_lr)},
            {"params": head_params, "lr": float(args.head_lr)},
        ],
        weight_decay=1e-4,
    )
    chunks = int(args.chunks)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, chunks), eta_min=1e-5)

    va_src = VaMuseumPosterSource(split="train", seed=int(args.seed))
    wild_hard_src = HardMinedWildGraphicSource(split="train", seed=int(args.seed))
    pt_src = PosterTerritorySource(split="train", seed=int(args.seed))
    ed_src = EditorialGraphicWebSource(split="train", seed=int(args.seed))
    local_src = LocalComplexFolderSource(args.local_pool_dir)

    imp_src = Imp1kStreamSource()
    uey_tr = UEyesStreamSource(split="Train", window="3s", multi_horizon=True)
    uey_val = UEyesStreamSource(split="Test", window="3s", multi_horizon=True)
    pku_src = PkuPosterStreamSource()
    sal_tr = SalTemptoVideoSource(split="train")
    sal_ids = sal_tr.video_ids()

    print("[v12] Loading held-out unseen complex + human validation sets...", flush=True)
    complex_val = _load_complex_val_items(teacher, n_va=8, n_wild_hard=8, n_pt=4, n_ed=4)
    print(f"[v12] Held-out complex val ready: n={len(complex_val)}", flush=True)

    best_score = -1e9
    history: list[dict[str, Any]] = []
    try:
        with tempfile.TemporaryDirectory(prefix="jt_v12_val_") as vtmp:
            vtmp_dir = Path(vtmp)
            human_val = _load_human_eval_items(imp_src, uey_val, 880, 30, 0, 40, vtmp_dir)
            base_c = _eval_curve(model, complex_val, device, torch, max_saccades=5, crop_frac=FOVEA_CROP_FRAC, use_repulsion=True)
            base_h = _eval_curve(model, human_val, device, torch, max_saccades=5, crop_frac=FOVEA_CROP_FRAC, use_repulsion=True)
            print(f"[v12] BASELINE complex_val: {base_c['curve']}", flush=True)
            print(f"[v12] BASELINE human_70:    {base_h['curve']}", flush=True)

            for ch in range(chunks):
                complex_items, c_stats = _collect_complex_chunk(
                    va_src,
                    wild_hard_src,
                    pt_src,
                    ed_src,
                    local_src,
                    teacher,
                    counts=(args.va_per_chunk, args.wild_hard_per_chunk, args.pt_per_chunk, args.ed_per_chunk, args.local_per_chunk),
                )
                print(f"[v12] Chunk {ch + 1}/{chunks} complex sources: {c_stats}", flush=True)

                anchor_items: list[dict[str, Any]] = []
                video_clips: list[list[dict[str, Any]]] = []
                with tempfile.TemporaryDirectory(prefix=f"jt_v12_c{ch + 1}_") as tmp:
                    td = Path(tmp)
                    imp_c, _ = audit_chunk(imp_src.fetch_chunk((ch * 14) % 700, 12, td), td)
                    uey_c, _ = audit_chunk(uey_tr.fetch_chunk((ch * 14) % 900, 12, td), td)
                    pku_c, _ = audit_chunk(pku_src.fetch_chunk((ch * 14) % 3000, 12, td), td)
                    for rec in imp_c + uey_c + pku_c:
                        with Image.open(td / rec["image_path"]) as im:
                            pil = im.convert("RGB").copy()
                        with Image.open(td / rec["target_sal_path"]) as sm:
                            gt3 = np.asarray(sm.convert("L").resize((SAL_GRID, SAL_GRID), Image.BILINEAR), dtype=np.float32) / 255.0
                        h1 = h7 = None
                        if rec.get("target_sal_1s_path") and rec.get("target_sal_7s_path"):
                            with Image.open(td / rec["target_sal_1s_path"]) as s1m:
                                h1 = np.asarray(s1m.convert("L").resize((SAL_GRID, SAL_GRID), Image.BILINEAR), dtype=np.float32) / 255.0
                            with Image.open(td / rec["target_sal_7s_path"]) as s7m:
                                h7 = np.asarray(s7m.convert("L").resize((SAL_GRID, SAL_GRID), Image.BILINEAR), dtype=np.float32) / 255.0
                        anchor_items.append(_prepare_static_item(pil, gt3, h1s_orig=h1, h7s_orig=h7))

                    s_off = (ch * 6) % max(1, len(sal_ids))
                    for vid in sal_ids[s_off : s_off + 6]:
                        recs = sal_tr.fetch_clip(vid, td, num_frames=6, fps=2.0)
                        if len(recs) < 3:
                            continue
                        fl = []
                        for r in recs:
                            with Image.open(r["image_path"]) as im:
                                pil = im.convert("RGB").copy()
                            it = _prepare_static_item(pil, r["gt_sal"])
                            it["target_sal"] = it["sal"]
                            it["driver_gt"] = None
                            fl.append(it)
                        video_clips.append(fl)

                    if args.ude:
                        mclips = generate_ude_motion_clips(Path(args.ude), td / "ude_m", num_clips=4, frames_per_clip=6, seed=int(args.seed) + ch * 29)
                        for mc in mclips:
                            fl = []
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
                                fl.append(it)
                            video_clips.append(fl)

                # Interleaved optimization
                model.train()
                random.shuffle(complex_items)
                random.shuffle(anchor_items)
                bs = 4
                losses: list[float] = []
                n_steps = max(1, (len(complex_items) + bs - 1) // bs)
                for si in range(n_steps):
                    optimizer.zero_grad(set_to_none=True)
                    cb = complex_items[si * bs : (si + 1) * bs]
                    lv = _step_complex_group(model, cb, device, torch, F, num_saccades=5, loss_scale=1.0)
                    if anchor_items:
                        ab = random.sample(anchor_items, min(3, len(anchor_items)))
                        lv += _step_complex_group(model, ab, device, torch, F, num_saccades=5, loss_scale=0.42, nss_w=0.10)
                    if video_clips and si % 3 == 0:
                        vc = video_clips[(si // 3) % len(video_clips)]
                        vl, _, _ = _run_video_clip_bptt(model, vc, device, torch, F, loss_scale=0.45, train_mode=True)
                        lv += vl
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    losses.append(lv)
                scheduler.step()

                ev_c = _eval_curve(model, complex_val, device, torch, max_saccades=5, crop_frac=FOVEA_CROP_FRAC, use_repulsion=True)
                ev_h = _eval_curve(model, human_val, device, torch, max_saccades=5, crop_frac=FOVEA_CROP_FRAC, use_repulsion=True)
                t5_c = ev_c["curve"]["t5"]["cc"]
                t0_c = ev_c["curve"]["t0"]["cc"]
                t5_h = ev_h["curve"]["t5"]["cc"]
                score = 0.55 * t5_c + 0.45 * t5_h + 0.20 * max(0.0, t5_c - t0_c)
                ml = round(statistics.mean(losses), 4) if losses else 0.0
                print(
                    f"[v12] Chunk {ch + 1}/{chunks} loss={ml:.4f} "
                    f"complex t0={t0_c:.4f}->t5={t5_c:.4f} (top={ev_c['curve']['t5']['top_hit']:.3f}) | "
                    f"human70 t0={ev_h['curve']['t0']['cc']:.4f}->t5={t5_h:.4f} | score={score:.4f}",
                    flush=True,
                )
                rec_h = {
                    "chunk": ch + 1,
                    "loss": ml,
                    "sources": c_stats,
                    "complex_val": ev_c,
                    "human_70": ev_h,
                    "score": round(score, 4),
                }
                history.append(rec_h)
                ck = {"model": model.state_dict(), "chunk": ch + 1, "score": score, "eval_complex": ev_c, "eval_human": ev_h}
                torch.save(ck, out_dir / "latest_v12_complex.pt")
                if score > best_score:
                    best_score = score
                    torch.save(ck, out_dir / "best_v12_complex.pt")
                    print(f"[v12] NEW BEST best_v12_complex.pt score={best_score:.4f}", flush=True)
                (out_dir / "train_metrics.json").write_text(
                    json.dumps({"best_score": best_score, "baseline_complex": base_c, "baseline_human": base_h, "history": history}, indent=2),
                    encoding="utf-8",
                )
                torch.cuda.empty_cache()
                gc.collect()
    finally:
        imp_src.close()
        uey_tr.close()
        uey_val.close()
        pku_src.close()
        wild_hard_src.close()

    return {"best_score": best_score, "checkpoint": str(out_dir / "best_v12_complex.pt")}


def run_eval_all(args: argparse.Namespace) -> dict[str, Any]:
    import onnxruntime as ort
    import torch
    import torch.nn.functional as F

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    art_dir = Path(args.artifact_dir) if args.artifact_dir else out_dir
    art_dir.mkdir(parents=True, exist_ok=True)

    teacher = DualSaliencyTeacher(Path(args.design_teacher_onnx), device=str(device), dg_max_side=512, min_agree_cc=0.15)
    v10_sess = ort.InferenceSession(str(args.design_teacher_onnx), providers=["CPUExecutionProvider"])
    v10_in = v10_sess.get_inputs()[0].name

    def _load_fovea(path_str: str) -> Any:
        m = build_fovea_net(backbone_name="convnext_atto", pretrained=False)
        ck = torch.load(path_str, map_location="cpu", weights_only=False)
        m.load_state_dict(ck.get("model") or ck, strict=True)
        return m.to(device).eval()

    m_v11 = _load_fovea(args.v11_checkpoint)
    m_v12 = _load_fovea(args.v12_checkpoint)

    # A) Golden Blind Test — Blacksteel/Jessica (+ all images in --blind-dir)
    blind_paths: list[Path] = []
    if args.blacksteel_image and Path(args.blacksteel_image).is_file():
        blind_paths.append(Path(args.blacksteel_image))
    if args.blind_dir and Path(args.blind_dir).is_dir():
        bdir = Path(args.blind_dir)
        b_manifest = bdir / "manifest.json"
        added_manifest = False
        if b_manifest.is_file():
            try:
                mdata = json.loads(b_manifest.read_text(encoding="utf-8"))
                for ent in mdata.get("items") or []:
                    rel = ent.get("file")
                    if rel and (bdir / rel).is_file():
                        blind_paths.append(bdir / rel)
                added_manifest = True
            except Exception:
                added_manifest = False
        if not added_manifest:
            for p in sorted(bdir.rglob("*")):
                if p.is_file() and p.suffix.lower() not in {".md", ".json", ".csv", ".txt", ".html", ".htm"}:
                    blind_paths.append(p)

    blind_results = []
    blind_agg_v10: list[dict[str, float]] = []
    blind_agg_v11: dict[int, list[dict[str, float]]] = {t: [] for t in range(6)}
    blind_agg_v12: dict[int, list[dict[str, float]]] = {t: [] for t in range(6)}
    blind_vis_rows: list[dict[str, Any]] = []

    for bp_idx, bp in enumerate(blind_paths):
        try:
            with Image.open(bp) as im_b:
                if getattr(im_b, "is_animated", False):
                    im_b.seek(0)
                pil = im_b.convert("RGB").copy()
        except Exception as err:
            print(f"[eval-blind] skip unreadable {bp.name}: {err}", flush=True)
            continue
        td = teacher.distill_complex_tiled(pil)
        gt = td["fused_prob"]
        it = _prepare_static_item(pil, td["h3_prob"], h1s_orig=td["h1_prob"], h7s_orig=gt)
        p10 = _run_v10_single_on_pil(v10_sess, v10_in, pil)
        m10 = compute_saliency_metrics(p10, gt)

        with torch.inference_mode():
            o11, c11, b11 = _rollout_5hop(m_v11, [it], device, torch, num_saccades=5, crop_frac=0.40, use_repulsion=False)
            o12, c12, b12 = _rollout_5hop(m_v12, [it], device, torch, num_saccades=5, crop_frac=FOVEA_CROP_FRAC, use_repulsion=True)

        def _trace(outs: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
            tr = {}
            for t, ot in enumerate(outs):
                sp = unletterbox_saliency_np(ot["sal_probs"][0, 0].cpu().numpy(), it["orig_wh"], size=PERIPH_SIZE, out_grid=SAL_GRID)
                tr[f"t{t}"] = compute_saliency_metrics(sp, gt)
            return tr

        tr11, tr12 = _trace(o11), _trace(o12)
        blind_agg_v10.append(m10)
        for t in range(6):
            blind_agg_v11[t].append(tr11[f"t{t}"])
            blind_agg_v12[t].append(tr12[f"t{t}"])

        blind_results.append(
            {
                "name": bp.name,
                "purity": score_complex_graphic_purity(pil),
                "v10_wild": m10,
                "v11_curve": tr11,
                "v11_centers": [(round(x, 2), round(y, 2)) for x, y in c11[0]],
                "v12_curve": tr12,
                "v12_centers": [(round(x, 2), round(y, 2)) for x, y in c12[0]],
            }
        )
        print(f"[eval-blind] {bp.name}: v10 CC={m10['cc']:.4f} | v11 t0={tr11['t0']['cc']:.4f}->t5={tr11['t5']['cc']:.4f} | v12 t0={tr12['t0']['cc']:.4f}->t5={tr12['t5']['cc']:.4f}", flush=True)
        if bp_idx == 0:
            print(f"[eval-blind]   v11 centers: {[(round(x,2), round(y,2)) for x,y in c11[0]]}", flush=True)
            print(f"[eval-blind]   v12 centers: {[(round(x,2), round(y,2)) for x,y in c12[0]]}", flush=True)

        s12_0 = unletterbox_saliency_np(o12[0]["sal_probs"][0, 0].cpu().numpy(), it["orig_wh"], size=PERIPH_SIZE, out_grid=SAL_GRID)
        s12_5 = unletterbox_saliency_np(o12[5]["sal_probs"][0, 0].cpu().numpy(), it["orig_wh"], size=PERIPH_SIZE, out_grid=SAL_GRID)

        # Render Blacksteel visual audit sheet for the first blind image
        if bp_idx == 0:
            ts = 256
            hdr = 28
            cols = [
                "2x2 Tiled Teacher GT",
                "v10_wild (9.1M, 1-shot)",
                "v11_fovea 5-Hop Path",
                "v12_complex 5-Hop Path",
                "v12 t=0 (Periph)",
                "v12 t=5 (Final)",
            ]
            sh = Image.new("RGB", (len(cols) * ts, ts + hdr + 26), (14, 16, 22))
            dr = ImageDraw.Draw(sh)
            fnt = _load_cjk_pil_font(12)
            for ci, cl in enumerate(cols):
                dr.text((ci * ts + 6, 6), cl, fill=(235, 240, 248), font=fnt)
            sh.paste(_overlay_heatmap(pil, gt, ts), (0, hdr))
            sh.paste(_overlay_heatmap(pil, p10, ts), (ts, hdr))
            sh.paste(_draw_numbered_saccades(pil, b11[0], ts), (2 * ts, hdr))
            sh.paste(_draw_numbered_saccades(pil, b12[0], ts), (3 * ts, hdr))
            sh.paste(_overlay_heatmap(pil, s12_0, ts), (4 * ts, hdr))
            sh.paste(_overlay_heatmap(pil, s12_5, ts), (5 * ts, hdr))
            foot = (
                f"CC vs 2x2-Tiled GT | v10={m10['cc']:.4f} | "
                f"v11 t0={tr11['t0']['cc']:.4f} -> t5={tr11['t5']['cc']:.4f} | "
                f"v12 t0={tr12['t0']['cc']:.4f} -> t1={tr12['t1']['cc']:.4f} -> t3={tr12['t3']['cc']:.4f} -> t5={tr12['t5']['cc']:.4f}"
            )
            dr.text((8, ts + hdr + 6), foot, fill=(160, 245, 180), font=fnt)
            sh.save(art_dir / "v12_blacksteel_5hop_audit.png")
        elif len(blind_vis_rows) < 8:
            blind_vis_rows.append(
                {
                    "name": bp.name,
                    "pil": pil,
                    "gt": gt,
                    "p10": p10,
                    "boxes": b12[0],
                    "s0": s12_0,
                    "s5": s12_5,
                    "cc0": tr12["t0"]["cc"],
                    "cc5": tr12["t5"]["cc"],
                }
            )

    blind_summary: dict[str, Any] = {"n": len(blind_agg_v10)}
    if blind_agg_v10:
        blind_summary["v10_wild"] = {k: round(statistics.mean(m[k] for m in blind_agg_v10), 4) for k in ("cc", "kl", "top_hit")}
        blind_summary["v11_curve"] = {
            f"t{t}": {k: round(statistics.mean(m[k] for m in blind_agg_v11[t]), 4) for k in ("cc", "kl", "top_hit")}
            for t in range(6)
        }
        blind_summary["v12_curve"] = {
            f"t{t}": {k: round(statistics.mean(m[k] for m in blind_agg_v12[t]), 4) for k in ("cc", "kl", "top_hit")}
            for t in range(6)
        }
        print(f"[eval-blind-AGG n={blind_summary['n']}] v10={blind_summary['v10_wild']}", flush=True)
        print(f"[eval-blind-AGG n={blind_summary['n']}] v11={blind_summary['v11_curve']}", flush=True)
        print(f"[eval-blind-AGG n={blind_summary['n']}] v12={blind_summary['v12_curve']}", flush=True)

    if blind_vis_rows:
        tw, lh = 196, 22
        cols = ["v12 5-Hop Path", "2x2 Tiled GT", "v10_wild", "v12 t=0", "v12 t=5"]
        sh = Image.new("RGB", (5 * tw, len(blind_vis_rows) * (tw + lh) + 28), (14, 16, 22))
        dr = ImageDraw.Draw(sh)
        fnt = _load_cjk_pil_font(12)
        for ci, cl in enumerate(cols):
            dr.text((ci * tw + 6, 6), cl, fill=(235, 240, 248), font=fnt)
        for ri, row in enumerate(blind_vis_rows):
            oy = 28 + ri * (tw + lh)
            dr.rectangle([0, oy, 5 * tw, oy + lh], fill=(24, 28, 38))
            dr.text((8, oy + 4), f"{row['name'][:26]}  t0={row['cc0']:.3f}->t5={row['cc5']:.3f}", fill=(210, 220, 232), font=fnt)
            sh.paste(_draw_numbered_saccades(row["pil"], row["boxes"], tw), (0, oy + lh))
            sh.paste(_overlay_heatmap(row["pil"], row["gt"], tw), (tw, oy + lh))
            sh.paste(_overlay_heatmap(row["pil"], row["p10"], tw), (2 * tw, oy + lh))
            sh.paste(_overlay_heatmap(row["pil"], row["s0"], tw), (3 * tw, oy + lh))
            sh.paste(_overlay_heatmap(row["pil"], row["s5"], tw), (4 * tw, oy + lh))
        sh.save(art_dir / "v12_blind15_audit.png")

    # B) Unseen Complex Graphic Benchmark (n=24)
    cval = _load_complex_val_items(teacher, n_va=8, n_wild_hard=8, n_pt=4, n_ed=4)
    v10_c_ms = [compute_saliency_metrics(_run_v10_single_on_pil(v10_sess, v10_in, it["pil_rgb"]), it["gt_sal_3s"]) for it in cval]
    v10_c = {k: round(statistics.mean(m[k] for m in v10_c_ms), 4) for k in ("cc", "kl", "top_hit")} if v10_c_ms else {}
    v11_c = _eval_curve(m_v11, cval, device, torch, max_saccades=5, crop_frac=0.40, use_repulsion=False)
    v12_c = _eval_curve(m_v12, cval, device, torch, max_saccades=5, crop_frac=FOVEA_CROP_FRAC, use_repulsion=True)
    print(f"[eval-complex] v10={v10_c} | v11={v11_c['curve']} | v12={v12_c['curve']}", flush=True)

    # Render unseen complex 8-row visual comparison
    seen_s, picked = set(), []
    for it in cval:
        if len(picked) < 8 and (it["source"] not in seen_s or len(seen_s) >= 4):
            seen_s.add(it["source"])
            picked.append(it)
    if picked:
        with torch.inference_mode():
            o12p, _, b12p = _rollout_5hop(m_v12, picked, device, torch, num_saccades=5, crop_frac=FOVEA_CROP_FRAC, use_repulsion=True)
        tw, lh = 196, 22
        cols = ["v12 5-Hop Path", "2x2 Tiled GT", "v10_wild", "v12 t=0", "v12 t=5"]
        sh = Image.new("RGB", (5 * tw, len(picked) * (tw + lh) + 28), (14, 16, 22))
        dr = ImageDraw.Draw(sh)
        fnt = _load_cjk_pil_font(12)
        for ci, cl in enumerate(cols):
            dr.text((ci * tw + 6, 6), cl, fill=(235, 240, 248), font=fnt)
        for ri, it in enumerate(picked):
            oy = 28 + ri * (tw + lh)
            dr.rectangle([0, oy, 5 * tw, oy + lh], fill=(24, 28, 38))
            dr.text((8, oy + 4), f"{it['source']} / {str(it['id'])[:20]}", fill=(210, 220, 232), font=fnt)
            p10 = _run_v10_single_on_pil(v10_sess, v10_in, it["pil_rgb"])
            s0 = unletterbox_saliency_np(o12p[0]["sal_probs"][ri, 0].cpu().numpy(), it["orig_wh"], size=PERIPH_SIZE, out_grid=SAL_GRID)
            s5 = unletterbox_saliency_np(o12p[5]["sal_probs"][ri, 0].cpu().numpy(), it["orig_wh"], size=PERIPH_SIZE, out_grid=SAL_GRID)
            sh.paste(_draw_numbered_saccades(it["pil_rgb"], b12p[ri], tw), (0, oy + lh))
            sh.paste(_overlay_heatmap(it["pil_rgb"], it["gt_sal_3s"], tw), (tw, oy + lh))
            sh.paste(_overlay_heatmap(it["pil_rgb"], p10, tw), (2 * tw, oy + lh))
            sh.paste(_overlay_heatmap(it["pil_rgb"], s0, tw), (3 * tw, oy + lh))
            sh.paste(_overlay_heatmap(it["pil_rgb"], s5, tw), (4 * tw, oy + lh))
        sh.save(art_dir / "v12_complex_unseen_audit.png")

    # C) Zero-regression anchors: 70 unseen human + SalTempto Val video
    imp_src = Imp1kStreamSource()
    uey_val = UEyesStreamSource(split="Test", window="3s", multi_horizon=True)
    try:
        with tempfile.TemporaryDirectory(prefix="jt_v12_h70_") as td_s:
            human_70 = _load_human_eval_items(imp_src, uey_val, 880, 30, 0, 40, Path(td_s))
            v12_h = _eval_curve(m_v12, human_70, device, torch, max_saccades=5, crop_frac=FOVEA_CROP_FRAC, use_repulsion=True)
            print(f"[eval-human70] v12={v12_h['curve']} | causal_ueyes={v12_h.get('causal_ueyes')}", flush=True)
    finally:
        imp_src.close()
        uey_val.close()

    vid_res = _eval_sal_tempto_video(m_v12, v10_sess, v10_in, device, torch, F, max_videos=6)
    print(f"[eval-video] SalTempto Val: {vid_res}", flush=True)

    report = {
        "blind_summary": blind_summary,
        "blind": blind_results,
        "complex_val": {"v10_wild": v10_c, "v11_fovea": v11_c, "v12_complex_fovea": v12_c},
        "human_70": v12_h,
        "sal_tempto_val": vid_res,
    }
    (out_dir / "v12_eval_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def run_polish_v121(args: argparse.Namespace) -> dict[str, Any]:
    """Phase A: Top-1 peak preservation + UDE pairwise ranking polish on top of v12_complex_fovea."""
    import torch
    import torch.nn.functional as F

    random.seed(int(args.seed))
    np.random.seed(int(args.seed))
    torch.manual_seed(int(args.seed))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    teacher = DualSaliencyTeacher(Path(args.design_teacher_onnx), device=str(device), dg_max_side=512, min_agree_cc=0.15)
    model = build_fovea_net(backbone_name="convnext_atto", pretrained=False)
    ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt.get("model") or ckpt, strict=True)
    model = model.to(device)
    print(f"[v12.1] Resumed strictly from {args.resume}", flush=True)

    backbone_params, head_params = [], []
    for name, p in model.named_parameters():
        if "vision.backbone" in name:
            backbone_params.append(p)
        else:
            head_params.append(p)
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": 1.5e-5},
            {"params": head_params, "lr": 6.0e-5},
        ],
        weight_decay=1e-4,
    )
    chunks = int(args.chunks)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, chunks), eta_min=5e-6)

    va_src = VaMuseumPosterSource(split="train", seed=int(args.seed) + 77)
    wild_hard_src = HardMinedWildGraphicSource(split="train", seed=int(args.seed) + 77)
    local_src = LocalComplexFolderSource(args.local_pool_dir, seed=int(args.seed) + 77)
    imp_src = Imp1kStreamSource()
    uey_tr = UEyesStreamSource(split="Train", window="3s", multi_horizon=True)
    uey_val = UEyesStreamSource(split="Test", window="3s", multi_horizon=True)
    pku_src = PkuPosterStreamSource()
    sal_tr = SalTemptoVideoSource(split="train")
    sal_ids = sal_tr.video_ids()

    print("[v12.1] Loading held-out unseen complex val (n=24)...", flush=True)
    complex_val = _load_complex_val_items(teacher, n_va=8, n_wild_hard=8, n_pt=4, n_ed=4)

    best_score = -1e9
    history: list[dict[str, Any]] = []
    try:
        with tempfile.TemporaryDirectory(prefix="jt_v121_work_") as wtmp:
            wdir = Path(wtmp)
            human_val = _load_human_eval_items(imp_src, uey_val, 880, 30, 0, 40, wdir / "hval")

            # Render 72 live UDE static graphic anchor scenes with exact regions_gt & driver GT
            ude_items: list[dict[str, Any]] = []
            if args.ude:
                ude_dir = wdir / "ude_anchors"
                ude_dir.mkdir(parents=True, exist_ok=True)
                specs = generate_graphic_specs(count=72, seed=20261229)
                with GraphicMcpClient(Path(args.ude), ude_dir) as cli:
                    for sp in specs:
                        build_doc_on_mcp(cli, sp)
                        rel = f"images/{sp['id']}.png"
                        cli.call_tool("render_export", {"format": "png", "path": rel})
                        with Image.open(ude_dir / rel) as im_u:
                            pil_u = im_u.convert("RGB").copy()
                        sp_lb = dict(sp)
                        sp_lb["image_path"] = rel
                        lb_regs = []
                        for reg in sp.get("regions_gt") or []:
                            nr = dict(reg)
                            nr["bbox"] = letterbox_bbox_norm(reg["bbox"], pil_u.size, size=PERIPH_SIZE)
                            lb_regs.append(nr)
                        sp_lb["regions_gt"] = lb_regs
                        tgt = jt_train.rasterize_targets(sp_lb, grid=SAL_GRID, base_dir=ude_dir)
                        sal_t = tgt["target_sal"][0] if tgt["target_sal"].ndim == 3 else tgt["target_sal"]
                        it_u = _prepare_static_item(
                            pil_u,
                            sal_t,
                            regions_gt=sp.get("regions_gt") or [],
                            driver_mask_gt=tgt["target_driver_mask"],
                        )
                        ude_items.append(it_u)
                print(f"[v12.1] Rendered {len(ude_items)} UDE ranking/driver anchor scenes", flush=True)

            base_c = _eval_curve(model, complex_val, device, torch, max_saccades=5, crop_frac=FOVEA_CROP_FRAC, use_repulsion=True)
            base_h = _eval_curve(model, human_val, device, torch, max_saccades=5, crop_frac=FOVEA_CROP_FRAC, use_repulsion=True)
            print(f"[v12.1] BASE complex_val: t4={base_c['curve']['t4']} t5={base_c['curve']['t5']}", flush=True)
            print(f"[v12.1] BASE human_70:    t5={base_h['curve']['t5']}", flush=True)

            for ch in range(chunks):
                raw_c: list[dict[str, Any]] = []
                raw_c.extend(local_src.next_batch(40))
                raw_c.extend(va_src.next_batch(16))
                raw_c.extend(wild_hard_src.next_batch(16))

                complex_items: list[dict[str, Any]] = []
                for r in raw_c:
                    td = teacher.distill_complex_tiled(
                        r["pil_rgb"],
                        text_boxes=r.get("boxes"),
                        global_w=0.50,
                        tiled_w=0.32,
                        des_w=0.18,
                    )
                    if not td["accepted"] and not str(r["source"]).startswith("local_"):
                        continue
                    it = _prepare_static_item(r["pil_rgb"], td["h3_prob"], h1s_orig=td["h1_prob"], h7s_orig=td["fused_prob"])
                    complex_items.append(it)

                anchor_items: list[dict[str, Any]] = []
                video_clips: list[list[dict[str, Any]]] = []
                with tempfile.TemporaryDirectory(prefix=f"jt_v121_c{ch + 1}_") as tmp:
                    td_p = Path(tmp)
                    imp_c, _ = audit_chunk(imp_src.fetch_chunk((ch * 10 + 120) % 700, 6, td_p), td_p)
                    uey_c, _ = audit_chunk(uey_tr.fetch_chunk((ch * 10 + 120) % 900, 6, td_p), td_p)
                    pku_c, _ = audit_chunk(pku_src.fetch_chunk((ch * 10 + 120) % 3000, 6, td_p), td_p)
                    for rec in imp_c + uey_c + pku_c:
                        with Image.open(td_p / rec["image_path"]) as im:
                            pil = im.convert("RGB").copy()
                        with Image.open(td_p / rec["target_sal_path"]) as sm:
                            gt3 = np.asarray(sm.convert("L").resize((SAL_GRID, SAL_GRID), Image.BILINEAR), dtype=np.float32) / 255.0
                        h1 = h7 = None
                        if rec.get("target_sal_1s_path") and rec.get("target_sal_7s_path"):
                            with Image.open(td_p / rec["target_sal_1s_path"]) as s1m:
                                h1 = np.asarray(s1m.convert("L").resize((SAL_GRID, SAL_GRID), Image.BILINEAR), dtype=np.float32) / 255.0
                            with Image.open(td_p / rec["target_sal_7s_path"]) as s7m:
                                h7 = np.asarray(s7m.convert("L").resize((SAL_GRID, SAL_GRID), Image.BILINEAR), dtype=np.float32) / 255.0
                        anchor_items.append(_prepare_static_item(pil, gt3, h1s_orig=h1, h7s_orig=h7))

                    s_off = (ch * 6 + 18) % max(1, len(sal_ids))
                    for vid in sal_ids[s_off : s_off + 6]:
                        recs = sal_tr.fetch_clip(vid, td_p, num_frames=6, fps=2.0)
                        if len(recs) < 3:
                            continue
                        fl = []
                        for r in recs:
                            with Image.open(r["image_path"]) as im:
                                pil = im.convert("RGB").copy()
                            it = _prepare_static_item(pil, r["gt_sal"])
                            it["target_sal"] = it["sal"]
                            it["driver_gt"] = None
                            fl.append(it)
                        video_clips.append(fl)

                    if args.ude:
                        mclips = generate_ude_motion_clips(Path(args.ude), td_p / "ude_m", num_clips=4, frames_per_clip=6, seed=int(args.seed) + ch * 31)
                        for mc in mclips:
                            fl = []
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
                                fl.append(it)
                            video_clips.append(fl)

                model.train()
                random.shuffle(complex_items)
                bs = 4
                losses: list[float] = []
                n_steps = max(1, (len(complex_items) + bs - 1) // bs)
                for si in range(n_steps):
                    optimizer.zero_grad(set_to_none=True)
                    cb = complex_items[si * bs : (si + 1) * bs]
                    # Peak-sharpened NSS weight = 0.28 for Top-1 preservation!
                    lv = _step_complex_group(model, cb, device, torch, F, num_saccades=5, nss_w=0.28, loss_scale=0.85)

                    # Every step: UDE static ranking & driver anchor (K=3 hops)
                    if ude_items:
                        ub = random.sample(ude_items, min(4, len(ude_items)))
                        u_outs, _, _ = _rollout_5hop(model, ub, device, torch, num_saccades=3, use_repulsion=True)
                        u_sal_b = torch.from_numpy(np.stack([x["sal"] for x in ub], axis=0)).unsqueeze(1).to(device)
                        u_drv_b = torch.from_numpy(np.stack([x["driver_prior"] for x in ub], axis=0)).to(device)
                        u_dens_b = torch.from_numpy(np.stack([x["dens"] for x in ub], axis=0)).to(device)
                        u_final = u_outs[-1]
                        l_u_sal = _sal_loss_fn(u_final["sal_logits"], u_final["sal_probs"], u_sal_b, torch, F, nss_w=0.25)
                        l_u_drv = jt_train.driver_disentanglement_loss(u_final["driver_maps"], u_drv_b)
                        l_u_dens = F.mse_loss(u_final["dens_pred"], u_dens_b)
                        l_u_rank = jt_train.pairwise_region_ranking_loss(
                            u_final["sal_probs"], [x["regions_gt"] for x in ub], margin=0.06
                        )
                        l_u = (0.60 * l_u_sal + 0.65 * l_u_drv + 0.20 * l_u_dens + 0.55 * l_u_rank) * 0.85
                        l_u.backward()
                        lv += float(l_u.detach().cpu().item())

                    if anchor_items and si % 2 == 0:
                        ab = random.sample(anchor_items, min(3, len(anchor_items)))
                        lv += _step_complex_group(model, ab, device, torch, F, num_saccades=5, nss_w=0.20, loss_scale=0.35)
                    if video_clips and si % 3 == 0:
                        vc = video_clips[(si // 3) % len(video_clips)]
                        vl, _, _ = _run_video_clip_bptt(model, vc, device, torch, F, loss_scale=0.45, train_mode=True)
                        lv += vl

                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    losses.append(lv)
                scheduler.step()

                ev_c = _eval_curve(model, complex_val, device, torch, max_saccades=5, crop_frac=FOVEA_CROP_FRAC, use_repulsion=True)
                ev_h = _eval_curve(model, human_val, device, torch, max_saccades=5, crop_frac=FOVEA_CROP_FRAC, use_repulsion=True)
                c_t4_cc = ev_c["curve"]["t4"]["cc"]
                c_t5_top = ev_c["curve"]["t5"]["top_hit"]
                h_t5_cc = ev_h["curve"]["t5"]["cc"]
                score = 0.45 * c_t4_cc + 0.25 * c_t5_top + 0.30 * h_t5_cc
                ml = round(statistics.mean(losses), 4) if losses else 0.0
                print(
                    f"[v12.1] Chunk {ch + 1}/{chunks} loss={ml:.4f} "
                    f"complex t0={ev_c['curve']['t0']['cc']:.4f}->t4={c_t4_cc:.4f} (t5_top={c_t5_top:.3f}) | "
                    f"human70 t5={h_t5_cc:.4f} | score={score:.4f}",
                    flush=True,
                )
                history.append({"chunk": ch + 1, "loss": ml, "complex_val": ev_c, "human_70": ev_h, "score": round(score, 4)})
                ck = {"model": model.state_dict(), "chunk": ch + 1, "score": score, "eval_complex": ev_c, "eval_human": ev_h}
                torch.save(ck, out_dir / "latest_v121.pt")
                if score > best_score:
                    best_score = score
                    torch.save(ck, out_dir / "best_v121.pt")
                    print(f"[v12.1] NEW BEST best_v121.pt score={best_score:.4f}", flush=True)
                (out_dir / "polish_metrics.json").write_text(
                    json.dumps({"best_score": best_score, "baseline_complex": base_c, "baseline_human": base_h, "history": history}, indent=2),
                    encoding="utf-8",
                )
                torch.cuda.empty_cache()
                gc.collect()
    finally:
        imp_src.close()
        uey_tr.close()
        uey_val.close()
        pku_src.close()
        wild_hard_src.close()

    return {"best_score": best_score, "checkpoint": str(out_dir / "best_v121.pt")}


def main() -> None:
    p = argparse.ArgumentParser(description="Jiangtun v12_complex_fovea trainer & evaluator")
    p.add_argument("--train-complex", action="store_true")
    p.add_argument("--polish-v121", action="store_true")
    p.add_argument("--eval-all", action="store_true")
    p.add_argument("--export-onnx", action="store_true")
    p.add_argument("--resume", default="")
    p.add_argument("--v11-checkpoint", default="")
    p.add_argument("--v12-checkpoint", default="")
    p.add_argument("--design-teacher-onnx", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--artifact-dir", default="")
    p.add_argument("--local-pool-dir", default="")
    p.add_argument("--blind-dir", default="")
    p.add_argument("--blacksteel-image", default="")
    p.add_argument("--ude", default="")
    p.add_argument("--chunks", type=int, default=5)
    p.add_argument("--va-per-chunk", type=int, default=36)
    p.add_argument("--wild-hard-per-chunk", type=int, default=36)
    p.add_argument("--pt-per-chunk", type=int, default=18)
    p.add_argument("--ed-per-chunk", type=int, default=18)
    p.add_argument("--local-per-chunk", type=int, default=32)
    p.add_argument("--backbone-lr", type=float, default=4e-5)
    p.add_argument("--head-lr", type=float, default=1.6e-4)
    p.add_argument("--seed", type=int, default=20261228)
    args = p.parse_args()

    if args.train_complex:
        run_train_complex(args)
    if args.polish_v121:
        run_polish_v121(args)
    if args.eval_all:
        run_eval_all(args)
    if args.export_onnx:
        import torch

        ck_path = args.v12_checkpoint or str(Path(args.output_dir) / "best_v12_complex.pt")
        model = build_fovea_net(backbone_name="convnext_atto", pretrained=False)
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck.get("model") or ck, strict=True)
        onnx_dir = Path(args.output_dir) / "onnx"
        exported = export_fovea_onnx(model, onnx_dir, quantize_int8=True)
        info = {
            "version": "v12_complex_fovea",
            "backbone": "convnext_atto",
            "unique_params": 3620000,
            "periph_size": PERIPH_SIZE,
            "fovea_size": FOVEA_SIZE,
            "crop_frac": FOVEA_CROP_FRAC,
            "ior_strength": FOVEA_IOR_STRENGTH,
            "repulsion_sigma": FOVEA_REPULSION_SIGMA,
            "adaptive_hops": "3..5",
            "checkpoint": ck_path,
            "files": exported,
        }
        (onnx_dir / "model_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        print(f"[v12] Exported ONNX to {onnx_dir}: {exported}", flush=True)


if __name__ == "__main__":
    main()

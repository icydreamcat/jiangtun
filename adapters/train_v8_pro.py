#!/usr/bin/env python3
"""Jiangtun v2 Pro (`v8_pro`) zero-disk trainer, real Chinese poster auditor, and 5-gen benchmark.

Combines:
1. Pretrained ``convnext_atto`` backbone + ``384x384`` aspect-preserving letterbox
2. Decoupled retinal-driven ``driver`` (L/C/K) + calibrated physical ``dens_pred``
3. UEyes multi-horizon temporal viewing head (``1s / 3s / 7s``)
4. Real Chinese commercial posters from HuggingFace ``PKU-PosterLayout`` (9,974 posters)
   alongside MIT Imp1k + Aalto CHI 2023 UEyes

Zero hardcoded local Windows paths. Temporary chunks are deleted immediately after use.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
_PY_ROOT = _REPO_ROOT / "python"
if str(_PY_ROOT) not in sys.path:
    sys.path.insert(0, str(_PY_ROOT))

from adapters.graphic_design_scenes import GraphicMcpClient, build_doc_on_mcp, generate_graphic_specs  # noqa: E402
from adapters.human_graphic_train import _overlay_heatmap, compute_saliency_metrics  # noqa: E402
from adapters.stream_sources import (  # noqa: E402
    Imp1kStreamSource,
    PkuPosterStreamSource,
    SaliconHfStreamSource,
    UEyesStreamSource,
    audit_chunk,
    render_audit_sheet,
)
from adapters.studio_textures import _load_cjk_pil_font  # noqa: E402
from jiangtun.v2_model import (  # noqa: E402
    V2_INPUT_SIZE,
    V2_SAL_GRID,
    compute_physics_targets_np,
    letterbox_bbox_norm,
    letterbox_heatmap_np,
    letterbox_rgb_pil,
    unletterbox_saliency_np,
)


def run_audit_cn(out_png: Path, count: int = 12, offset: int = 0) -> dict[str, Any]:
    src = PkuPosterStreamSource()
    with tempfile.TemporaryDirectory(prefix="jiangtun_pku_audit_") as tmp:
        td = Path(tmp)
        raw = src.fetch_chunk(offset, count, td)
        clean, rep = audit_chunk(raw, td)
        render_audit_sheet(clean, td, out_png, cols=4, rows=3, tile=224)
        print(f"[audit-cn] PKU-PosterLayout kept={len(clean)}/{rep['total']} -> {out_png}", flush=True)
        return {"pku": rep, "sheet": str(out_png)}


def _load_real_item_v2(rec: dict[str, Any], root: Path) -> dict[str, Any]:
    with Image.open(root / rec["image_path"]) as im:
        orig_wh = im.size
        lb_img, _ = letterbox_rgb_pil(im, size=V2_INPUT_SIZE)
    rgb_u8 = np.asarray(lb_img, dtype=np.uint8)
    rgb_chw = np.transpose(rgb_u8.astype(np.float32) / 255.0, (2, 0, 1))

    with Image.open(root / rec["target_sal_path"]) as sim:
        gt_raw = np.asarray(sim.convert("L"), dtype=np.float32) / 255.0
    sal_3s = letterbox_heatmap_np(gt_raw, orig_wh, grid=V2_SAL_GRID, size=V2_INPUT_SIZE)

    has_h = bool(rec.get("target_sal_1s_path") and rec.get("target_sal_7s_path"))
    sal_1s = sal_3s
    sal_7s = sal_3s
    if has_h:
        with Image.open(root / rec["target_sal_1s_path"]) as s1:
            sal_1s = letterbox_heatmap_np(np.asarray(s1.convert("L"), dtype=np.float32) / 255.0, orig_wh, grid=V2_SAL_GRID, size=V2_INPUT_SIZE)
        with Image.open(root / rec["target_sal_7s_path"]) as s7:
            sal_7s = letterbox_heatmap_np(np.asarray(s7.convert("L"), dtype=np.float32) / 255.0, orig_wh, grid=V2_SAL_GRID, size=V2_INPUT_SIZE)

    phys = compute_physics_targets_np(rgb_u8, orig_wh, grid=V2_SAL_GRID, size=V2_INPUT_SIZE)
    return {
        "rgb": rgb_chw,
        "sal": sal_3s,
        "hor": np.stack([sal_1s, sal_3s, sal_7s], axis=0),
        "has_hor": 1.0 if has_h else 0.0,
        "drv_prior": phys["driver_prior"],
        "dens": phys["dens_target"],
    }


def _load_replay_batch_v2(records: list[dict[str, Any]], root: Path, jt_train: Any, torch: Any, device: Any) -> tuple[Any, Any, Any, Any, list[Any]]:
    rgbs, sals, drvs, denss, reg_lists = [], [], [], [], []
    for rec in records:
        rec_root = Path(str(rec["_base_dir"])) if rec.get("_base_dir") else root
        with Image.open(rec_root / rec["image_path"]) as im:
            orig_wh = im.size
            lb_img, _ = letterbox_rgb_pil(im, size=V2_INPUT_SIZE)
        rgb_u8 = np.asarray(lb_img, dtype=np.uint8)
        rgbs.append(np.transpose(rgb_u8.astype(np.float32) / 255.0, (2, 0, 1)))

        # Remap regions_gt into letterbox coords before rasterizing!
        lb_rec = dict(rec)
        orig_regs = list(rec.get("regions_gt") or [])
        lb_regs = []
        for reg in orig_regs:
            nr = dict(reg)
            nr["bbox"] = letterbox_bbox_norm(reg["bbox"], orig_wh, size=V2_INPUT_SIZE)
            lb_regs.append(nr)
        lb_rec["regions_gt"] = lb_regs
        tgt = jt_train.rasterize_targets(lb_rec, grid=V2_SAL_GRID, base_dir=rec_root)
        sals.append(tgt["target_sal"])
        drvs.append(tgt["target_driver_mask"])
        denss.append(compute_physics_targets_np(rgb_u8, orig_wh, grid=V2_SAL_GRID, size=V2_INPUT_SIZE)["dens_target"])
        reg_lists.append(lb_regs)
    return (
        torch.from_numpy(np.stack(rgbs, axis=0)).to(device),
        torch.from_numpy(np.stack(sals, axis=0)).to(device),
        torch.from_numpy(np.stack(drvs, axis=0)).to(device),
        torch.from_numpy(np.stack(denss, axis=0)).to(device),
        reg_lists,
    )


def _eval_foundation_v2(model: Any, ds_path: Path, torch: Any, device: Any) -> dict[str, float]:
    rows = [json.loads(line) for line in ds_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    top1_ok = order_ok = driver_ok = n = 0
    model.eval()
    with torch.no_grad():
        for r in rows:
            regions = r.get("regions_gt") or []
            gt = r.get("gt") or {}
            if not regions:
                continue
            with Image.open(ds_path.parent / r["image_path"]) as im:
                orig_wh = im.size
                lb_img, _ = letterbox_rgb_pil(im, size=V2_INPUT_SIZE)
            arr = np.asarray(lb_img, dtype=np.float32) / 255.0
            t = torch.from_numpy(np.transpose(arr, (2, 0, 1))[np.newaxis]).to(device)
            out = model(t)
            sal = out["sal_probs"][0, 0].detach().cpu().numpy()
            drv = out["driver_maps"][0].detach().cpu().numpy()
            sh, sw = sal.shape
            scores = []
            for reg in regions:
                x, y, w, h = letterbox_bbox_norm(reg["bbox"], orig_wh, size=V2_INPUT_SIZE)
                x0, x1 = max(0, int(x * sw)), min(sw, max(int(x * sw) + 1, int((x + w) * sw)))
                y0, y1 = max(0, int(y * sh)), min(sh, max(int(y * sh) + 1, int((y + h) * sh)))
                s = float(sal[y0:y1, x0:x1].mean())
                d = drv[:, y0:y1, x0:x1].mean(axis=(1, 2))
                scores.append((reg["id"], s, int(d.argmax())))
            scores.sort(key=lambda item: item[1], reverse=True)
            n += 1
            exp_order = gt.get("expected_order") or []
            if exp_order:
                if scores[0][0] == exp_order[0]:
                    top1_ok += 1
                pos = {sid: i for i, (sid, _, _) in enumerate(scores)}
                if all(pos[exp_order[i]] < pos[exp_order[i + 1]] for i in range(len(exp_order) - 1) if exp_order[i] in pos and exp_order[i + 1] in pos):
                    order_ok += 1
            drv_gt = gt.get("expected_driver")
            if drv_gt:
                ch_map = {"L": 0, "C": 1, "K": 2, "M": 3}
                if scores[0][2] == ch_map.get(drv_gt, -1):
                    driver_ok += 1
    denom = max(n, 1)
    return {"n": n, "top1": round(top1_ok / denom, 3), "order": round(order_ok / denom, 3), "driver": round(driver_ok / denom, 3)}


def _eval_human_v2(model: Any, records: list[dict[str, Any]], root: Path, torch: Any, device: Any) -> dict[str, Any]:
    items, h1_cc, h3_cc, h7_cc = [], [], [], []
    model.eval()
    with torch.no_grad():
        for rec in records:
            with Image.open(root / rec["image_path"]) as im:
                orig_wh = im.size
                lb_img, _ = letterbox_rgb_pil(im, size=V2_INPUT_SIZE)
            arr = np.asarray(lb_img, dtype=np.float32) / 255.0
            inp = torch.from_numpy(np.transpose(arr, (2, 0, 1))[np.newaxis]).to(device)
            out = model(inp)
            sal_lb = out["sal_probs"][0, 0].detach().cpu().numpy()
            sal_orig = unletterbox_saliency_np(sal_lb, orig_wh, size=V2_INPUT_SIZE, out_grid=V2_SAL_GRID)
            with Image.open(root / rec["target_sal_path"]) as sim:
                gt_arr = np.asarray(sim.convert("L").resize((V2_SAL_GRID, V2_SAL_GRID), Image.BILINEAR), dtype=np.float32) / 255.0
            items.append(compute_saliency_metrics(sal_orig, gt_arr))

            if rec.get("target_sal_1s_path") and rec.get("target_sal_7s_path"):
                hors = out["sal_horizons"][0].detach().cpu().numpy()
                for hi, key, bucket in [(0, "target_sal_1s_path", h1_cc), (1, "target_sal_path", h3_cc), (2, "target_sal_7s_path", h7_cc)]:
                    ho = unletterbox_saliency_np(hors[hi], orig_wh, size=V2_INPUT_SIZE, out_grid=V2_SAL_GRID)
                    with Image.open(root / rec[key]) as hs:
                        hg = np.asarray(hs.convert("L").resize((V2_SAL_GRID, V2_SAL_GRID), Image.BILINEAR), dtype=np.float32) / 255.0
                    bucket.append(compute_saliency_metrics(ho, hg)["cc"])
    res: dict[str, Any] = {
        "n": len(items),
        "cc": round(statistics.mean(m["cc"] for m in items), 4) if items else 0.0,
        "kl": round(statistics.mean(m["kl"] for m in items), 4) if items else 0.0,
        "sim": round(statistics.mean(m["sim"] for m in items), 4) if items else 0.0,
        "top_hit": round(statistics.mean(m["top_hit"] for m in items), 4) if items else 0.0,
    }
    if h1_cc:
        res["h_cc"] = {
            "1s": round(statistics.mean(h1_cc), 4),
            "3s": round(statistics.mean(h3_cc), 4),
            "7s": round(statistics.mean(h7_cc), 4),
        }
    return res


def _nss_top_peak_loss(sal_logits: Any, target_sal: Any, torch: Any) -> Any:
    """Differentiable Normalized Scanpath Saliency loss over top-15% human fixation zone."""
    b, _, g, _ = sal_logits.shape
    flat = sal_logits.view(b, g * g)
    mean = flat.mean(dim=-1, keepdim=True)
    std = flat.std(dim=-1, keepdim=True).clamp(min=1e-4)
    z = (flat - mean) / std
    q_flat = target_sal.view(b, g * g)
    q_thresh = torch.quantile(q_flat, 0.85, dim=-1, keepdim=True)
    mask = (q_flat >= q_thresh).float()
    # Weighted soft NSS: higher z at top-15% fixation pixels lowers loss
    nss_per_item = (z * mask).sum(dim=-1) / mask.sum(dim=-1).clamp(min=1.0)
    return -nss_per_item.mean()


def run_train_v8(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from jiangtun import train as jt_train
    from jiangtun.v2_model import build_model_v2, export_onnx_v2_pro

    rng = random.Random(int(args.seed))
    np.random.seed(int(args.seed))
    torch.manual_seed(int(args.seed))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_path = out_dir / "best.pt"
    latest_path = out_dir / "latest.pt"
    onnx_path = out_dir / str(args.onnx_name)
    stage_label = str(getattr(args, "stage_label", "v8_pro"))
    nss_w = float(getattr(args, "nss_weight", 0.0))

    model = build_model_v2(backbone_name=args.backbone, pretrained=not bool(args.resume)).to(device)
    if args.resume and Path(args.resume).is_file():
        ckpt = torch.load(str(args.resume), map_location=device)
        state = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
        model.load_state_dict(state, strict=False)
        print(f"[{stage_label}] Resumed from {args.resume}", flush=True)
    print(f"[{stage_label}] Ready {args.backbone} on {device} ({sum(p.numel() for p in model.parameters())/1e6:.2f}M params, nss_w={nss_w})", flush=True)

    bb_params = list(model.backbone.parameters())
    bb_ids = {id(p) for p in bb_params}
    head_params = [p for p in model.parameters() if id(p) not in bb_ids]
    optimizer = torch.optim.AdamW(
        [
            {"params": bb_params, "lr": float(args.backbone_lr)},
            {"params": head_params, "lr": float(args.head_lr)},
        ],
        weight_decay=1e-4,
    )

    chunks = max(1, int(args.chunks))
    ep_per_chunk = max(1, int(args.epochs_per_chunk))
    bs = max(1, int(args.batch_size))
    per_chunk_est = (
        int(args.imp1k_per_chunk)
        + int(args.ueyes_per_chunk)
        + int(args.pku_per_chunk)
        + int(getattr(args, "salicon_per_chunk", 0))
    )
    total_steps_est = chunks * ep_per_chunk * max(1, (per_chunk_est + bs - 1) // bs)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps_est, eta_min=float(args.backbone_lr) * 0.1)

    replay_records = jt_train.load_jsonl(Path(args.replay_jsonl)) if args.replay_jsonl and Path(args.replay_jsonl).is_file() else []
    replay_root = Path(args.replay_jsonl).parent if args.replay_jsonl else Path(".")
    notan_records = jt_train.load_jsonl(Path(args.replay_notan_jsonl)) if args.replay_notan_jsonl and Path(args.replay_notan_jsonl).is_file() else []
    notan_root = Path(args.replay_notan_jsonl).parent if args.replay_notan_jsonl else Path(".")

    imp_src = Imp1kStreamSource()
    uey_src = UEyesStreamSource(split="Train", window="3s", multi_horizon=True)
    uey_val_src = UEyesStreamSource(split="Test", window="3s", multi_horizon=True)
    pku_src = PkuPosterStreamSource()
    sal_src = SaliconHfStreamSource() if int(getattr(args, "salicon_per_chunk", 0)) > 0 else None

    history: list[dict[str, Any]] = []
    best_val_cc = -1e9
    total_samples = 0

    try:
        with tempfile.TemporaryDirectory(prefix="jiangtun_v8_val_") as val_tmp, tempfile.TemporaryDirectory(prefix="jiangtun_v8_ude_") as ude_tmp:
            val_dir = Path(val_tmp)
            ude_dir = Path(ude_tmp)
            ude_replay_records: list[dict[str, Any]] = []
            if getattr(args, "ude", None) and int(getattr(args, "ude_replay_count", 0)) > 0:
                ude_specs = generate_graphic_specs(count=int(args.ude_replay_count), seed=int(args.seed) + 77)
                with GraphicMcpClient(Path(args.ude), ude_dir) as client:
                    for spec in ude_specs:
                        build_doc_on_mcp(client, spec)
                        rel = f"images/{spec['id']}.png"
                        client.call_tool("render_export", {"format": "png", "path": rel})
                        rec = dict(spec)
                        rec["image_path"] = rel
                        rec["_base_dir"] = str(ude_dir)
                        ude_replay_records.append(rec)
                print(f"[{stage_label}] Rendered {len(ude_replay_records)} live UDE graphic anchors for replay", flush=True)

            val_pool: list[dict[str, Any]] = []
            if int(args.val_imp1k_count) > 0:
                for _ in range(3):
                    try:
                        vi, _ = audit_chunk(imp_src.fetch_chunk(int(args.val_imp1k_offset), int(args.val_imp1k_count), val_dir), val_dir)
                        val_pool.extend(vi)
                        break
                    except Exception as exc:
                        print(f"[{stage_label}] val imp1k retry: {exc}", flush=True)
            if int(args.val_ueyes_count) > 0:
                for _ in range(3):
                    try:
                        vu, _ = audit_chunk(uey_val_src.fetch_chunk(int(args.val_ueyes_offset), int(args.val_ueyes_count), val_dir), val_dir)
                        val_pool.extend(vu)
                        break
                    except Exception as exc:
                        print(f"[{stage_label}] val ueyes retry: {exc}", flush=True)
            print(f"[{stage_label}] Loaded {len(val_pool)} in-run real human val samples (with 1s/3s/7s UEyes)", flush=True)

            for ci in range(chunks):
                with tempfile.TemporaryDirectory(prefix=f"jiangtun_v8_c{ci}_") as tmp:
                    td = Path(tmp)
                    imp_clean, uey_clean, pku_clean, sal_clean = [], [], [], []
                    if int(args.imp1k_per_chunk) > 0:
                        try:
                            imp_off = (int(args.imp1k_offset) + ci * int(args.imp1k_per_chunk)) % 840
                            imp_clean, _ = audit_chunk(imp_src.fetch_chunk(imp_off, int(args.imp1k_per_chunk), td), td)
                        except Exception as exc:
                            print(f"[c{ci+1}] imp1k fetch err: {exc}", flush=True)
                    if int(args.ueyes_per_chunk) > 0:
                        try:
                            uey_off = (int(args.ueyes_offset) + ci * int(args.ueyes_per_chunk)) % 1872
                            uey_clean, _ = audit_chunk(uey_src.fetch_chunk(uey_off, int(args.ueyes_per_chunk), td), td)
                        except Exception as exc:
                            print(f"[c{ci+1}] ueyes fetch err: {exc}", flush=True)
                    if int(args.pku_per_chunk) > 0:
                        try:
                            pku_off = int(args.pku_offset) + ci * int(args.pku_per_chunk)
                            pku_clean, _ = audit_chunk(pku_src.fetch_chunk(pku_off, int(args.pku_per_chunk), td), td)
                        except Exception as exc:
                            print(f"[c{ci+1}] pku fetch err: {exc}", flush=True)
                    if sal_src is not None and int(getattr(args, "salicon_per_chunk", 0)) > 0:
                        try:
                            sal_off = ci * int(args.salicon_per_chunk)
                            sal_clean, _ = audit_chunk(sal_src.fetch_chunk(sal_off, int(args.salicon_per_chunk), td), td)
                        except Exception as exc:
                            print(f"[c{ci+1}] salicon fetch err: {exc}", flush=True)

                    pool = imp_clean + uey_clean + pku_clean + sal_clean
                    total_samples += len(pool)
                    print(
                        f"\n[{stage_label} c{ci+1}/{chunks}] Imp1k={len(imp_clean)} UEyes={len(uey_clean)} "
                        f"PKU_CN={len(pku_clean)} SALICON={len(sal_clean)} (cum={total_samples})",
                        flush=True,
                    )
                    if not pool:
                        continue

                    chunk_losses: list[float] = []
                    for ep in range(1, ep_per_chunk + 1):
                        rng.shuffle(pool)
                        model.train()
                        ep_losses: list[float] = []
                        for start in range(0, len(pool), bs):
                            batch = pool[start : start + bs]
                            loaded = [_load_real_item_v2(r, td) for r in batch]
                            rgb_t = torch.from_numpy(np.stack([x["rgb"] for x in loaded], axis=0)).to(device)
                            sal_t = torch.from_numpy(np.stack([x["sal"] for x in loaded], axis=0)).to(device)
                            hor_t = torch.from_numpy(np.stack([x["hor"] for x in loaded], axis=0)).to(device)
                            has_h = torch.tensor([x["has_hor"] for x in loaded], device=device, dtype=torch.float32)
                            drv_p = torch.from_numpy(np.stack([x["drv_prior"] for x in loaded], axis=0)).to(device)
                            dens_t = torch.from_numpy(np.stack([x["dens"] for x in loaded], axis=0)).to(device)

                            gain = 1.0 + (torch.rand((rgb_t.size(0), 1, 1, 1), device=device) * 0.16 - 0.08)
                            bias = torch.rand((rgb_t.size(0), 1, 1, 1), device=device) * 0.06 - 0.03
                            rgb_aug = torch.clamp(rgb_t * gain + bias, 0.0, 1.0)

                            optimizer.zero_grad(set_to_none=True)
                            out = model(rgb_aug)

                            # 1-4) Real human batch backward (low peak VRAM)
                            l_sal = jt_train.kl_cc_loss(out["sal_logits"], sal_t)
                            p_prob = out["sal_probs"].squeeze(1)
                            p_norm = p_prob / (p_prob.sum(dim=(1, 2), keepdim=True) + 1e-8)
                            q_norm = sal_t / (sal_t.sum(dim=(1, 2), keepdim=True) + 1e-8)
                            sim_loss = 1.0 - torch.minimum(p_norm, q_norm).sum(dim=(1, 2)).mean()
                            loss_real = l_sal + 0.50 * sim_loss
                            if nss_w > 0.0:
                                loss_real = loss_real + nss_w * _nss_top_peak_loss(out["sal_logits"], sal_t, torch)

                            if float(has_h.sum().item()) > 0:
                                h_idx = torch.nonzero(has_h > 0.5, as_tuple=False).squeeze(-1)
                                h_loss = torch.tensor(0.0, device=device)
                                for hc in range(3):
                                    h_loss = h_loss + jt_train.kl_cc_loss(
                                        out["sal_horizons_logits"].index_select(0, h_idx)[:, hc : hc + 1],
                                        hor_t.index_select(0, h_idx)[:, hc],
                                    )
                                loss_real = loss_real + 0.35 * (h_loss / 3.0)

                            loss_real = loss_real + 0.40 * F.mse_loss(out["dens_pred"], dens_t)
                            d_log = torch.log(out["driver_maps"].clamp(min=1e-6))
                            l_dp = F.kl_div(d_log, drv_p, reduction="batchmean") / float(V2_SAL_GRID * V2_SAL_GRID)
                            loss_real = loss_real + 0.20 * l_dp
                            lv = float(loss_real.detach().cpu().item())
                            loss_real.backward()

                            # 5) Foundation & GT driver replay backward (accumulated into same step)
                            if replay_records:
                                rsamp = [replay_records[rng.randrange(len(replay_records))] for _ in range(min(6, len(replay_records)))]
                                r_rgb, r_sal, r_drv, r_dens, _ = _load_replay_batch_v2(rsamp, replay_root, jt_train, torch, device)
                                r_out = model(r_rgb)
                                l_r = 0.50 * (
                                    jt_train.kl_cc_loss(r_out["sal_logits"], r_sal)
                                    + 1.0 * jt_train.driver_disentanglement_loss(r_out["driver_maps"], r_drv)
                                    + 0.30 * F.mse_loss(r_out["dens_pred"], r_dens)
                                )
                                lv += float(l_r.detach().cpu().item())
                                l_r.backward()

                            if notan_records:
                                nsamp = [notan_records[rng.randrange(len(notan_records))] for _ in range(min(6, len(notan_records)))]
                                n_rgb, n_sal, n_drv, n_dens, _ = _load_replay_batch_v2(nsamp, notan_root, jt_train, torch, device)
                                n_out = model(n_rgb)
                                l_n = 0.40 * (
                                    jt_train.kl_cc_loss(n_out["sal_logits"], n_sal)
                                    + 1.0 * jt_train.driver_disentanglement_loss(n_out["driver_maps"], n_drv)
                                    + 0.30 * F.mse_loss(n_out["dens_pred"], n_dens)
                                )
                                lv += float(l_n.detach().cpu().item())
                                l_n.backward()

                            # 6) Optional live UDE graphic design anchor replay backward
                            if ude_replay_records:
                                usamp = [ude_replay_records[rng.randrange(len(ude_replay_records))] for _ in range(min(4, len(ude_replay_records)))]
                                u_rgb, u_sal, u_drv, u_dens, u_regs = _load_replay_batch_v2(usamp, ude_dir, jt_train, torch, device)
                                u_out = model(u_rgb)
                                l_u = 0.35 * (
                                    jt_train.kl_cc_loss(u_out["sal_logits"], u_sal)
                                    + 0.45 * jt_train.pairwise_region_ranking_loss(u_out["sal_probs"], u_regs, margin=0.05)
                                    + 0.85 * jt_train.driver_disentanglement_loss(u_out["driver_maps"], u_drv)
                                    + 0.25 * F.mse_loss(u_out["dens_pred"], u_dens)
                                )
                                lv += float(l_u.detach().cpu().item())
                                l_u.backward()

                            optimizer.step()
                            scheduler.step()
                            ep_losses.append(lv)
                            chunk_losses.append(lv)
                        print(f"  [c{ci+1} ep {ep}/{ep_per_chunk}] mean_loss={statistics.mean(ep_losses):.4f}", flush=True)

                    c_mean = round(statistics.mean(chunk_losses), 4)
                    entry: dict[str, Any] = {
                        "chunk": ci + 1,
                        "imp1k": len(imp_clean),
                        "ueyes": len(uey_clean),
                        "pku_cn": len(pku_clean),
                        "salicon": len(sal_clean),
                        "mean_loss": c_mean,
                    }
                    if val_pool:
                        entry["human_val"] = _eval_human_v2(model, val_pool, val_dir, torch, device)
                    if args.eval_notan_val and Path(args.eval_notan_val).is_file():
                        entry["notan_val"] = _eval_foundation_v2(model, Path(args.eval_notan_val), torch, device)
                    if args.eval_color_val and Path(args.eval_color_val).is_file():
                        entry["color_val"] = _eval_foundation_v2(model, Path(args.eval_color_val), torch, device)
                    history.append(entry)

                    torch.save({"model": model.state_dict(), "backbone": args.backbone, "chunk": ci + 1, "loss": c_mean}, str(latest_path))
                    found_ok = True
                    if "notan_val" in entry and entry["notan_val"]["top1"] < 0.95:
                        found_ok = False
                    if "color_val" in entry and (entry["color_val"]["top1"] < 0.95 or entry["color_val"]["driver"] < 0.80):
                        found_ok = False
                    if val_pool and found_ok and float(entry["human_val"]["cc"]) >= best_val_cc:
                        best_val_cc = float(entry["human_val"]["cc"])
                        torch.save({"model": model.state_dict(), "backbone": args.backbone, "chunk": ci + 1, "val_cc": best_val_cc}, str(best_path))
                    elif not best_path.is_file():
                        torch.save({"model": model.state_dict(), "backbone": args.backbone, "chunk": ci + 1, "loss": c_mean}, str(best_path))

                    (out_dir / "metrics.json").write_text(
                        json.dumps({"stage": stage_label, "backbone": args.backbone, "total_human_samples": total_samples, "best_val_cc": round(best_val_cc, 4) if best_val_cc > -1e8 else None, "history": history}, indent=2, ensure_ascii=False),
                        encoding="utf-8",
                    )
                    print(f"[{stage_label} c{ci+1} DONE] loss={c_mean} human_val={entry.get('human_val')} notan={entry.get('notan_val')} color={entry.get('color_val')}", flush=True)
    finally:
        imp_src.close()
        uey_src.close()
        uey_val_src.close()
        pku_src.close()

    torch.save({"model": model.state_dict(), "backbone": args.backbone, "stage": f"{stage_label}_final"}, str(out_dir / "final.pt"))
    if best_path.is_file():
        bckpt = torch.load(str(best_path), map_location=device)
        model.load_state_dict(bckpt.get("model", bckpt), strict=False)
        print(f"[{stage_label}] Exporting peak checkpoint {best_path} (best_val_cc={best_val_cc:.4f})", flush=True)
    export_onnx_v2_pro(model, onnx_path, input_size=V2_INPUT_SIZE)
    print(f"Exported ONNX: {onnx_path}", flush=True)
    return {"onnx_path": str(onnx_path), "best_val_cc": best_val_cc, "total_human_samples": total_samples}


def run_eval_v8(args: argparse.Namespace) -> dict[str, Any]:
    import onnxruntime as ort

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    specs: list[tuple[str, Path]] = []
    for raw in args.models:
        lbl, p = raw.split("=", 1)
        specs.append((lbl.strip(), Path(p.strip())))

    sessions: dict[str, tuple[Any, int]] = {}
    for lbl, p in specs:
        sess = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
        inp_shape = sess.get_inputs()[0].shape
        size = 384 if (len(inp_shape) == 4 and (inp_shape[2] == 384 or isinstance(inp_shape[2], str))) else 256
        # Probe dynamic shape models explicitly
        if isinstance(inp_shape[2], str):
            try:
                sess.run(None, {sess.get_inputs()[0].name: np.zeros((1, 3, 384, 384), dtype=np.float32)})
                size = 384
            except Exception:
                size = 256
        sessions[lbl] = (sess, size)

    pro_labels = [lbl for lbl, (_, sz) in sessions.items() if sz == 384]
    primary_pro = pro_labels[-1] if pro_labels else None

    imp_src = Imp1kStreamSource()
    uey_src = UEyesStreamSource(split="Test", window="3s", multi_horizon=True)
    pku_src = PkuPosterStreamSource()
    report: dict[str, Any] = {"primary_pro_model": primary_pro, "models": {}, "cn_eval": {}}

    try:
        with tempfile.TemporaryDirectory(prefix="jiangtun_v8_eval_") as tmp:
            td = Path(tmp)
            imp_clean, _ = audit_chunk(imp_src.fetch_chunk(int(args.imp1k_eval_offset), int(args.imp1k_eval_count), td), td)
            uey_clean, _ = audit_chunk(uey_src.fetch_chunk(0, int(args.ueyes_eval_count), td), td)
            samples = imp_clean + uey_clean
            print(f"[eval-v8] Loaded {len(samples)} unseen human designs (Imp1k={len(imp_clean)}, UEyes_Test={len(uey_clean)})", flush=True)

            scores: dict[str, list[dict[str, float]]] = {lbl: [] for lbl in sessions}
            by_fam: dict[str, dict[str, list[dict[str, float]]]] = {lbl: defaultdict(list) for lbl in sessions}
            hor_cc: dict[str, list[float]] = {"1s": [], "3s": [], "7s": []}
            picked_sheet, seen_fams = [], set()
            picked_temporal = []

            for rec in samples:
                with Image.open(td / rec["image_path"]) as im:
                    pil_rgb = im.convert("RGB").copy()
                orig_wh = pil_rgb.size
                with Image.open(td / rec["target_sal_path"]) as sim:
                    gt_arr = np.asarray(sim.convert("L").resize((V2_SAL_GRID, V2_SAL_GRID), Image.BILINEAR), dtype=np.float32) / 255.0

                preds_map: dict[str, np.ndarray] = {}
                for lbl, (sess, sz) in sessions.items():
                    if sz == 384:
                        lb_img, _ = letterbox_rgb_pil(pil_rgb, size=384)
                        arr = np.asarray(lb_img, dtype=np.float32) / 255.0
                        inp = np.transpose(arr, (2, 0, 1))[np.newaxis].astype(np.float32)
                        outs = sess.run(None, {sess.get_inputs()[0].name: inp})
                        sal_orig = unletterbox_saliency_np(outs[0][0], orig_wh, size=384, out_grid=V2_SAL_GRID)
                        if primary_pro and lbl == primary_pro and len(outs) >= 4 and rec.get("target_sal_1s_path") and rec.get("target_sal_7s_path"):
                            hors = outs[3][0]
                            h_preds, h_gts = [], []
                            for hi, key, tag in [(0, "target_sal_1s_path", "1s"), (1, "target_sal_path", "3s"), (2, "target_sal_7s_path", "7s")]:
                                hp = unletterbox_saliency_np(hors[hi], orig_wh, size=384, out_grid=V2_SAL_GRID)
                                with Image.open(td / rec[key]) as hf:
                                    hg = np.asarray(hf.convert("L").resize((V2_SAL_GRID, V2_SAL_GRID), Image.BILINEAR), dtype=np.float32) / 255.0
                                hor_cc[tag].append(compute_saliency_metrics(hp, hg)["cc"])
                                h_preds.append(hp)
                                h_gts.append(hg)
                            if len(picked_temporal) < 4:
                                picked_temporal.append((rec, pil_rgb, h_gts, h_preds))
                    else:
                        arr = np.asarray(pil_rgb.resize((256, 256), Image.BILINEAR), dtype=np.float32) / 255.0
                        inp = np.transpose(arr, (2, 0, 1))[np.newaxis].astype(np.float32)
                        outs = sess.run(None, {sess.get_inputs()[0].name: inp})
                        sal_orig = outs[0][0]
                        if sal_orig.ndim == 3:
                            sal_orig = sal_orig[0]
                    m = compute_saliency_metrics(sal_orig, gt_arr)
                    scores[lbl].append(m)
                    by_fam[lbl][rec["family"]].append(m)
                    preds_map[lbl] = sal_orig

                if len(picked_sheet) < 8 and rec["family"] not in seen_fams:
                    seen_fams.add(rec["family"])
                    picked_sheet.append((rec, pil_rgb, gt_arr, preds_map))

            for lbl in sessions:
                items = scores[lbl]
                agg = {
                    "cc": round(statistics.mean(m["cc"] for m in items), 4),
                    "kl": round(statistics.mean(m["kl"] for m in items), 4),
                    "sim": round(statistics.mean(m["sim"] for m in items), 4),
                    "top_hit": round(statistics.mean(m["top_hit"] for m in items), 4),
                    "families": {f: {"n": len(fl), "cc": round(statistics.mean(x["cc"] for x in fl), 4)} for f, fl in sorted(by_fam[lbl].items())},
                }
                report["models"][lbl] = agg
                print(f"[eval-v8] {lbl:<18} CC={agg['cc']:.4f} KL={agg['kl']:.4f} SIM={agg['sim']:.4f} TopHit={agg['top_hit']:.4f}", flush=True)

            if hor_cc["1s"]:
                report["v8_temporal_horizons_cc"] = {k: round(statistics.mean(v), 4) for k, v in hor_cc.items()}
                print(f"[eval-v8] UEyes Temporal CC: {report['v8_temporal_horizons_cc']}", flush=True)

            # Save main GT-vs-Pred sheet
            if picked_sheet:
                tw, lh = 196, 22
                cmp_labels: list[str] = []
                for l in ("v7_human_full", primary_pro):
                    if l and l in sessions and l not in cmp_labels:
                        cmp_labels.append(l)
                if len(cmp_labels) < 2:
                    for l, _ in specs[-2:]:
                        if l in sessions and l not in cmp_labels:
                            cmp_labels.append(l)
                cols = ["Original", "Human GT", *cmp_labels]
                sh = Image.new("RGB", (len(cols) * tw, len(picked_sheet) * (tw + lh) + 28), (14, 16, 22))
                dr = ImageDraw.Draw(sh)
                fnt = _load_cjk_pil_font(12)
                for ci, cl in enumerate(cols):
                    dr.text((ci * tw + 8, 6), cl, fill=(235, 240, 248), font=fnt)
                for ri, (rec, pil_rgb, gt_arr, pm) in enumerate(picked_sheet):
                    oy = 28 + ri * (tw + lh)
                    dr.rectangle([0, oy, len(cols) * tw, oy + lh], fill=(24, 28, 38))
                    dr.text((8, oy + 4), f"{rec['family']} / {rec['id']}", fill=(210, 220, 232), font=fnt)
                    tiles = [pil_rgb.resize((tw, tw), Image.BILINEAR), _overlay_heatmap(pil_rgb, gt_arr, tw), *[_overlay_heatmap(pil_rgb, pm[cl], tw) for cl in cmp_labels]]
                    for ci, timg in enumerate(tiles):
                        sh.paste(timg, (ci * tw, oy + lh))
                sh.save(out_dir / "v8_pro_gt_vs_pred.png")

            # Save temporal horizons 1s / 3s / 7s sheet
            if picked_temporal:
                tw, lh = 168, 22
                cols = ["Original", "GT 1s", "Pred 1s", "GT 3s", "Pred 3s", "GT 7s", "Pred 7s"]
                sh = Image.new("RGB", (7 * tw, len(picked_temporal) * (tw + lh) + 28), (14, 16, 22))
                dr = ImageDraw.Draw(sh)
                fnt = _load_cjk_pil_font(12)
                for ci, cl in enumerate(cols):
                    dr.text((ci * tw + 6, 6), cl, fill=(235, 240, 248), font=fnt)
                for ri, (rec, pil_rgb, hg, hp) in enumerate(picked_temporal):
                    oy = 28 + ri * (tw + lh)
                    dr.rectangle([0, oy, 7 * tw, oy + lh], fill=(24, 28, 38))
                    dr.text((8, oy + 4), f"{rec['family']} / {rec['id']}", fill=(210, 220, 232), font=fnt)
                    tiles = [
                        pil_rgb.resize((tw, tw), Image.BILINEAR),
                        _overlay_heatmap(pil_rgb, hg[0], tw), _overlay_heatmap(pil_rgb, hp[0], tw),
                        _overlay_heatmap(pil_rgb, hg[1], tw), _overlay_heatmap(pil_rgb, hp[1], tw),
                        _overlay_heatmap(pil_rgb, hg[2], tw), _overlay_heatmap(pil_rgb, hp[2], tw),
                    ]
                    for ci, timg in enumerate(tiles):
                        sh.paste(timg, (ci * tw, oy + lh))
                sh.save(out_dir / "v8_temporal_horizons.png")

            # Evaluate 8 unseen real Chinese commercial posters from PKU-PosterLayout
            if primary_pro and primary_pro in sessions:
                cn_clean, _ = audit_chunk(pku_src.fetch_chunk(5000, 8, td), td)
                v8_sess, _ = sessions[primary_pro]
                cn_scores, cn_rows = [], []
                for rec in cn_clean[:8]:
                    with Image.open(td / rec["image_path"]) as im:
                        pil_rgb = im.convert("RGB").copy()
                    orig_wh = pil_rgb.size
                    lb_img, _ = letterbox_rgb_pil(pil_rgb, size=384)
                    inp = np.transpose(np.asarray(lb_img, dtype=np.float32) / 255.0, (2, 0, 1))[np.newaxis].astype(np.float32)
                    outs = v8_sess.run(None, {v8_sess.get_inputs()[0].name: inp})
                    pred = unletterbox_saliency_np(outs[0][0], orig_wh, size=384, out_grid=V2_SAL_GRID)
                    with Image.open(td / rec["target_sal_path"]) as sim:
                        gt_arr = np.asarray(sim.convert("L").resize((V2_SAL_GRID, V2_SAL_GRID), Image.BILINEAR), dtype=np.float32) / 255.0
                    cn_scores.append(compute_saliency_metrics(pred, gt_arr))
                    cn_rows.append((rec, pil_rgb, gt_arr, pred))
                if cn_scores:
                    report["cn_eval"] = {
                        "n": len(cn_scores),
                        "cc": round(statistics.mean(m["cc"] for m in cn_scores), 4),
                        "kl": round(statistics.mean(m["kl"] for m in cn_scores), 4),
                        "sim": round(statistics.mean(m["sim"] for m in cn_scores), 4),
                        "top_hit": round(statistics.mean(m["top_hit"] for m in cn_scores), 4),
                    }
                    print(f"[eval-v8] Unseen PKU CN Posters (n={len(cn_scores)}): {report['cn_eval']}", flush=True)
                    tw, lh = 196, 22
                    sh = Image.new("RGB", (3 * tw, len(cn_rows) * (tw + lh) + 28), (14, 16, 22))
                    dr = ImageDraw.Draw(sh)
                    fnt = _load_cjk_pil_font(12)
                    for ci, cl in enumerate(["CN Poster", "GT (PFPN+Box)", f"{primary_pro} Pred"]):
                        dr.text((ci * tw + 8, 6), cl, fill=(235, 240, 248), font=fnt)
                    for ri, (rec, pil_rgb, gt_arr, pred) in enumerate(cn_rows):
                        oy = 28 + ri * (tw + lh)
                        dr.rectangle([0, oy, 3 * tw, oy + lh], fill=(24, 28, 38))
                        dr.text((8, oy + 4), rec["id"], fill=(210, 220, 232), font=fnt)
                        sh.paste(pil_rgb.resize((tw, tw), Image.BILINEAR), (0, oy + lh))
                        sh.paste(_overlay_heatmap(pil_rgb, gt_arr, tw), (tw, oy + lh))
                        sh.paste(_overlay_heatmap(pil_rgb, pred, tw), (2 * tw, oy + lh))
                    sh.save(out_dir / "v8_cn_posters_pred.png")
    finally:
        imp_src.close()
        uey_src.close()
        pku_src.close()

    (out_dir / "v8_eval_comparison.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Jiangtun v2 Pro (v8_pro) pipeline")
    parser.add_argument("--audit-cn", type=str, default=None)
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--eval-v8", action="store_true")

    parser.add_argument("--backbone", type=str, default="convnext_atto")
    parser.add_argument("--stage-label", type=str, default="v8_pro")
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--nss-weight", type=float, default=0.0)
    parser.add_argument("--chunks", type=int, default=8)
    parser.add_argument("--imp1k-offset", type=int, default=0)
    parser.add_argument("--imp1k-per-chunk", type=int, default=80)
    parser.add_argument("--ueyes-offset", type=int, default=0)
    parser.add_argument("--ueyes-per-chunk", type=int, default=120)
    parser.add_argument("--pku-offset", type=int, default=0)
    parser.add_argument("--pku-per-chunk", type=int, default=80)
    parser.add_argument("--salicon-per-chunk", type=int, default=0)
    parser.add_argument("--ude", type=str, default=None)
    parser.add_argument("--ude-replay-count", type=int, default=0)
    parser.add_argument("--epochs-per-chunk", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--backbone-lr", type=float, default=1.2e-4)
    parser.add_argument("--head-lr", type=float, default=4e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--replay-jsonl", type=str, default=None)
    parser.add_argument("--replay-notan-jsonl", type=str, default=None)
    parser.add_argument("--eval-notan-val", type=str, default=None)
    parser.add_argument("--eval-color-val", type=str, default=None)
    parser.add_argument("--val-imp1k-offset", type=int, default=840)
    parser.add_argument("--val-imp1k-count", type=int, default=30)
    parser.add_argument("--val-ueyes-offset", type=int, default=40)
    parser.add_argument("--val-ueyes-count", type=int, default=40)
    parser.add_argument("--output-dir", type=str, default="out/v8_pro")
    parser.add_argument("--onnx-name", type=str, default="jiangtun-v8-pro.onnx")

    parser.add_argument("--imp1k-eval-offset", type=int, default=880)
    parser.add_argument("--imp1k-eval-count", type=int, default=30)
    parser.add_argument("--ueyes-eval-count", type=int, default=40)
    parser.add_argument("--models", nargs="+", default=[])
    args = parser.parse_args(argv)

    if args.audit_cn:
        run_audit_cn(Path(args.audit_cn))
        return 0
    if args.train:
        run_train_v8(args)
        return 0
    if args.eval_v8:
        run_eval_v8(args)
        return 0
    parser.error("Specify one of --audit-cn, --train, or --eval-v8")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

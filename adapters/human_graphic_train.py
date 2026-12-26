#!/usr/bin/env python3
"""Zero-disk real human graphic design streaming trainer & benchmark (`v6_human_graphic`).

Streams real human eye-tracking / visual importance heatmaps on genuine graphic
designs from:
- **MIT Imp1k** (998 real ads, movie posters, infographics, mobile UIs, webpages)
- **Aalto CHI 2023 UEyes** (1,981 real eye-tracked desktop, mobile, poster, web UIs)

All downloaded chunks live strictly inside a ``TemporaryDirectory`` and are deleted
immediately after each chunk or evaluation finishes. Contains ZERO hardcoded local
Windows paths.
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

from adapters.stream_sources import (  # noqa: E402
    Imp1kStreamSource,
    UEyesStreamSource,
    _yellow_orange_red_lut,
    audit_chunk,
    render_audit_sheet,
)
from adapters.studio_textures import _load_cjk_pil_font  # noqa: E402


def compute_saliency_metrics(pred: np.ndarray, gt: np.ndarray) -> dict[str, float]:
    """Compute standard eye-tracking saliency metrics (CC, KL, SIM, TopPeakHit)."""
    eps = 1e-8
    p = np.maximum(np.asarray(pred, dtype=np.float64), 0.0)
    q = np.maximum(np.asarray(gt, dtype=np.float64), 0.0)

    # Pearson CC
    pm = p - p.mean()
    qm = q - q.mean()
    denom = float(np.sqrt((pm * pm).sum() * (qm * qm).sum()))
    cc = float((pm * qm).sum() / denom) if denom > eps else 0.0

    # Distribution-normalized KL & SIM
    p_dist = p / (float(p.sum()) + eps)
    q_dist = q / (float(q.sum()) + eps)
    kl = float((q_dist * np.log((q_dist + eps) / (p_dist + eps))).sum())
    sim = float(np.minimum(p_dist, q_dist).sum())

    # TopPeakHit: does argmax of pred fall within top-15% human fixation zone?
    thresh = float(np.quantile(q, 0.85))
    pi = int(np.argmax(p))
    py, px = divmod(pi, p.shape[1])
    top_hit = 1.0 if float(q[py, px]) >= thresh else 0.0

    return {"cc": cc, "kl": kl, "sim": sim, "top_hit": top_hit}


def _overlay_heatmap(img: Image.Image, hmap: np.ndarray, size: int = 200) -> Image.Image:
    rgb = img.convert("RGB").resize((size, size), Image.BILINEAR)
    base = np.asarray(rgb, dtype=np.float32)
    hm = np.asarray(Image.fromarray(np.clip(hmap, 0.0, 1.0).astype(np.float32)).resize((size, size), Image.BILINEAR), dtype=np.float32)
    mn, mx = float(hm.min()), float(hm.max())
    norm = (hm - mn) / (mx - mn) if mx > mn else np.zeros_like(hm)
    lut = _yellow_orange_red_lut(norm).astype(np.float32)
    alpha = 0.58 * norm[:, :, None]
    comp = np.clip(base * (1.0 - alpha) + lut * alpha, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(comp, mode="RGB")


def run_audit_sources(out_png: Path, imp1k_n: int = 8, ueyes_n: int = 8) -> dict[str, Any]:
    imp_src = Imp1kStreamSource()
    uey_src = UEyesStreamSource(split="Train", window="3s")
    try:
        with tempfile.TemporaryDirectory(prefix="jiangtun_human_audit_") as tmp:
            td = Path(tmp)
            imp_raw = imp_src.fetch_chunk(0, imp1k_n, td)
            imp_clean, imp_rep = audit_chunk(imp_raw, td)
            uey_raw = uey_src.fetch_chunk(0, ueyes_n, td)
            uey_clean, uey_rep = audit_chunk(uey_raw, td)
            combined = imp_clean + uey_clean
            render_audit_sheet(combined, td, out_png, cols=4, rows=4, tile=224)
            print(f"[audit-sources] Imp1k kept={len(imp_clean)}/{imp_rep['total']} UEyes kept={len(uey_clean)}/{uey_rep['total']} -> {out_png}", flush=True)
            return {"imp1k": imp_rep, "ueyes": uey_rep, "sheet": str(out_png)}
    finally:
        imp_src.close()
        uey_src.close()


def _eval_foundation(model: Any, ds_path: Path, torch: Any, device: Any) -> dict[str, float]:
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
                arr = np.asarray(im.convert("RGB").resize((256, 256), Image.BILINEAR), dtype=np.float32)
            t = torch.from_numpy(np.transpose(arr / 255.0, (2, 0, 1))[np.newaxis]).to(device)
            out = model(t)
            sal = out["sal_probs"][0].detach().cpu().numpy()
            if sal.ndim == 3:
                sal = sal[0]
            drv = out["driver_maps"][0].detach().cpu().numpy()
            sh, sw = sal.shape
            dh, dw = drv.shape[1], drv.shape[2]
            scores = []
            for reg in regions:
                x, y, w, h = reg["bbox"]
                x0, x1 = max(0, int(x * sw)), min(sw, max(int(x * sw) + 1, int((x + w) * sw)))
                y0, y1 = max(0, int(y * sh)), min(sh, max(int(y * sh) + 1, int((y + h) * sh)))
                s = float(sal[y0:y1, x0:x1].mean())
                dx0, dx1 = max(0, int(x * dw)), min(dw, max(int(x * dw) + 1, int((x + w) * dw)))
                dy0, dy1 = max(0, int(y * dh)), min(dh, max(int(y * dh) + 1, int((y + h) * dh)))
                d = drv[:, dy0:dy1, dx0:dx1].mean(axis=(1, 2))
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


def _eval_human_torch(model: Any, records: list[dict[str, Any]], root: Path, torch: Any, device: Any) -> dict[str, float]:
    items: list[dict[str, float]] = []
    model.eval()
    with torch.no_grad():
        for rec in records:
            with Image.open(root / rec["image_path"]) as im:
                arr = np.asarray(im.convert("RGB").resize((256, 256), Image.BILINEAR), dtype=np.float32) / 255.0
            inp = torch.from_numpy(np.transpose(arr, (2, 0, 1))[np.newaxis]).to(device)
            sal_out = model(inp)["sal_probs"][0].detach().cpu().numpy()
            if sal_out.ndim == 3:
                sal_out = sal_out[0]
            with Image.open(root / rec["target_sal_path"]) as sim:
                gt_arr = np.asarray(sim.convert("L").resize((32, 32), Image.BILINEAR), dtype=np.float32) / 255.0
            items.append(compute_saliency_metrics(sal_out, gt_arr))
    if not items:
        return {"n": 0, "cc": 0.0, "kl": 0.0, "sim": 0.0, "top_hit": 0.0}
    return {
        "n": len(items),
        "cc": round(statistics.mean(m["cc"] for m in items), 4),
        "kl": round(statistics.mean(m["kl"] for m in items), 4),
        "sim": round(statistics.mean(m["sim"] for m in items), 4),
        "top_hit": round(statistics.mean(m["top_hit"] for m in items), 4),
    }


def run_human_training(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from jiangtun import train as jt_train
    from jiangtun.streaming_bench import _export_onnx_v2

    rng = random.Random(int(args.seed))
    np.random.seed(int(args.seed))
    torch.manual_seed(int(args.seed))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_path = out_dir / "best.pt"
    latest_path = out_dir / "latest.pt"
    onnx_path = out_dir / str(args.onnx_name)
    driver_w = float(getattr(args, "driver_replay_weight", 0.85))

    model = jt_train.build_model().to(device)
    if args.resume and Path(args.resume).is_file():
        ckpt = torch.load(str(args.resume), map_location=device)
        state = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
        model.load_state_dict(state, strict=False)
        print(f"[v6_human] Resumed from {args.resume}", flush=True)

    replay_records: list[dict[str, Any]] = []
    replay_root = Path(".")
    if args.replay_jsonl and Path(args.replay_jsonl).is_file():
        replay_root = Path(args.replay_jsonl).parent
        replay_records = jt_train.load_jsonl(Path(args.replay_jsonl))

    notan_records: list[dict[str, Any]] = []
    notan_root = Path(".")
    if args.replay_notan_jsonl and Path(args.replay_notan_jsonl).is_file():
        notan_root = Path(args.replay_notan_jsonl).parent
        notan_records = jt_train.load_jsonl(Path(args.replay_notan_jsonl))

    chunks = max(1, int(args.chunks))
    epochs_per_chunk = max(1, int(args.epochs_per_chunk))
    batch_size = max(1, int(args.batch_size))
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=1e-4)
    total_steps_est = chunks * epochs_per_chunk * max(1, (int(args.imp1k_per_chunk) + int(args.ueyes_per_chunk) + batch_size - 1) // batch_size)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps_est, eta_min=float(args.lr) * 0.12)

    imp_src = Imp1kStreamSource()
    uey_src = UEyesStreamSource(split="Train", window="3s")
    uey_val_src = UEyesStreamSource(split="Test", window="3s")
    history: list[dict[str, Any]] = []
    best_val_cc = -1e9
    best_loss = float("inf")
    total_samples = 0
    val_enabled = int(getattr(args, "val_imp1k_count", 0)) > 0 or int(getattr(args, "val_ueyes_count", 0)) > 0

    try:
        with tempfile.TemporaryDirectory(prefix="jiangtun_human_val_") as val_tmp:
            val_dir = Path(val_tmp)
            val_pool: list[dict[str, Any]] = []
            if val_enabled:
                if int(args.val_imp1k_count) > 0:
                    for attempt in (1, 2, 3):
                        try:
                            vi_raw = imp_src.fetch_chunk(int(args.val_imp1k_offset), int(args.val_imp1k_count), val_dir)
                            vi_clean, _ = audit_chunk(vi_raw, val_dir)
                            val_pool.extend(vi_clean)
                            break
                        except Exception as exc:
                            print(f"[human_train] val imp1k attempt {attempt} failed: {exc}", flush=True)
                if int(args.val_ueyes_count) > 0:
                    for attempt in (1, 2, 3):
                        try:
                            vu_raw = uey_val_src.fetch_chunk(int(args.val_ueyes_offset), int(args.val_ueyes_count), val_dir)
                            vu_clean, _ = audit_chunk(vu_raw, val_dir)
                            val_pool.extend(vu_clean)
                            break
                        except Exception as exc:
                            print(f"[human_train] val ueyes attempt {attempt} failed: {exc}", flush=True)
                print(f"[human_train] Loaded {len(val_pool)} in-run real human val samples", flush=True)

            for ci in range(chunks):
                with tempfile.TemporaryDirectory(prefix=f"jiangtun_v7_c{ci}_") as tmp:
                    td = Path(tmp)
                    imp_off = int(args.imp1k_offset) + ci * int(args.imp1k_per_chunk)
                    uey_off = int(args.ueyes_offset) + ci * int(args.ueyes_per_chunk)

                    imp_clean: list[dict[str, Any]] = []
                    uey_clean: list[dict[str, Any]] = []
                    if int(args.imp1k_per_chunk) > 0:
                        try:
                            imp_raw = imp_src.fetch_chunk(imp_off, int(args.imp1k_per_chunk), td)
                            imp_clean, imp_rep = audit_chunk(imp_raw, td)
                        except Exception as exc:
                            print(f"[chunk {ci + 1}] imp1k fetch error: {exc}", flush=True)
                            imp_rep = {"total": 0, "kept": 0}
                    else:
                        imp_rep = {"total": 0, "kept": 0}
                    if int(args.ueyes_per_chunk) > 0:
                        try:
                            uey_raw = uey_src.fetch_chunk(uey_off, int(args.ueyes_per_chunk), td)
                            uey_clean, uey_rep = audit_chunk(uey_raw, td)
                        except Exception as exc:
                            print(f"[chunk {ci + 1}] ueyes fetch error: {exc}", flush=True)
                            uey_rep = {"total": 0, "kept": 0}

                    pool = imp_clean + uey_clean
                    total_samples += len(pool)
                    print(
                        f"\n[chunk {ci + 1}/{chunks}] streamed Imp1k={len(imp_clean)}/{imp_rep['total']} "
                        f"UEyes={len(uey_clean)}/{uey_rep['total']} (total_kept={len(pool)}, cum={total_samples})",
                        flush=True,
                    )
                    if not pool:
                        continue

                    chunk_losses: list[float] = []
                    for ep in range(1, epochs_per_chunk + 1):
                        rng.shuffle(pool)
                        model.train()
                        ep_losses: list[float] = []
                        for start in range(0, len(pool), batch_size):
                            batch = pool[start : start + batch_size]
                            rgb_t, sal_t, _drv, _dens, _regs = jt_train._load_batch_tensors(batch, td, torch, device)
                            # Mild photometric jitter (preserves layout geometry & reading order)
                            gain = 1.0 + (torch.rand((rgb_t.size(0), 1, 1, 1), device=device) * 0.16 - 0.08)
                            bias = torch.rand((rgb_t.size(0), 1, 1, 1), device=device) * 0.06 - 0.03
                            rgb_aug = torch.clamp(rgb_t * gain + bias, 0.0, 1.0)

                            optimizer.zero_grad(set_to_none=True)
                            out = model(rgb_aug)

                            # Real human distribution loss: KL+CC + differentiable SIM + L1
                            l_sal = jt_train.kl_cc_loss(out["sal_logits"], sal_t)
                            p_prob = out["sal_probs"].squeeze(1)
                            p_norm = p_prob / (p_prob.sum(dim=(1, 2), keepdim=True) + 1e-8)
                            q_norm = sal_t / (sal_t.sum(dim=(1, 2), keepdim=True) + 1e-8)
                            sim_loss = 1.0 - torch.minimum(p_norm, q_norm).sum(dim=(1, 2)).mean()
                            l1_loss = F.l1_loss(p_norm, q_norm) * 100.0
                            loss = l_sal + 0.50 * sim_loss + 0.20 * l1_loss

                            if replay_records:
                                rsamp = [replay_records[rng.randrange(len(replay_records))] for _ in range(min(6, len(replay_records)))]
                                r_rgb, r_sal, r_drv, r_dens, r_regs = jt_train._load_batch_tensors(rsamp, replay_root, torch, device)
                                r_out = model(r_rgb)
                                l_r = jt_train.kl_cc_loss(r_out["sal_logits"], r_sal)
                                if r_regs and any(r_regs):
                                    l_r = l_r + driver_w * jt_train.driver_disentanglement_loss(r_out["driver_maps"], r_drv) + 0.2 * F.mse_loss(r_out["dens_pred"], r_dens)
                                loss = loss + 0.45 * l_r

                            if notan_records:
                                nsamp = [notan_records[rng.randrange(len(notan_records))] for _ in range(min(6, len(notan_records)))]
                                n_rgb, n_sal, n_drv, n_dens, n_regs = jt_train._load_batch_tensors(nsamp, notan_root, torch, device)
                                n_out = model(n_rgb)
                                l_n = jt_train.kl_cc_loss(n_out["sal_logits"], n_sal)
                                if n_regs and any(n_regs):
                                    l_n = l_n + driver_w * jt_train.driver_disentanglement_loss(n_out["driver_maps"], n_drv) + 0.2 * F.mse_loss(n_out["dens_pred"], n_dens)
                                loss = loss + 0.35 * l_n

                            loss.backward()
                            optimizer.step()
                            scheduler.step()
                            lval = float(loss.detach().cpu().item())
                            ep_losses.append(lval)
                            chunk_losses.append(lval)

                        print(f"  [chunk {ci + 1} ep {ep}/{epochs_per_chunk}] mean_loss={statistics.mean(ep_losses):.4f}", flush=True)

                    c_mean = round(statistics.mean(chunk_losses), 4)
                    entry: dict[str, Any] = {
                        "chunk": ci + 1,
                        "imp1k_kept": len(imp_clean),
                        "ueyes_kept": len(uey_clean),
                        "mean_loss": c_mean,
                    }
                    if val_pool:
                        entry["human_val"] = _eval_human_torch(model, val_pool, val_dir, torch, device)
                    if args.eval_notan_val and Path(args.eval_notan_val).is_file():
                        entry["notan_val"] = _eval_foundation(model, Path(args.eval_notan_val), torch, device)
                    if args.eval_color_val and Path(args.eval_color_val).is_file():
                        entry["color_val"] = _eval_foundation(model, Path(args.eval_color_val), torch, device)
                    history.append(entry)

                    # Crash-resilient per-chunk save
                    torch.save({"model": model.state_dict(), "chunk": ci + 1, "loss": c_mean}, str(latest_path))
                    found_ok = True
                    if "notan_val" in entry and entry["notan_val"]["top1"] < 0.95:
                        found_ok = False
                    if "color_val" in entry and entry["color_val"]["top1"] < 0.95:
                        found_ok = False

                    if val_pool and found_ok:
                        vcc = float(entry["human_val"]["cc"])
                        if vcc >= best_val_cc:
                            best_val_cc = vcc
                            best_loss = c_mean
                            torch.save({"model": model.state_dict(), "chunk": ci + 1, "val_cc": best_val_cc, "loss": c_mean}, str(best_path))
                    elif c_mean <= best_loss:
                        best_loss = c_mean
                        torch.save({"model": model.state_dict(), "chunk": ci + 1, "loss": best_loss}, str(best_path))

                    summary_live = {
                        "stage": "v7_human_full" if chunks >= 8 else "v6_human_graphic",
                        "total_human_samples": total_samples,
                        "chunks": len(history),
                        "best_val_cc": round(best_val_cc, 4) if best_val_cc > -1e8 else None,
                        "best_loss": round(best_loss, 6) if best_loss < float("inf") else None,
                        "onnx_path": str(onnx_path),
                        "history": history,
                    }
                    (out_dir / "metrics.json").write_text(json.dumps(summary_live, indent=2, ensure_ascii=False), encoding="utf-8")
                    print(
                        f"[chunk {ci + 1} DONE] loss={c_mean} human_val={entry.get('human_val')} "
                        f"notan={entry.get('notan_val')} color={entry.get('color_val')}",
                        flush=True,
                    )
    finally:
        imp_src.close()
        uey_src.close()
        uey_val_src.close()

    torch.save({"model": model.state_dict(), "stage": "human_graphic_final"}, str(out_dir / "final.pt"))
    if best_path.is_file():
        bckpt = torch.load(str(best_path), map_location=device)
        bstate = bckpt.get("model", bckpt) if isinstance(bckpt, dict) else bckpt
        model.load_state_dict(bstate, strict=False)
        cc_str = f"{best_val_cc:.4f}" if best_val_cc > -1e8 else "n/a"
        print(f"[human_train] Exporting peak checkpoint {best_path} (best_val_cc={cc_str})", flush=True)
    _export_onnx_v2(model, onnx_path, torch)
    print(f"Exported ONNX: {onnx_path}", flush=True)

    summary = {
        "stage": "v7_human_full" if chunks >= 8 else "v6_human_graphic",
        "total_human_samples": total_samples,
        "chunks": len(history),
        "best_val_cc": round(best_val_cc, 4) if best_val_cc > -1e8 else None,
        "best_loss": round(best_loss, 6) if best_loss < float("inf") else None,
        "onnx_path": str(onnx_path),
        "history": history,
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def run_eval_human(args: argparse.Namespace) -> dict[str, Any]:
    import onnxruntime as ort

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_specs: list[tuple[str, Path]] = []
    for raw in args.models:
        label, path_str = raw.split("=", 1)
        model_specs.append((label.strip(), Path(path_str.strip())))

    sessions = {
        label: ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        for label, path in model_specs
    }

    imp_src = Imp1kStreamSource()
    uey_src = UEyesStreamSource(split="Test", window="3s")
    comparison: dict[str, Any] = {"eval_samples": 0, "models": {}}

    try:
        with tempfile.TemporaryDirectory(prefix="jiangtun_v6_eval_") as tmp:
            td = Path(tmp)
            imp_raw = imp_src.fetch_chunk(int(args.imp1k_eval_offset), int(args.imp1k_eval_count), td)
            imp_clean, _ = audit_chunk(imp_raw, td)
            uey_raw = uey_src.fetch_chunk(0, int(args.ueyes_eval_count), td)
            uey_clean, _ = audit_chunk(uey_raw, td)
            samples = imp_clean + uey_clean
            comparison["eval_samples"] = len(samples)
            print(f"[eval-human] Loaded {len(samples)} unseen real human designs (Imp1k={len(imp_clean)}, UEyes_Test={len(uey_clean)})", flush=True)

            # Pick up to 8 diverse showcase items (1 per unique family) for GT-vs-Pred sheet
            picked_for_sheet: list[tuple[dict[str, Any], Image.Image, np.ndarray, dict[str, np.ndarray]]] = []
            seen_fams: set[str] = set()

            per_model_scores: dict[str, list[dict[str, float]]] = {lbl: [] for lbl in sessions}
            per_model_by_fam: dict[str, dict[str, list[dict[str, float]]]] = {lbl: defaultdict(list) for lbl in sessions}

            for rec in samples:
                with Image.open(td / rec["image_path"]) as im:
                    pil_rgb = im.convert("RGB").copy()
                arr = np.asarray(pil_rgb.resize((256, 256), Image.BILINEAR), dtype=np.float32) / 255.0
                inp_t = np.transpose(arr, (2, 0, 1))[np.newaxis, :, :, :].astype(np.float32)
                with Image.open(td / rec["target_sal_path"]) as sim:
                    gt_arr = np.asarray(sim.convert("L").resize((32, 32), Image.BILINEAR), dtype=np.float32) / 255.0

                preds_map: dict[str, np.ndarray] = {}
                for lbl, sess in sessions.items():
                    inp_name = sess.get_inputs()[0].name
                    sal_out = sess.run(None, {inp_name: inp_t})[0][0]
                    if sal_out.ndim == 3:
                        sal_out = sal_out[0]
                    m = compute_saliency_metrics(sal_out, gt_arr)
                    per_model_scores[lbl].append(m)
                    per_model_by_fam[lbl][rec["family"]].append(m)
                    preds_map[lbl] = sal_out

                if len(picked_for_sheet) < 8 and rec["family"] not in seen_fams:
                    seen_fams.add(rec["family"])
                    picked_for_sheet.append((rec, pil_rgb, gt_arr, preds_map))

            for lbl in sessions:
                items = per_model_scores[lbl]
                agg = {
                    "cc": round(statistics.mean(m["cc"] for m in items), 4),
                    "kl": round(statistics.mean(m["kl"] for m in items), 4),
                    "sim": round(statistics.mean(m["sim"] for m in items), 4),
                    "top_hit": round(statistics.mean(m["top_hit"] for m in items), 4),
                    "families": {
                        fam: {
                            "n": len(flist),
                            "cc": round(statistics.mean(x["cc"] for x in flist), 4),
                            "kl": round(statistics.mean(x["kl"] for x in flist), 4),
                            "sim": round(statistics.mean(x["sim"] for x in flist), 4),
                        }
                        for fam, flist in sorted(per_model_by_fam[lbl].items())
                    },
                }
                comparison["models"][lbl] = agg
                print(
                    f"[eval-human] {lbl:<18} CC={agg['cc']:.4f} KL={agg['kl']:.4f} SIM={agg['sim']:.4f} TopHit={agg['top_hit']:.4f}",
                    flush=True,
                )

            # Render GT vs Pred side-by-side sheet (Original | Human GT | prev | latest)
            if picked_for_sheet:
                tw, lh = 196, 22
                cols_labels = ["Original", "Human GT"]
                if "v6_human_graphic" in sessions and "v7_human_full" in sessions:
                    cmp_labels = ["v6_human_graphic", "v7_human_full"]
                else:
                    cmp_labels = [lbl for lbl in ("v5_graphic", "v6_human_graphic") if lbl in sessions]
                if len(cmp_labels) < 2:
                    cmp_labels = [lbl for lbl, _ in model_specs][-2:]
                cols_labels.extend(cmp_labels)
                sheet_w = 4 * tw
                sheet_h = len(picked_for_sheet) * (tw + lh) + 28
                sheet = Image.new("RGB", (sheet_w, sheet_h), (14, 16, 22))
                draw = ImageDraw.Draw(sheet)
                font = _load_cjk_pil_font(12)
                for ci, cl in enumerate(cols_labels):
                    draw.text((ci * tw + 8, 6), cl, fill=(235, 240, 248), font=font)
                for ri, (rec, pil_rgb, gt_arr, preds_map) in enumerate(picked_for_sheet):
                    oy = 28 + ri * (tw + lh)
                    draw.rectangle([0, oy, sheet_w, oy + lh], fill=(24, 28, 38))
                    draw.text((8, oy + 4), f"{rec['family']} / {rec['id']}", fill=(210, 220, 232), font=font)
                    tiles = [
                        pil_rgb.resize((tw, tw), Image.BILINEAR),
                        _overlay_heatmap(pil_rgb, gt_arr, size=tw),
                    ]
                    for cl in cmp_labels:
                        tiles.append(_overlay_heatmap(pil_rgb, preds_map[cl], size=tw))
                    for ci, timg in enumerate(tiles):
                        sheet.paste(timg, (ci * tw, oy + lh))
                vis_name = str(getattr(args, "vis_name", "v6_human_gt_vs_pred.png"))
                vis_path = out_dir / vis_name
                sheet.save(vis_path)
                comparison["visual_sheet"] = str(vis_path)
                print(f"Wrote visual GT-vs-Pred sheet: {vis_path}", flush=True)
    finally:
        imp_src.close()
        uey_src.close()

    out_json = out_dir / "human_eval_comparison.json"
    out_json.write_text(json.dumps(comparison, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote human eval comparison: {out_json}", flush=True)
    return comparison


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Real human graphic design streaming trainer & benchmark (Imp1k + UEyes)")
    parser.add_argument("--audit-sources", type=str, default=None, help="Output PNG path for 4x4 real human source audit sheet")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--eval-human", action="store_true")

    parser.add_argument("--chunks", type=int, default=4)
    parser.add_argument("--imp1k-offset", type=int, default=0)
    parser.add_argument("--imp1k-per-chunk", type=int, default=60)
    parser.add_argument("--ueyes-offset", type=int, default=0)
    parser.add_argument("--ueyes-per-chunk", type=int, default=60)
    parser.add_argument("--epochs-per-chunk", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--lr", type=float, default=4e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--replay-jsonl", type=str, default=None)
    parser.add_argument("--replay-notan-jsonl", type=str, default=None)
    parser.add_argument("--eval-notan-val", type=str, default=None)
    parser.add_argument("--eval-color-val", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default="out/v6_human_graphic")
    parser.add_argument("--onnx-name", type=str, default="jiangtun-v6-human-graphic.onnx")
    parser.add_argument("--driver-replay-weight", type=float, default=0.85)
    parser.add_argument("--val-imp1k-offset", type=int, default=840)
    parser.add_argument("--val-imp1k-count", type=int, default=0)
    parser.add_argument("--val-ueyes-offset", type=int, default=40)
    parser.add_argument("--val-ueyes-count", type=int, default=0)
    parser.add_argument("--vis-name", type=str, default="v6_human_gt_vs_pred.png")

    parser.add_argument("--imp1k-eval-offset", type=int, default=880)
    parser.add_argument("--imp1k-eval-count", type=int, default=40)
    parser.add_argument("--ueyes-eval-count", type=int, default=40)
    parser.add_argument("--models", nargs="+", default=[])
    args = parser.parse_args(argv)

    if args.audit_sources:
        run_audit_sources(Path(args.audit_sources))
        return 0
    if args.train:
        run_human_training(args)
        return 0
    if args.eval_human:
        if not args.models:
            parser.error("--models is required with --eval-human")
        run_eval_human(args)
        return 0

    parser.error("Specify one of --audit-sources, --train, or --eval-human")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

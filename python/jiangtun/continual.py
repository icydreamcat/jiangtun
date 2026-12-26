#!/usr/bin/env python3
"""Ephemeral continual streaming trainer and visual audit CLI for Jiangtun.

Top-level cursor/gating helpers are importable WITHOUT ``torch``.
PyTorch is lazy-imported strictly inside ``_run_chunks`` only.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

# Ensure repo root is importable when executed directly as a script.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from adapters.stream_sources import (  # noqa: E402
    DEFAULT_IMP1K_URL,
    DEFAULT_SALICON_REPO,
    Imp1kStreamSource,
    SaliconHfStreamSource,
    UdeEphemeralSource,
    audit_chunk,
    render_audit_sheet,
)

DEFAULT_CURSOR: dict[str, Any] = {
    "imp1k_offset": 0,
    "salicon_offset": 0,
    "ude_seed": 1000,
    "chunks_done": 0,
    "best_score": -1e9,
    "history": [],
}


def load_cursor(path: Path) -> dict[str, Any]:
    """Load continual training cursor JSON, filling missing defaults."""
    cursor_path = Path(path)
    if not cursor_path.exists():
        data = dict(DEFAULT_CURSOR)
        data["history"] = []
        return data
    loaded = json.loads(cursor_path.read_text(encoding="utf-8"))
    merged = dict(DEFAULT_CURSOR)
    merged["history"] = []
    merged.update(loaded)
    if not isinstance(merged.get("history"), list):
        merged["history"] = []
    return merged


def save_cursor(path: Path, cursor: dict[str, Any]) -> None:
    """Persist continual training cursor JSON atomically."""
    cursor_path = Path(path)
    cursor_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cursor_path.with_suffix(cursor_path.suffix + ".tmp")
    tmp.write_text(json.dumps(cursor, indent=2), encoding="utf-8")
    tmp.replace(cursor_path)


def should_accept_update(prev_score: float, new_score: float, tol: float = 0.005) -> bool:
    """Return True if ``new_score`` does not regress below ``prev_score - tol``."""
    return float(new_score) >= float(prev_score) - float(tol)


def _compute_sentinel_score(metrics: dict[str, Any]) -> float:
    if metrics.get("region_count", 0) > 0:
        return (
            0.40 * float(metrics.get("top1_acc", 0.0))
            + 0.30 * float(metrics.get("order_acc", 0.0))
            + 0.20 * float(metrics.get("driver_acc", 0.0))
            + 0.10 * float(metrics.get("noise_consistency", 0.0))
        )
    return float(metrics.get("mean_cc", 0.0)) - 0.1 * float(metrics.get("mean_kl", 0.0))


def _export_onnx_v2(model: Any, onnx_path: Path, torch: Any) -> Path:
    """Export wrapped Jiangtun-Net model to ``onnx_path`` (CPU eval)."""

    class _OnnxWrapper(torch.nn.Module):
        def __init__(self, inner: Any) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, rgb: Any) -> tuple[Any, Any, Any]:
            out = self.inner(rgb, None)
            return out["sal_probs"], out["driver_maps"], out["dens_pred"]

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    wrapper = _OnnxWrapper(model).cpu().eval()
    dummy = torch.zeros(1, 3, 256, 256, dtype=torch.float32)
    torch.onnx.export(
        wrapper,
        dummy,
        str(onnx_path),
        input_names=["rgb"],
        output_names=["sal_probs", "driver_maps", "dens_pred"],
        dynamic_axes={
            "rgb": {0: "batch"},
            "sal_probs": {0: "batch"},
            "driver_maps": {0: "batch"},
            "dens_pred": {0: "batch"},
        },
        opset_version=17,
        dynamo=False,
    )
    return onnx_path


def _run_audit_only(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cursor_path = out_dir / "state" / "cursor.json"
    cursor = load_cursor(cursor_path)

    imp1k_src = Imp1kStreamSource(url=args.imp1k_url)
    salicon_src = SaliconHfStreamSource(repo=args.salicon_repo, split=args.salicon_split)

    tmp_dir = Path(tempfile.mkdtemp(prefix="jiangtun_audit_"))
    try:
        imp1k_records: list[dict[str, Any]] = []
        imp1k_report: dict[str, Any] = {"total": 0, "kept": 0, "dropped": 0, "reasons": {}}
        if args.imp1k_count > 0:
            imp1k_raw = imp1k_src.fetch_chunk(
                offset=int(cursor["imp1k_offset"]),
                count=int(args.imp1k_count),
                out_dir=tmp_dir,
            )
            imp1k_records, imp1k_report = audit_chunk(imp1k_raw, tmp_dir)
            render_audit_sheet(
                imp1k_records,
                tmp_dir,
                out_dir / "imp1k_audit_4x4.png",
                cols=4,
                rows=4,
                tile=224,
            )

        salicon_records: list[dict[str, Any]] = []
        salicon_report: dict[str, Any] = {"total": 0, "kept": 0, "dropped": 0, "reasons": {}}
        if args.salicon_count > 0:
            salicon_raw = salicon_src.fetch_chunk(
                offset=int(cursor["salicon_offset"]),
                count=int(args.salicon_count),
                out_dir=tmp_dir,
            )
            salicon_records, salicon_report = audit_chunk(salicon_raw, tmp_dir)
            render_audit_sheet(
                salicon_records,
                tmp_dir,
                out_dir / "salicon_audit_4x4.png",
                cols=4,
                rows=4,
                tile=224,
            )

        report = {
            "imp1k": imp1k_report,
            "salicon": salicon_report,
            "imp1k_offset": int(cursor["imp1k_offset"]),
            "salicon_offset": int(cursor["salicon_offset"]),
        }
        (out_dir / "audit_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return 0


def _run_chunks(args: argparse.Namespace) -> int:
    # Lazy-import torch and jiangtun.train ONLY during actual training.
    from jiangtun import train as jt_train

    torch, _nn, F = jt_train._require_torch()

    out_dir = Path(args.out_dir)
    ckpt_dir = out_dir / "checkpoints"
    state_dir = out_dir / "state"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    state_dir.mkdir(parents=True, exist_ok=True)

    cursor_path = state_dir / "cursor.json"
    best_path = ckpt_dir / "best.pt"
    onnx_v2_path = out_dir / "jiangtun-v2.onnx"
    cursor = load_cursor(cursor_path)

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(args.amp and device.type == "cuda")

    model = jt_train.build_model().to(device)
    resume_path: Path | None = None
    if args.resume:
        resume_path = Path(args.resume)
    elif best_path.exists():
        resume_path = best_path

    if resume_path is not None and resume_path.exists():
        ckpt = torch.load(str(resume_path), map_location=device)
        state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        model.load_state_dict(state, strict=True)
        for param in model.parameters():
            param.requires_grad = True

    sentinel_records: list[dict[str, Any]] = []
    sentinel_root = Path(".")
    if args.sentinel_val_jsonl:
        s_path = Path(args.sentinel_val_jsonl)
        sentinel_root = s_path.parent
        sentinel_records = jt_train.load_jsonl(s_path)
        for rec in sentinel_records:
            rec.setdefault("_base_dir", str(sentinel_root))

    imp1k_src = Imp1kStreamSource(url=args.imp1k_url)
    salicon_src = SaliconHfStreamSource(repo=args.salicon_repo, split=args.salicon_split)
    ude_src = UdeEphemeralSource(Path(args.ude)) if args.ude else None

    for chunk_idx in range(int(args.chunks)):
        tmp_dir = Path(tempfile.mkdtemp(prefix=f"jiangtun_chunk_{chunk_idx}_"))
        try:
            imp1k_off = int(cursor["imp1k_offset"])
            salicon_off = int(cursor["salicon_offset"])
            ude_seed = int(cursor["ude_seed"])

            chunk_records: list[dict[str, Any]] = []
            audit_summary: dict[str, Any] = {}

            if args.imp1k_per_chunk > 0:
                imp1k_raw = imp1k_src.fetch_chunk(imp1k_off, int(args.imp1k_per_chunk), tmp_dir)
                imp1k_clean, imp1k_rep = audit_chunk(imp1k_raw, tmp_dir)
                audit_summary["imp1k"] = imp1k_rep
                chunk_records.extend(imp1k_clean)

            if args.salicon_per_chunk > 0:
                salicon_raw = salicon_src.fetch_chunk(salicon_off, int(args.salicon_per_chunk), tmp_dir)
                salicon_clean, salicon_rep = audit_chunk(salicon_raw, tmp_dir)
                audit_summary["salicon"] = salicon_rep
                chunk_records.extend(salicon_clean)

            if ude_src is not None and args.ude_per_chunk > 0:
                ude_raw = ude_src.fetch_chunk(int(args.ude_per_chunk), ude_seed, tmp_dir, stage="all")
                ude_clean, ude_rep = audit_chunk(ude_raw, tmp_dir)
                audit_summary["ude"] = ude_rep
                chunk_records.extend(ude_clean)

            if not chunk_records:
                print(f"[chunk {chunk_idx + 1}/{args.chunks}] empty after audit; skipping")
                cursor["imp1k_offset"] = imp1k_off + int(args.imp1k_per_chunk)
                cursor["salicon_offset"] = salicon_off + int(args.salicon_per_chunk)
                cursor["ude_seed"] = ude_seed + 1
                save_cursor(cursor_path, cursor)
                continue

            # Snapshot weights before chunk update for automatic rollback.
            prev_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            prev_best = float(cursor.get("best_score", -1e9))

            optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
            scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
            rng = random.Random(args.seed + chunk_idx)

            last_loss = 0.0
            for _epoch in range(1, int(args.epochs_per_chunk) + 1):
                model.train()
                epoch_recs = list(chunk_records)
                rng.shuffle(epoch_recs)
                noise_pairs = [
                    items
                    for items in jt_train.group_pairs(epoch_recs).values()
                    if len(items) >= 2 and str(items[0].get("family") or "") == "noise_invariance"
                ]

                epoch_loss = 0.0
                steps = 0
                for start in range(0, len(epoch_recs), int(args.batch_size)):
                    batch = epoch_recs[start : start + int(args.batch_size)]
                    rgb_t, sal_t, drv_t, dens_t, regions_b = jt_train._load_batch_tensors(
                        batch, tmp_dir, torch, device
                    )
                    region_indices = [i for i, regs in enumerate(regions_b) if regs]

                    optimizer.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", enabled=use_amp):
                        out = model(rgb_t)
                        loss_sal = jt_train.kl_cc_loss(out["sal_logits"], sal_t)
                        if region_indices:
                            reg_idx_t = torch.tensor(region_indices, device=device, dtype=torch.long)
                            reg_sal_probs = out["sal_probs"].index_select(0, reg_idx_t)
                            reg_drv_maps = out["driver_maps"].index_select(0, reg_idx_t)
                            reg_drv_t = drv_t.index_select(0, reg_idx_t)
                            reg_dens_pred = out["dens_pred"].index_select(0, reg_idx_t)
                            reg_dens_t = dens_t.index_select(0, reg_idx_t)
                            reg_list = [regions_b[i] for i in region_indices]

                            loss_rank = jt_train.pairwise_region_ranking_loss(reg_sal_probs, reg_list, margin=0.05)
                            loss_drv = jt_train.driver_disentanglement_loss(reg_drv_maps, reg_drv_t)
                            loss_dens = F.mse_loss(reg_dens_pred, reg_dens_t)
                            loss = loss_sal + 0.5 * loss_rank + 0.5 * loss_drv + 0.2 * loss_dens
                        else:
                            loss = loss_sal

                        if noise_pairs:
                            pair = noise_pairs[steps % len(noise_pairs)]
                            rgb_a, _, _, _, _ = jt_train._load_batch_tensors([pair[0]], tmp_dir, torch, device)
                            rgb_b, _, _, _, _ = jt_train._load_batch_tensors([pair[1]], tmp_dir, torch, device)
                            out_a = model(rgb_a)
                            out_b = model(rgb_b)
                            loss = loss + 0.3 * jt_train.noise_invariance_kl_loss(
                                out_a["sal_probs"], out_b["sal_probs"]
                            )

                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()

                    epoch_loss += float(loss.detach().cpu().item())
                    steps += 1
                last_loss = epoch_loss / max(1, steps)

            accepted = True
            new_score = prev_best
            val_metrics: dict[str, Any] = {}
            if sentinel_records:
                val_metrics = jt_train._eval_model(
                    model, sentinel_records, sentinel_root, int(args.batch_size), torch, device
                )
                new_score = _compute_sentinel_score(val_metrics)
                accepted = should_accept_update(prev_best, new_score, tol=float(args.rollback_tol))

            if accepted:
                if sentinel_records:
                    if new_score >= prev_best:
                        cursor["best_score"] = new_score
                        torch.save(
                            {"model": model.state_dict(), "chunk": int(cursor["chunks_done"]) + 1, "score": new_score},
                            str(best_path),
                        )
                        _export_onnx_v2(model, onnx_v2_path, torch)
                        model.to(device)
                else:
                    torch.save(
                        {"model": model.state_dict(), "chunk": int(cursor["chunks_done"]) + 1},
                        str(best_path),
                    )
                    _export_onnx_v2(model, onnx_v2_path, torch)
                    model.to(device)
            else:
                model.load_state_dict(prev_state, strict=True)
                model.to(device)

            cursor["imp1k_offset"] = imp1k_off + int(args.imp1k_per_chunk)
            cursor["salicon_offset"] = salicon_off + int(args.salicon_per_chunk)
            cursor["ude_seed"] = ude_seed + 1
            cursor["chunks_done"] = int(cursor["chunks_done"]) + 1
            entry = {
                "chunk": int(cursor["chunks_done"]),
                "train_loss": round(last_loss, 6),
                "kept_samples": len(chunk_records),
                "accepted": accepted,
                "score": None if not sentinel_records else round(new_score, 6),
                "audit": audit_summary,
            }
            if val_metrics:
                entry["sentinel_metrics"] = val_metrics
            cursor["history"].append(entry)
            save_cursor(cursor_path, cursor)
            print(
                f"[chunk {cursor['chunks_done']}] samples={len(chunk_records)} loss={last_loss:.4f} "
                f"accepted={accepted} score={entry['score']}"
            )
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Jiangtun ephemeral continual streaming trainer")
    parser.add_argument("--out-dir", type=str, required=True, help="Persistent state/output directory")
    parser.add_argument("--audit-only", action="store_true", help="Fetch small sample chunks and render 4x4 audit sheets")
    parser.add_argument("--imp1k-count", type=int, default=16, help="IMP1K sample count for --audit-only")
    parser.add_argument("--salicon-count", type=int, default=16, help="SALICON sample count for --audit-only")
    parser.add_argument("--imp1k-url", type=str, default=DEFAULT_IMP1K_URL)
    parser.add_argument("--salicon-repo", type=str, default=DEFAULT_SALICON_REPO)
    parser.add_argument("--salicon-split", type=str, default="train")

    parser.add_argument("--chunks", type=int, default=0, help="Number of rolling ephemeral chunks to train")
    parser.add_argument("--imp1k-per-chunk", type=int, default=48)
    parser.add_argument("--salicon-per-chunk", type=int, default=48)
    parser.add_argument("--ude-per-chunk", type=int, default=24)
    parser.add_argument("--ude", type=str, default=None, help="Optional path to ude executable for anchor synthesis")
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--sentinel-val-jsonl", type=str, default=None)
    parser.add_argument("--epochs-per-chunk", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--rollback-tol", type=float, default=0.005)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--amp", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.audit_only:
        return _run_audit_only(args)
    if args.chunks > 0:
        return _run_chunks(args)
    parser.error("Specify either --audit-only or --chunks <N>")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

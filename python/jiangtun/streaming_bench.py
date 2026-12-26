#!/usr/bin/env python3
"""Zero-disk persistent UDE 3D benchmark, preview sheet renderer, and live stream trainer.

Reuses ``McpClient`` from ``adapters.ude_synth``, scene builders from
``adapters.master_scenes``, and model/loss helpers from ``jiangtun.train``.
``torch`` is lazy-imported strictly inside ``run_stream_training``.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

# Ensure repo root and python/ are importable when executed directly.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
_PY_ROOT = _REPO_ROOT / "python"
if str(_PY_ROOT) not in sys.path:
    sys.path.insert(0, str(_PY_ROOT))

from adapters.master_scenes import (  # noqa: E402
    COUNTERFACTUAL_KINDS,
    DRIFT_TRAJECTORIES,
    apply_scene_to_mcp,
    build_cinematic_vertical_cn,
    build_tech_3d_poster,
    generate_correlated_drift,
    generate_counterfactual_pair,
)
from adapters.stage4_worlds import (  # noqa: E402
    ARCHETYPE_CAMERAS,
    ARCHETYPE_MOODS,
    STAGE4_ARCHETYPES,
    build_archetype_scene,
    sample_archetype_view,
)
from adapters.ude_synth import McpClient  # noqa: E402

BENCHMARK_PROFILES: tuple[tuple[str, str], ...] = (
    ("raster", "draft"),
    ("raytrace", "draft"),
    ("raytrace", "preview"),
    ("pathtrace", "draft"),
    ("pathtrace", "preview"),
)
BENCHMARK_RESOLUTIONS: tuple[int, ...] = (256, 512)
BENCHMARK_RUNS: int = 6


def resolve_ude_bin(ude_bin: str | None) -> Path:
    """Resolve the ``ude`` executable from CLI flag, ``UDE_BIN`` env, or ``PATH``."""
    candidate = ude_bin or os.environ.get("UDE_BIN") or "ude"
    path = Path(candidate)
    if path.is_file():
        return path
    found = shutil.which(candidate)
    if found:
        return Path(found)
    raise FileNotFoundError(
        f"UDE executable not found ({candidate!r}). Pass --ude-bin or set UDE_BIN."
    )


def summarize_timings(
    mode: str,
    quality: str,
    resolution: int,
    timings_ms: list[float],
) -> dict[str, Any]:
    """Compute concise summary statistics for a benchmark profile."""
    if not timings_ms:
        return {
            "mode": mode,
            "quality": quality,
            "resolution": int(resolution),
            "n": 0,
            "mean_ms": 0.0,
            "median_ms": 0.0,
            "min_ms": 0.0,
            "max_ms": 0.0,
        }
    return {
        "mode": mode,
        "quality": quality,
        "resolution": int(resolution),
        "n": len(timings_ms),
        "mean_ms": round(float(statistics.fmean(timings_ms)), 2),
        "median_ms": round(float(statistics.median(timings_ms)), 2),
        "min_ms": round(float(min(timings_ms)), 2),
        "max_ms": round(float(max(timings_ms)), 2),
    }


def format_benchmark_table(rows: list[dict[str, Any]]) -> str:
    """Format benchmark summary rows as a concise aligned table."""
    lines = [
        f"{'mode/quality':<20} {'res':>4} {'n':>3} {'mean_ms':>9} {'median_ms':>10} {'min_ms':>8} {'max_ms':>8}",
        "-" * 68,
    ]
    for r in rows:
        label = f"{r['mode']}/{r['quality']}"
        lines.append(
            f"{label:<20} {r['resolution']:>4d} {r['n']:>3d} {r['mean_ms']:>9.2f} "
            f"{r['median_ms']:>10.2f} {r['min_ms']:>8.2f} {r['max_ms']:>8.2f}"
        )
    return "\n".join(lines)


class UdeStreamRenderer:
    """Persistent zero-disk UDE renderer using a single recycled ``live_frame.png``."""

    def __init__(self, ude_bin: Path | str) -> None:
        self.ude_bin = Path(ude_bin)
        self._tmpdir: tempfile.TemporaryDirectory[str] | None = None
        self._client: McpClient | None = None
        self._rel_frame = "images/live_frame.png"
        self.temp_path: Path | None = None

    def __enter__(self) -> "UdeStreamRenderer":
        self._tmpdir = tempfile.TemporaryDirectory(prefix="jiangtun_stream_")
        self.temp_path = Path(self._tmpdir.name)
        self._client = McpClient(ude_exe=self.ude_bin, out_dir=self.temp_path)
        self._client.__enter__()
        return self

    def close(self) -> None:
        """Terminate the persistent MCP subprocess and delete the temp directory."""
        client = self._client
        self._client = None
        tmpdir = self._tmpdir
        self._tmpdir = None
        try:
            if client is not None:
                client.__exit__(None, None, None)
        finally:
            if tmpdir is not None:
                try:
                    tmpdir.cleanup()
                except Exception:
                    shutil.rmtree(tmpdir.name, ignore_errors=True)

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    @property
    def frame_path(self) -> Path:
        if self._client is None:
            raise RuntimeError("UdeStreamRenderer is not active")
        return self._client.workspace_dir / self._rel_frame

    def render_scene(self, spec: dict[str, Any]) -> tuple[np.ndarray, float]:
        """Submit ``spec`` to UDE, export to recycled ``live_frame.png``, and decode RGB."""
        from PIL import Image

        if self._client is None:
            raise RuntimeError("UdeStreamRenderer is not active")

        t0 = time.perf_counter()
        apply_scene_to_mcp(self._client, spec)
        self._client.call_tool(
            "render_export",
            {
                "format": "png",
                "path": self._rel_frame,
                "scale": 1.0,
                "inline_image": False,
            },
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        with Image.open(self.frame_path) as img:
            rgb = np.asarray(img.convert("RGB"), dtype=np.uint8).copy()
        return rgb, elapsed_ms


def run_benchmark_3d(
    ude_bin: Path,
    runs: int = BENCHMARK_RUNS,
    json_out: Path | None = None,
) -> list[dict[str, Any]]:
    """Run the 3D render benchmark matrix across modes, qualities, and resolutions."""
    rows: list[dict[str, Any]] = []
    with UdeStreamRenderer(ude_bin) as renderer:
        for res in BENCHMARK_RESOLUTIONS:
            for mode, quality in BENCHMARK_PROFILES:
                timings: list[float] = []
                for idx in range(int(runs)):
                    builder = build_tech_3d_poster if (idx % 2 == 0) else build_cinematic_vertical_cn
                    spec = builder(size=res, mode=mode, quality=quality, spec_id=f"bench_{mode}_{quality}_{res}_{idx}")
                    _, elapsed_ms = renderer.render_scene(spec)
                    timings.append(elapsed_ms)
                rows.append(summarize_timings(mode, quality, res, timings))

    print(format_benchmark_table(rows))
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps({"results": rows}, indent=2), encoding="utf-8")
    return rows


def build_preview_sheet_specs(
    size: int = 320,
    mode: str = "raster",
    quality: str = "draft",
) -> list[tuple[str, dict[str, Any]]]:
    """Build 16 labeled specs for a 4x4 preview sheet."""
    items: list[tuple[str, dict[str, Any]]] = [
        ("tech_3d_poster", build_tech_3d_poster(size=size, mode=mode, quality=quality)),
        ("cinematic_vert_cn", build_cinematic_vertical_cn(size=size, mode=mode, quality=quality)),
        ("tech_3d_grain", build_tech_3d_poster(size=size, mode=mode, quality=quality, film_grain=True)),
        ("cinematic_grain", build_cinematic_vertical_cn(size=size, mode=mode, quality=quality, film_grain=True)),
    ]
    drifts = generate_correlated_drift(
        base_scene_fn=build_tech_3d_poster,
        trajectory=None,
        steps=1,
        size=size,
        mode=mode,
        quality=quality,
    )
    assert isinstance(drifts, dict)
    for traj in DRIFT_TRAJECTORIES:
        items.append((f"drift:{traj}", drifts[traj][0]))

    # 3 counterfactual pairs = 6 tiles
    for kind in COUNTERFACTUAL_KINDS:
        base_fn = build_cinematic_vertical_cn if kind == "chroma_accent_swap" else build_tech_3d_poster
        pair = generate_counterfactual_pair(kind=kind, base_scene_fn=base_fn, size=size, mode=mode, quality=quality)
        items.append((f"cf:{kind}:A", pair["a"]))
        items.append((f"cf:{kind}:B", pair["b"]))

    # Fill the 16th tile with an extra warm-shifted vertical cinema frame.
    vert_warm = generate_correlated_drift(
        base_scene_fn=build_cinematic_vertical_cn,
        trajectory="warm_shift",
        steps=1,
        size=size,
        mode=mode,
        quality=quality,
    )
    assert isinstance(vert_warm, list)
    items.append(("vert:warm_shift", vert_warm[0]))
    return items[:16]


def render_preview_sheet(
    ude_bin: Path,
    out_path: Path,
    tile: int = 320,
    mode: str = "raster",
    quality: str = "draft",
) -> Path:
    """Render a 4x4 labeled preview sheet showing master scenes, drifts, and counterfactual pairs."""
    from PIL import Image, ImageDraw

    cols, rows = 4, 4
    label_h = 22
    sheet = Image.new("RGB", (cols * tile, rows * (tile + label_h)), (18, 20, 26))
    draw = ImageDraw.Draw(sheet)

    specs = build_preview_sheet_specs(size=tile, mode=mode, quality=quality)
    with UdeStreamRenderer(ude_bin) as renderer:
        for idx, (label, spec) in enumerate(specs):
            rgb, elapsed_ms = renderer.render_scene(spec)
            tile_img = Image.fromarray(rgb, mode="RGB")
            if tile_img.size != (tile, tile):
                tile_img = tile_img.resize((tile, tile), Image.BILINEAR)
            c = idx % cols
            r = idx // cols
            ox = c * tile
            oy = r * (tile + label_h)
            sheet.paste(tile_img, (ox, oy))
            draw.rectangle([ox, oy + tile, ox + tile, oy + tile + label_h], fill=(24, 28, 36))
            draw.text((ox + 6, oy + tile + 5), f"{label} ({elapsed_ms:.0f}ms)", fill=(220, 226, 236))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)
    return out_path


def _export_onnx_v2(model: Any, onnx_path: Path, torch: Any) -> Path:
    """Export wrapped Jiangtun-Net model to ``onnx_path`` with ``dynamo=False``."""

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


def _rgb_uint8_to_tensor(rgb: np.ndarray, torch: Any, device: Any) -> Any:
    """Convert HWC uint8 RGB image to [1, 3, 256, 256] float32 tensor in [0, 1]."""
    from PIL import Image

    if rgb.shape[0] != 256 or rgb.shape[1] != 256:
        img = Image.fromarray(rgb, mode="RGB").resize((256, 256), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0
    else:
        arr = rgb.astype(np.float32) / 255.0
    chw = np.transpose(arr, (2, 0, 1))[np.newaxis, :, :, :].astype(np.float32)
    return torch.from_numpy(chw).to(device)


def run_stream_training(args: argparse.Namespace, ude_bin: Path) -> dict[str, Any]:
    """Run live zero-disk counterfactual + replay training loop."""
    from jiangtun import train as jt_train

    torch, _nn, F = jt_train._require_torch()

    rng = random.Random(int(args.seed))
    np.random.seed(int(args.seed))
    torch.manual_seed(int(args.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(args.seed))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_path = out_dir / "best.pt"
    onnx_path = out_dir / "jiangtun-v2.onnx"
    metrics_path = out_dir / "metrics.json"

    model = jt_train.build_model().to(device)
    if args.resume:
        ckpt = torch.load(str(Path(args.resume)), map_location=device)
        state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        model.load_state_dict(state, strict=True)
        for p in model.parameters():
            p.requires_grad = True

    replay_records: list[dict[str, Any]] = []
    replay_root = Path(".")
    if args.replay_jsonl:
        r_path = Path(args.replay_jsonl)
        replay_root = r_path.parent
        replay_records = jt_train.load_jsonl(r_path)
        for rec in replay_records:
            rec.setdefault("_base_dir", str(replay_root))

    optimizer = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=1e-4)
    history: list[dict[str, Any]] = []
    best_loss = float("inf")

    steps = int(args.stream_steps)
    stage4_ratio = max(0.0, min(1.0, float(getattr(args, "stage4_ratio", 0.0))))
    raw_archs = str(getattr(args, "stage4_archetypes", "all")).strip()
    if not raw_archs or raw_archs.lower() == "all":
        stage4_pool = STAGE4_ARCHETYPES
    else:
        stage4_pool = tuple(a.strip() for a in raw_archs.split(",") if a.strip())

    with tempfile.TemporaryDirectory(prefix="jiangtun_s4_tex_") as tex_tmp, UdeStreamRenderer(ude_bin) as renderer:
        for step in range(1, steps + 1):
            model.train()
            if stage4_ratio > 0.0 and rng.random() < stage4_ratio:
                spec_a = sample_archetype_view(
                    tex_tmp,
                    rng,
                    archetypes=stage4_pool,
                    size=int(args.resolution),
                    mode=args.render_mode,
                    quality=args.render_quality,
                    jitter=0.14,
                )
                arch = spec_a["meta"]["archetype"]
                cam = spec_a["meta"]["camera_preset"]
                mood_a = spec_a["meta"]["mood"]
                alt_moods = [m for m in ARCHETYPE_MOODS[arch] if m != mood_a]
                mood_b = rng.choice(alt_moods) if alt_moods else mood_a
                spec_b = build_archetype_scene(
                    arch,
                    camera_preset=cam,
                    mood=mood_b,
                    texture_dir=tex_tmp,
                    size=int(args.resolution),
                    mode=args.render_mode,
                    quality=args.render_quality,
                    seed=rng.randint(1, 999999),
                    jitter=0.10,
                )
                pair = {"a": spec_a, "b": spec_b, "expected_shift": "shift"}
                kind = f"stage4:{arch}:{cam}"
            else:
                kind = COUNTERFACTUAL_KINDS[(step - 1) % len(COUNTERFACTUAL_KINDS)]
                base_fn = build_tech_3d_poster if (step % 2 == 1) else build_cinematic_vertical_cn
                pair = generate_counterfactual_pair(
                    kind=kind,
                    base_scene_fn=base_fn,
                    size=int(args.resolution),
                    mode=args.render_mode,
                    quality=args.render_quality,
                    pair_idx=step,
                )

            rgb_a_np, ms_a = renderer.render_scene(pair["a"])
            rgb_b_np, ms_b = renderer.render_scene(pair["b"])

            rgb_a = _rgb_uint8_to_tensor(rgb_a_np, torch, device)
            rgb_b = _rgb_uint8_to_tensor(rgb_b_np, torch, device)
            tgt_a = jt_train.rasterize_targets(pair["a"], grid=32)
            tgt_b = jt_train.rasterize_targets(pair["b"], grid=32)
            sal_a_t = torch.from_numpy(tgt_a["target_sal"][np.newaxis, :, :]).to(device)
            sal_b_t = torch.from_numpy(tgt_b["target_sal"][np.newaxis, :, :]).to(device)
            drv_a_t = torch.from_numpy(tgt_a["target_driver_mask"][np.newaxis, :, :, :]).to(device)
            drv_b_t = torch.from_numpy(tgt_b["target_driver_mask"][np.newaxis, :, :, :]).to(device)

            optimizer.zero_grad(set_to_none=True)
            out_a = model(rgb_a)
            out_b = model(rgb_b)

            loss_sal = 0.5 * (
                jt_train.kl_cc_loss(out_a["sal_logits"], sal_a_t)
                + jt_train.kl_cc_loss(out_b["sal_logits"], sal_b_t)
            )
            loss_drv = 0.5 * (
                jt_train.driver_disentanglement_loss(out_a["driver_maps"], drv_a_t)
                + jt_train.driver_disentanglement_loss(out_b["driver_maps"], drv_b_t)
            )
            loss_rank = 0.5 * (
                jt_train.pairwise_region_ranking_loss(out_a["sal_probs"], [tgt_a["regions_gt"]])
                + jt_train.pairwise_region_ranking_loss(out_b["sal_probs"], [tgt_b["regions_gt"]])
            )

            # Counterfactual objective: invariance for grain, sensitivity/divergence for light & chroma.
            if pair["expected_shift"] == "invariant":
                loss_cf = jt_train.noise_invariance_kl_loss(out_a["sal_probs"], out_b["sal_probs"])
            else:
                sym_kl = jt_train.noise_invariance_kl_loss(out_a["sal_probs"], out_b["sal_probs"])
                loss_cf = F.relu(0.08 - sym_kl)

            loss = loss_sal + 0.4 * loss_drv + 0.4 * loss_rank + 0.3 * loss_cf

            loss_replay_val = 0.0
            if replay_records:
                sample = [replay_records[rng.randrange(len(replay_records))]]
                r_rgb, r_sal, r_drv, r_dens, r_regs = jt_train._load_batch_tensors(
                    sample, replay_root, torch, device
                )
                r_out = model(r_rgb)
                l_r = jt_train.kl_cc_loss(r_out["sal_logits"], r_sal)
                if r_regs and r_regs[0]:
                    l_r = (
                        l_r
                        + 0.4 * jt_train.driver_disentanglement_loss(r_out["driver_maps"], r_drv)
                        + 0.2 * F.mse_loss(r_out["dens_pred"], r_dens)
                    )
                loss = loss + 0.5 * l_r
                loss_replay_val = float(l_r.detach().cpu().item())

            loss.backward()
            optimizer.step()

            loss_val = float(loss.detach().cpu().item())
            entry = {
                "step": step,
                "kind": kind,
                "loss": round(loss_val, 6),
                "loss_sal": round(float(loss_sal.detach().cpu().item()), 6),
                "loss_cf": round(float(loss_cf.detach().cpu().item()), 6),
                "loss_replay": round(loss_replay_val, 6),
                "render_ms": round(ms_a + ms_b, 2),
            }
            history.append(entry)
            if loss_val <= best_loss:
                best_loss = loss_val
                torch.save(
                    {"model": model.state_dict(), "step": step, "loss": best_loss},
                    str(best_path),
                )
            print(
                f"[stream {step:03d}/{steps:03d}] kind={kind:<18} "
                f"loss={loss_val:.4f} cf={entry['loss_cf']:.4f} render_ms={entry['render_ms']:.1f}"
            )

    if best_path.exists():
        ckpt = torch.load(str(best_path), map_location="cpu")
        model.load_state_dict(ckpt["model"], strict=True)
    _export_onnx_v2(model, onnx_path, torch)

    summary = {
        "steps": steps,
        "render_mode": args.render_mode,
        "render_quality": args.render_quality,
        "resolution": int(args.resolution),
        "best_loss": round(best_loss, 6) if best_loss < float("inf") else None,
        "best_checkpoint": str(best_path),
        "onnx_path": str(onnx_path),
        "history": history,
    }
    metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_stage4_benchmark(
    ude_bin: Path,
    runs: int = 4,
    json_out: Path | None = None,
) -> list[dict[str, Any]]:
    """Benchmark all Stage 4 multi-archetype worlds across object counts and resolutions."""
    rows: list[dict[str, Any]] = []
    profiles: tuple[tuple[str, str], ...] = (("raytrace", "draft"), ("pathtrace", "draft"))
    header = (
        f"{'archetype':<20} {'objs':>4} {'tex':>3} {'mode/quality':<16} {'res':>4} "
        f"{'mean_ms':>8} {'median_ms':>9} {'min_ms':>8} {'max_ms':>8}"
    )
    print(header)
    print("-" * len(header))

    with tempfile.TemporaryDirectory(prefix="jiangtun_s4_bench_") as tex_tmp, UdeStreamRenderer(ude_bin) as renderer:
        for arch in STAGE4_ARCHETYPES:
            for res in BENCHMARK_RESOLUTIONS:
                for mode, quality in profiles:
                    spec = build_archetype_scene(
                        arch,
                        texture_dir=tex_tmp,
                        size=res,
                        mode=mode,
                        quality=quality,
                        seed=42,
                    )
                    timings: list[float] = []
                    for _ in range(runs):
                        _, elapsed_ms = renderer.render_scene(spec)
                        timings.append(elapsed_ms)
                    row = {
                        "archetype": arch,
                        "objs": int(spec["meta"]["object_count"]),
                        "tex": int(spec["meta"]["material_graph_count"]),
                        "mode": mode,
                        "quality": quality,
                        "res": res,
                        "runs": runs,
                        "mean_ms": round(statistics.mean(timings), 2),
                        "median_ms": round(statistics.median(timings), 2),
                        "min_ms": round(min(timings), 2),
                        "max_ms": round(max(timings), 2),
                    }
                    rows.append(row)
                    print(
                        f"{arch:<20} {row['objs']:>4} {row['tex']:>3} "
                        f"{mode + '/' + quality:<16} {res:>4} "
                        f"{row['mean_ms']:>8.2f} {row['median_ms']:>9.2f} "
                        f"{row['min_ms']:>8.2f} {row['max_ms']:>8.2f}"
                    )

    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return rows


def render_stage4_previews(
    ude_bin: Path,
    out_dir: Path,
    tile: int = 400,
    mode: str = "raytrace",
    quality: str = "draft",
) -> list[Path]:
    """Render contact sheets for all 3 Stage 4 archetypes cycling across moods."""
    from PIL import Image, ImageDraw

    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    layouts = {
        "cozy_studio_room": (4, 2, "cozy_studio_room_8views.png"),
        "gallery_exhibition": (3, 2, "gallery_exhibition_6views.png"),
        "night_street_kiosk": (3, 2, "night_street_kiosk_6views.png"),
    }

    with tempfile.TemporaryDirectory(prefix="jiangtun_s4_prev_") as tex_tmp, UdeStreamRenderer(ude_bin) as renderer:
        for arch in STAGE4_ARCHETYPES:
            cols, rows, filename = layouts[arch]
            cameras = list(ARCHETYPE_CAMERAS[arch].keys())
            moods = list(ARCHETYPE_MOODS[arch].keys())
            label_h = 26
            sheet = Image.new("RGB", (cols * tile, rows * (tile + label_h)), (16, 18, 24))
            draw = ImageDraw.Draw(sheet)

            for idx, cam in enumerate(cameras[: cols * rows]):
                mood = moods[idx % len(moods)]
                spec = build_archetype_scene(
                    arch,
                    camera_preset=cam,
                    mood=mood,
                    texture_dir=tex_tmp,
                    size=tile,
                    mode=mode,
                    quality=quality,
                    seed=42,
                )
                rgb, elapsed_ms = renderer.render_scene(spec)
                tile_img = Image.fromarray(rgb, mode="RGB")
                if tile_img.size != (tile, tile):
                    tile_img = tile_img.resize((tile, tile), Image.BILINEAR)
                c = idx % cols
                r = idx // cols
                ox = c * tile
                oy = r * (tile + label_h)
                sheet.paste(tile_img, (ox, oy))
                draw.rectangle([ox, oy + tile, ox + tile, oy + tile + label_h], fill=(22, 26, 34))
                top1 = spec["gt"].get("expected_first") or "none"
                draw.text(
                    (ox + 6, oy + tile + 6),
                    f"{cam} | {mood} | top1:{top1} ({elapsed_ms:.0f}ms)",
                    fill=(224, 230, 240),
                )

            out_path = out_dir / filename
            sheet.save(out_path)
            written.append(out_path)
            print(f"Wrote Stage 4 preview: {out_path}")

    return written


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Zero-disk persistent UDE 3D benchmark, preview sheet, and live stream trainer"
    )
    parser.add_argument("--ude-bin", type=str, default=None, help="Path to ude executable (or UDE_BIN env)")
    parser.add_argument("--benchmark-3d", action="store_true", help="Run 3D render benchmark matrix")
    parser.add_argument("--stage4-benchmark", action="store_true", help="Run Stage 4 multi-archetype stress benchmark")
    parser.add_argument("--stage4-preview-dir", type=str, default=None, help="Output directory for Stage 4 contact sheets")
    parser.add_argument("--stage4-ratio", type=float, default=0.0, help="Fraction of stream steps sampled from Stage 4")
    parser.add_argument("--stage4-archetypes", type=str, default="all", help="Comma-separated Stage 4 archetypes or 'all'")
    parser.add_argument("--json-out", type=str, default=None, help="Optional JSON output path for benchmark results")
    parser.add_argument("--preview-sheet", type=str, default=None, help="Output path for 4x4 preview sheet PNG")
    parser.add_argument("--stream-steps", type=int, default=0, help="Number of live zero-disk training steps")
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint path to resume from")
    parser.add_argument("--replay-jsonl", type=str, default=None, help="Optional replay JSONL dataset path")
    parser.add_argument("--output-dir", type=str, default="out/jiangtun_stream", help="Output directory for stream training")
    parser.add_argument("--render-mode", type=str, default="raster", choices=("raster", "raytrace", "pathtrace"))
    parser.add_argument("--render-quality", type=str, default="draft", choices=("draft", "preview", "hero", "custom"))
    parser.add_argument("--resolution", type=int, default=256, help="Render resolution for stream training")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate for stream training")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    did_work = bool(
        args.benchmark_3d
        or args.stage4_benchmark
        or args.stage4_preview_dir
        or args.preview_sheet
        or args.stream_steps > 0
    )
    if not did_work:
        parser.error(
            "Specify at least one of --benchmark-3d, --stage4-benchmark, "
            "--stage4-preview-dir, --preview-sheet, or --stream-steps <N>"
        )

    ude_bin = resolve_ude_bin(args.ude_bin)

    if args.benchmark_3d:
        json_out = Path(args.json_out) if args.json_out else None
        run_benchmark_3d(ude_bin=ude_bin, runs=BENCHMARK_RUNS, json_out=json_out)

    if args.stage4_benchmark:
        json_out = Path(args.json_out) if args.json_out else None
        run_stage4_benchmark(ude_bin=ude_bin, runs=4, json_out=json_out)

    if args.stage4_preview_dir:
        render_stage4_previews(
            ude_bin=ude_bin,
            out_dir=Path(args.stage4_preview_dir),
            tile=400,
            mode=args.render_mode if args.render_mode != "raster" else "raytrace",
            quality=args.render_quality,
        )

    if args.preview_sheet:
        sheet_path = render_preview_sheet(
            ude_bin=ude_bin,
            out_path=Path(args.preview_sheet),
            tile=320,
            mode=args.render_mode,
            quality=args.render_quality,
        )
        print(f"Wrote preview sheet: {sheet_path}")

    if args.stream_steps > 0:
        run_stream_training(args, ude_bin=ude_bin)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

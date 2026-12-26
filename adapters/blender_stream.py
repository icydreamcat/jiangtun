#!/usr/bin/env python3
"""Host-side zero-disk Blender Cycles OptiX streaming bridge for Jiangtun.

Pure-Python helpers are importable without ``bpy`` or ``torch``.
All local asset/Blender paths are passed via CLI flags or env vars (zero
hardcoded Windows paths in this module).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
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

from adapters.studio_textures import _load_cjk_pil_font  # noqa: E402

IMAGE_EXTS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".tif", ".tiff", ".tga", ".exr", ".webp"})
WORKER_SCRIPT: Path = _REPO_ROOT / "adapters" / "blender_worker.py"

WORLD_POSTER_COPY: dict[str, tuple[str, str, str]] = {
    "machinery_foundry": ("重工纪元", "INDUSTRIAL FOUNDRY · 2026", "#FF8A2B"),
    "gaea_bamboo_sanctuary": ("竹构光境", "BAMBOO SANCTUARY · 2026", "#4ECDC4"),
    "shangrila_mist_temple": ("云顶古刹", "MIST TEMPLE ARCHIVE", "#E8B04B"),
    "supercar_studio": ("极速流线", "CONCEPT COUPE · EDITION 04", "#FF3B30"),
}


def resolve_blender_bin(blender_bin: str | None = None) -> Path:
    """Resolve ``blender`` executable from CLI arg, ``BLENDER_BIN`` env, or ``PATH``."""
    candidate = blender_bin or os.environ.get("BLENDER_BIN") or "blender"
    p = Path(candidate)
    if p.is_file():
        return p
    found = shutil.which(candidate)
    if found:
        return Path(found)
    raise FileNotFoundError(f"Blender executable not found: {candidate}")


def discover_texture_index(roots: list[str | Path]) -> dict[str, Path]:
    """Recursively index image texture files by lowercase basename."""
    index: dict[str, Path] = {}
    for root in roots:
        rp = Path(root)
        if not rp.exists():
            continue
        for dirpath, _dirnames, filenames in os.walk(rp):
            for fname in filenames:
                if Path(fname).suffix.lower() in IMAGE_EXTS:
                    key = fname.lower()
                    if key not in index:
                        index[key] = Path(dirpath) / fname
    return index


def load_worlds_config(config_path: str | Path) -> dict[str, dict[str, Any]]:
    """Load and validate a runtime KitBash3D worlds configuration JSON."""
    data = json.loads(Path(config_path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not data:
        raise ValueError("worlds config must be a non-empty JSON object")
    for name, cfg in data.items():
        if not isinstance(cfg, dict) or "asset_path" not in cfg:
            raise ValueError(f"world '{name}' missing required 'asset_path'")
    return data


def apply_cn_poster_overlay(
    rgb: np.ndarray,
    title: str,
    subtitle: str,
    accent_hex: str = "#00E5FF",
    badge: str = "OPTIX",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Overlay crisp editorial Chinese typography onto a Cycles OptiX RGB plate.

    Returns ``(composited_rgb_uint8, headline_region_gt)`` with normalized
    ``[u0, v0, u1, v1]`` bbox coordinates.
    """
    h, w = rgb.shape[:2]
    img = Image.fromarray(rgb.astype(np.uint8), mode="RGB").convert("RGBA")
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    s = accent_hex.strip().lstrip("#")
    accent = (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16), 255)

    # Subtle bottom gradient strip for contrast without hiding the 3D scene
    grad_top = int(h * 0.64)
    for y in range(grad_top, h):
        t = (y - grad_top) / max(1, h - grad_top)
        alpha = int(165 * (t ** 1.3))
        draw.line([(0, y), (w, y)], fill=(8, 10, 14, alpha))

    pad_x = max(12, int(w * 0.055))
    title_size = max(20, int(h * 0.115))
    sub_size = max(10, int(h * 0.036))
    f_title = _load_cjk_pil_font(title_size, bold=True)
    f_sub = _load_cjk_pil_font(sub_size, bold=False)

    # Top-left minimal badge + hairline rule
    bx0, by0 = pad_x, max(10, int(h * 0.05))
    bw, bh = max(44, int(w * 0.18)), max(16, int(h * 0.055))
    draw.rectangle([bx0, by0, bx0 + bw, by0 + bh], fill=accent)
    draw.text((bx0 + 6, by0 + max(1, (bh - sub_size) // 2 - 1)), badge, fill=(10, 12, 16, 255), font=f_sub)
    draw.line([(bx0 + bw + 8, by0 + bh // 2), (w - pad_x, by0 + bh // 2)], fill=(255, 255, 255, 90), width=1)

    # Bottom-left editorial Chinese headline + subtitle
    title_y = int(h * 0.77)
    sub_y = int(h * 0.90)
    draw.rectangle([pad_x, title_y + 4, pad_x + 4, title_y + title_size + 4], fill=accent)
    draw.text((pad_x + 12, title_y), title, fill=(248, 250, 252, 255), font=f_title)
    draw.text((pad_x + 12, sub_y), subtitle, fill=(210, 218, 228, 235), font=f_sub)

    comp = Image.alpha_composite(img, overlay).convert("RGB")
    u0 = round(pad_x / w, 4)
    v0 = round(max(0.0, (title_y - 4) / h), 4)
    u1 = round(min(1.0, (pad_x + 12 + min(w - pad_x * 2, title_size * len(title) * 1.05)) / w), 4)
    v1 = round(min(1.0, (sub_y + sub_size + 6) / h), 4)
    region = {
        "id": "cn_poster_headline",
        "role": "headline",
        "bbox": [u0, v0, u1, v1],
        "depth": 0.1,
        "score": 9.9,
        "driver": "C",
        "rank": 1,
    }
    return np.asarray(comp, dtype=np.uint8), region


class BlenderStreamRenderer:
    """Persistent headless Blender 5.x Cycles OptiX zero-disk renderer."""

    def __init__(self, blender_bin: str | Path, worker_script: Path = WORKER_SCRIPT) -> None:
        self.blender_bin = Path(blender_bin)
        self.worker_script = Path(worker_script)
        self._proc: subprocess.Popen[str] | None = None
        self._tmpdir: tempfile.TemporaryDirectory[str] | None = None
        self._frame_path: Path | None = None

    def __enter__(self) -> "BlenderStreamRenderer":
        self._tmpdir = tempfile.TemporaryDirectory(prefix="jiangtun_blender_")
        self._frame_path = Path(self._tmpdir.name) / "live_blender.png"
        env = dict(os.environ)
        env["PYTHONUTF8"] = "1"
        self._proc = subprocess.Popen(
            [str(self.blender_bin), "-b", "--python-exit-code", "1", "--python", str(self.worker_script)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
        )
        assert self._proc.stdout is not None
        while True:
            line = self._proc.stdout.readline()
            if not line:
                err = self._proc.stderr.read() if self._proc.stderr else ""
                raise RuntimeError(f"Blender worker exited before READY: {err.strip()[-800:]}")
            line = line.strip()
            if line.startswith("{"):
                msg = json.loads(line)
                if msg.get("event") == "READY":
                    break
        return self

    def _send(self, payload: dict[str, Any]) -> dict[str, Any]:
        assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
        self._proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self._proc.stdin.flush()
        while True:
            line = self._proc.stdout.readline()
            if not line:
                err = self._proc.stderr.read() if self._proc.stderr else ""
                raise RuntimeError(f"Blender worker closed stdout: {err.strip()[-800:]}")
            line = line.strip()
            if line.startswith("{"):
                res = json.loads(line)
                if not res.get("ok", True):
                    raise RuntimeError(f"Blender worker error: {res.get('error')}")
                return res

    def load_world(self, world_name: str, cfg: dict[str, Any]) -> dict[str, Any]:
        return self._send({
            "cmd": "load_world",
            "world_name": world_name,
            "asset_path": cfg["asset_path"],
            "texture_roots": cfg.get("texture_roots", []),
        })

    def render_view(
        self,
        *,
        azimuth_deg: float = 25.0,
        elevation_deg: float = 16.0,
        distance_mult: float = 1.0,
        focal_mm: float = 35.0,
        mood: str = "golden_sun",
        samples: int = 16,
        resolution: int = 256,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        assert self._frame_path is not None
        res = self._send({
            "cmd": "render_view",
            "azimuth_deg": azimuth_deg,
            "elevation_deg": elevation_deg,
            "distance_mult": distance_mult,
            "focal_mm": focal_mm,
            "mood": mood,
            "samples": samples,
            "resolution": resolution,
            "out_path": str(self._frame_path),
        })
        with Image.open(self._frame_path) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8).copy()
        return rgb, res

    def close(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.poll() is None and self._proc.stdin is not None:
                    self._proc.stdin.write('{"cmd":"quit"}\n')
                    self._proc.stdin.flush()
                    self._proc.wait(timeout=5)
            except Exception:
                self._proc.kill()
            finally:
                self._proc = None
        if self._tmpdir is not None:
            self._tmpdir.cleanup()
            self._tmpdir = None
            self._frame_path = None

    def __exit__(self, *_exc: object) -> None:
        self.close()


# ---------------------------------------------------------------------------
# CLI modes: benchmark, showcase, live zero-disk OptiX stream training
# ---------------------------------------------------------------------------


def run_benchmark(blender_bin: Path, worlds: dict[str, dict[str, Any]], resolution: int = 256) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    print(f"{'world':<24} {'samples':>7} {'res':>4} {'load_ms':>8} {'median_ms':>9} {'tex_ok':>6} {'tex_fix':>7} {'miss':>5}")
    print("-" * 80)
    with BlenderStreamRenderer(blender_bin) as r:
        for name, cfg in worlds.items():
            info = r.load_world(name, cfg)
            tex = info["textures"]
            for smp in (12, 16):
                timings: list[float] = []
                for idx in range(3):
                    _, res = r.render_view(
                        azimuth_deg=20.0 + idx * 35.0,
                        elevation_deg=15.0,
                        mood="cyber_neon_studio" if name == "supercar_studio" else "golden_sun",
                        samples=smp,
                        resolution=resolution,
                    )
                    timings.append(float(res["render_ms"]))
                row = {
                    "world": name,
                    "samples": smp,
                    "res": resolution,
                    "load_ms": info["load_ms"],
                    "median_ms": round(statistics.median(timings), 1),
                    "gpu": info["gpu"],
                    "textures": tex,
                }
                rows.append(row)
                print(
                    f"{name:<24} {smp:>7} {resolution:>4} {info['load_ms']:>8.1f} "
                    f"{row['median_ms']:>9.1f} {tex['ok']:>6} {tex['remapped']:>7} {tex['missing']:>5}"
                )
    return rows


def render_showcase(
    blender_bin: Path,
    worlds: dict[str, dict[str, Any]],
    out_path: Path,
    tile: int = 440,
    samples: int = 24,
) -> Path:
    names = list(worlds.keys())[:4]
    cols, rows = len(names), 2
    label_h = 26
    sheet = Image.new("RGB", (cols * tile, rows * (tile + label_h)), (14, 16, 22))
    draw = ImageDraw.Draw(sheet)

    mood_pairs = {
        "machinery_foundry": [("golden_sun", 28.0, 11.0, False), ("cyber_neon_studio", -38.0, 8.0, True)],
        "gaea_bamboo_sanctuary": [("golden_sun", 22.0, 9.0, False), ("overcast_editorial", -28.0, 11.0, False)],
        "shangrila_mist_temple": [("golden_sun", 18.0, 9.0, False), ("chiaroscuro_rim", -32.0, 10.0, False)],
        "supercar_studio": [("cyber_neon_studio", -35.0, 10.0, False), ("chiaroscuro_rim", 38.0, 11.0, True)],
    }

    with BlenderStreamRenderer(blender_bin) as r:
        for c, name in enumerate(names):
            info = r.load_world(name, worlds[name])
            print(f"[showcase] loaded {name} in {info['load_ms']:.0f}ms tex={info['textures']}")
            shots = mood_pairs.get(name, [("golden_sun", 25.0, 10.0, False), ("cyber_neon_studio", -35.0, 9.0, True)])
            for row_idx, (mood, az, el, with_poster) in enumerate(shots):
                rgb, res = r.render_view(
                    azimuth_deg=az,
                    elevation_deg=el,
                    distance_mult=0.88 if row_idx == 1 else 0.92,
                    focal_mm=38.0 if row_idx == 1 else 35.0,
                    mood=mood,
                    samples=samples,
                    resolution=tile,
                )
                label = f"{name} | {mood} ({res['render_ms']:.0f}ms)"
                if with_poster:
                    title, sub, acc = WORLD_POSTER_COPY.get(name, ("光影档案", "OPTIX ARCHIVE", "#00E5FF"))
                    rgb, _ = apply_cn_poster_overlay(rgb, title, sub, acc)
                    label = f"{name} + CN_POSTER | {mood} ({res['render_ms']:.0f}ms)"
                ox, oy = c * tile, row_idx * (tile + label_h)
                sheet.paste(Image.fromarray(rgb, "RGB"), (ox, oy))
                draw.rectangle([ox, oy + tile, ox + tile, oy + tile + label_h], fill=(20, 24, 32))
                draw.text((ox + 6, oy + tile + 6), label, fill=(226, 232, 242))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)
    return out_path


def run_optix_stream_training(args: argparse.Namespace, blender_bin: Path, worlds: dict[str, dict[str, Any]]) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from jiangtun import train as jt_train
    from jiangtun.streaming_bench import _export_onnx_v2, _rgb_uint8_to_tensor

    rng = random.Random(int(args.seed))
    torch.manual_seed(int(args.seed))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = jt_train.build_model().to(device)
    if args.resume and Path(args.resume).is_file():
        ckpt = torch.load(str(args.resume), map_location=device)
        state = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
        model.load_state_dict(state, strict=False)

    replay_records: list[dict[str, Any]] = []
    replay_root = Path(".")
    if args.replay_jsonl:
        r_path = Path(args.replay_jsonl)
        replay_root = r_path.parent
        replay_records = jt_train.load_jsonl(r_path)
        for rec in replay_records:
            rec.setdefault("_base_dir", str(replay_root))

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_path = out_dir / "best.pt"
    onnx_path = out_dir / "jiangtun-v2-optix.onnx"
    metrics_path = out_dir / "metrics.json"

    optimizer = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=1e-4)
    moods = ("golden_sun", "cyber_neon_studio", "overcast_editorial", "chiaroscuro_rim")
    world_names = list(worlds.keys())
    steps = int(args.stream_steps)
    per_world = max(1, steps // max(1, len(world_names)))
    history: list[dict[str, Any]] = []
    best_loss = float("inf")

    with BlenderStreamRenderer(blender_bin) as renderer:
        current_world: str | None = None
        for step in range(1, steps + 1):
            target_world = world_names[min(len(world_names) - 1, (step - 1) // per_world)]
            if target_world != current_world:
                info = renderer.load_world(target_world, worlds[target_world])
                current_world = target_world
                print(f"[optix] loaded world={target_world} load_ms={info['load_ms']:.0f} tex={info['textures']}")

            mood = rng.choice(moods)
            az = rng.uniform(-75.0, 75.0)
            el = rng.uniform(10.0, 32.0)
            rgb_np, res = renderer.render_view(
                azimuth_deg=az,
                elevation_deg=el,
                distance_mult=rng.uniform(0.85, 1.25),
                focal_mm=rng.uniform(28.0, 50.0),
                mood=mood,
                samples=int(args.samples),
                resolution=int(args.resolution),
            )
            regions_gt = list(res["regions_gt"])
            if rng.random() < float(args.poster_overlay_prob):
                title, sub, acc = WORLD_POSTER_COPY.get(target_world, ("光影档案", "OPTIX ARCHIVE", "#00E5FF"))
                rgb_np, headline_reg = apply_cn_poster_overlay(rgb_np, title, sub, acc)
                regions_gt.insert(0, headline_reg)

            # Convert xyxy bboxes to xywh for rasterize_targets
            synth_regions = [
                {
                    "id": reg["id"],
                    "bbox": [reg["bbox"][0], reg["bbox"][1], reg["bbox"][2] - reg["bbox"][0], reg["bbox"][3] - reg["bbox"][1]],
                    "rank": reg.get("rank", i + 1) - 1,
                    "driver": reg.get("driver", "L"),
                }
                for i, reg in enumerate(regions_gt)
                if reg["bbox"][2] > reg["bbox"][0] and reg["bbox"][3] > reg["bbox"][1]
            ]
            spec = {
                "regions_gt": synth_regions,
                "gt": {
                    "expected_first": synth_regions[0]["id"] if synth_regions else None,
                    "expected_order": [r["id"] for r in synth_regions],
                    "expected_driver": synth_regions[0]["driver"] if synth_regions else "L",
                },
            }

            rgb_t = _rgb_uint8_to_tensor(rgb_np, torch, device)
            tgt = jt_train.rasterize_targets(spec, grid=32)
            sal_t = torch.from_numpy(tgt["target_sal"][np.newaxis, :, :]).to(device)
            drv_t = torch.from_numpy(tgt["target_driver_mask"][np.newaxis, :, :, :]).to(device)

            model.train()
            optimizer.zero_grad(set_to_none=True)
            out = model(rgb_t)
            loss_sal = jt_train.kl_cc_loss(out["sal_logits"], sal_t)
            loss_drv = jt_train.driver_disentanglement_loss(out["driver_maps"], drv_t)
            loss_rank = jt_train.pairwise_region_ranking_loss(out["sal_probs"], [tgt["regions_gt"]])
            loss = loss_sal + 0.35 * loss_drv + 0.35 * loss_rank

            replay_val = 0.0
            if replay_records:
                sample = [replay_records[rng.randrange(len(replay_records))]]
                r_rgb, r_sal, r_drv, r_dens, r_regs = jt_train._load_batch_tensors(sample, replay_root, torch, device)
                r_out = model(r_rgb)
                l_r = jt_train.kl_cc_loss(r_out["sal_logits"], r_sal)
                if r_regs and r_regs[0]:
                    l_r = l_r + 0.4 * jt_train.driver_disentanglement_loss(r_out["driver_maps"], r_drv) + 0.2 * F.mse_loss(r_out["dens_pred"], r_dens)
                loss = loss + 0.6 * l_r
                replay_val = float(l_r.detach().cpu().item())

            loss.backward()
            optimizer.step()
            lval = float(loss.detach().cpu().item())
            if lval <= best_loss:
                best_loss = lval
                torch.save({"model": model.state_dict(), "step": step, "loss": best_loss}, str(best_path))
            entry = {
                "step": step,
                "world": target_world,
                "mood": mood,
                "loss": round(lval, 4),
                "replay": round(replay_val, 4),
                "render_ms": res["render_ms"],
            }
            history.append(entry)
            print(f"[optix {step:03d}/{steps:03d}] {target_world:<22} mood={mood:<18} loss={lval:.4f} render_ms={res['render_ms']:.1f}")

    if best_path.exists():
        ckpt = torch.load(str(best_path), map_location="cpu")
        model.load_state_dict(ckpt["model"], strict=True)
    _export_onnx_v2(model, onnx_path, torch)
    summary = {"steps": steps, "best_loss": round(best_loss, 6), "onnx_path": str(onnx_path), "history": history}
    metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def render_assembled_showcase(
    blender_bin: Path,
    manifest_path: Path,
    out_path: Path,
    tile: int = 420,
    samples: int = 24,
) -> Path:
    """Render a 3x4 contact sheet of pre-assembled multi-asset KitBash3D worlds."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    world_items = list(manifest.items())
    cols = max(len(w.get("cameras", [])) for _, w in world_items) if world_items else 4
    rows = len(world_items)
    label_h = 26
    sheet = Image.new("RGB", (cols * tile, rows * (tile + label_h)), (12, 14, 20))
    draw = ImageDraw.Draw(sheet)

    with BlenderStreamRenderer(blender_bin) as r:
        for row_idx, (wname, wcfg) in enumerate(world_items):
            info = r._send({
                "cmd": "load_world",
                "world_name": wname,
                "asset_path": wcfg["blend_path"],
                "assembled": True,
                "texture_roots": [],
            })
            print(f"[assembled] loaded {wname} in {info['load_ms']:.0f}ms tex={info['textures']}")
            for col_idx, cam in enumerate(wcfg.get("cameras", [])[:cols]):
                res = r._send({
                    "cmd": "render_view",
                    "camera_pos": cam["position"],
                    "camera_target": cam["target"],
                    "focal_mm": cam.get("focal_mm", 30.0),
                    "mood": cam.get("mood", "assembled"),
                    "samples": samples,
                    "resolution": tile,
                    "out_path": str(r._frame_path),
                })
                with Image.open(r._frame_path) as im:
                    rgb = np.asarray(im.convert("RGB"), dtype=np.uint8).copy()
                label = f"{wname} | {cam['name']} ({res['render_ms']:.0f}ms)"
                if cam.get("poster"):
                    title, sub, acc = cam["poster"]
                    rgb, _ = apply_cn_poster_overlay(rgb, title, sub, acc)
                    label = f"{wname} | {cam['name']} + CN ({res['render_ms']:.0f}ms)"
                ox, oy = col_idx * tile, row_idx * (tile + label_h)
                sheet.paste(Image.fromarray(rgb, "RGB"), (ox, oy))
                draw.rectangle([ox, oy + tile, ox + tile, oy + tile + label_h], fill=(20, 24, 32))
                draw.text((ox + 6, oy + tile + 6), label, fill=(226, 232, 242))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)
    return out_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Zero-disk Blender Cycles OptiX KitBash3D bridge")
    parser.add_argument("--blender-bin", type=str, default=None)
    parser.add_argument("--worlds-json", type=str, default=None)
    parser.add_argument("--assembled-manifest", type=str, default=None)
    parser.add_argument("--assembled-showcase", type=str, default=None)
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--showcase", type=str, default=None)
    parser.add_argument("--stream-steps", type=int, default=0)
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--samples", type=int, default=12)
    parser.add_argument("--poster-overlay-prob", type=float, default=0.35)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--replay-jsonl", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default="out/jiangtun_optix")
    parser.add_argument("--lr", type=float, default=8e-5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    blender_bin = resolve_blender_bin(args.blender_bin)

    if args.assembled_showcase and args.assembled_manifest:
        out = render_assembled_showcase(
            blender_bin,
            Path(args.assembled_manifest),
            Path(args.assembled_showcase),
            tile=420,
            samples=max(16, args.samples),
        )
        print(f"Wrote assembled showcase: {out}")
        return 0

    if not args.worlds_json:
        parser.error("--worlds-json is required unless using --assembled-manifest/--assembled-showcase")
    worlds = load_worlds_config(args.worlds_json)

    if args.benchmark:
        run_benchmark(blender_bin, worlds, resolution=args.resolution)
    if args.showcase:
        out = render_showcase(blender_bin, worlds, Path(args.showcase), tile=440, samples=max(16, args.samples))
        print(f"Wrote Blender showcase: {out}")
    if args.stream_steps > 0:
        run_optix_stream_training(args, blender_bin, worlds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

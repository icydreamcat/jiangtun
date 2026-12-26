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
    "shangrila_mountain_citadel": ("云顶古刹", "SHANGRILA CITADEL · 2026", "#E8B04B"),
    "gaea_canal_village": ("竹构水乡", "GAEA CANAL VILLAGE · 2026", "#4ECDC4"),
    "cyber_garage_bay": ("赛博机库", "CYBER GARAGE BAY · 2026", "#FF8A2B"),
    "neo_shanghai_megacity": ("新上海苍穹", "NEO SHANGHAI MEGACITY", "#00E5FF"),
    "secret_lab_brutalist_bunker": ("秘密研究坞", "SECRET LAB BUNKER · 05", "#00E5FF"),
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


COLOR_GRADES: tuple[str, ...] = (
    "neutral",
    "warm_cinema",
    "teal_orange",
    "fade_pastel",
    "chiaroscuro",
    "muted_film",
)

DIEGETIC_SIGN_KINDS: tuple[str, ...] = (
    "cn_wayfinding_sign",
    "icon_badge_panel",
    "vertical_neon_banner",
    "editorial_spec_card",
)


def apply_color_grade(rgb: np.ndarray, grade_name: str) -> np.ndarray:
    """Apply a pure-NumPy correlated color grade preserving ``(H, W, 3)`` ``uint8``."""
    if grade_name == "neutral":
        return rgb.astype(np.uint8, copy=True)
    f = rgb.astype(np.float32) / 255.0
    luma = (0.2126 * f[..., 0] + 0.7152 * f[..., 1] + 0.0722 * f[..., 2])[..., None]
    if grade_name == "warm_cinema":
        f = np.stack([f[..., 0] * 1.12 + 0.02, f[..., 1] * 1.01, f[..., 2] * 0.86], axis=-1)
    elif grade_name == "teal_orange":
        shadows = np.clip(1.0 - luma, 0.0, 1.0)
        highs = np.clip(luma, 0.0, 1.0)
        f = f + shadows * np.array([-0.04, 0.03, 0.09], dtype=np.float32) + highs * np.array([0.09, 0.02, -0.06], dtype=np.float32)
    elif grade_name == "fade_pastel":
        f = 0.08 + f * 0.82
        luma2 = (0.2126 * f[..., 0] + 0.7152 * f[..., 1] + 0.0722 * f[..., 2])[..., None]
        f = luma2 + (f - luma2) * 0.72
    elif grade_name == "chiaroscuro":
        f = np.clip((f - 0.5) * 1.38 + 0.48, 0.0, 1.0)
    elif grade_name == "muted_film":
        f = luma + (f - luma) * 0.55
        f = np.clip(f * 0.96 + 0.03, 0.0, 1.0)
    else:
        raise ValueError(f"Unknown color grade: {grade_name}")
    return np.clip(f * 255.0, 0.0, 255.0).astype(np.uint8)


def generate_diegetic_sign_texture(
    out_path: str | Path,
    kind: str,
    rng: random.Random,
) -> Path:
    """Generate a crisp 2D graphic signboard / icon texture for 3D in-scene embedding."""
    if kind not in DIEGETIC_SIGN_KINDS:
        raise ValueError(f"Unknown diegetic sign kind: {kind}")
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    palettes = [
        ((16, 20, 28), (0, 229, 255), (248, 250, 252)),
        ((24, 18, 20), (255, 138, 43), (255, 248, 236)),
        ((18, 26, 24), (78, 205, 196), (242, 248, 246)),
        ((28, 16, 26), (255, 59, 132), (255, 244, 250)),
        ((242, 240, 234), (214, 58, 47), (22, 24, 30)),
    ]
    bg, acc, fg = rng.choice(palettes)
    f_xl = _load_cjk_pil_font(42, bold=True)
    f_lg = _load_cjk_pil_font(30, bold=True)
    f_md = _load_cjk_pil_font(22, bold=True)
    f_sm = _load_cjk_pil_font(15, bold=False)

    if kind == "cn_wayfinding_sign":
        img = Image.new("RGB", (320, 180), bg)
        d = ImageDraw.Draw(img)
        d.rectangle([0, 0, 16, 180], fill=acc)
        num = f"0{rng.randint(1, 8)}"
        label = rng.choice(["云顶展区", "竹构茶社", "极速工坊", "光影走廊", "观景平台", "维修通道"])
        arrow = rng.choice(["→", "↑", "←", "↗"])
        d.rectangle([28, 22, 86, 60], fill=acc)
        d.text((38, 26), num, fill=bg, font=f_md)
        d.text((28, 76), f"{label} {arrow}", fill=fg, font=f_lg)
        d.line([(28, 132), (296, 132)], fill=acc, width=2)
        d.text((28, 144), "UDE WAYFINDING · LIVE", fill=fg, font=f_sm)
    elif kind == "icon_badge_panel":
        img = Image.new("RGB", (240, 240), bg)
        d = ImageDraw.Draw(img)
        d.rectangle([10, 10, 230, 230], outline=acc, width=5)
        glyph = rng.choice(["triangle", "play", "target", "star"])
        if glyph == "triangle":
            d.polygon([(120, 38), (186, 148), (54, 148)], outline=acc, width=7)
            d.rectangle([114, 78, 126, 116], fill=fg)
            d.ellipse([114, 124, 126, 136], fill=fg)
        elif glyph == "play":
            d.ellipse([54, 34, 186, 166], outline=acc, width=6)
            d.polygon([(102, 68), (158, 100), (102, 132)], fill=fg)
        elif glyph == "target":
            d.ellipse([56, 36, 184, 164], outline=acc, width=6)
            d.ellipse([86, 66, 154, 134], outline=fg, width=4)
            d.ellipse([108, 88, 132, 112], fill=acc)
        else:
            d.line([(120, 36), (120, 164)], fill=acc, width=7)
            d.line([(56, 100), (184, 100)], fill=acc, width=7)
            d.ellipse([98, 78, 142, 122], fill=fg)
        tag = rng.choice(["核心焦点", "高光区", "24H 开放", "安全通道"])
        d.text((54, 178), tag, fill=fg, font=f_lg)
    elif kind == "vertical_neon_banner":
        img = Image.new("RGB", (180, 340), bg)
        d = ImageDraw.Draw(img)
        d.rectangle([8, 8, 172, 332], outline=acc, width=6)
        text = rng.choice(["深夜工坊", "山顶茶寮", "水岸市集", "概念测试"])
        for i, ch in enumerate(text):
            d.text((66, 34 + i * 62), ch, fill=fg, font=f_xl)
        d.rectangle([30, 294, 150, 314], fill=acc)
    else:  # editorial_spec_card
        img = Image.new("RGB", (300, 190), bg)
        d = ImageDraw.Draw(img)
        d.rectangle([0, 0, 300, 42], fill=acc)
        title = rng.choice(["光影档案 04", "空间构图卡", "视觉测试标", "材质采样组"])
        d.text((16, 8), title, fill=bg, font=f_md)
        d.text((16, 58), f"ID // {rng.randint(100, 999)}", fill=fg, font=f_lg)
        d.text((16, 106), "CONTRAST · DEPTH · FLOW", fill=fg, font=f_sm)
        for bx in range(16, 200, 10):
            bw = 3 if (bx // 10) % 2 == 0 else 6
            d.rectangle([bx, 138, bx + bw, 172], fill=fg)

    img.save(p)
    return p


def _eval_model_on_jsonl(model: Any, ds_path: Path, torch: Any, device: Any) -> dict[str, float]:
    rows = [json.loads(l) for l in ds_path.read_text(encoding="utf-8").splitlines() if l.strip()]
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
    return {
        "n": n,
        "top1": round(top1_ok / denom, 3),
        "order": round(order_ok / denom, 3),
        "driver": round(driver_ok / denom, 3),
    }


def run_sequential_scene_training(
    args: argparse.Namespace,
    blender_bin: Path,
    manifest_path: Path,
) -> dict[str, Any]:
    """Train sequentially scene-by-scene with live light/color/camera/3D-signage mutations."""
    import torch
    import torch.nn.functional as F
    from jiangtun import train as jt_train
    from jiangtun.streaming_bench import _export_onnx_v2, _rgb_uint8_to_tensor

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rng = random.Random(int(args.seed))
    np.random.seed(int(args.seed))
    torch.manual_seed(int(args.seed))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = jt_train.build_model().to(device)
    if args.resume and Path(args.resume).is_file():
        ckpt = torch.load(str(args.resume), map_location=device)
        state = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
        model.load_state_dict(state, strict=False)

    replay_records: list[dict[str, Any]] = []
    replay_root = Path(".")
    if args.replay_jsonl and Path(args.replay_jsonl).is_file():
        r_path = Path(args.replay_jsonl)
        replay_root = r_path.parent
        replay_records = jt_train.load_jsonl(r_path)
        for rec in replay_records:
            rec.setdefault("_base_dir", str(replay_root))

    notan_records: list[dict[str, Any]] = []
    notan_root = Path(".")
    notan_arg = getattr(args, "replay_notan_jsonl", None)
    if notan_arg and Path(notan_arg).is_file():
        n_path = Path(notan_arg)
        notan_root = n_path.parent
        notan_records = jt_train.load_jsonl(n_path)
        for rec in notan_records:
            rec.setdefault("_base_dir", str(notan_root))

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    steps_per_scene = int(args.steps_per_scene)
    total_steps = max(1, steps_per_scene * len(manifest))
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_steps, eta_min=float(args.lr) * 0.15
    )
    audit_tiles: list[tuple[str, np.ndarray]] = []
    scene_reports: list[dict[str, Any]] = []
    history: list[dict[str, Any]] = []
    best_loss = float("inf")
    best_path = out_dir / "best.pt"
    onnx_path = out_dir / str(getattr(args, "onnx_name", "jiangtun-v3-scenes.onnx"))

    tint_palette = [
        (1.0, 0.84, 0.62),  # warm tungsten
        (0.66, 0.88, 1.0),  # cool overcast
        (0.25, 0.92, 1.0),  # cyber cyan
        (1.0, 0.42, 0.72),  # neon magenta
        (1.0, 0.95, 0.85),  # neutral daylight
    ]

    with tempfile.TemporaryDirectory(prefix="jiangtun_signs_") as sign_tmp, BlenderStreamRenderer(blender_bin) as renderer:
        for scene_name, wcfg in manifest.items():
            info = renderer._send({
                "cmd": "load_world",
                "world_name": scene_name,
                "asset_path": wcfg["blend_path"],
                "assembled": True,
                "regions_3d": wcfg.get("regions_3d", []),
                "texture_roots": [],
            })
            print(f"\n[seq] === Entering scene: {scene_name} (load={info['load_ms']:.0f}ms lights={info.get('base_light_count', 0)}) ===", flush=True)
            cams = list(wcfg.get("cameras") or [])
            audit_indices = {
                max(1, int(steps_per_scene * q))
                for q in (0.15, 0.42, 0.68, 0.94)
            }
            scene_losses: list[float] = []

            for local_step in range(1, steps_per_scene + 1):
                base_cam = rng.choice(cams)
                pos = [
                    float(base_cam["position"][0]) + rng.uniform(-1.6, 1.6),
                    float(base_cam["position"][1]) + rng.uniform(-1.6, 1.6),
                    max(0.65, float(base_cam["position"][2]) + rng.uniform(-0.8, 1.2)),
                ]
                tgt = [
                    float(base_cam["target"][0]) + rng.uniform(-1.2, 1.2),
                    float(base_cam["target"][1]) + rng.uniform(-1.2, 1.2),
                    max(0.4, float(base_cam["target"][2]) + rng.uniform(-0.8, 1.0)),
                ]
                focal_mm = max(20.0, min(52.0, float(base_cam.get("focal_mm", 30.0)) + rng.uniform(-4.5, 6.0)))
                lighting = {
                    "sun_elevation_deg": rng.uniform(6.0, 42.0),
                    "sun_rotation_deg": rng.uniform(0.0, 360.0),
                    "bg_strength": rng.uniform(0.18, 0.68),
                    "air_density": rng.uniform(1.0, 2.6),
                    "dust_density": rng.uniform(0.8, 3.2),
                    "light_energy_mult": rng.uniform(0.45, 2.1),
                    "light_tint_rgb": list(rng.choice(tint_palette)),
                    "light_tint_mix": rng.uniform(0.15, 0.65),
                    "exposure": rng.uniform(-0.55, 0.45),
                }

                injected_props: list[dict[str, Any]] = []
                if rng.random() < float(args.inject_3d_prob):
                    n_props = 2 if rng.random() < 0.4 else 1
                    for pi in range(n_props):
                        kind = rng.choice(DIEGETIC_SIGN_KINDS)
                        tex_file = Path(sign_tmp) / f"sign_{pi}.png"
                        generate_diegetic_sign_texture(tex_file, kind, rng)
                        is_vert = kind == "vertical_neon_banner"
                        dist = rng.uniform(4.2, 7.8)
                        injected_props.append({
                            "id": f"sign3d_{kind}_{pi}",
                            "texture_path": str(tex_file),
                            "distance": round(dist, 2),
                            "offset_right": round(rng.uniform(-dist * 0.28, dist * 0.28), 2),
                            "offset_up": round(rng.uniform(-dist * 0.12, dist * 0.06), 2),
                            "width": 1.05 if is_vert else round(rng.uniform(1.4, 2.1), 2),
                            "height": 1.95 if is_vert else round(rng.uniform(1.0, 1.45), 2),
                            "yaw_offset_deg": round(rng.uniform(-22.0, 22.0), 1),
                            "emissive": round(rng.uniform(0.55, 1.95), 2),
                            "driver": "C",
                        })

                res = renderer._send({
                    "cmd": "render_view",
                    "camera_pos": pos,
                    "camera_target": tgt,
                    "focal_mm": focal_mm,
                    "lighting": lighting,
                    "injected_props": injected_props,
                    "samples": int(args.samples),
                    "resolution": int(args.resolution),
                    "out_path": str(renderer._frame_path),
                })
                with Image.open(renderer._frame_path) as im:
                    rgb_np = np.asarray(im.convert("RGB"), dtype=np.uint8).copy()

                grade = rng.choice(COLOR_GRADES)
                rgb_np = apply_color_grade(rgb_np, grade)

                regions_gt = list(res.get("regions_gt") or [])
                if rng.random() < float(args.poster_overlay_prob):
                    title, sub, acc = WORLD_POSTER_COPY.get(scene_name, ("光影档案", "OPTIX ARCHIVE", "#00E5FF"))
                    rgb_np, h_reg = apply_cn_poster_overlay(rgb_np, title, sub, acc)
                    regions_gt.insert(0, h_reg)

                if local_step in audit_indices and len(audit_tiles) < 12:
                    audit_tiles.append((f"{scene_name[:9]}|s{local_step}|{grade}|inj={len(injected_props)}", rgb_np.copy()))

                synth_regions = [
                    {
                        "id": reg["id"],
                        "bbox": [reg["bbox"][0], reg["bbox"][1], reg["bbox"][2] - reg["bbox"][0], reg["bbox"][3] - reg["bbox"][1]],
                        "rank": i,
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
                tgt_map = jt_train.rasterize_targets(spec, grid=32)
                sal_t = torch.from_numpy(tgt_map["target_sal"][np.newaxis, :, :]).to(device)
                drv_t = torch.from_numpy(tgt_map["target_driver_mask"][np.newaxis, :, :, :]).to(device)

                model.train()
                optimizer.zero_grad(set_to_none=True)
                out = model(rgb_t)
                loss_sal = jt_train.kl_cc_loss(out["sal_logits"], sal_t)
                loss_drv = jt_train.driver_disentanglement_loss(out["driver_maps"], drv_t)
                loss_rank = jt_train.pairwise_region_ranking_loss(out["sal_probs"], [tgt_map["regions_gt"]])
                loss = loss_sal + 0.35 * loss_drv + 0.35 * loss_rank

                replay_val = 0.0
                if replay_records:
                    sample = [replay_records[rng.randrange(len(replay_records))]]
                    r_rgb, r_sal, r_drv, r_dens, r_regs = jt_train._load_batch_tensors(sample, replay_root, torch, device)
                    r_out = model(r_rgb)
                    l_r = jt_train.kl_cc_loss(r_out["sal_logits"], r_sal)
                    if r_regs and r_regs[0]:
                        l_r = l_r + 0.4 * jt_train.driver_disentanglement_loss(r_out["driver_maps"], r_drv) + 0.2 * F.mse_loss(r_out["dens_pred"], r_dens)
                    loss = loss + 0.50 * l_r
                    replay_val += float(l_r.detach().cpu().item())
                if notan_records:
                    n_sample = [notan_records[rng.randrange(len(notan_records))]]
                    n_rgb, n_sal, n_drv, n_dens, n_regs = jt_train._load_batch_tensors(n_sample, notan_root, torch, device)
                    n_out = model(n_rgb)
                    l_n = jt_train.kl_cc_loss(n_out["sal_logits"], n_sal)
                    if n_regs and n_regs[0]:
                        l_n = l_n + 0.4 * jt_train.driver_disentanglement_loss(n_out["driver_maps"], n_drv) + 0.2 * F.mse_loss(n_out["dens_pred"], n_dens)
                    loss = loss + 0.40 * l_n
                    replay_val += float(l_n.detach().cpu().item())

                loss.backward()
                optimizer.step()
                scheduler.step()
                lval = float(loss.detach().cpu().item())
                scene_losses.append(lval)
                if lval <= best_loss:
                    best_loss = lval
                    torch.save({"model": model.state_dict(), "scene": scene_name, "step": local_step, "loss": best_loss}, str(best_path))
                entry = {
                    "scene": scene_name,
                    "step": local_step,
                    "grade": grade,
                    "injected": len(injected_props),
                    "loss": round(lval, 4),
                    "replay": round(replay_val, 4),
                    "render_ms": res["render_ms"],
                }
                history.append(entry)
                if local_step == 1 or local_step % 6 == 0 or local_step == steps_per_scene:
                    print(
                        f"[{scene_name[:12]:<12} {local_step:02d}/{steps_per_scene:02d}] "
                        f"grade={grade:<11} inj={len(injected_props)} loss={lval:.4f} render_ms={res['render_ms']:.0f}",
                        flush=True,
                    )

            # Save per-scene checkpoint & evaluate foundation retention before advancing!
            scene_ckpt = out_dir / f"{scene_name}.pt"
            torch.save({"model": model.state_dict(), "scene": scene_name}, str(scene_ckpt))
            report: dict[str, Any] = {
                "scene": scene_name,
                "steps": steps_per_scene,
                "mean_loss": round(statistics.mean(scene_losses), 4) if scene_losses else None,
                "last_loss": round(scene_losses[-1], 4) if scene_losses else None,
                "checkpoint": str(scene_ckpt),
            }
            if args.eval_notan_val and Path(args.eval_notan_val).is_file():
                report["notan_val"] = _eval_model_on_jsonl(model, Path(args.eval_notan_val), torch, device)
            if args.eval_color_val and Path(args.eval_color_val).is_file():
                report["color_val"] = _eval_model_on_jsonl(model, Path(args.eval_color_val), torch, device)
            scene_reports.append(report)
            print(f"[seq] DONE {scene_name}: mean_loss={report['mean_loss']} notan={report.get('notan_val')} color={report.get('color_val')}", flush=True)

    # Export final model from end of sequential curriculum
    _export_onnx_v2(model, onnx_path, torch)
    torch.save({"model": model.state_dict(), "stage": "v3_scenes_final"}, str(out_dir / "final.pt"))

    if args.audit_sheet and audit_tiles:
        cols, rows = 4, max(1, (len(audit_tiles) + 3) // 4)
        tw, th, lh = 256, 256, 22
        sheet = Image.new("RGB", (cols * tw, rows * (th + lh)), (14, 16, 22))
        draw = ImageDraw.Draw(sheet)
        for i, (lbl, tile_rgb) in enumerate(audit_tiles):
            c, r = i % cols, i // cols
            ox, oy = c * tw, r * (th + lh)
            sheet.paste(Image.fromarray(tile_rgb, "RGB").resize((tw, th), Image.BILINEAR), (ox, oy))
            draw.rectangle([ox, oy + th, ox + tw, oy + th + lh], fill=(22, 26, 34))
            draw.text((ox + 4, oy + th + 4), lbl, fill=(224, 230, 240))
        ap = Path(args.audit_sheet)
        ap.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(ap)
        print(f"Wrote training audit sheet: {ap}")

    summary = {
        "steps_per_scene": steps_per_scene,
        "best_loss": round(best_loss, 6) if best_loss < float("inf") else None,
        "onnx_path": str(onnx_path),
        "scenes": scene_reports,
        "history": history,
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Zero-disk Blender Cycles OptiX KitBash3D bridge")
    parser.add_argument("--blender-bin", type=str, default=None)
    parser.add_argument("--worlds-json", type=str, default=None)
    parser.add_argument("--assembled-manifest", type=str, default=None)
    parser.add_argument("--assembled-showcase", type=str, default=None)
    parser.add_argument("--train-sequential", action="store_true")
    parser.add_argument("--steps-per-scene", type=int, default=24)
    parser.add_argument("--inject-3d-prob", type=float, default=0.75)
    parser.add_argument("--eval-notan-val", type=str, default=None)
    parser.add_argument("--eval-color-val", type=str, default=None)
    parser.add_argument("--audit-sheet", type=str, default=None)
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--showcase", type=str, default=None)
    parser.add_argument("--stream-steps", type=int, default=0)
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--samples", type=int, default=12)
    parser.add_argument("--poster-overlay-prob", type=float, default=0.35)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--replay-jsonl", type=str, default=None)
    parser.add_argument("--replay-notan-jsonl", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default="out/jiangtun_optix")
    parser.add_argument("--onnx-name", type=str, default="jiangtun-v3-scenes.onnx")
    parser.add_argument("--lr", type=float, default=8e-5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    blender_bin = resolve_blender_bin(args.blender_bin)

    if args.train_sequential:
        if not args.assembled_manifest:
            parser.error("--assembled-manifest is required with --train-sequential")
        run_sequential_scene_training(args, blender_bin, Path(args.assembled_manifest))
        return 0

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

"""Build True-GT Smooth Camera Pan cache (fixes cropped-GT centerbias distortion).

Generates 12-frame smooth panning clips (0.80x0.80 sliding viewport, zero black
borders, varied pan directions with exact normalized velocity `(vx, vy)`), and
runs `DualSaliencyTeacher.distill(cur)` FRESHLY on every cropped viewport frame!
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from adapters.saliency_teacher import DualSaliencyTeacher, normalize_prob_map
from jiangtun.stream_v7_unified import STREAM_SAL_GRID as SAL_GRID

DEFAULT_STATIC_CACHE = Path(r"D:\DSH_UDE\output\research\jiangtun-runs\v13_stream\teacher_cache")
DEFAULT_DESIGN_ONNX = Path(r"D:\DSH_UDE\output\research\jiangtun-runs\v8_pro\jiangtun-v8-pro.onnx")
DEFAULT_OUT_DIR = Path(r"D:\DSH_UDE\output\research\jiangtun-runs\v15_unified_field\pan_cache")

# (dx_start, dy_start, dx_end, dy_end) in [0.0, 0.20] viewport margin
PAN_DIRECTIONS = [
    (0.00, 0.10, 0.20, 0.10),  # pan right
    (0.20, 0.10, 0.00, 0.10),  # pan left
    (0.10, 0.00, 0.10, 0.20),  # pan down
    (0.10, 0.20, 0.10, 0.00),  # pan up
    (0.00, 0.02, 0.20, 0.18),  # pan down-right
    (0.20, 0.18, 0.00, 0.02),  # pan up-left
    (0.00, 0.18, 0.20, 0.02),  # pan up-right
    (0.20, 0.02, 0.00, 0.18),  # pan down-left
]


def _crop_viewport(pil: Image.Image, x0f: float, y0f: float, wf: float = 0.80, hf: float = 0.80) -> Image.Image:
    w, h = pil.size
    x0 = max(0, min(w - 16, int(round(x0f * w))))
    y0 = max(0, min(h - 16, int(round(y0f * h))))
    x1 = max(x0 + 16, min(w, int(round((x0f + wf) * w))))
    y1 = max(y0 + 16, min(h, int(round((y0f + hf) * h))))
    return pil.crop((x0, y0, x1, y1))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-clips", type=int, default=24)
    parser.add_argument("--blind-clips", type=int, default=12)
    parser.add_argument("--frames", type=int, default=12)
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    index_p = out_dir / "index.json"
    if index_p.is_file():
        print(f"[pan_cache] Reusing existing cache at {out_dir}", flush=True)
        return 0

    sc = json.loads((DEFAULT_STATIC_CACHE / "index.json").read_text(encoding="utf-8"))
    rng = random.Random(20261231)
    pool_sel = list(sc["pool"])
    rng.shuffle(pool_sel)
    pool_sel = pool_sel[: args.train_clips]
    blind_sel = list(sc["blind"]) + [e for e in sc.get("extra_eval", []) if "media_" in e["name"]]
    blind_sel = blind_sel[: args.blind_clips]

    teacher = DualSaliencyTeacher(
        design_onnx_path=DEFAULT_DESIGN_ONNX,
        device="cuda" if torch.cuda.is_available() else "cpu",
        out_grid=SAL_GRID,
    )

    entries: dict[str, list[dict[str, Any]]] = {"train": [], "blind": []}
    t0 = time.perf_counter()

    for split, items in (("blind", blind_sel), ("train", pool_sel)):
        for idx, it in enumerate(items):
            with Image.open(it["img"]) as im:
                pil = im.convert("RGB").copy()
            xs0, ys0, xs1, ys1 = PAN_DIRECTIONS[idx % len(PAN_DIRECTIONS)]
            # Image motion vector (opposite of camera pan direction)
            raw_vx = -(xs1 - xs0)
            raw_vy = -(ys1 - ys0)
            mag = max(1e-6, math.hypot(raw_vx, raw_vy))
            uvx, uvy = float(raw_vx / mag), float(raw_vy / mag)

            cdir = out_dir / split / f"pan_{idx:03d}"
            cdir.mkdir(parents=True, exist_ok=True)
            frames_meta = []
            for fi in range(args.frames):
                frac = fi / float(max(1, args.frames - 1))
                x0f = xs0 + (xs1 - xs0) * frac
                y0f = ys0 + (ys1 - ys0) * frac
                cur = _crop_viewport(pil, x0f, y0f, 0.80, 0.80)
                dg = teacher.distill(cur)
                sal = normalize_prob_map(dg["fused_prob"].astype(np.float32))
                ip = cdir / f"f_{fi:02d}.jpg"
                np_p = cdir / f"f_{fi:02d}.npz"
                cur.save(ip, quality=90)
                np.savez_compressed(np_p, sal=sal, vx=np.float32(uvx), vy=np.float32(uvy))
                frames_meta.append({"img": str(ip), "npz": str(np_p)})

            entries[split].append(
                {
                    "id": f"pan_{idx:03d}",
                    "src": it["name"],
                    "vx": round(uvx, 4),
                    "vy": round(uvy, 4),
                    "frames": frames_meta,
                }
            )
            if (idx + 1) % 6 == 0 or idx + 1 == len(items):
                print(f"[pan_cache] {split}: {idx + 1}/{len(items)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    del teacher
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    index_p.write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[pan_cache] DONE train={len(entries['train'])} blind={len(entries['blind'])} elapsed={time.perf_counter()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

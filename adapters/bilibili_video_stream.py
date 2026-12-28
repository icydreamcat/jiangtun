"""Direct-port Bilibili real video stream cache builder (zero proxy traffic, zero MP4 retention).

Fetches public Bilibili popular videos using `urllib.request.ProxyHandler({})`
(domestic direct port only!), seeks directly into a mid-video offset via
`ffmpeg` HTTP range requests (12 continuous frames at 3 fps, 512px width),
computes dynamic saliency teacher targets (`DeepGaze IIE + v8_pro` blended with
frame-to-frame motion energy), and deletes any temporary frames immediately.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import shutil
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from adapters.saliency_teacher import DualSaliencyTeacher, normalize_prob_map
from jiangtun.stream_v7_unified import STREAM_SAL_GRID as SAL_GRID


def find_ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError("ffmpeg not found on PATH; required for direct video streaming")
    return exe


def compute_motion_energy_map(prev_rgb: np.ndarray, cur_rgb: np.ndarray, grid: int = SAL_GRID) -> tuple[np.ndarray, float]:
    p = np.asarray(prev_rgb, dtype=np.float32) / 255.0
    c = np.asarray(cur_rgb, dtype=np.float32) / 255.0
    lp = 0.2126 * p[:, :, 0] + 0.7152 * p[:, :, 1] + 0.0722 * p[:, :, 2]
    lc = 0.2126 * c[:, :, 0] + 0.7152 * c[:, :, 1] + 0.0722 * c[:, :, 2]
    diff = np.abs(lc - lp)
    mean_dl = float(diff.mean())
    pil_d = Image.fromarray(np.clip(diff * 255.0, 0, 255).astype(np.uint8), mode="L").resize((grid, grid), Image.BILINEAR)
    arr = np.asarray(pil_d, dtype=np.float32) / 255.0
    s = float(arr.sum())
    prob = (arr / s) if s > 1e-6 else np.full((grid, grid), 1.0 / (grid * grid), dtype=np.float32)
    return prob.astype(np.float32), mean_dl

DEFAULT_DESIGN_ONNX = Path(r"D:\DSH_UDE\output\research\jiangtun-runs\v8_pro\jiangtun-v8-pro.onnx")
DEFAULT_CACHE_DIR = Path(r"D:\DSH_UDE\output\research\jiangtun-runs\v14_pipelined\bili_video_cache")
_UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/126.0.0.0 Safari/537.36"
_HDR = {"User-Agent": _UA, "Referer": "https://www.bilibili.com"}


def _direct_opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _get_json_direct(url: str, timeout: float = 12.0) -> dict[str, Any]:
    req = urllib.request.Request(url, headers=_HDR)
    with _direct_opener().open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_popular_candidates(pages: int = 4, ps: int = 30) -> list[dict[str, Any]]:
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for pn in range(1, pages + 1):
        try:
            data = _get_json_direct(f"https://api.bilibili.com/x/web-interface/popular?ps={ps}&pn={pn}")
            if data.get("code") != 0:
                print(f"[bili] page {pn} code={data.get('code')}", flush=True)
                continue
            for item in data.get("data", {}).get("list", []) or []:
                bvid = str(item.get("bvid", "")).strip()
                dur = int(item.get("duration", 0) or 0)
                cid = int(item.get("cid", 0) or 0)
                if not bvid or bvid in seen or dur < 30 or dur > 600:
                    continue
                seen.add(bvid)
                out.append(
                    {
                        "bvid": bvid,
                        "cid": cid,
                        "duration": dur,
                        "title": str(item.get("title", ""))[:60],
                    }
                )
        except Exception as err:
            print(f"[bili] WARN popular page {pn} failed: {err}", flush=True)
        time.sleep(0.25)
    return out


def resolve_playurl_direct(bvid: str, cid: int) -> tuple[int, str]:
    if cid <= 0:
        info = _get_json_direct(f"https://api.bilibili.com/x/web-interface/view?bvid={bvid}")
        if info.get("code") != 0:
            return 0, ""
        cid = int(info.get("data", {}).get("cid", 0) or 0)
    pu = _get_json_direct(f"https://api.bilibili.com/x/player/playurl?bvid={bvid}&cid={cid}&qn=32&fnval=1&platform=html5")
    if pu.get("code") != 0:
        return cid, ""
    durl = pu.get("data", {}).get("durl", []) or []
    return cid, (str(durl[0].get("url", "")) if durl else "")


def stream_clip_frames_ffmpeg(
    stream_url: str,
    tmp_dir: Path,
    *,
    start_sec: float,
    num_frames: int = 12,
    fps: float = 3.0,
    width: int = 512,
) -> list[Image.Image]:
    ffmpeg = find_ffmpeg()
    tmp_dir.mkdir(parents=True, exist_ok=True)
    pattern = str(tmp_dir / "f_%03d.jpg")
    env = dict(os.environ)
    for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy"):
        env.pop(k, None)
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-headers",
        f"Referer: https://www.bilibili.com\r\nUser-Agent: {_UA}\r\n",
        "-ss",
        f"{start_sec:.2f}",
        "-i",
        stream_url,
        "-vf",
        f"fps={fps:.2f},scale={width}:-2",
        "-frames:v",
        str(int(num_frames)),
        "-q:v",
        "3",
        pattern,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=35, env=env)
    if proc.returncode != 0:
        return []
    frames = []
    for fp in sorted(tmp_dir.glob("f_*.jpg")):
        with Image.open(fp) as im:
            frames.append(im.convert("RGB").copy())
    return frames


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-clips", type=int, default=40)
    parser.add_argument("--blind-clips", type=int, default=12)
    parser.add_argument("--frames-per-clip", type=int, default=12)
    parser.add_argument("--fps", type=float, default=3.0)
    parser.add_argument("--out-dir", default=str(DEFAULT_CACHE_DIR))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    index_p = out_dir / "index.json"
    total_target = args.train_clips + args.blind_clips

    print(f"[bili] Fetching popular candidates via direct domestic port (target={total_target} clips)...", flush=True)
    candidates = fetch_popular_candidates(pages=4, ps=30)
    rng = random.Random(20261229)
    rng.shuffle(candidates)
    print(f"[bili] Found {len(candidates)} candidate videos (30s..600s)", flush=True)
    if not candidates:
        raise RuntimeError("No Bilibili candidates fetched")

    teacher = DualSaliencyTeacher(
        design_onnx_path=DEFAULT_DESIGN_ONNX,
        device="cuda" if torch.cuda.is_available() else "cpu",
        out_grid=SAL_GRID,
    )

    entries: dict[str, list[dict[str, Any]]] = {"train": [], "blind": []}
    t0 = time.perf_counter()
    attempts = 0
    collected = 0

    with tempfile.TemporaryDirectory(prefix="jiangtun_bili_") as tmp_root:
        tmp_root_p = Path(tmp_root)
        for cand in candidates:
            if collected >= total_target:
                break
            attempts += 1
            bvid = cand["bvid"]
            dur = cand["duration"]
            try:
                cid, url = resolve_playurl_direct(bvid, cand["cid"])
                if not url:
                    continue
                start_sec = max(2.0, min(dur - 8.0, dur * rng.uniform(0.15, 0.70)))
                c_tmp = tmp_root_p / bvid
                frames = stream_clip_frames_ffmpeg(
                    url,
                    c_tmp,
                    start_sec=start_sec,
                    num_frames=args.frames_per_clip,
                    fps=args.fps,
                    width=512,
                )
                shutil.rmtree(c_tmp, ignore_errors=True)
                if len(frames) < args.frames_per_clip:
                    continue

                split = "blind" if len(entries["blind"]) < args.blind_clips else "train"
                clip_dir = out_dir / split / bvid
                clip_dir.mkdir(parents=True, exist_ok=True)

                frame_recs = []
                prev_np = None
                for fi, pil in enumerate(frames):
                    cur_np = np.asarray(pil, dtype=np.uint8)
                    if prev_np is None:
                        mot_map = np.zeros((SAL_GRID, SAL_GRID), dtype=np.float32)
                        mot_mag = 0.0
                    else:
                        mot_map, mot_mag = compute_motion_energy_map(prev_np, cur_np, grid=SAL_GRID)
                    prev_np = cur_np

                    dg = teacher.distill(pil)
                    dg_sal = normalize_prob_map(dg["fused_prob"].astype(np.float32))
                    # Motion-weighted blend: moving clips highlight active objects, static shots stay pure DeepGaze
                    w_mot = float(np.clip(mot_mag / 0.12, 0.0, 1.0)) * 0.18
                    dyn_sal = normalize_prob_map((1.0 - w_mot) * dg_sal + w_mot * normalize_prob_map(mot_map))

                    img_p = clip_dir / f"f_{fi:02d}.jpg"
                    npz_p = clip_dir / f"f_{fi:02d}.npz"
                    pil.save(img_p, quality=88)
                    np.savez_compressed(npz_p, sal=dyn_sal.astype(np.float32), motion_mag=np.float32(mot_mag))
                    frame_recs.append({"img": str(img_p), "npz": str(npz_p), "motion_mag": round(mot_mag, 4)})

                entries[split].append(
                    {
                        "bvid": bvid,
                        "title": cand["title"],
                        "start_sec": round(start_sec, 1),
                        "frames": frame_recs,
                    }
                )
                collected += 1
                if collected % 8 == 0 or collected == total_target:
                    print(
                        f"[bili] collected={collected}/{total_target} (train={len(entries['train'])}, blind={len(entries['blind'])}, attempts={attempts}, {time.perf_counter()-t0:.1f}s)",
                        flush=True,
                    )
            except Exception as err:
                print(f"[bili] WARN {bvid}: {err}", flush=True)
            time.sleep(0.15)

    del teacher
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    index_p.write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[bili] DONE train={len(entries['train'])} blind={len(entries['blind'])} attempts={attempts} elapsed={time.perf_counter()-t0:.1f}s -> {index_p}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

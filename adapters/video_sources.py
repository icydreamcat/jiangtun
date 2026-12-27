"""Zero-disk streaming video frame & human gaze extractors for Jiangtun-Fovea (v3).

Sources:
1. ``SalTemptoVideoSource``: ``bethgelab/video_saliency`` (1080p MP4 + 500 Hz
   multi-subject real eye-tracking CSVs, Train=204 / Val=10).
2. ``PexelsVideoStreamSource``: ``minh132/pexels-videos`` (522 HD stock MP4s),
   extracted on-the-fly with motion energy maps.
3. ``UdeMotionClipSource``: Live ``ude.exe`` 6-frame motion-graphics clips with
   exact ``M`` (Motion) driver masks and synthetic mid-clip hard scene cuts.

All MP4/CSV payloads live strictly in caller-managed temporary directories and
are deleted immediately after frame extraction.
"""

from __future__ import annotations

import csv
import io
import json
import random
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from adapters.graphic_design_scenes import GraphicMcpClient, build_doc_on_mcp, generate_graphic_specs
from jiangtun.fovea_model import SAL_GRID

_UA = "Mozilla/5.0 (compatible; JiangtunResearch/1.0)"
_HF_RAW = "https://huggingface.co/datasets"
_HF_API = "https://huggingface.co/api/datasets"


def _http_get_bytes(url: str, timeout: float = 45.0, retries: int = 3) -> bytes:
    last_err: Exception | None = None
    for attempt in range(retries):
        req = urllib.request.Request(url, headers={"User-Agent": _UA})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as err:
            last_err = err
            if err.code == 429 or 500 <= err.code < 600:
                time.sleep(1.5 * (2**attempt))
                continue
            raise
        except Exception as err:
            last_err = err
            time.sleep(1.0 * (2**attempt))
    assert last_err is not None
    raise last_err


def find_ffmpeg() -> str:
    """Locate ``ffmpeg`` on ``PATH`` (zero hardcoded OS paths)."""
    exe = shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError("ffmpeg not found on PATH; required for zero-disk video streaming")
    return exe


def extract_video_frames_ffmpeg(
    mp4_path: Path,
    out_dir: Path,
    *,
    num_frames: int = 8,
    fps: float = 2.5,
    width: int = 640,
    start_sec: float = 0.5,
) -> list[tuple[Path, float]]:
    """Decode ``num_frames`` frames at ``fps`` via ffmpeg, returning ``[(path, timestamp_ms), ...]``."""
    ffmpeg = find_ffmpeg()
    out_dir.mkdir(parents=True, exist_ok=True)
    pattern = str(out_dir / "f_%03d.jpg")
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-ss",
        f"{start_sec:.2f}",
        "-i",
        str(mp4_path),
        "-vf",
        f"fps={fps:.3f},scale={width}:-2",
        "-frames:v",
        str(int(num_frames)),
        "-q:v",
        "3",
        pattern,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if proc.returncode != 0:
        return []
    frames = sorted(out_dir.glob("f_*.jpg"))
    out: list[tuple[Path, float]] = []
    for i, fp in enumerate(frames):
        ts_ms = (start_sec + i / max(1e-4, fps)) * 1000.0
        out.append((fp, ts_ms))
    return out


def parse_saltempto_gaze_csv(
    csv_text: str,
    frame_timestamps_ms: list[float],
    *,
    src_w: float = 1920.0,
    src_h: float = 1080.0,
    window_ms: float = 150.0,
    grid: int = SAL_GRID,
) -> list[np.ndarray]:
    """Bin 500 Hz eye-tracking CSV samples into unnormalized ``[grid, grid]`` fixation histograms."""
    counts = [np.zeros((grid, grid), dtype=np.float32) for _ in frame_timestamps_ms]
    if not frame_timestamps_ms or not csv_text.strip():
        return counts

    ts_arr = np.asarray(frame_timestamps_ms, dtype=np.float64)
    reader = csv.DictReader(io.StringIO(csv_text))
    for row in reader:
        try:
            if row.get("timestamp_start") not in (None, ""):
                t_val = float(row["timestamp_start"]) * 1000.0
            else:
                t_val = float(row.get("time") or -1.0)
        except ValueError:
            continue
        if t_val < 0.0:
            continue
        diffs = np.abs(ts_arr - t_val)
        best_i = int(np.argmin(diffs))
        if diffs[best_i] > window_ms:
            continue
        pts: list[tuple[float, float]] = []
        for xk, yk in (("left_x", "left_y"), ("right_x", "right_y")):
            xv, yv = row.get(xk), row.get(yk)
            if not xv or not yv:
                continue
            try:
                xf, yf = float(xv), float(yv)
            except ValueError:
                continue
            if np.isfinite(xf) and np.isfinite(yf) and 0.0 <= xf <= src_w and 0.0 <= yf <= src_h:
                pts.append((xf / src_w, yf / src_h))
        if not pts:
            continue
        mx = sum(p[0] for p in pts) / len(pts)
        my = sum(p[1] for p in pts) / len(pts)
        gx = max(0, min(grid - 1, int(mx * grid)))
        gy = max(0, min(grid - 1, int(my * grid)))
        counts[best_i][gy, gx] += 1.0
    return counts


def gaussian_blur_prob_map(hist: np.ndarray, sigma: float = 1.6) -> np.ndarray | None:
    """Smooth a fixation histogram with a separable Gaussian kernel into a probability map."""
    total = float(np.sum(hist))
    if total <= 0.5:
        return None
    g = hist.shape[0]
    rad = max(1, int(round(sigma * 3.0)))
    xs = np.arange(-rad, rad + 1, dtype=np.float32)
    k = np.exp(-0.5 * (xs / max(0.3, sigma)) ** 2)
    k /= float(k.sum())
    tmp = np.apply_along_axis(lambda v: np.convolve(v, k, mode="same"), 1, hist.astype(np.float32))
    out = np.apply_along_axis(lambda v: np.convolve(v, k, mode="same"), 0, tmp)
    out = np.maximum(out, 0.0)
    s = float(out.sum())
    if s <= 1e-8:
        return None
    return (out / s).astype(np.float32)


def compute_motion_energy_map(prev_rgb: np.ndarray, cur_rgb: np.ndarray, grid: int = SAL_GRID) -> tuple[np.ndarray, float]:
    """Compute normalized ``[grid, grid]`` luminance difference map and global mean ``|dL|``."""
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


class SalTemptoVideoSource:
    """Streams real 1080p human eye-tracked videos from ``bethgelab/video_saliency``."""

    def __init__(self, split: str = "train") -> None:
        self.split = split
        self._video_ids: list[str] | None = None

    def video_ids(self) -> list[str]:
        if self._video_ids is None:
            csv_name = "train_videos.csv" if self.split == "train" else "val_videos.csv"
            url = f"{_HF_RAW}/bethgelab/video_saliency/raw/main/data/{csv_name}"
            txt = _http_get_bytes(url, timeout=15.0).decode("utf-8", "ignore")
            ids = []
            for line in txt.splitlines():
                tok = line.strip().split(",")[0].strip()
                if tok.startswith("video_"):
                    ids.append(tok)
            self._video_ids = ids
        return self._video_ids

    def fetch_clip(self, video_id: str, out_dir: Path, *, num_frames: int = 8, fps: float = 2.0, start_sec: float = 0.6) -> list[dict[str, Any]]:
        """Download one MP4 + subject gaze CSVs, extract frames+GT maps, delete MP4 immediately."""
        clip_dir = out_dir / video_id
        clip_dir.mkdir(parents=True, exist_ok=True)
        mp4_p = clip_dir / f"{video_id}.mp4"
        try:
            mp4_bytes = _http_get_bytes(f"{_HF_RAW}/bethgelab/video_saliency/resolve/main/data/videos/{video_id}.mp4", timeout=60.0, retries=2)
            mp4_p.write_bytes(mp4_bytes)
            frames = extract_video_frames_ffmpeg(mp4_p, clip_dir / "frames", num_frames=num_frames, fps=fps, width=640, start_sec=start_sec)
        except Exception as err:
            print(f"[saltempto] video {video_id} failed: {err}", flush=True)
            return []
        finally:
            if mp4_p.is_file():
                mp4_p.unlink()

        if len(frames) < 2:
            return []

        timestamps = [ts for _, ts in frames]
        # Fetch eyetracking CSV file listing for this video
        try:
            listing_raw = _http_get_bytes(f"{_HF_API}/bethgelab/video_saliency/tree/main/data/eyetracking/{video_id}", timeout=15.0)
            csv_paths = [x["path"] for x in json.loads(listing_raw.decode("utf-8")) if str(x.get("path", "")).endswith(".csv")]
        except Exception as err:
            print(f"[saltempto] gaze list {video_id} failed: {err}", flush=True)
            return []

        agg_hists = [np.zeros((SAL_GRID, SAL_GRID), dtype=np.float32) for _ in frames]
        for cp in csv_paths[:8]:  # up to 8 subjects for speed (plenty for smooth human density)
            try:
                ctext = _http_get_bytes(f"{_HF_RAW}/bethgelab/video_saliency/resolve/main/{cp}", timeout=20.0, retries=2).decode("utf-8", "ignore")
                sub_hists = parse_saltempto_gaze_csv(ctext, timestamps, grid=SAL_GRID)
                for i in range(len(agg_hists)):
                    agg_hists[i] += sub_hists[i]
            except Exception:
                continue

        clip_recs: list[dict[str, Any]] = []
        for i, (fp, ts_ms) in enumerate(frames):
            gt = gaussian_blur_prob_map(agg_hists[i], sigma=1.6)
            if gt is None:
                continue
            clip_recs.append(
                {
                    "video_id": video_id,
                    "frame_idx": i,
                    "timestamp_ms": ts_ms,
                    "image_path": fp,
                    "gt_sal": gt,
                    "source": "saltempto",
                }
            )
        return clip_recs


class PexelsVideoStreamSource:
    """Streams real HD stock MP4 clips from ``minh132/pexels-videos`` (zero-disk)."""

    def __init__(self) -> None:
        self._mp4_names: list[str] | None = None

    def mp4_names(self) -> list[str]:
        if self._mp4_names is None:
            try:
                raw = _http_get_bytes(f"{_HF_API}/minh132/pexels-videos/tree/main", timeout=20.0)
                tree = json.loads(raw.decode("utf-8"))
                self._mp4_names = sorted(str(x["path"]) for x in tree if str(x.get("path", "")).endswith(".mp4"))
            except Exception as err:
                print(f"[pexels] tree fetch failed: {err}", flush=True)
                self._mp4_names = []
        return self._mp4_names

    def fetch_clip(self, mp4_name: str, out_dir: Path, *, num_frames: int = 8, fps: float = 2.0, start_sec: float = 0.5) -> list[dict[str, Any]]:
        clip_dir = out_dir / Path(mp4_name).stem
        clip_dir.mkdir(parents=True, exist_ok=True)
        mp4_p = clip_dir / "clip.mp4"
        try:
            mp4_bytes = _http_get_bytes(f"{_HF_RAW}/minh132/pexels-videos/resolve/main/{mp4_name}", timeout=60.0, retries=2)
            mp4_p.write_bytes(mp4_bytes)
            frames = extract_video_frames_ffmpeg(mp4_p, clip_dir / "frames", num_frames=num_frames, fps=fps, width=640, start_sec=start_sec)
        except Exception as err:
            print(f"[pexels] {mp4_name} failed: {err}", flush=True)
            return []
        finally:
            if mp4_p.is_file():
                mp4_p.unlink()

        return [
            {
                "video_id": Path(mp4_name).stem,
                "frame_idx": i,
                "timestamp_ms": ts_ms,
                "image_path": fp,
                "source": "pexels",
            }
            for i, (fp, ts_ms) in enumerate(frames)
        ]


def generate_ude_motion_clips(
    ude_exe: Path,
    out_dir: Path,
    *,
    num_clips: int = 12,
    frames_per_clip: int = 6,
    seed: int = 2026,
) -> list[list[dict[str, Any]]]:
    """Render live 6-frame motion-graphics clips via ``ude.exe`` with exact ``M`` driver GT."""
    rng = random.Random(int(seed))
    specs = generate_graphic_specs(count=num_clips * 2, seed=seed)
    clips: list[list[dict[str, Any]]] = []

    with GraphicMcpClient(ude_exe, out_dir) as client:
        for ci in range(num_clips):
            base = specs[ci]
            alt = specs[num_clips + ci]
            has_cut = rng.random() < 0.30
            cut_idx = frames_per_clip // 2 if has_cut else -1
            moving_layer_ids: set[str] = set()
            regs = list(base.get("regions_gt") or [])
            candidates = [r for r in regs if r.get("kind") in ("text", "rect") and r.get("id")]
            if candidates:
                moving_layer_ids.add(str(rng.choice(candidates)["id"]))

            dx_step = rng.choice([-24, -16, 16, 24])
            dy_step = rng.choice([-10, 0, 10])
            clip_frames: list[dict[str, Any]] = []

            for fi in range(frames_per_clip):
                active_spec = alt if (has_cut and fi >= cut_idx) else base
                is_cut = has_cut and fi == cut_idx
                mod_spec = dict(active_spec)
                mod_regs = []
                shift_mul = (fi - cut_idx) if (has_cut and fi >= cut_idx) else fi
                for reg in active_spec.get("regions_gt") or []:
                    nr = dict(reg)
                    if (not has_cut or fi < cut_idx) and str(reg.get("id")) in moving_layer_ids and shift_mul > 0:
                        bx, by, bw, bh = reg["bbox"]
                        nx = max(0.0, min(1.0 - bw, bx + dx_step * shift_mul / float(active_spec["canvas_w"])))
                        ny = max(0.0, min(1.0 - bh, by + dy_step * shift_mul / float(active_spec["canvas_h"])))
                        nr["bbox"] = [nx, ny, bw, bh]
                        nr["driver"] = "M"
                    mod_regs.append(nr)
                mod_spec["regions_gt"] = mod_regs

                try:
                    build_doc_on_mcp(client, mod_spec)
                    rel = f"images/mclip_{ci:02d}_f{fi:02d}.png"
                    client.call_tool("render_export", {"format": "png", "path": rel})
                    clip_frames.append(
                        {
                            "clip_id": f"mclip_{ci:02d}",
                            "frame_idx": fi,
                            "is_cut": is_cut,
                            "image_path": out_dir / rel,
                            "spec": mod_spec,
                            "moving_ids": list(moving_layer_ids) if not (has_cut and fi >= cut_idx) else [],
                            "source": "ude_motion",
                        }
                    )
                except Exception:
                    continue
            if len(clip_frames) >= 4:
                clips.append(clip_frames)
    return clips

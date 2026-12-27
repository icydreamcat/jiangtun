"""Zero-disk streaming sources for real internet video thumbnails, portfolios,
and complex composited graphic designs.

All sources download into a caller-managed temporary directory (wiped after
each training chunk) and return lightweight record dicts compatible with
``train_v8_pro`` / ``train_v10_wild`` pipelines.
"""

from __future__ import annotations

import base64
import io
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

_UA = "Mozilla/5.0 (compatible; JiangtunResearch/1.0)"
_HF_ROWS_URL = "https://datasets-server.huggingface.co/rows"
_BEHANCE_RSS_URL = "https://www.behance.net/feeds/projects"
_BEHANCE_IMG_RE = re.compile(r"https://mir-s3-cdn-cf\.behance\.net/projects/(?:404|808|original)/[^\s\"'<>]+", re.I)

# Curated high-production public YouTube Atom XML feeds (design/tech/science/film/craft).
_DEFAULT_YT_CHANNELS = [
    "UCHnyfMqiRRG1u-2MsSQLbXA",  # Veritasium
    "UCBJycsmduvYEL83R_U4JriQ",  # MKBHD
    "UCXuqSBlHAE6Xw-yeJA0Tunw",  # Linus Tech Tips
    "UCVls1GmFKf6WlTraIb_IaJg",  # DistroTube / Tech
    "UC2C_jShtL725hvbm1arSV9w",  # CGP Grey
    "UCYO_jab_esuFRV4b17AJtAw",  # 3Blue1Brown
    "UCsooa4yRKGN_zEE8iknghZA",  # TED-Ed
    "UC6107grRI4m0o2-emgoDnAA",  # SmarterEveryDay
]


def _http_get_bytes(url: str, timeout: float = 18.0, retries: int = 3) -> bytes:
    """GET bytes with exponential backoff on HTTP 429 / transient errors."""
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
            time.sleep(0.8 * (2**attempt))
    assert last_err is not None
    raise last_err


def _fetch_hf_rows(dataset: str, split: str, offset: int, count: int, batch: int = 40) -> list[dict[str, Any]]:
    """Paginate HuggingFace datasets-server ``/rows`` cleanly."""
    rows: list[dict[str, Any]] = []
    cur = int(offset)
    end = cur + max(0, int(count))
    while cur < end:
        take = min(batch, end - cur)
        params = urllib.parse.urlencode(
            {"dataset": dataset, "config": "default", "split": split, "offset": cur, "length": take}
        )
        raw = _http_get_bytes(f"{_HF_ROWS_URL}?{params}", timeout=25.0, retries=4)
        payload = json.loads(raw.decode("utf-8"))
        chunk = [entry["row"] for entry in payload.get("rows", []) if isinstance(entry, dict) and "row" in entry]
        if not chunk:
            break
        rows.extend(chunk)
        cur += len(chunk)
        if len(chunk) < take:
            break
    return rows


def trim_letterbox_bars(img: Image.Image, thresh: float = 16.0) -> Image.Image:
    """Trim dark horizontal letterbox bars from 4:3 YouTube ``hqdefault`` thumbnails."""
    rgb = img.convert("RGB")
    arr = np.asarray(rgb, dtype=np.float32)
    h, w, _ = arr.shape
    if h < 80 or w < 80:
        return rgb
    row_mean = arr.mean(axis=(1, 2))
    row_std = arr.std(axis=(1, 2))
    active = np.where((row_mean > thresh) | (row_std > 12.0))[0]
    if active.size < int(h * 0.45):
        return rgb
    y0, y1 = int(active[0]), int(active[-1]) + 1
    if (y1 - y0) < int(h * 0.50):
        return rgb
    if y0 > 8 or (h - y1) > 8:
        return rgb.crop((0, y0, w, y1))
    return rgb


def parse_behance_rss_urls(xml_text: str) -> list[str]:
    """Extract unique Behance project cover URLs from RSS XML."""
    seen: set[str] = set()
    out: list[str] = []
    for raw in _BEHANCE_IMG_RE.findall(xml_text):
        norm = re.sub(r"/projects/(?:404|808|original)/", "/projects/808/", raw)
        if norm not in seen:
            seen.add(norm)
            out.append(norm)
    return out


def parse_poster100k_boxes(mask_regions_raw: Any) -> list[tuple[float, float, float, float, float]]:
    """Parse Poster100K ``[[y1, x1, y2, x2], ...]`` (0..1000) to normalized ``(x0, y0, x1, y1, w)``."""
    if isinstance(mask_regions_raw, str):
        try:
            regions = json.loads(mask_regions_raw)
        except Exception:
            return []
    elif isinstance(mask_regions_raw, list):
        regions = mask_regions_raw
    else:
        return []
    out: list[tuple[float, float, float, float, float]] = []
    for r in regions:
        if not isinstance(r, (list, tuple)) or len(r) != 4:
            continue
        y1, x1, y2, x2 = [float(v) / 1000.0 for v in r]
        if x2 > x1 + 0.02 and y2 > y1 + 0.015:
            area = (x2 - x1) * (y2 - y1)
            weight = 1.0 if area >= 0.02 else 0.7
            out.append((max(0.0, x1), max(0.0, y1), min(1.0, x2), min(1.0, y2), weight))
    return out


def parse_genposter_boxes(layers: Any) -> list[tuple[float, float, float, float, float]]:
    """Extract normalized title/subtitle/text boxes from GenPoster100K ``layers`` dict."""
    if not isinstance(layers, dict):
        return []
    bboxes = layers.get("bbox") or []
    sizes = layers.get("psd_size") or []
    names = layers.get("layer_name") or []
    font_sizes = layers.get("font_size") or []
    out: list[tuple[float, float, float, float, float]] = []
    max_fs = max((float(fs) for fs in font_sizes if fs), default=1.0)
    for i, bb in enumerate(bboxes):
        if not isinstance(bb, (list, tuple)) or len(bb) != 4:
            continue
        pw, ph = (float(sizes[i][0]), float(sizes[i][1])) if i < len(sizes) and len(sizes[i]) == 2 else (1.0, 1.0)
        if pw <= 1.0 or ph <= 1.0:
            continue
        x0, y0, x1, y1 = float(bb[0]) / pw, float(bb[1]) / ph, float(bb[2]) / pw, float(bb[3]) / ph
        if x1 <= x0 + 0.02 or y1 <= y0 + 0.015:
            continue
        name = str(names[i]).lower() if i < len(names) else ""
        fs = float(font_sizes[i]) if i < len(font_sizes) and font_sizes[i] else 0.0
        if "title" in name and "subtitle" not in name:
            w = 1.0
        elif "subtitle" in name:
            w = 0.75
        else:
            w = 0.45 + 0.45 * min(1.0, fs / max(1.0, max_fs))
        out.append((max(0.0, x0), max(0.0, y0), min(1.0, x1), min(1.0, y1), w))
    return out


def parse_crello_text_boxes(row: dict[str, Any]) -> list[tuple[float, float, float, float, float]]:
    """Extract normalized ``TextElement`` (``type == 1``) boxes from a Crello row."""
    cw = float(row.get("canvas_width") or 0.0)
    ch = float(row.get("canvas_height") or 0.0)
    if cw <= 1.0 or ch <= 1.0:
        return []
    types = row.get("type") or []
    lefts = row.get("left") or []
    tops = row.get("top") or []
    widths = row.get("width") or []
    heights = row.get("height") or []
    fsizes = row.get("font_size") or []
    max_fs = max((float(fs) for t, fs in zip(types, fsizes) if t == 1 and fs), default=1.0)
    out: list[tuple[float, float, float, float, float]] = []
    for i, t in enumerate(types):
        if t != 1:
            continue
        if i >= len(lefts) or i >= len(tops) or i >= len(widths) or i >= len(heights):
            continue
        x0 = float(lefts[i]) / cw
        y0 = float(tops[i]) / ch
        x1 = x0 + float(widths[i]) / cw
        y1 = y0 + float(heights[i]) / ch
        if x1 <= x0 + 0.02 or y1 <= y0 + 0.015:
            continue
        fs = float(fsizes[i]) if i < len(fsizes) and fsizes[i] else 0.0
        w = 0.45 + 0.55 * min(1.0, fs / max(1.0, max_fs))
        out.append((max(0.0, x0), max(0.0, y0), min(1.0, x1), min(1.0, y1), w))
    return out


def _validate_and_save_rgb(raw_bytes: bytes, out_path: Path, trim_bars: bool = False) -> tuple[int, int] | None:
    """Decode bytes, reject tiny/extreme/flat images, save JPEG to ``out_path``."""
    try:
        with Image.open(io.BytesIO(raw_bytes)) as im:
            rgb = im.convert("RGB")
    except Exception:
        return None
    if trim_bars:
        rgb = trim_letterbox_bars(rgb)
    w, h = rgb.size
    if min(w, h) < 160:
        return None
    ratio = max(w, h) / float(max(1, min(w, h)))
    if ratio > 3.2:
        return None
    arr = np.asarray(rgb.resize((64, 64), Image.BILINEAR), dtype=np.float32)
    if float(arr.std()) < 10.0:
        return None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rgb.save(out_path, format="JPEG", quality=92)
    return (w, h)


class YouTubeThumbStreamSource:
    """Streams real YouTube video covers from ``l3afai/youtube-thumbnails`` + live Atom feeds."""

    def fetch_chunk(self, offset: int, count: int, out_dir: Path, workers: int = 6) -> list[dict[str, Any]]:
        img_dir = out_dir / "wild_youtube_thumb"
        img_dir.mkdir(parents=True, exist_ok=True)
        try:
            rows = _fetch_hf_rows("l3afai/youtube-thumbnails", "train", offset, count, batch=40)
        except Exception as err:
            print(f"[wild_yt] HF fetch failed at offset={offset}: {err}", flush=True)
            rows = []

        def _save_row(idx: int, row: dict[str, Any]) -> dict[str, Any] | None:
            src = (row.get("image") or {}).get("src")
            vid = str(row.get("video_id") or f"{offset + idx}")
            if not src:
                return None
            try:
                raw = _http_get_bytes(src, timeout=14.0, retries=2)
            except Exception:
                return None
            p = img_dir / f"yt_{vid}.jpg"
            sz = _validate_and_save_rgb(raw, p, trim_bars=True)
            if sz is None:
                return None
            return {
                "id": f"yt_{vid}",
                "family": "wild_youtube_thumb",
                "image_path": str(p.relative_to(out_dir)).replace("\\", "/"),
                "text_boxes": [],
                "orig_wh": sz,
            }

        recs: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_save_row, i, r) for i, r in enumerate(rows)]
            for fut in as_completed(futs):
                item = fut.result()
                if item is not None:
                    recs.append(item)
        return sorted(recs, key=lambda r: r["id"])


class BehanceShowcaseStreamSource:
    """Streams fresh portfolio cover designs from Behance's public projects RSS feed."""

    def __init__(self) -> None:
        self._cached_urls: list[str] | None = None

    def _get_urls(self) -> list[str]:
        if self._cached_urls is None:
            try:
                xml = _http_get_bytes(_BEHANCE_RSS_URL, timeout=18.0, retries=3).decode("utf-8", "ignore")
                self._cached_urls = parse_behance_rss_urls(xml)
            except Exception as err:
                print(f"[wild_behance] RSS fetch failed: {err}", flush=True)
                self._cached_urls = []
        return self._cached_urls

    def fetch_chunk(self, offset: int, count: int, out_dir: Path, workers: int = 6) -> list[dict[str, Any]]:
        urls = self._get_urls()
        if not urls:
            return []
        img_dir = out_dir / "wild_behance_portfolio"
        img_dir.mkdir(parents=True, exist_ok=True)
        # Rotate cleanly when offset passes current RSS window
        picked: list[tuple[int, str]] = []
        for i in range(count):
            u = urls[(offset + i) % len(urls)]
            picked.append((offset + i, u))

        def _dl(item: tuple[int, str]) -> dict[str, Any] | None:
            idx, url808 = item
            raw: bytes | None = None
            for cand in (url808, url808.replace("/projects/808/", "/projects/404/")):
                try:
                    raw = _http_get_bytes(cand, timeout=14.0, retries=2)
                    break
                except Exception:
                    continue
            if raw is None:
                return None
            p = img_dir / f"behance_{idx:05d}.jpg"
            sz = _validate_and_save_rgb(raw, p, trim_bars=False)
            if sz is None:
                return None
            return {
                "id": f"behance_{idx:05d}",
                "family": "wild_behance_portfolio",
                "image_path": str(p.relative_to(out_dir)).replace("\\", "/"),
                "text_boxes": [],
                "orig_wh": sz,
            }

        recs: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for fut in as_completed([ex.submit(_dl, it) for it in picked]):
                it = fut.result()
                if it is not None:
                    recs.append(it)
        return sorted(recs, key=lambda r: r["id"])


class Poster100KStreamSource:
    """Streams complex composited movie/TV posters with text-region masks from ``PosterCraft/Poster100K``."""

    def fetch_chunk(self, offset: int, count: int, out_dir: Path) -> list[dict[str, Any]]:
        img_dir = out_dir / "wild_poster100k"
        img_dir.mkdir(parents=True, exist_ok=True)
        try:
            rows = _fetch_hf_rows("PosterCraft/Poster100K", "train", offset, count, batch=20)
        except Exception as err:
            print(f"[wild_poster100k] HF fetch failed at offset={offset}: {err}", flush=True)
            return []

        recs: list[dict[str, Any]] = []
        for idx, row in enumerate(rows):
            b64 = row.get("image")
            if not isinstance(b64, str) or len(b64) < 200:
                continue
            try:
                raw = base64.b64decode(b64)
            except Exception:
                continue
            pid = f"p100k_{offset + idx:05d}"
            p = img_dir / f"{pid}.jpg"
            sz = _validate_and_save_rgb(raw, p, trim_bars=False)
            if sz is None:
                continue
            recs.append(
                {
                    "id": pid,
                    "family": "wild_poster100k",
                    "image_path": str(p.relative_to(out_dir)).replace("\\", "/"),
                    "text_boxes": parse_poster100k_boxes(row.get("mask_regions")),
                    "orig_wh": sz,
                }
            )
        return recs


class GenPosterStreamSource:
    """Streams PSD-rendered commercial posters with title/layer bboxes from ``GenPoster100K``."""

    def fetch_chunk(self, offset: int, count: int, out_dir: Path, workers: int = 6) -> list[dict[str, Any]]:
        img_dir = out_dir / "wild_genposter_psd"
        img_dir.mkdir(parents=True, exist_ok=True)
        try:
            rows = _fetch_hf_rows("creative-graphic-design/GenPoster100K", "train", offset, count, batch=25)
        except Exception as err:
            print(f"[wild_genposter] HF fetch failed at offset={offset}: {err}", flush=True)
            return []

        def _dl(idx: int, row: dict[str, Any]) -> dict[str, Any] | None:
            src = (row.get("merged_image") or {}).get("src")
            if not src:
                return None
            try:
                raw = _http_get_bytes(src, timeout=16.0, retries=2)
            except Exception:
                return None
            gid = f"gp_{row.get('id', offset + idx)}"
            p = img_dir / f"{gid}.jpg"
            sz = _validate_and_save_rgb(raw, p, trim_bars=False)
            if sz is None:
                return None
            return {
                "id": gid,
                "family": "wild_genposter_psd",
                "image_path": str(p.relative_to(out_dir)).replace("\\", "/"),
                "text_boxes": parse_genposter_boxes(row.get("layers")),
                "orig_wh": sz,
            }

        recs: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for fut in as_completed([ex.submit(_dl, i, r) for i, r in enumerate(rows)]):
                it = fut.result()
                if it is not None:
                    recs.append(it)
        return sorted(recs, key=lambda r: r["id"])


class CrelloStreamSource:
    """Streams multi-layer graphic designs (social covers, YT, posters) from ``cyberagent/crello``."""

    def fetch_chunk(self, offset: int, count: int, out_dir: Path, workers: int = 6) -> list[dict[str, Any]]:
        img_dir = out_dir / "wild_crello_layered"
        img_dir.mkdir(parents=True, exist_ok=True)
        try:
            rows = _fetch_hf_rows("cyberagent/crello", "train", offset, count, batch=25)
        except Exception as err:
            print(f"[wild_crello] HF fetch failed at offset={offset}: {err}", flush=True)
            return []

        def _dl(idx: int, row: dict[str, Any]) -> dict[str, Any] | None:
            src = (row.get("preview") or {}).get("src")
            if not src:
                return None
            try:
                raw = _http_get_bytes(src, timeout=16.0, retries=2)
            except Exception:
                return None
            cid = str(row.get("id") or f"{offset + idx}")
            p = img_dir / f"crello_{cid}.jpg"
            sz = _validate_and_save_rgb(raw, p, trim_bars=False)
            if sz is None:
                return None
            return {
                "id": f"crello_{cid}",
                "family": "wild_crello_layered",
                "image_path": str(p.relative_to(out_dir)).replace("\\", "/"),
                "text_boxes": parse_crello_text_boxes(row),
                "orig_wh": sz,
            }

        recs: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for fut in as_completed([ex.submit(_dl, i, r) for i, r in enumerate(rows)]):
                it = fut.result()
                if it is not None:
                    recs.append(it)
        return sorted(recs, key=lambda r: r["id"])

"""High-purity complex graphic compositing sources (zero-disk streaming).

Provides:
1. ``score_complex_graphic_purity``: filters out minimal logos, blank slides,
   tiny icons, and low-complexity single-subject posters.
2. ``VaMuseumPosterSource``: V&A Museum official JSON + IIIF poster archive
   (4,076 graphic posters, 1965+ modern graphic montage / typography focus).
3. ``CreativePsdStreamSource``: direct HuggingFace Parquet streaming of CVPR 2026
   ``creative-graphic-design/CreativePSD`` keeping strictly ``total_layers >= 18``.
4. ``PosterTerritorySource``: international graphic poster competition archive
   WordPress API (deduplicating resized thumbnails).
5. ``EditorialGraphicWebSource``: PeopleOfPrint (graphic-design category),
   Abduzeedo RSS, and Mindsparkle RSS (editorial/packaging/experimental print).
6. ``LocalComplexFolderSource``: hot-pluggable local directory reader supporting
   extensionless CDN images saved from browsers.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import re
import urllib.request
from pathlib import Path
from typing import Any, Iterator

import numpy as np
from PIL import Image

_UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
_IMG_RE = re.compile(r"https?://[^\s\"'<>]+\.(?:jpg|jpeg|png|webp)", re.I)
_WP_SIZE_RE = re.compile(r"-\d+x\d+(?=\.(?:jpg|jpeg|png|webp)$)", re.I)


def _http_get_bytes(url: str, timeout: int = 18) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": _UA})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _http_get_pil(url: str, min_side: int = 380, timeout: int = 14) -> tuple[Image.Image, str] | None:
    raw = _http_get_bytes(url, timeout=timeout)
    h = hashlib.sha1(raw).hexdigest()
    im = Image.open(io.BytesIO(raw)).convert("RGB")
    if min(im.size) < min_side:
        return None
    return im, h


def _pil_sha1(im: Image.Image) -> str:
    thumb = im.resize((64, 64), Image.BILINEAR)
    return hashlib.sha1(thumb.tobytes()).hexdigest()


def score_complex_graphic_purity(pil_rgb: Image.Image) -> dict[str, Any]:
    """Score whether an image is a dense multi-island complex graphic design."""
    w, h = pil_rgb.size
    mn, mx = min(w, h), max(w, h)
    if mn < 380 or (mx / float(max(1, mn))) > 3.2:
        return {
            "passed": False,
            "reason": "size_or_aspect",
            "edge_mean": 0.0,
            "edge_active_frac": 0.0,
            "spatial_entropy": 0.0,
            "peak_count": 0,
            "complexity": 0.0,
        }

    small = pil_rgb.resize((160, 160), Image.BILINEAR)
    arr = np.asarray(small, dtype=np.float32) / 255.0
    lum = 0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]

    gx = np.abs(lum[:, 2:] - lum[:, :-2])[1:-1, :]
    gy = np.abs(lum[2:, :] - lum[:-2, :])[:, 1:-1]
    grad = np.sqrt(gx * gx + gy * gy + 1e-8)
    edge_mean = float(grad.mean())
    edge_active_frac = float((grad > 0.08).mean())

    # 4x4 patch contrast + chroma energy -> entropy
    c_max = arr.max(axis=2)
    c_min = arr.min(axis=2)
    sat = (c_max - c_min) / np.maximum(c_max, 1e-4)
    patches = []
    for py in range(4):
        for px in range(4):
            y0, y1 = py * 40, (py + 1) * 40
            x0, x1 = px * 40, (px + 1) * 40
            p_l = lum[y0:y1, x0:x1]
            p_s = sat[y0:y1, x0:x1]
            patches.append(float(p_l.std()) + 0.35 * float(p_s.mean()))
    p_arr = np.maximum(np.asarray(patches, dtype=np.float32), 1e-6)
    p_prob = p_arr / float(p_arr.sum())
    spatial_entropy = float(-np.sum(p_prob * np.log(np.maximum(p_prob, 1e-8))))

    # 16x16 multi-peak count (combined edge + chroma energy)
    e16 = np.zeros((16, 16), dtype=np.float32)
    for py in range(16):
        for px in range(16):
            y0, y1 = py * 10, (py + 1) * 10
            x0, x1 = px * 10, (px + 1) * 10
            p_l = lum[y0:y1, x0:x1]
            p_s = sat[y0:y1, x0:x1]
            p_gx = float(np.abs(np.diff(p_l, axis=1)).mean())
            p_gy = float(np.abs(np.diff(p_l, axis=0)).mean())
            e16[py, px] = (p_gx + p_gy) + 0.25 * float(p_s.std()) + 0.12 * float(p_l.std())

    e_max = float(e16.max())
    thr = 0.38 * e_max
    work = e16.copy()
    peaks = 0
    for _ in range(12):
        idx = int(np.argmax(work))
        val = float(work.flat[idx])
        if val <= thr or val <= 1e-5:
            break
        peaks += 1
        ry, rx = divmod(idx, 16)
        y0, y1 = max(0, ry - 2), min(16, ry + 3)
        x0, x1 = max(0, rx - 2), min(16, rx + 3)
        work[y0:y1, x0:x1] = -1.0

    # Spatial entropy over 16 patches has theoretical max ln(16) ~ 2.77
    passed = (
        edge_mean >= 0.038
        and edge_active_frac >= 0.10
        and peaks >= 3
        and spatial_entropy >= 1.65
    )
    complexity = round(min(5.0, edge_mean * 18.0 + peaks * 0.28 + spatial_entropy * 0.45), 3)
    return {
        "passed": bool(passed),
        "reason": "ok" if passed else "low_complexity",
        "edge_mean": round(edge_mean, 4),
        "edge_active_frac": round(edge_active_frac, 4),
        "spatial_entropy": round(spatial_entropy, 4),
        "peak_count": int(peaks),
        "complexity": complexity,
    }


def _extract_psd_boxes(layer_info_raw: Any, orig_wh: tuple[int, int]) -> list[tuple[float, float, float, float, float]]:
    """Best-effort extraction of normalized ``(x0,y0,x1,y1,w)`` layer bboxes from CreativePSD."""
    if not layer_info_raw:
        return []
    try:
        info = json.loads(layer_info_raw) if isinstance(layer_info_raw, str) else layer_info_raw
    except Exception:
        return []
    w_im, h_im = float(max(1, orig_wh[0])), float(max(1, orig_wh[1]))
    boxes: list[tuple[float, float, float, float, float]] = []

    def _walk(node: Any) -> None:
        if len(boxes) >= 24:
            return
        if isinstance(node, list):
            for ch in node:
                _walk(ch)
            return
        if not isinstance(node, dict):
            return
        bb = node.get("bbox") or node.get("bounds") or node.get("box")
        if isinstance(bb, (list, tuple)) and len(bb) == 4:
            try:
                x0, y0, x1, y1 = [float(v) for v in bb]
                if max(abs(x0), abs(y0), abs(x1), abs(y1)) > 2.0:
                    x0, x1 = x0 / w_im, x1 / w_im
                    y0, y1 = y0 / h_im, y1 / h_im
                if x1 > x0 and y1 > y0:
                    area = (x1 - x0) * (y1 - y0)
                    if 0.002 < area < 0.72:
                        is_text = "text" in str(node.get("type", "")).lower() or "text" in str(node.get("kind", "")).lower()
                        boxes.append((max(0.0, x0), max(0.0, y0), min(1.0, x1), min(1.0, y1), 1.0 if is_text else 0.55))
            except Exception:
                pass
        for k in ("children", "layers", "items"):
            if k in node:
                _walk(node[k])

    _walk(info)
    return boxes


class VaMuseumPosterSource:
    """Zero-disk stream from V&A Museum poster collection API (1965+ graphic design)."""

    def __init__(self, split: str = "train", seed: int = 12, year_from: int = 1965) -> None:
        self.split = split
        self.year_from = year_from
        self.page = 1 if split == "val" else 2 + (seed % 8)
        self.seen: set[str] = set()
        self.seen_sha: set[str] = set()
        self._buf: list[tuple[str, str]] = []

    def _refill(self) -> None:
        url = (
            f"https://api.vam.ac.uk/v2/objects/search?q=poster"
            f"&year_made_from={self.year_from}&images_exist=1&page_size=40&page={self.page}"
        )
        self.page += 1
        try:
            data = json.loads(_http_get_bytes(url, timeout=14).decode("utf-8", "ignore"))
        except Exception:
            return
        for rec in data.get("records", []):
            iid = rec.get("_primaryImageId")
            oid = str(rec.get("systemNumber", iid or ""))
            if not iid or oid in self.seen:
                continue
            h_mod = int(hashlib.md5(oid.encode("utf-8")).hexdigest()[:8], 16) % 15
            if self.split == "val" and h_mod != 0 and self.page > 3:
                continue
            if self.split == "train" and h_mod == 0:
                continue
            self.seen.add(oid)
            self._buf.append((oid, f"https://framemark.vam.ac.uk/collections/{iid}/full/!700,700/0/default.jpg"))

    def next_batch(self, count: int) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        tries = 0
        while len(out) < count and tries < count * 5:
            if not self._buf:
                self._refill()
                if not self._buf:
                    break
            oid, img_url = self._buf.pop(0)
            tries += 1
            try:
                got = _http_get_pil(img_url, min_side=380, timeout=12)
            except Exception:
                continue
            if got is None:
                continue
            im, sha = got
            if sha in self.seen_sha:
                continue
            purity = score_complex_graphic_purity(im)
            if not purity["passed"]:
                continue
            self.seen_sha.add(sha)
            out.append({"source": "va_museum", "id": oid, "pil_rgb": im, "boxes": None, "purity": purity})
        return out


class HardMinedWildGraphicSource:
    """Fast zero-disk hard miner over GenPoster100K, Poster100K, and Crello.

    Strictly keeps only ultra-dense multi-island designs satisfying:
    ``edge_mean >= 0.055``, ``edge_active_frac >= 0.16``, ``peak_count >= 5``,
    and ``spatial_entropy >= 2.05`` (plus optional PSD/text box bonus).
    """

    def __init__(self, split: str = "train", seed: int = 12) -> None:
        import tempfile
        from adapters.wild_sources import CrelloStreamSource, GenPosterStreamSource, Poster100KStreamSource

        self.split = split
        self._tmpdir_obj = tempfile.TemporaryDirectory(prefix="jt_hardmine_")
        self._tmpdir = Path(self._tmpdir_obj.name)
        self.sources = [
            ("genposter_hard", GenPosterStreamSource(), 0 if split == "val" else 200 + (seed % 500)),
            ("poster100k_hard", Poster100KStreamSource(), 0 if split == "val" else 200 + (seed % 500)),
            ("crello_hard", CrelloStreamSource(), 0 if split == "val" else 200 + (seed % 500)),
        ]
        self._offsets = [s[2] for s in self.sources]
        self._src_idx = 0
        self.seen_sha: set[str] = set()
        self._buf: list[dict[str, Any]] = []

    def close(self) -> None:
        try:
            self._tmpdir_obj.cleanup()
        except Exception:
            pass

    @staticmethod
    def _is_hard_complex(purity: dict[str, Any], n_boxes: int) -> bool:
        if not purity["passed"]:
            return False
        if (
            purity["edge_mean"] >= 0.055
            and purity["edge_active_frac"] >= 0.16
            and purity["peak_count"] >= 5
            and purity["spatial_entropy"] >= 2.05
        ):
            return True
        if n_boxes >= 6 and purity["edge_mean"] >= 0.045 and purity["peak_count"] >= 4 and purity["spatial_entropy"] >= 1.95:
            return True
        return False

    def _refill_one(self) -> None:
        idx = self._src_idx % len(self.sources)
        self._src_idx += 1
        label, src, _ = self.sources[idx]
        off = self._offsets[idx]
        self._offsets[idx] += 40
        recs = src.fetch_chunk(off, 40, self._tmpdir)
        for rec in recs:
            p = self._tmpdir / rec["image_path"]
            try:
                with Image.open(p) as im_f:
                    im = im_f.convert("RGB").copy()
            except Exception:
                continue
            finally:
                try:
                    p.unlink(missing_ok=True)
                except Exception:
                    pass
            if min(im.size) < 380:
                continue
            sha = _pil_sha1(im)
            if sha in self.seen_sha:
                continue
            boxes = rec.get("text_boxes") or []
            purity = score_complex_graphic_purity(im)
            if not self._is_hard_complex(purity, len(boxes)):
                continue
            self.seen_sha.add(sha)
            self._buf.append(
                {
                    "source": label,
                    "id": rec.get("id", f"{label}_{off}"),
                    "pil_rgb": im,
                    "boxes": boxes or None,
                    "purity": purity,
                }
            )

    def next_batch(self, count: int) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        tries = 0
        while len(out) < count and tries < 9:
            if not self._buf:
                self._refill_one()
                tries += 1
                if not self._buf:
                    continue
            take = min(len(self._buf), count - len(out))
            out.extend(self._buf[:take])
            self._buf = self._buf[take:]
        return out


class CreativePsdStreamSource:
    """Direct HF Parquet streaming of CVPR 2026 ``CreativePSD`` (``total_layers >= 18``)."""

    def __init__(self, split: str = "train", min_layers: int = 18, seed: int = 12) -> None:
        self.split = split
        self.min_layers = int(min_layers)
        if split == "val":
            self.shards = list(range(0, 10))
        else:
            import random

            rng = random.Random(seed)
            self.shards = list(range(10, 512))
            rng.shuffle(self.shards)
        self._shard_idx = 0
        self._buf: list[dict[str, Any]] = []
        self.failed_shards = 0

    def _refill(self) -> None:
        import pyarrow.parquet as pq

        attempts = 0
        while not self._buf and self._shard_idx < len(self.shards) and attempts < 4:
            shard = self.shards[self._shard_idx]
            self._shard_idx += 1
            attempts += 1
            url = (
                "https://huggingface.co/datasets/creative-graphic-design/CreativePSD/"
                f"resolve/main/data/train-{shard:05d}-of-00512.parquet"
            )
            try:
                raw = _http_get_bytes(url, timeout=35)
                tbl = pq.read_table(
                    io.BytesIO(raw),
                    columns=["psd_name", "total_layers", "final_rendering", "layer_info_json"],
                )
                cols = tbl.to_pydict()
                del raw, tbl
            except Exception:
                self.failed_shards += 1
                continue

            names = cols.get("psd_name", [])
            layers = cols.get("total_layers", [])
            renders = cols.get("final_rendering", [])
            linfos = cols.get("layer_info_json", [])
            order = sorted(range(len(layers)), key=lambda i: int(layers[i] or 0), reverse=True)
            for i in order:
                tl = int(layers[i] or 0)
                if tl < self.min_layers:
                    continue
                fr = renders[i]
                b = fr.get("bytes") if isinstance(fr, dict) else None
                if not b:
                    continue
                try:
                    im = Image.open(io.BytesIO(b)).convert("RGB")
                except Exception:
                    continue
                if min(im.size) < 380:
                    continue
                purity = score_complex_graphic_purity(im)
                if not purity["passed"]:
                    continue
                boxes = _extract_psd_boxes(linfos[i] if i < len(linfos) else None, im.size)
                self._buf.append(
                    {
                        "source": "creative_psd",
                        "id": str(names[i] or f"s{shard}_{i}"),
                        "total_layers": tl,
                        "pil_rgb": im,
                        "boxes": boxes or None,
                        "purity": purity,
                    }
                )

    def next_batch(self, count: int) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        tries = 0
        while len(out) < count and tries < 6:
            if not self._buf:
                self._refill()
                tries += 1
                if not self._buf:
                    break
            take = min(len(self._buf), count - len(out))
            out.extend(self._buf[:take])
            self._buf = self._buf[take:]
        return out


class PosterTerritorySource:
    """Zero-disk stream from PosterTerritory international poster archive WP API."""

    def __init__(self, split: str = "train", seed: int = 12) -> None:
        self.split = split
        self.page = 1 if split == "val" else 2 + (seed % 10)
        self.seen: set[str] = set()
        self.seen_sha: set[str] = set()
        self._buf: list[tuple[str, str]] = []

    def _refill(self) -> None:
        url = f"https://posterterritory.com/wp-json/wp/v2/posts?per_page=15&page={self.page}&_fields=id,title,content"
        self.page += 1
        try:
            posts = json.loads(_http_get_bytes(url, timeout=14).decode("utf-8", "ignore"))
        except Exception:
            return
        if not isinstance(posts, list):
            return
        for p in posts:
            html = p.get("content", {}).get("rendered", "")
            raw_urls = _IMG_RE.findall(html)
            # Deduplicate WordPress scaled thumbnails (keep base/original URL)
            dedup: list[str] = []
            seen_keys: set[str] = set()
            for u in raw_urls:
                ul = u.lower()
                if any(k in ul for k in ("gravatar", "avatar", "logo", "icon", "150x150", "300x")):
                    continue
                key = _WP_SIZE_RE.sub("", u).split("?")[0]
                if key in seen_keys or key in self.seen:
                    continue
                seen_keys.add(key)
                self.seen.add(key)
                dedup.append(u)
            for idx, u in enumerate(dedup[:2]):
                self._buf.append((f"pt_{p.get('id', 0)}_{idx}", u))

    def next_batch(self, count: int) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        tries = 0
        while len(out) < count and tries < count * 5:
            if not self._buf:
                self._refill()
                if not self._buf:
                    break
            oid, img_url = self._buf.pop(0)
            tries += 1
            try:
                got = _http_get_pil(img_url, min_side=380, timeout=12)
            except Exception:
                continue
            if got is None:
                continue
            im, sha = got
            if sha in self.seen_sha:
                continue
            purity = score_complex_graphic_purity(im)
            if not purity["passed"]:
                continue
            self.seen_sha.add(sha)
            out.append({"source": "poster_territory", "id": oid, "pil_rgb": im, "boxes": None, "purity": purity})
        return out


class EditorialGraphicWebSource:
    """Zero-disk stream interleaving PeopleOfPrint (graphic-design), Abduzeedo & Mindsparkle."""

    def __init__(self, split: str = "train", seed: int = 12) -> None:
        self.split = split
        self.pop_page = 1 if split == "val" else 2 + (seed % 8)
        self.rss_loaded = False
        self.seen: set[str] = set()
        self.seen_sha: set[str] = set()
        self._rss_buf: list[tuple[str, str, str]] = []
        self._pop_buf: list[tuple[str, str, str]] = []
        self._toggle = 0

    @staticmethod
    def _clean_pop_url(u: str) -> str:
        for prefix in ("https://i0.wp.com/", "https://i1.wp.com/", "https://i2.wp.com/"):
            if u.startswith(prefix):
                u = "https://" + u[len(prefix) :]
        return u.split("?")[0]

    def _refill_rss(self) -> None:
        if self.rss_loaded:
            return
        self.rss_loaded = True
        feeds = [
            ("abduzeedo", "https://abduzeedo.com/rss.xml"),
            ("mindsparkle", "https://mindsparklemag.com/feed/"),
        ]
        for tag, feed_url in feeds:
            try:
                xml = _http_get_bytes(feed_url, timeout=12).decode("utf-8", "ignore")
            except Exception:
                continue
            items = re.findall(r"<item>(.*?)</item>", xml, re.S)
            for idx, it in enumerate(items):
                for u in _IMG_RE.findall(it):
                    ul = u.lower()
                    if any(k in ul for k in ("logo", "icon", "avatar", "150x150", "gravatar")):
                        continue
                    cu = _WP_SIZE_RE.sub("", u).split("?")[0]
                    if cu in self.seen:
                        continue
                    self.seen.add(cu)
                    self._rss_buf.append((tag, f"{tag}_{idx}", u))
                    break

    def _refill_pop(self) -> None:
        url = (
            "https://www.peopleofprint.com/wp-json/wp/v2/posts"
            f"?categories=54&per_page=15&page={self.pop_page}&_fields=id,content"
        )
        self.pop_page += 1
        try:
            posts = json.loads(_http_get_bytes(url, timeout=14).decode("utf-8", "ignore"))
        except Exception:
            return
        if not isinstance(posts, list):
            return
        for p in posts:
            html = p.get("content", {}).get("rendered", "")
            picked = 0
            for raw_u in _IMG_RE.findall(html):
                u = self._clean_pop_url(raw_u)
                ul = u.lower()
                if any(k in ul for k in ("logo", "icon", "avatar", "150x150", "gravatar")):
                    continue
                if u in self.seen:
                    continue
                self.seen.add(u)
                self._pop_buf.append(("peopleofprint", f"pop_{p.get('id', 0)}_{picked}", u))
                picked += 1
                if picked >= 2:
                    break

    def _pop_next(self) -> tuple[str, str, str] | None:
        if not self.rss_loaded and self.split == "train":
            self._refill_rss()
        if not self._pop_buf:
            self._refill_pop()
        self._toggle += 1
        if self._toggle % 2 == 0 and self._rss_buf:
            return self._rss_buf.pop(0)
        if self._pop_buf:
            return self._pop_buf.pop(0)
        if self._rss_buf:
            return self._rss_buf.pop(0)
        return None

    def next_batch(self, count: int) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        tries = 0
        while len(out) < count and tries < count * 5:
            cand = self._pop_next()
            if cand is None:
                break
            tag, oid, img_url = cand
            tries += 1
            try:
                got = _http_get_pil(img_url, min_side=380, timeout=12)
            except Exception:
                continue
            if got is None:
                continue
            im, sha = got
            if sha in self.seen_sha:
                continue
            purity = score_complex_graphic_purity(im)
            if not purity["passed"]:
                continue
            self.seen_sha.add(sha)
            out.append({"source": tag, "id": oid, "pil_rgb": im, "boxes": None, "purity": purity})
        return out


class LocalComplexFolderSource:
    """Hot-pluggable local directory reader (supports manifest.json + extensionless/GIF/PNG files)."""

    def __init__(self, folder: str | Path | None, min_side: int = 480, seed: int = 20261228) -> None:
        self.folder = Path(folder) if folder else None
        self.min_side = int(min_side)
        self.seed = int(seed)
        self._items: list[dict[str, Any]] | None = None
        self._cursor = 0

    @staticmethod
    def _decode_rgb(raw: bytes) -> Image.Image:
        with Image.open(io.BytesIO(raw)) as im:
            if getattr(im, "is_animated", False):
                im.seek(0)
            return im.convert("RGB").copy()

    def _scan_manifest(self, manifest_path: Path) -> list[dict[str, Any]]:
        import random

        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        entries = data.get("items") or []
        by_cat: dict[str, list[dict[str, Any]]] = {"A": [], "B": [], "C": [], "D": []}
        other: list[dict[str, Any]] = []
        seen_hashes: set[str] = set()
        assert self.folder is not None

        for ent in entries:
            rel = ent.get("file")
            if not rel:
                continue
            p = self.folder / rel
            if not p.is_file():
                continue
            try:
                raw = p.read_bytes()
                h = hashlib.sha1(raw).hexdigest()
                if h in seen_hashes:
                    continue
                im = self._decode_rgb(raw)
                seen_hashes.add(h)
            except Exception:
                continue
            cat = str(ent.get("category") or "").strip().upper()[:1]
            item = {
                "source": f"local_{cat or 'X'}",
                "id": str(ent.get("asset_id") or p.name),
                "category": cat or "X",
                "path": str(p),
                "pil_rgb": im,
                "boxes": None,
                "purity": ent.get("qc") or score_complex_graphic_purity(im),
            }
            if cat in by_cat:
                by_cat[cat].append(item)
            else:
                other.append(item)

        rng = random.Random(self.seed)
        for lst in by_cat.values():
            rng.shuffle(lst)
        rng.shuffle(other)

        # Stratified 4:3:2:1 interleaving (e.g. 20 A + 15 B + 10 C + 5 D = 50/chunk)
        weights = [("A", 4), ("B", 3), ("C", 2), ("D", 1)]
        idx_map = {k: 0 for k in by_cat}
        interleaved: list[dict[str, Any]] = []
        while True:
            added = False
            for cat, w in weights:
                lst = by_cat[cat]
                pos = idx_map[cat]
                if pos < len(lst):
                    take = min(w, len(lst) - pos)
                    interleaved.extend(lst[pos : pos + take])
                    idx_map[cat] = pos + take
                    added = True
            if not added:
                break
        interleaved.extend(other)
        print(
            f"[local_pool] Loaded {len(interleaved)} curated manifest items "
            f"(A={len(by_cat['A'])}, B={len(by_cat['B'])}, C={len(by_cat['C'])}, D={len(by_cat['D'])})",
            flush=True,
        )
        return interleaved

    def _scan(self) -> list[dict[str, Any]]:
        if self.folder is None or not self.folder.is_dir():
            return []
        manifest_path = self.folder / "manifest.json"
        if manifest_path.is_file():
            try:
                return self._scan_manifest(manifest_path)
            except Exception as err:
                print(f"[local_pool] manifest read failed ({err}); falling back to recursive scan", flush=True)
        seen_hashes: set[str] = set()
        found: list[dict[str, Any]] = []
        for p in sorted(self.folder.rglob("*")):
            if not p.is_file():
                continue
            if p.suffix.lower() in {".html", ".htm", ".css", ".js", ".json", ".txt", ".md", ".xml", ".svg", ".csv"}:
                continue
            try:
                raw = p.read_bytes()
                if len(raw) < 12_000:
                    continue
                h = hashlib.sha1(raw).hexdigest()
                if h in seen_hashes:
                    continue
                im = self._decode_rgb(raw)
                if min(im.size) < self.min_side:
                    continue
                purity = score_complex_graphic_purity(im)
                if not purity["passed"]:
                    continue
                seen_hashes.add(h)
                found.append(
                    {
                        "source": "local_pool",
                        "id": p.name,
                        "path": str(p),
                        "pil_rgb": im,
                        "boxes": None,
                        "purity": purity,
                    }
                )
            except Exception:
                continue
        return found

    def count(self) -> int:
        if self._items is None:
            self._items = self._scan()
        return len(self._items)

    def next_batch(self, count: int) -> list[dict[str, Any]]:
        if self._items is None:
            self._items = self._scan()
            print(f"[local_pool] {self.folder}: {len(self._items)} images ready", flush=True)
        if not self._items:
            return []
        out: list[dict[str, Any]] = []
        for _ in range(min(count, len(self._items))):
            out.append(self._items[self._cursor % len(self._items)])
            self._cursor += 1
        return out

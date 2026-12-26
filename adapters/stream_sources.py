#!/usr/bin/env python3
"""Ephemeral streaming data sources and visual audit helpers for Jiangtun.

Stdlib + Pillow + NumPy only (strictly NO ``torch`` import). Supports:
- ``HttpRangeFile``: seekable HTTP Range reader with block caching so remote
  zip archives can be queried and partially extracted without downloading the
  full archive.
- ``Imp1kStreamSource``: round-robin category-interleaved streaming from
  ``imp1k.zip`` via HTTP Range requests.
- ``SaliconHfStreamSource``: paginated HuggingFace Hub tree API streaming from
  ``TPagent/salicon``.
- ``UdeEphemeralSource``: on-demand anchor synthesis via ``adapters/ude_synth.py``.
- ``audit_chunk`` & ``render_audit_sheet``: automated integrity gating and
  4x4 contact-sheet rendering for human visual verification.
"""

from __future__ import annotations

import concurrent.futures
import http.client
import io
import json
import re
import ssl
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
import zlib
from collections import OrderedDict, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

DEFAULT_USER_AGENT = "jiangtun/0.1"
DEFAULT_IMP1K_URL = "https://predimportance.mit.edu/data/imp1k.zip"
DEFAULT_UEYES_URL = "https://zenodo.org/api/records/8010312/files/UEyes_dataset.zip/content"
DEFAULT_PKU_POSTER_API = "https://datasets-server.huggingface.co/rows"
DEFAULT_SALICON_REPO = "TPagent/salicon"
_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}
_NEXT_LINK_RE = re.compile(r'<([^>]+)>;\s*rel="next"', re.IGNORECASE)
_CONTENT_RANGE_RE = re.compile(r"bytes\s+\d+-\d+/(\d+|\*)", re.IGNORECASE)

_RETRYABLE_EXCS = (
    urllib.error.HTTPError,
    urllib.error.URLError,
    ssl.SSLError,
    http.client.IncompleteRead,
    http.client.HTTPException,
    TimeoutError,
    OSError,
)


def _make_ssl_context() -> ssl.SSLContext:
    """Create a TLS context tolerant of legacy servers closing without close_notify."""
    ctx = ssl.create_default_context()
    ctx.options |= getattr(ssl, "OP_IGNORE_UNEXPECTED_EOF", 0x80000)
    return ctx


def _urlopen_with_retry(
    req: urllib.request.Request,
    *,
    timeout: float = 30.0,
    retries: int = 4,
) -> Any:
    """Execute an HTTP request with bounded retry, SSL EOF tolerance, and backoff."""
    ctx = _make_ssl_context()
    last_exc: Exception | None = None
    for attempt in range(max(1, retries)):
        try:
            cur_req = req
            if attempt > 0:
                headers = dict(req.headers)
                headers["Connection"] = "close"
                cur_req = urllib.request.Request(req.full_url, headers=headers, method=req.get_method())
            return urllib.request.urlopen(cur_req, timeout=timeout, context=ctx)
        except _RETRYABLE_EXCS as exc:
            last_exc = exc
            if isinstance(exc, urllib.error.HTTPError) and 400 <= exc.code < 500 and exc.code not in (408, 429):
                raise
            if attempt + 1 < retries:
                if isinstance(exc, urllib.error.HTTPError) and exc.code == 429:
                    time.sleep(1.5 * (2**attempt))
                else:
                    time.sleep(0.6 * (2**attempt))
    assert last_exc is not None
    raise last_exc


def _fetch_bytes_with_retry(
    req: urllib.request.Request,
    *,
    timeout: float = 30.0,
    retries: int = 4,
) -> bytes:
    """Fetch full HTTP response body with retries covering both connect and read."""
    ctx = _make_ssl_context()
    last_exc: Exception | None = None
    for attempt in range(max(1, retries)):
        try:
            cur_req = req
            if attempt > 0:
                headers = dict(req.headers)
                headers["Connection"] = "close"
                cur_req = urllib.request.Request(req.full_url, headers=headers, method=req.get_method())
            with urllib.request.urlopen(cur_req, timeout=timeout, context=ctx) as resp:
                return resp.read()
        except _RETRYABLE_EXCS as exc:
            last_exc = exc
            if isinstance(exc, urllib.error.HTTPError) and 400 <= exc.code < 500 and exc.code not in (408, 429):
                raise
            if attempt + 1 < retries:
                if isinstance(exc, urllib.error.HTTPError) and exc.code == 429:
                    time.sleep(1.5 * (2**attempt))
                else:
                    time.sleep(0.6 * (2**attempt))
    assert last_exc is not None
    raise last_exc


def _download_file(
    url: str,
    dest: Path,
    *,
    timeout: float = 30.0,
    retries: int = 4,
    user_agent: str = DEFAULT_USER_AGENT,
) -> None:
    """Download a single URL to disk atomically with retry."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": user_agent})
    data = _fetch_bytes_with_retry(req, timeout=timeout, retries=retries)
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_bytes(data)
    tmp.replace(dest)


def _parse_next_link(link_header: str | None) -> str | None:
    """Extract rel=\"next\" URL from an HTTP Link header."""
    if not link_header:
        return None
    match = _NEXT_LINK_RE.search(link_header)
    return match.group(1) if match else None


def _extract_zip_member_direct(
    url: str,
    total_size: int,
    zinfo: zipfile.ZipInfo,
    *,
    timeout: float = 18.0,
    retries: int = 3,
    user_agent: str = DEFAULT_USER_AGENT,
) -> bytes:
    """Statelessly fetch, decompress, and CRC-verify one ZIP/ZIP64 member via HTTP Range."""
    fname_len_est = len(zinfo.filename.encode("utf-8", errors="replace"))
    start = int(zinfo.header_offset)
    end = min(int(total_size) - 1, start + 30 + fname_len_est + 512 + int(zinfo.compress_size))
    req = urllib.request.Request(
        url,
        headers={"User-Agent": user_agent, "Range": f"bytes={start}-{end}"},
    )
    raw = _fetch_bytes_with_retry(req, timeout=timeout, retries=retries)
    if len(raw) < 30 or raw[:4] != b"PK\x03\x04":
        raise zipfile.BadZipFile(f"Invalid local header for {zinfo.filename}")
    fname_len, extra_len = struct.unpack("<HH", raw[26:30])
    data_start = 30 + fname_len + extra_len
    needed_total = data_start + int(zinfo.compress_size)
    if len(raw) < needed_total:
        tail_start = start + len(raw)
        tail_end = min(int(total_size) - 1, start + needed_total - 1)
        tail_req = urllib.request.Request(
            url,
            headers={"User-Agent": user_agent, "Range": f"bytes={tail_start}-{tail_end}"},
        )
        raw = raw + _fetch_bytes_with_retry(tail_req, timeout=timeout, retries=retries)
    comp = raw[data_start : data_start + int(zinfo.compress_size)]
    if zinfo.compress_type == zipfile.ZIP_STORED:
        out = comp
    elif zinfo.compress_type == zipfile.ZIP_DEFLATED:
        out = zlib.decompress(comp, -15)
    else:
        raise zipfile.BadZipFile(f"Unsupported compression {zinfo.compress_type} for {zinfo.filename}")
    actual_crc = zlib.crc32(out) & 0xFFFFFFFF
    expected_crc = int(zinfo.CRC) & 0xFFFFFFFF
    if actual_crc != expected_crc:
        raise zipfile.BadZipFile(
            f"CRC mismatch for {zinfo.filename}: expected {expected_crc:#x}, got {actual_crc:#x}"
        )
    return out


class HttpRangeFile(io.RawIOBase):
    """Seekable read-only file backed by HTTP ``Range: bytes=start-end`` requests.

    Uses a bounded block cache so ``zipfile.ZipFile`` reads only the central
    directory and the requested member entries instead of the full archive.
    """

    def __init__(
        self,
        url: str,
        *,
        block_size: int = 65536,
        max_cached_blocks: int = 64,
        timeout: float = 30.0,
        retries: int = 3,
        user_agent: str = DEFAULT_USER_AGENT,
    ) -> None:
        super().__init__()
        self.url = url
        self.block_size = max(4096, int(block_size))
        self.max_cached_blocks = max(4, int(max_cached_blocks))
        self.timeout = timeout
        self.retries = retries
        self.user_agent = user_agent
        self._pos = 0
        self._cache: OrderedDict[int, bytes] = OrderedDict()
        self.bytes_downloaded = 0
        self.size = self._probe_size()

    def _probe_size(self) -> int:
        head_req = urllib.request.Request(
            self.url,
            method="HEAD",
            headers={"User-Agent": self.user_agent},
        )
        try:
            with _urlopen_with_retry(head_req, timeout=self.timeout, retries=self.retries) as resp:
                length = resp.headers.get("Content-Length")
                if length and length.isdigit():
                    return int(length)
        except Exception:
            pass

        range_req = urllib.request.Request(
            self.url,
            headers={"User-Agent": self.user_agent, "Range": "bytes=0-0"},
        )
        with _urlopen_with_retry(range_req, timeout=self.timeout, retries=self.retries) as resp:
            content_range = resp.headers.get("Content-Range", "")
            match = _CONTENT_RANGE_RE.search(content_range)
            if match and match.group(1) != "*":
                self.bytes_downloaded += 1
                return int(match.group(1))
            length = resp.headers.get("Content-Length")
            if length and length.isdigit() and resp.status == 200:
                data = resp.read()
                self.bytes_downloaded += len(data)
                return len(data)
        raise RuntimeError(f"Could not determine remote file size for {self.url}")

    def _fetch_range(self, start: int, end_inclusive: int) -> bytes:
        if end_inclusive < start:
            return b""
        req = urllib.request.Request(
            self.url,
            headers={
                "User-Agent": self.user_agent,
                "Range": f"bytes={start}-{end_inclusive}",
            },
        )
        data = _fetch_bytes_with_retry(req, timeout=self.timeout, retries=self.retries)
        self.bytes_downloaded += len(data)
        expected = end_inclusive - start + 1
        if len(data) > expected:
            return data[:expected]
        return data

    def _read_block(self, block_idx: int) -> bytes:
        cached = self._cache.get(block_idx)
        if cached is not None:
            self._cache.move_to_end(block_idx)
            return cached
        start = block_idx * self.block_size
        if start >= self.size:
            return b""
        end = min(self.size - 1, start + self.block_size - 1)
        data = self._fetch_range(start, end)
        self._cache[block_idx] = data
        self._cache.move_to_end(block_idx)
        while len(self._cache) > self.max_cached_blocks:
            self._cache.popitem(last=False)
        return data

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            new_pos = int(offset)
        elif whence == io.SEEK_CUR:
            new_pos = self._pos + int(offset)
        elif whence == io.SEEK_END:
            new_pos = self.size + int(offset)
        else:
            raise ValueError(f"Invalid whence value: {whence}")
        if new_pos < 0:
            raise ValueError(f"Negative seek position: {new_pos}")
        self._pos = new_pos
        return self._pos

    def read(self, size: int = -1) -> bytes:
        if self._pos >= self.size:
            return b""
        if size is None or size < 0:
            end = self.size
        else:
            end = min(self.size, self._pos + int(size))
        if end <= self._pos:
            return b""

        # For large contiguous reads (e.g., extracting an image entry), fetch directly.
        span = end - self._pos
        if span > self.block_size * 2:
            data = self._fetch_range(self._pos, end - 1)
            self._pos += len(data)
            return data

        out = bytearray()
        while self._pos < end:
            block_idx = self._pos // self.block_size
            block_off = self._pos % self.block_size
            block = self._read_block(block_idx)
            if not block or block_off >= len(block):
                break
            take = min(end - self._pos, len(block) - block_off)
            out.extend(block[block_off : block_off + take])
            self._pos += take
        return bytes(out)

    def readinto(self, b: Any) -> int:
        view = memoryview(b).cast("B")
        data = self.read(len(view))
        n = len(data)
        view[:n] = data
        return n


class Imp1kStreamSource:
    """Streams paired images and saliency maps from ``imp1k.zip`` via HTTP Range."""

    def __init__(
        self,
        url: str = DEFAULT_IMP1K_URL,
        *,
        timeout: float = 20.0,
        retries: int = 5,
        max_workers: int = 4,
    ) -> None:
        self.url = url
        self.timeout = timeout
        self.retries = retries
        self.max_workers = max(1, int(max_workers))
        self._remote: HttpRangeFile | None = None
        self._zf: zipfile.ZipFile | None = None
        self._cached_pairs: list[tuple[str, str, str, str]] | None = None

    def _ensure_open(self) -> tuple[zipfile.ZipFile, list[tuple[str, str, str, str]]]:
        if self._zf is None or self._cached_pairs is None:
            self._remote = HttpRangeFile(self.url, timeout=self.timeout, retries=self.retries)
            self._zf = zipfile.ZipFile(self._remote, "r")
            self._cached_pairs = self.pair_zip_names(self._zf.namelist())
        return self._zf, self._cached_pairs

    def close(self) -> None:
        if self._zf is not None:
            try:
                self._zf.close()
            except Exception:
                pass
            self._zf = None
        self._remote = None

    @staticmethod
    def pair_zip_names(names: list[str]) -> list[tuple[str, str, str, str]]:
        """Pair ``imp1k/imgs/<cat>/<name>.<ext>`` with ``imp1k/maps/<cat>/<name>.<ext>``.

        Returns ``(category, stem, img_member, map_member)`` tuples round-robin
        interleaved across sorted categories so small chunks cover all 5 design types.
        """
        imgs: dict[tuple[str, str], str] = {}
        maps: dict[tuple[str, str], str] = {}

        for raw_name in names:
            norm = raw_name.replace("\\", "/")
            if norm.endswith("/") or norm.startswith("__MACOSX/"):
                continue
            parts = norm.split("/")
            # Expected: imp1k/{imgs|maps}/{category}/{filename}
            if len(parts) < 4:
                continue
            if parts[0] != "imp1k":
                continue
            kind = parts[1]
            category = parts[2]
            filename = parts[-1]
            if not category or not filename or filename.startswith("."):
                continue
            ext = Path(filename).suffix.lower()
            if ext not in _IMAGE_EXTS:
                continue
            stem = Path(filename).stem
            key = (category, stem)
            if kind == "imgs":
                imgs[key] = raw_name
            elif kind == "maps":
                maps[key] = raw_name

        by_cat: dict[str, list[tuple[str, str, str, str]]] = defaultdict(list)
        for cat, stem in sorted(set(imgs.keys()) & set(maps.keys())):
            by_cat[cat].append((cat, stem, imgs[(cat, stem)], maps[(cat, stem)]))

        categories = sorted(by_cat.keys())
        interleaved: list[tuple[str, str, str, str]] = []
        idx = 0
        while True:
            added = False
            for cat in categories:
                items = by_cat[cat]
                if idx < len(items):
                    interleaved.append(items[idx])
                    added = True
            if not added:
                break
            idx += 1
        return interleaved

    def fetch_chunk(self, offset: int, count: int, out_dir: Path) -> list[dict[str, Any]]:
        """Extract only ``pairs[offset : offset + count]`` from remote ``imp1k.zip``."""
        out_dir = Path(out_dir)
        img_dir = out_dir / "imp1k_imgs"
        map_dir = out_dir / "imp1k_maps"
        img_dir.mkdir(parents=True, exist_ok=True)
        map_dir.mkdir(parents=True, exist_ok=True)

        zf, pairs = self._ensure_open()
        assert self._remote is not None
        total_size = self._remote.size
        selected = pairs[max(0, offset) : max(0, offset) + max(0, count)]
        tasks: list[tuple[int, str, str, Path, Path, zipfile.ZipInfo, zipfile.ZipInfo]] = []
        for idx, (cat, stem, img_member, map_member) in enumerate(selected):
            img_ext = Path(img_member).suffix.lower()
            map_ext = Path(map_member).suffix.lower()
            rec_id = f"{cat}_{stem}"
            img_out = img_dir / f"{rec_id}{img_ext}"
            map_out = map_dir / f"{rec_id}{map_ext}"
            tasks.append((idx, cat, rec_id, img_out, map_out, zf.getinfo(img_member), zf.getinfo(map_member)))

        def _dl_pair(item: tuple[int, str, str, Path, Path, zipfile.ZipInfo, zipfile.ZipInfo]) -> tuple[int, dict[str, Any] | None]:
            idx, cat, rec_id, img_out, map_out, zi_img, zi_map = item
            try:
                img_bytes = _extract_zip_member_direct(self.url, total_size, zi_img, timeout=self.timeout, retries=self.retries)
                map_bytes = _extract_zip_member_direct(self.url, total_size, zi_map, timeout=self.timeout, retries=self.retries)
                img_out.write_bytes(img_bytes)
                map_out.write_bytes(map_bytes)
                return idx, {
                    "id": rec_id,
                    "family": f"imp1k_{cat}",
                    "stage": "real",
                    "image_path": img_out.relative_to(out_dir).as_posix(),
                    "target_sal_path": map_out.relative_to(out_dir).as_posix(),
                    "regions_gt": [],
                    "_base_dir": str(out_dir),
                }
            except Exception as exc:
                print(f"[imp1k] skipping {rec_id}: {exc}", flush=True)
                img_out.unlink(missing_ok=True)
                map_out.unlink(missing_ok=True)
                return idx, None

        results: list[tuple[int, dict[str, Any] | None]] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            for res in pool.map(_dl_pair, tasks):
                results.append(res)
        results.sort(key=lambda pair: pair[0])
        return [rec for _, rec in results if rec is not None]


class UEyesStreamSource:
    """Streams real human eye-tracked UI/poster heatmaps from Zenodo UEyes via HTTP Range."""

    def __init__(
        self,
        url: str = DEFAULT_UEYES_URL,
        *,
        split: str = "Train",
        window: str = "3s",
        multi_horizon: bool = False,
        timeout: float = 20.0,
        retries: int = 4,
        max_workers: int = 4,
    ) -> None:
        self.url = url
        self.split = split
        self.window = window
        self.multi_horizon = bool(multi_horizon)
        self.timeout = timeout
        self.retries = retries
        self.max_workers = max(1, int(max_workers))
        self._remote: HttpRangeFile | None = None
        self._zf: zipfile.ZipFile | None = None
        self._cached_pairs: list[tuple[str, str, str, str]] | None = None
        self._horizon_maps: dict[str, dict[str, str]] = {"1s": {}, "7s": {}}

    @staticmethod
    def _index_horizon_maps(names: list[str], window: str) -> dict[str, str]:
        prefix = f"ueyes_dataset/saliency_maps/heatmaps_{window.lower()}/"
        out: dict[str, str] = {}
        for raw_name in names:
            norm = raw_name.replace("\\", "/")
            if norm.endswith("/") or norm.startswith("__MACOSX/"):
                continue
            if norm.lower().startswith(prefix):
                fname = Path(norm).name
                if fname and not fname.startswith(".") and Path(fname).suffix.lower() in _IMAGE_EXTS:
                    out[Path(fname).stem.lower()] = raw_name
        return out

    @staticmethod
    def pair_zip_entries(
        names: list[str],
        csv_text: str,
        *,
        split: str = "Train",
        window: str = "3s",
    ) -> list[tuple[str, str, str, str]]:
        """Pair UEyes images with ``saliency_maps/heatmaps_{window}/`` maps.

        Returns round-robin interleaved ``(category, stem, img_member, map_member)``
        tuples across sorted categories (``desktop``, ``mobile``, ``poster``, ``web``).
        """
        img_members: dict[str, str] = {}
        map_members: dict[str, str] = {}
        map_prefix = f"ueyes_dataset/saliency_maps/heatmaps_{window.lower()}/"

        for raw_name in names:
            norm = raw_name.replace("\\", "/")
            if norm.endswith("/") or norm.startswith("__MACOSX/"):
                continue
            low = norm.lower()
            fname = Path(norm).name
            if not fname or fname.startswith("."):
                continue
            ext = Path(fname).suffix.lower()
            if ext not in _IMAGE_EXTS:
                continue
            if low.startswith("ueyes_dataset/images/"):
                img_members[fname.lower()] = raw_name
            elif low.startswith(map_prefix):
                map_members[Path(fname).stem.lower()] = raw_name

        want_split = split.strip().lower()
        by_cat: dict[str, list[tuple[str, str, str, str]]] = defaultdict(list)
        lines = [ln.strip() for ln in csv_text.splitlines() if ln.strip()]
        for ln in lines[1:]:
            parts = [p.strip() for p in ln.split(";")]
            if len(parts) < 4:
                continue
            image_name, category, _block, row_split = parts[0], parts[1], parts[2], parts[3]
            if row_split.lower() != want_split:
                continue
            img_member = img_members.get(image_name.lower())
            stem = Path(image_name).stem
            map_member = map_members.get(stem.lower())
            if img_member and map_member:
                by_cat[category].append((category, stem, img_member, map_member))

        categories = sorted(by_cat.keys())
        interleaved: list[tuple[str, str, str, str]] = []
        idx = 0
        while True:
            added = False
            for cat in categories:
                items = by_cat[cat]
                if idx < len(items):
                    interleaved.append(items[idx])
                    added = True
            if not added:
                break
            idx += 1
        return interleaved

    def _ensure_open(self) -> tuple[zipfile.ZipFile, list[tuple[str, str, str, str]]]:
        if self._zf is None or self._cached_pairs is None:
            self._remote = HttpRangeFile(self.url, timeout=self.timeout, retries=self.retries)
            self._zf = zipfile.ZipFile(self._remote, "r")
            all_names = self._zf.namelist()
            csv_text = self._zf.read("UEyes_dataset/image_types.csv").decode("utf-8", errors="ignore")
            self._cached_pairs = self.pair_zip_entries(
                all_names, csv_text, split=self.split, window=self.window
            )
            if self.multi_horizon:
                self._horizon_maps = {
                    "1s": self._index_horizon_maps(all_names, "1s"),
                    "7s": self._index_horizon_maps(all_names, "7s"),
                }
        return self._zf, self._cached_pairs

    def close(self) -> None:
        if self._zf is not None:
            try:
                self._zf.close()
            except Exception:
                pass
            self._zf = None
        self._remote = None

    def fetch_chunk(self, offset: int, count: int, out_dir: Path) -> list[dict[str, Any]]:
        """Extract only ``pairs[offset : offset + count]`` from remote UEyes zip."""
        out_dir = Path(out_dir)
        img_dir = out_dir / "ueyes_imgs"
        map_dir = out_dir / "ueyes_maps"
        img_dir.mkdir(parents=True, exist_ok=True)
        map_dir.mkdir(parents=True, exist_ok=True)

        zf, pairs = self._ensure_open()
        assert self._remote is not None
        total_size = self._remote.size
        selected = pairs[max(0, offset) : max(0, offset) + max(0, count)]
        tasks: list[tuple[int, str, str, Path, Path, zipfile.ZipInfo, zipfile.ZipInfo, zipfile.ZipInfo | None, Path | None, zipfile.ZipInfo | None, Path | None]] = []
        for idx, (cat, stem, img_member, map_member) in enumerate(selected):
            img_ext = Path(img_member).suffix.lower()
            map_ext = Path(map_member).suffix.lower()
            rec_id = f"{cat}_{stem}"
            img_out = img_dir / f"{rec_id}{img_ext}"
            map_out = map_dir / f"{rec_id}{map_ext}"
            zi_1s: zipfile.ZipInfo | None = None
            out_1s: Path | None = None
            zi_7s: zipfile.ZipInfo | None = None
            out_7s: Path | None = None
            if self.multi_horizon:
                m1 = self._horizon_maps.get("1s", {}).get(stem.lower())
                if m1:
                    zi_1s = zf.getinfo(m1)
                    out_1s = map_dir / f"{rec_id}_1s{Path(m1).suffix.lower()}"
                m7 = self._horizon_maps.get("7s", {}).get(stem.lower())
                if m7:
                    zi_7s = zf.getinfo(m7)
                    out_7s = map_dir / f"{rec_id}_7s{Path(m7).suffix.lower()}"
            tasks.append((idx, cat, rec_id, img_out, map_out, zf.getinfo(img_member), zf.getinfo(map_member), zi_1s, out_1s, zi_7s, out_7s))

        def _dl_pair(item: Any) -> tuple[int, dict[str, Any] | None]:
            idx, cat, rec_id, img_out, map_out, zi_img, zi_map, zi_1s, out_1s, zi_7s, out_7s = item
            try:
                img_bytes = _extract_zip_member_direct(self.url, total_size, zi_img, timeout=self.timeout, retries=self.retries)
                map_bytes = _extract_zip_member_direct(self.url, total_size, zi_map, timeout=self.timeout, retries=self.retries)
                img_out.write_bytes(img_bytes)
                map_out.write_bytes(map_bytes)
                rec: dict[str, Any] = {
                    "id": rec_id,
                    "family": f"ueyes_{cat}",
                    "stage": "real",
                    "image_path": img_out.relative_to(out_dir).as_posix(),
                    "target_sal_path": map_out.relative_to(out_dir).as_posix(),
                    "regions_gt": [],
                    "_base_dir": str(out_dir),
                }
                if zi_1s is not None and out_1s is not None:
                    b1 = _extract_zip_member_direct(self.url, total_size, zi_1s, timeout=self.timeout, retries=self.retries)
                    out_1s.write_bytes(b1)
                    rec["target_sal_1s_path"] = out_1s.relative_to(out_dir).as_posix()
                if zi_7s is not None and out_7s is not None:
                    b7 = _extract_zip_member_direct(self.url, total_size, zi_7s, timeout=self.timeout, retries=self.retries)
                    out_7s.write_bytes(b7)
                    rec["target_sal_7s_path"] = out_7s.relative_to(out_dir).as_posix()
                return idx, rec
            except Exception as exc:
                print(f"[ueyes] skipping {rec_id}: {exc}", flush=True)
                img_out.unlink(missing_ok=True)
                map_out.unlink(missing_ok=True)
                if out_1s is not None:
                    out_1s.unlink(missing_ok=True)
                if out_7s is not None:
                    out_7s.unlink(missing_ok=True)
                return idx, None

        results: list[tuple[int, dict[str, Any] | None]] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            for res in pool.map(_dl_pair, tasks):
                results.append(res)
        results.sort(key=lambda pair: pair[0])
        return [rec for _, rec in results if rec is not None]


class PkuPosterStreamSource:
    """Streams real Chinese commercial posters from HuggingFace ``PKU-PosterLayout``."""

    def __init__(
        self,
        dataset: str = "creative-graphic-design/PKU-PosterLayout",
        split: str = "train",
        *,
        timeout: float = 20.0,
        retries: int = 4,
        max_workers: int = 4,
    ) -> None:
        self.dataset = dataset
        self.split = split
        self.timeout = timeout
        self.retries = retries
        self.max_workers = max(1, int(max_workers))

    def close(self) -> None:
        pass

    @staticmethod
    def synthesize_poster_heatmap(
        pfpn_sal: np.ndarray,
        annotations: dict[str, Any] | None,
        img_wh: tuple[int, int],
    ) -> np.ndarray:
        """Fuse ``0.55 * pfpn_sal + 0.45 * soft_gaussian_boxes(Text + Logo)`` into uint8 [0..255]."""
        w, h = max(1, int(img_wh[0])), max(1, int(img_wh[1]))
        sal = np.maximum(np.asarray(pfpn_sal, dtype=np.float32), 0.0)
        if sal.shape != (h, w):
            sal = np.asarray(Image.fromarray(sal, mode="F").resize((w, h), Image.BILINEAR), dtype=np.float32)
        s_mx = float(sal.max())
        if s_mx > 1e-6:
            sal = sal / s_mx

        box_map = np.zeros((h, w), dtype=np.float32)
        ann = annotations or {}
        classes = list(ann.get("cls_elem") or [])
        boxes = list(ann.get("box_elem") or [])
        if classes and boxes:
            # Build soft Gaussian blobs on a compact grid for speed, then upsample
            gh = max(16, min(96, h // 4))
            gw = max(16, min(96, w // 4))
            yy, xx = np.mgrid[0:gh, 0:gw].astype(np.float32)
            blob = np.zeros((gh, gw), dtype=np.float32)
            for cls_id, box in zip(classes, boxes):
                if len(box) != 4:
                    continue
                # cls 0=Text, 1=Logo, 2=Underlay (give Text/Logo primary visual weight)
                weight = 1.0 if int(cls_id) == 0 else (0.9 if int(cls_id) == 1 else 0.35)
                x1, y1, x2, y2 = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
                if x2 <= x1 or y2 <= y1:
                    continue
                cx = ((x1 + x2) * 0.5) * gw / float(w)
                cy = ((y1 + y2) * 0.5) * gh / float(h)
                sx = max(1.5, ((x2 - x1) * 0.36) * gw / float(w))
                sy = max(1.5, ((y2 - y1) * 0.36) * gh / float(h))
                g = np.exp(-0.5 * (((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2))
                blob = np.maximum(blob, g * weight)
            b_mx = float(blob.max())
            if b_mx > 1e-6:
                blob = blob / b_mx
                box_map = np.asarray(
                    Image.fromarray(blob.astype(np.float32), mode="F").resize((w, h), Image.BILINEAR),
                    dtype=np.float32,
                )

        if float(box_map.max()) > 1e-6:
            fused = 0.55 * sal + 0.45 * box_map
        else:
            fused = sal
        f_mx = float(fused.max())
        if f_mx > 1e-6:
            fused = fused / f_mx
        return np.clip(fused * 255.0, 0.0, 255.0).astype(np.uint8)

    def fetch_chunk(self, offset: int, count: int, out_dir: Path) -> list[dict[str, Any]]:
        out_dir = Path(out_dir)
        img_dir = out_dir / "pku_imgs"
        map_dir = out_dir / "pku_maps"
        img_dir.mkdir(parents=True, exist_ok=True)
        map_dir.mkdir(parents=True, exist_ok=True)

        rows: list[tuple[int, dict[str, Any]]] = []
        remaining = max(0, int(count))
        cur_off = max(0, int(offset))
        ds_enc = urllib.parse.quote(self.dataset, safe="")
        while remaining > 0:
            take = min(100, remaining)
            url = (
                f"{DEFAULT_PKU_POSTER_API}?dataset={ds_enc}"
                f"&config=default&split={self.split}&offset={cur_off}&length={take}"
            )
            req = urllib.request.Request(url, headers={"User-Agent": DEFAULT_USER_AGENT})
            payload = json.loads(_fetch_bytes_with_retry(req, timeout=self.timeout, retries=self.retries).decode("utf-8"))
            batch_rows = payload.get("rows") or []
            if not batch_rows:
                break
            for item in batch_rows:
                rows.append((int(item.get("row_idx", cur_off)), item.get("row") or {}))
            cur_off += len(batch_rows)
            remaining -= len(batch_rows)
            if len(batch_rows) < take:
                break

        def _dl_row(item: tuple[int, dict[str, Any]]) -> tuple[int, dict[str, Any] | None]:
            row_idx, row = item
            try:
                img_info = row.get("original_poster") or {}
                sal_info = row.get("pfpn_saliency_map") or row.get("basnet_saliency_map") or {}
                img_url = img_info.get("src")
                sal_url = sal_info.get("src")
                if not img_url or not sal_url:
                    return row_idx, None
                img_bytes = _fetch_bytes_with_retry(
                    urllib.request.Request(img_url, headers={"User-Agent": DEFAULT_USER_AGENT}),
                    timeout=self.timeout,
                    retries=self.retries,
                )
                sal_bytes = _fetch_bytes_with_retry(
                    urllib.request.Request(sal_url, headers={"User-Agent": DEFAULT_USER_AGENT}),
                    timeout=self.timeout,
                    retries=self.retries,
                )
                rec_id = f"pku_{row_idx:05d}"
                img_out = img_dir / f"{rec_id}.jpg"
                map_out = map_dir / f"{rec_id}.png"
                with Image.open(io.BytesIO(img_bytes)) as pim:
                    rgb = pim.convert("RGB")
                    rgb.save(img_out, format="JPEG", quality=92)
                    wh = rgb.size
                with Image.open(io.BytesIO(sal_bytes)) as sim:
                    pfpn_arr = np.asarray(sim.convert("L"), dtype=np.float32) / 255.0
                fused_u8 = self.synthesize_poster_heatmap(pfpn_arr, row.get("annotations"), wh)
                Image.fromarray(fused_u8, mode="L").save(map_out)
                return row_idx, {
                    "id": rec_id,
                    "family": "pku_cn_poster",
                    "stage": "real",
                    "image_path": img_out.relative_to(out_dir).as_posix(),
                    "target_sal_path": map_out.relative_to(out_dir).as_posix(),
                    "regions_gt": [],
                    "_base_dir": str(out_dir),
                }
            except Exception as exc:
                print(f"[pku] skipping row {row_idx}: {exc}", flush=True)
                return row_idx, None

        results: list[tuple[int, dict[str, Any] | None]] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            for res in pool.map(_dl_row, rows):
                results.append(res)
        results.sort(key=lambda pair: pair[0])
        return [rec for _, rec in results if rec is not None]


class SaliconHfStreamSource:
    """Streams paired images and saliency maps from HuggingFace Hub via tree API."""

    def __init__(
        self,
        repo: str = DEFAULT_SALICON_REPO,
        split: str = "train",
        *,
        timeout: float = 30.0,
        retries: int = 3,
    ) -> None:
        self.repo = repo
        self.split = split
        self.timeout = timeout
        self.retries = retries

    def _list_tree_page(self, url: str) -> tuple[list[dict[str, Any]], str | None]:
        req = urllib.request.Request(url, headers={"User-Agent": DEFAULT_USER_AGENT})
        with _urlopen_with_retry(req, timeout=self.timeout, retries=self.retries) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
            next_url = _parse_next_link(resp.headers.get("Link"))
        if not isinstance(payload, list):
            return [], None
        return payload, next_url

    def _collect_pairs(self, needed: int) -> list[tuple[str, str, str]]:
        """Paginate HF tree APIs until at least ``needed`` stem-matched pairs exist."""
        img_url: str | None = (
            f"https://huggingface.co/api/datasets/{self.repo}/tree/main/{self.split}/images"
        )
        sal_url: str | None = (
            f"https://huggingface.co/api/datasets/{self.repo}/tree/main/{self.split}/saliency"
        )

        imgs: dict[str, str] = {}
        sals: dict[str, str] = {}

        while img_url or sal_url:
            if img_url:
                entries, img_url = self._list_tree_page(img_url)
                for item in entries:
                    if item.get("type") != "file":
                        continue
                    rel_path = str(item.get("path", ""))
                    ext = Path(rel_path).suffix.lower()
                    if ext in _IMAGE_EXTS:
                        imgs[Path(rel_path).stem] = rel_path
            if sal_url:
                entries, sal_url = self._list_tree_page(sal_url)
                for item in entries:
                    if item.get("type") != "file":
                        continue
                    rel_path = str(item.get("path", ""))
                    ext = Path(rel_path).suffix.lower()
                    if ext in _IMAGE_EXTS:
                        sals[Path(rel_path).stem] = rel_path

            matched = set(imgs.keys()) & set(sals.keys())
            if len(matched) >= needed:
                break

        stems = sorted(set(imgs.keys()) & set(sals.keys()))
        return [(stem, imgs[stem], sals[stem]) for stem in stems]

    def _resolve_url(self, rel_path: str) -> str:
        quoted = urllib.parse.quote(rel_path, safe="/")
        return f"https://huggingface.co/datasets/{self.repo}/resolve/main/{quoted}"

    def fetch_chunk(self, offset: int, count: int, out_dir: Path) -> list[dict[str, Any]]:
        """Download only ``pairs[offset : offset + count]`` from HuggingFace Hub."""
        out_dir = Path(out_dir)
        img_dir = out_dir / "salicon_imgs"
        map_dir = out_dir / "salicon_maps"
        img_dir.mkdir(parents=True, exist_ok=True)
        map_dir.mkdir(parents=True, exist_ok=True)

        start = max(0, offset)
        end = start + max(0, count)
        pairs = self._collect_pairs(needed=end)
        selected = pairs[start:end]

        records: list[dict[str, Any]] = []
        for stem, img_rel, sal_rel in selected:
            img_out = img_dir / Path(img_rel).name
            map_out = map_dir / Path(sal_rel).name
            _download_file(self._resolve_url(img_rel), img_out, timeout=self.timeout, retries=self.retries)
            _download_file(self._resolve_url(sal_rel), map_out, timeout=self.timeout, retries=self.retries)
            records.append(
                {
                    "id": stem,
                    "family": "salicon",
                    "stage": "real",
                    "image_path": img_out.relative_to(out_dir).as_posix(),
                    "target_sal_path": map_out.relative_to(out_dir).as_posix(),
                    "regions_gt": [],
                    "_base_dir": str(out_dir),
                }
            )
        return records


class UdeEphemeralSource:
    """Generates fresh physics + typography anchor samples via ``adapters/ude_synth.py``."""

    def __init__(self, ude_exe: Path) -> None:
        self.ude_exe = Path(ude_exe)
        self._synth_script = Path(__file__).resolve().parent / "ude_synth.py"

    def fetch_chunk(
        self,
        count: int,
        seed: int,
        out_dir: Path,
        *,
        stage: str = "all",
    ) -> list[dict[str, Any]]:
        """Invoke ``ude_synth.py`` into ``out_dir/ude_synth`` and return tagged records."""
        if count <= 0:
            return []
        sub_dir = Path(out_dir) / "ude_synth"
        sub_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable,
            str(self._synth_script),
            "--ude",
            str(self.ude_exe),
            "--out",
            str(sub_dir),
            "--count",
            str(int(count)),
            "--seed",
            str(int(seed)),
            "--stage",
            stage,
        ]
        subprocess.run(cmd, check=True)
        dataset_path = sub_dir / "dataset.jsonl"
        records: list[dict[str, Any]] = []
        if dataset_path.exists():
            with dataset_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    text = line.strip()
                    if not text:
                        continue
                    rec = json.loads(text)
                    rec["_base_dir"] = str(sub_dir)
                    records.append(rec)
        return records


def audit_chunk(
    records: list[dict[str, Any]],
    base_dir: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Validate image and saliency heatmap integrity for every record in a chunk."""
    default_root = Path(base_dir)
    clean: list[dict[str, Any]] = []
    reasons: dict[str, int] = defaultdict(int)

    for rec in records:
        root = Path(str(rec["_base_dir"])) if rec.get("_base_dir") else default_root
        img_rel = rec.get("image_path")
        if not img_rel:
            reasons["missing_image"] += 1
            continue
        img_path = root / str(img_rel)
        if not img_path.is_file():
            reasons["missing_image"] += 1
            continue

        try:
            with Image.open(img_path) as img:
                img.verify()
            with Image.open(img_path) as img:
                w, h = img.size
                img.convert("RGB")
        except Exception:
            reasons["corrupt_image"] += 1
            continue

        if w < 32 or h < 32:
            reasons["too_small"] += 1
            continue
        aspect = float(max(w, h)) / float(max(1, min(w, h)))
        if aspect > 6.0:
            reasons["extreme_aspect_ratio"] += 1
            continue

        sal_rel = rec.get("target_sal_path")
        if sal_rel:
            sal_path = root / str(sal_rel)
            if not sal_path.is_file():
                reasons["missing_heatmap"] += 1
                continue
            try:
                with Image.open(sal_path) as simg:
                    gray = simg.convert("L")
                    arr = np.asarray(gray, dtype=np.float32)
            except Exception:
                reasons["corrupt_heatmap"] += 1
                continue

            if arr.size == 0:
                reasons["corrupt_heatmap"] += 1
                continue
            sal_min = float(arr.min())
            sal_max = float(arr.max())
            sal_std = float(arr.std())
            fg_mass = float(np.maximum(arr, 0.0).sum())
            if sal_max <= sal_min or sal_std < 1e-3 or fg_mass <= 0.0:
                reasons["flat_or_empty_heatmap"] += 1
                continue

        clean.append(rec)

    report = {
        "total": len(records),
        "kept": len(clean),
        "dropped": len(records) - len(clean),
        "reasons": dict(sorted(reasons.items())),
    }
    return clean, report


def _letterbox_rgb(img: Image.Image, tile: int, bg: tuple[int, int, int] = (24, 24, 28)) -> tuple[Image.Image, tuple[int, int, int, int]]:
    """Resize RGB image preserving aspect ratio onto a ``tile x tile`` canvas."""
    rgb = img.convert("RGB")
    w, h = rgb.size
    scale = min(float(tile) / max(1, w), float(tile) / max(1, h))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    resized = rgb.resize((nw, nh), Image.BILINEAR)
    canvas = Image.new("RGB", (tile, tile), bg)
    ox = (tile - nw) // 2
    oy = (tile - nh) // 2
    canvas.paste(resized, (ox, oy))
    return canvas, (ox, oy, nw, nh)


def _yellow_orange_red_lut(norm_map: np.ndarray) -> np.ndarray:
    """Map [0, 1] saliency values to an RGB yellow-orange-red colormap."""
    t = np.clip(norm_map, 0.0, 1.0)
    # 0.0 -> (255, 235, 60) yellow, 0.5 -> (255, 130, 0) orange, 1.0 -> (235, 20, 20) red
    r = np.where(t < 0.5, 255.0, 255.0 - 40.0 * (t - 0.5))
    g = np.where(t < 0.5, 235.0 - 210.0 * t, 130.0 - 220.0 * (t - 0.5))
    b = np.where(t < 0.5, 60.0 - 120.0 * t, 20.0 * (t - 0.5) * 2.0)
    rgb = np.stack([r, g, b], axis=-1)
    return np.clip(rgb, 0.0, 255.0).astype(np.uint8)


def render_audit_sheet(
    records: list[dict[str, Any]],
    base_dir: Path,
    out_png: Path,
    cols: int = 4,
    rows: int = 4,
    tile: int = 224,
) -> Path:
    """Render a ``cols x rows`` contact sheet with saliency overlay for visual audit."""
    header = 20
    sheet_w = cols * tile
    sheet_h = rows * (tile + header)
    sheet = Image.new("RGB", (sheet_w, sheet_h), (16, 18, 22))
    draw = ImageDraw.Draw(sheet)
    default_root = Path(base_dir)

    max_tiles = cols * rows
    for idx, rec in enumerate(records[:max_tiles]):
        r = idx // cols
        c = idx % cols
        x0 = c * tile
        y0 = r * (tile + header)

        # Dark header bar with <family>/<id>.
        draw.rectangle([x0, y0, x0 + tile - 1, y0 + header - 1], fill=(28, 32, 40))
        label = f"{rec.get('family', 'unknown')}/{rec.get('id', idx)}"
        if len(label) > 30:
            label = label[:27] + "..."
        draw.text((x0 + 6, y0 + 4), label, fill=(235, 240, 245))

        root = Path(str(rec["_base_dir"])) if rec.get("_base_dir") else default_root
        img_path = root / str(rec["image_path"])
        try:
            with Image.open(img_path) as raw_img:
                base_tile, (ox, oy, nw, nh) = _letterbox_rgb(raw_img, tile)
        except Exception:
            draw.rectangle([x0, y0 + header, x0 + tile - 1, y0 + header + tile - 1], fill=(70, 24, 24))
            draw.text((x0 + 8, y0 + header + 8), "UNREADABLE", fill=(255, 200, 200))
            continue

        sal_rel = rec.get("target_sal_path")
        if sal_rel:
            sal_path = root / str(sal_rel)
            if sal_path.is_file():
                try:
                    with Image.open(sal_path) as simg:
                        gray = simg.convert("L").resize((nw, nh), Image.BILINEAR)
                    sal_arr = np.asarray(gray, dtype=np.float32)
                    s_min = float(sal_arr.min())
                    s_max = float(sal_arr.max())
                    if s_max > s_min:
                        norm = (sal_arr - s_min) / (s_max - s_min)
                        heat_rgb = _yellow_orange_red_lut(norm).astype(np.float32)
                        base_arr = np.asarray(base_tile, dtype=np.float32).copy()
                        patch = base_arr[oy : oy + nh, ox : ox + nw]
                        alpha = 0.45 * norm[:, :, None]
                        base_arr[oy : oy + nh, ox : ox + nw] = patch * (1.0 - alpha) + heat_rgb * alpha
                        base_tile = Image.fromarray(np.clip(base_arr, 0.0, 255.0).astype(np.uint8), mode="RGB")
                except Exception:
                    pass

        sheet.paste(base_tile, (x0, y0 + header))

    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_png)
    return out_png

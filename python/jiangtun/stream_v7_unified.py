"""Jiangtun-Stream v7: Self-Contained Unified Spatiotemporal Field.

Zero imports from legacy modules (`stream_v4`, `fovea_model`, `v2_model`) and
zero hand-coded physics rules inside `forward`.

- **ONE unified latent field `h_t [B, 64, 32, 32]`** evolves continuously via
  multi-scale dilated spatial mixer + ConvGRU + global 8x8 self-attention.
- Static design visual flow AND dynamic video motion trend share the SAME
  learned direction trend field `flow_vec [B, 2, 32, 32]`.
- Independent `EyeSensor` and `UnifiedFieldCore` communicate strictly through
  immutable snapshots (`UnifiedPerceptPacket` forward, `FieldFeedback` backward)
  with zero shared mutable memory.
"""

from __future__ import annotations

import math
import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image

STREAM_SAL_GRID = 32
FOVEA_DIM = 96
V7_RET_SIZE = 128
FEEDBACK_CH = 5  # [sal_norm, flow_x, flow_y, conf_map, next_gaze_norm]
_PAD_VAL = 20


@dataclass(frozen=True)
class StreamTierConfig:
    name: str
    periph_size: int = 80
    ret_dim: int = 32
    patch_size: int = 160
    fovea_grid: int = 10
    crop_frac: float = 0.26
    cortex_dim: int = 64
    capacity_budget: float = 0.52
    use_tiny_encoder: bool = False


STREAM_TIERS: dict[str, StreamTierConfig] = {
    "tiny": StreamTierConfig(
        name="tiny",
        periph_size=80,
        ret_dim=24,
        patch_size=96,
        fovea_grid=8,
        crop_frac=0.22,
        cortex_dim=32,
        capacity_budget=0.45,
        use_tiny_encoder=True,
    ),
    "b1_narrow": StreamTierConfig(
        name="b1_narrow",
        periph_size=80,
        ret_dim=32,
        patch_size=128,
        fovea_grid=8,
        crop_frac=0.22,
        cortex_dim=48,
        capacity_budget=0.42,
        use_tiny_encoder=False,
    ),
    "b2_balanced": StreamTierConfig(
        name="b2_balanced",
        periph_size=80,
        ret_dim=32,
        patch_size=160,
        fovea_grid=10,
        crop_frac=0.26,
        cortex_dim=64,
        capacity_budget=0.52,
        use_tiny_encoder=False,
    ),
    "b3_wide": StreamTierConfig(
        name="b3_wide",
        periph_size=80,
        ret_dim=32,
        patch_size=192,
        fovea_grid=12,
        crop_frac=0.30,
        cortex_dim=96,
        capacity_budget=0.65,
        use_tiny_encoder=False,
    ),
}


def get_stream_tier(tier: str) -> StreamTierConfig:
    if tier not in STREAM_TIERS:
        raise ValueError(f"Unknown stream tier {tier!r}; expected one of {sorted(STREAM_TIERS)}")
    return STREAM_TIERS[tier]


# ---------------------------------------------------------------------------
# Self-Contained Pure-NumPy / PIL Geometry & Window Helpers
# ---------------------------------------------------------------------------


def letterbox_box_params(orig_w: int, orig_h: int, size: int = V7_RET_SIZE) -> tuple[int, int, int, int]:
    """Return `(ox, oy, nw, nh)` integer placement inside a `size x size` square."""
    ow = max(1, int(orig_w))
    oh = max(1, int(orig_h))
    scale = min(float(size) / float(ow), float(size) / float(oh))
    nw = max(1, min(size, int(round(ow * scale))))
    nh = max(1, min(size, int(round(oh * scale))))
    ox = (size - nw) // 2
    oy = (size - nh) // 2
    return ox, oy, nw, nh


def letterbox_rgb_pil(
    img: Image.Image,
    size: int = V7_RET_SIZE,
    pad_val: int = _PAD_VAL,
) -> tuple[Image.Image, tuple[int, int, int, int]]:
    """Resize RGB image preserving aspect ratio onto a neutral `size x size` canvas."""
    rgb = img.convert("RGB")
    ox, oy, nw, nh = letterbox_box_params(rgb.width, rgb.height, size=size)
    resized = rgb.resize((nw, nh), Image.BILINEAR)
    canvas = Image.new("RGB", (size, size), (pad_val, pad_val, pad_val))
    canvas.paste(resized, (ox, oy))
    return canvas, (ox, oy, nw, nh)


def letterbox_heatmap_np(
    hmap_2d: np.ndarray,
    orig_wh: tuple[int, int],
    grid: int = STREAM_SAL_GRID,
    size: int = V7_RET_SIZE,
) -> np.ndarray:
    """Place a grayscale saliency map into the active letterbox region on a `grid x grid` map."""
    ox, oy, nw, nh = letterbox_box_params(orig_wh[0], orig_wh[1], size=size)
    sx = float(grid) / float(size)
    gx0 = max(0, min(grid - 1, int(round(ox * sx))))
    gy0 = max(0, min(grid - 1, int(round(oy * sx))))
    gw = max(1, min(grid - gx0, int(round(nw * sx))))
    gh = max(1, min(grid - gy0, int(round(nh * sx))))

    hm = np.maximum(np.asarray(hmap_2d, dtype=np.float32), 0.0)
    pil_hm = Image.fromarray(hm, mode="F").resize((gw, gh), Image.BILINEAR)
    arr = np.maximum(np.asarray(pil_hm, dtype=np.float32), 0.0)

    out = np.zeros((grid, grid), dtype=np.float32)
    out[gy0 : gy0 + gh, gx0 : gx0 + gw] = arr
    s = float(out.sum())
    if s > 1e-8:
        out = out / np.float32(s)
    else:
        out[gy0 : gy0 + gh, gx0 : gx0 + gw] = np.float32(1.0 / max(1, gw * gh))
    return out


def unletterbox_saliency_np(
    sal_grid: np.ndarray,
    orig_wh: tuple[int, int],
    size: int = V7_RET_SIZE,
    out_grid: int = STREAM_SAL_GRID,
) -> np.ndarray:
    """Crop active letterbox region from `sal_grid` and resize back to original aspect coords."""
    arr = np.maximum(np.asarray(sal_grid, dtype=np.float32), 0.0)
    if arr.ndim == 3:
        arr = arr[0]
    gh_in, gw_in = arr.shape
    ox, oy, nw, nh = letterbox_box_params(orig_wh[0], orig_wh[1], size=size)
    x0 = max(0, min(gw_in - 1, int(round(ox * gw_in / float(size)))))
    y0 = max(0, min(gh_in - 1, int(round(oy * gh_in / float(size)))))
    x1 = max(x0 + 1, min(gw_in, int(round((ox + nw) * gw_in / float(size)))))
    y1 = max(y0 + 1, min(gh_in, int(round((oy + nh) * gh_in / float(size)))))
    crop = arr[y0:y1, x0:x1]
    resized = np.asarray(
        Image.fromarray(crop, mode="F").resize((out_grid, out_grid), Image.BILINEAR),
        dtype=np.float32,
    )
    resized = np.maximum(resized, 0.0)
    s = float(resized.sum())
    if s > 1e-8:
        return (resized / s).astype(np.float32)
    return np.full((out_grid, out_grid), 1.0 / float(out_grid * out_grid), dtype=np.float32)


def crop_fovea_pil(
    pil_rgb: Image.Image,
    crop_box_orig: tuple[float, float, float, float],
    out_size: int = 160,
) -> Image.Image:
    """Crop a high-resolution patch from original RGB and resize to `out_size`."""
    w, h = pil_rgb.size
    x0 = max(0, min(w - 1, int(round(crop_box_orig[0] * w))))
    y0 = max(0, min(h - 1, int(round(crop_box_orig[1] * h))))
    x1 = max(x0 + 1, min(w, int(round(crop_box_orig[2] * w))))
    y1 = max(y0 + 1, min(h, int(round(crop_box_orig[3] * h))))
    return pil_rgb.crop((x0, y0, x1, y1)).convert("RGB").resize((out_size, out_size), Image.BILINEAR)


def _soft_window_2d_np(h: int, w: int) -> np.ndarray:
    wy = np.hanning(h + 2)[1:-1].astype(np.float32)
    wx = np.hanning(w + 2)[1:-1].astype(np.float32)
    win = np.outer(wy, wx)
    mx = float(win.max())
    return (win / mx) if mx > 1e-6 else np.ones((h, w), dtype=np.float32)


def paste_stream_fovea_np(
    f_fov: np.ndarray,
    lb_boxes: Sequence[tuple[float, float, float, float]],
    grid: int = STREAM_SAL_GRID,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy fovea patch splat into `[B, C, grid, grid]` canvas + mask."""
    b, c, _, _ = f_fov.shape
    canvas = np.zeros((b, c, grid, grid), dtype=np.float32)
    mask = np.zeros((b, 1, grid, grid), dtype=np.float32)
    for i in range(b):
        x0f, y0f, x1f, y1f = lb_boxes[i]
        x0 = max(0, min(grid - 1, int(round(x0f * grid))))
        y0 = max(0, min(grid - 1, int(round(y0f * grid))))
        x1 = max(x0 + 1, min(grid, int(round(x1f * grid))))
        y1 = max(y0 + 1, min(grid, int(round(y1f * grid))))
        tw, th = x1 - x0, y1 - y0
        win = _soft_window_2d_np(th, tw)
        for ch in range(c):
            patch_img = Image.fromarray(f_fov[i, ch].astype(np.float32), mode="F").resize((tw, th), Image.BILINEAR)
            canvas[i, ch, y0:y1, x0:x1] = np.asarray(patch_img, dtype=np.float32) * win
        mask[i, 0, y0:y1, x0:x1] = win
    return canvas, mask


# ---------------------------------------------------------------------------
# Immutable Pipelined Snapshots (Zero Shared Mutable Memory)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FieldFeedback:
    """Immutable read-only async feedback snapshot published by Brain."""

    frame_id: int
    feedback_map: np.ndarray  # [5, 32, 32], read-only


@dataclass(frozen=True)
class UnifiedPerceptPacket:
    """Immutable percept packet passed from Eye to Brain (zero aliasing)."""

    frame_id: int
    orig_wh: tuple[int, int]
    r_t: Any
    eye_gaze_logits: Any
    f_fov_canvas: Any
    fov_mask: Any
    gaze_xy: tuple[float, float]
    crop_orig: tuple[float, float, float, float]
    crop_lb: tuple[float, float, float, float]


def make_empty_field_feedback(grid: int = STREAM_SAL_GRID) -> FieldFeedback:
    arr = np.zeros((FEEDBACK_CH, grid, grid), dtype=np.float32)
    arr[0].fill(1.0 / (grid * grid))
    arr[4].fill(1.0 / (grid * grid))
    arr.setflags(write=False)
    return FieldFeedback(frame_id=-1, feedback_map=arr)


def argmax_gaze_to_boxes_np(
    gaze_logits_32: np.ndarray,
    orig_wh: tuple[int, int],
    *,
    ret_size: int = V7_RET_SIZE,
    crop_frac: float = 0.26,
) -> tuple[tuple[float, float], tuple[float, float, float, float], tuple[float, float, float, float]]:
    """Pure argmax decoder of the model's learned gaze logits (zero heuristics)."""
    g_map = np.asarray(gaze_logits_32, dtype=np.float32)
    if g_map.ndim == 3:
        g_map = g_map[0]
    g = g_map.shape[0]
    ox, oy, nw, nh = letterbox_box_params(orig_wh[0], orig_wh[1], size=ret_size)
    lx0, ly0 = ox / float(ret_size), oy / float(ret_size)
    lw, lh = nw / float(ret_size), nh / float(ret_size)
    gx0 = max(0, min(g - 1, int(math.floor(lx0 * g))))
    gy0 = max(0, min(g - 1, int(math.floor(ly0 * g))))
    gx1 = max(gx0 + 1, min(g, int(math.ceil((lx0 + lw) * g))))
    gy1 = max(gy0 + 1, min(g, int(math.ceil((ly0 + lh) * g))))

    masked = np.full((g, g), -1e9, dtype=np.float32)
    masked[gy0:gy1, gx0:gx1] = g_map[gy0:gy1, gx0:gx1]
    py, px = divmod(int(np.argmax(masked)), g)
    cx_lb = (px + 0.5) / float(g)
    cy_lb = (py + 0.5) / float(g)
    cx_orig = float(np.clip((cx_lb - lx0) / max(1e-6, lw), 0.0, 1.0))
    cy_orig = float(np.clip((cy_lb - ly0) / max(1e-6, lh), 0.0, 1.0))

    w_px, h_px = float(max(1, orig_wh[0])), float(max(1, orig_wh[1]))
    side_px = float(crop_frac) * min(w_px, h_px)
    hw = min(0.5, 0.5 * side_px / w_px)
    hh = min(0.5, 0.5 * side_px / h_px)
    cx_c = float(np.clip(cx_orig, hw, 1.0 - hw))
    cy_c = float(np.clip(cy_orig, hh, 1.0 - hh))
    crop_orig = (cx_c - hw, cy_c - hh, cx_c + hw, cy_c + hh)
    crop_lb = (
        max(0.0, min(1.0, lx0 + crop_orig[0] * lw)),
        max(0.0, min(1.0, ly0 + crop_orig[1] * lh)),
        max(0.0, min(1.0, lx0 + crop_orig[2] * lw)),
        max(0.0, min(1.0, ly0 + crop_orig[3] * lh)),
    )
    return (cx_orig, cy_orig), crop_orig, crop_lb


# ---------------------------------------------------------------------------
# PyTorch Model: JiangtunUnifiedV7
# ---------------------------------------------------------------------------


def build_stream_v7_net(tier: str = "b2_balanced", pretrained: bool = False) -> Any:
    """Construct `JiangtunUnifiedV7`: pure neural Unified Spatiotemporal Field."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    cfg = get_stream_tier(tier)
    ret_dim = cfg.ret_dim
    c_dim = cfg.cortex_dim

    def _sobel_kernels() -> tuple[Any, Any]:
        kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]).view(1, 1, 3, 3) / 4.0
        ky = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]).view(1, 1, 3, 3) / 4.0
        return kx, ky

    class TinyFoveaEncoder(nn.Module):
        def __init__(self, out_dim: int, out_grid: int) -> None:
            super().__init__()
            self.out_grid = out_grid
            self.net = nn.Sequential(
                nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
                nn.GroupNorm(4, 32),
                nn.GELU(),
                nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
                nn.GroupNorm(8, 64),
                nn.GELU(),
                nn.Conv2d(64, out_dim, kernel_size=3, stride=2, padding=1),
                nn.GroupNorm(8, out_dim),
                nn.GELU(),
            )

        def forward(self, fov_rgb: Any, out_grid: int | None = None) -> Any:
            g = out_grid or self.out_grid
            feat = self.net(fov_rgb)
            return F.interpolate(feat, size=(g, g), mode="bilinear", align_corners=False)

    class SharedVisionCore(nn.Module):
        """Matches v12 `JiangtunFoveaNet.vision` state_dict identically."""

        def __init__(self, backbone_name: str = "convnext_atto", use_pretrained: bool = False) -> None:
            super().__init__()
            import timm

            self.register_buffer("im_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
            self.register_buffer("im_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
            self.backbone = timm.create_model(backbone_name, pretrained=use_pretrained, features_only=True)
            in_chs = list(self.backbone.feature_info.channels())
            self.num_stages = min(4, len(in_chs))
            chs = in_chs[-self.num_stages :]
            self.lats = nn.ModuleList([nn.Conv2d(c, FOVEA_DIM, kernel_size=1) for c in chs])
            self.fpn_refine = nn.Sequential(
                nn.Conv2d(FOVEA_DIM, FOVEA_DIM, kernel_size=3, padding=1, groups=FOVEA_DIM),
                nn.Conv2d(FOVEA_DIM, FOVEA_DIM, kernel_size=1),
                nn.GroupNorm(8, FOVEA_DIM),
                nn.GELU(),
            )

        def forward(self, rgb: Any, out_grid: int) -> Any:
            x_norm = (rgb - self.im_mean) / self.im_std
            feats = self.backbone(x_norm)[-self.num_stages :]
            p = self.lats[-1](feats[-1])
            for i in range(self.num_stages - 2, -1, -1):
                cur = self.lats[i](feats[i])
                p = cur + F.interpolate(p, size=cur.shape[-2:], mode="bilinear", align_corners=False)
            return self.fpn_refine(F.interpolate(p, size=(out_grid, out_grid), mode="bilinear", align_corners=False))

    class MultiScaleSpatialRetina(nn.Module):
        def __init__(self, out_dim: int = 32) -> None:
            super().__init__()
            kx, ky = _sobel_kernels()
            self.register_buffer("sobel_x", kx)
            self.register_buffer("sobel_y", ky)
            self.stem = nn.Sequential(
                nn.Conv2d(4, 24, kernel_size=3, stride=2, padding=1),
                nn.GroupNorm(4, 24),
                nn.GELU(),
                nn.Conv2d(24, out_dim, kernel_size=3, stride=2, padding=1),
                nn.GroupNorm(4 if out_dim % 4 == 0 else 1, out_dim),
                nn.GELU(),
            )
            self.b1 = nn.Sequential(
                nn.Conv2d(out_dim, out_dim, kernel_size=3, padding=1, dilation=1, groups=out_dim),
                nn.Conv2d(out_dim, out_dim, kernel_size=1),
                nn.GELU(),
            )
            self.b2 = nn.Sequential(
                nn.Conv2d(out_dim, out_dim, kernel_size=3, padding=2, dilation=2, groups=out_dim),
                nn.Conv2d(out_dim, out_dim, kernel_size=1),
                nn.GELU(),
            )
            self.b4 = nn.Sequential(
                nn.Conv2d(out_dim, out_dim, kernel_size=3, padding=4, dilation=4, groups=out_dim),
                nn.Conv2d(out_dim, out_dim, kernel_size=1),
                nn.GELU(),
            )
            self.fuse = nn.Sequential(
                nn.Conv2d(out_dim * 3, out_dim, kernel_size=1),
                nn.GroupNorm(4 if out_dim % 4 == 0 else 1, out_dim),
                nn.GELU(),
            )

        def forward(self, rgb_128: Any) -> Any:
            r, g, b = rgb_128[:, 0:1], rgb_128[:, 1:2], rgb_128[:, 2:3]
            luma = 0.2126 * r + 0.7152 * g + 0.0722 * b
            rg = r - g
            by = b - 0.5 * (r + g)
            gx = F.conv2d(luma, self.sobel_x, padding=1)
            gy = F.conv2d(luma, self.sobel_y, padding=1)
            edge = torch.sqrt(gx * gx + gy * gy + 1e-6)
            x = self.stem(torch.cat([luma, rg, by, edge], dim=1))
            y = torch.cat([self.b1(x), self.b2(x), self.b4(x)], dim=1)
            out = x + self.fuse(y)
            if out.shape[-1] != STREAM_SAL_GRID or out.shape[-2] != STREAM_SAL_GRID:
                out = F.interpolate(out, size=(STREAM_SAL_GRID, STREAM_SAL_GRID), mode="bilinear", align_corners=False)
            return out

    class GlobalFieldAttention(nn.Module):
        def __init__(self, dim: int, heads: int = 4) -> None:
            super().__init__()
            self.norm1 = nn.LayerNorm(dim)
            self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=heads, batch_first=True)
            self.norm2 = nn.LayerNorm(dim)
            self.ffn = nn.Sequential(
                nn.Linear(dim, dim * 2),
                nn.GELU(),
                nn.Linear(dim * 2, dim),
            )
            self.res_gate = nn.Parameter(torch.tensor(0.25))

        def forward(self, h: Any) -> Any:
            b, c, g, _ = h.shape
            s = F.adaptive_avg_pool2d(h, (8, 8))
            tok = s.flatten(2).transpose(1, 2)
            nt = self.norm1(tok)
            at, _ = self.attn(nt, nt, nt, need_weights=False)
            tok = tok + at
            tok = tok + self.ffn(self.norm2(tok))
            out = tok.transpose(1, 2).view(b, c, 8, 8)
            out = F.interpolate(out, size=(g, g), mode="bilinear", align_corners=False)
            return h + torch.tanh(self.res_gate) * out

    class UnifiedFieldCore(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ctx_b1 = nn.Sequential(
                nn.Conv2d(c_dim, c_dim, kernel_size=3, padding=1, dilation=1, groups=c_dim),
                nn.Conv2d(c_dim, c_dim, kernel_size=1),
                nn.GELU(),
            )
            self.ctx_b2 = nn.Sequential(
                nn.Conv2d(c_dim, c_dim, kernel_size=3, padding=2, dilation=2, groups=c_dim),
                nn.Conv2d(c_dim, c_dim, kernel_size=1),
                nn.GELU(),
            )
            self.ctx_b4 = nn.Sequential(
                nn.Conv2d(c_dim, c_dim, kernel_size=3, padding=4, dilation=4, groups=c_dim),
                nn.Conv2d(c_dim, c_dim, kernel_size=1),
                nn.GELU(),
            )
            self.ctx_fuse = nn.Sequential(
                nn.Conv2d(c_dim * 3, c_dim, kernel_size=1),
                nn.GroupNorm(8, c_dim),
                nn.GELU(),
            )
            self.in_proj = nn.Sequential(
                nn.Conv2d(ret_dim + FOVEA_DIM + 1, c_dim, kernel_size=1),
                nn.GroupNorm(8, c_dim),
                nn.GELU(),
            )
            gru_ch = c_dim * 2
            self.gate_z = nn.Sequential(
                nn.Conv2d(gru_ch, gru_ch, kernel_size=3, padding=1, groups=gru_ch),
                nn.Conv2d(gru_ch, c_dim, kernel_size=1),
            )
            self.gate_r = nn.Sequential(
                nn.Conv2d(gru_ch, gru_ch, kernel_size=3, padding=1, groups=gru_ch),
                nn.Conv2d(gru_ch, c_dim, kernel_size=1),
            )
            self.cand_h = nn.Sequential(
                nn.Conv2d(gru_ch, gru_ch, kernel_size=3, padding=1, groups=gru_ch),
                nn.Conv2d(gru_ch, c_dim, kernel_size=1),
            )
            self.global_attn = GlobalFieldAttention(c_dim, heads=4)
            self.sal_head = nn.Sequential(
                nn.Conv2d(c_dim, 64, kernel_size=3, padding=1),
                nn.GroupNorm(8, 64),
                nn.GELU(),
                nn.Conv2d(64, 32, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Conv2d(32, 1, kernel_size=1),
            )
            self.flow_head = nn.Sequential(
                nn.Conv2d(c_dim, 32, kernel_size=3, padding=1),
                nn.GroupNorm(4, 32),
                nn.GELU(),
                nn.Conv2d(32, 2, kernel_size=1),
                nn.Tanh(),
            )
            self.conf_head = nn.Sequential(
                nn.Conv2d(c_dim, 32, kernel_size=3, padding=1),
                nn.GroupNorm(4, 32),
                nn.GELU(),
                nn.Conv2d(32, 1, kernel_size=1),
                nn.Sigmoid(),
            )
            self.next_gaze_head = nn.Sequential(
                nn.Conv2d(c_dim, 32, kernel_size=3, padding=1),
                nn.GroupNorm(4, 32),
                nn.GELU(),
                nn.Conv2d(32, 1, kernel_size=1),
            )

        def forward(
            self,
            r_t: Any,
            f_fov_canvas: Any,
            fov_mask: Any,
            h_prev: Any,
        ) -> tuple[dict[str, Any], Any]:
            h_ctx = h_prev + self.ctx_fuse(torch.cat([self.ctx_b1(h_prev), self.ctx_b2(h_prev), self.ctx_b4(h_prev)], dim=1))
            x = self.in_proj(torch.cat([r_t, f_fov_canvas, fov_mask], dim=1))
            xh = torch.cat([x, h_ctx], dim=1)
            z = torch.sigmoid(self.gate_z(xh))
            r_g = torch.sigmoid(self.gate_r(xh))
            cand = torch.tanh(self.cand_h(torch.cat([x, r_g * h_ctx], dim=1)))
            h_mid = (1.0 - z) * h_ctx + z * cand
            h_t = self.global_attn(h_mid)

            b, _, g, _ = h_t.shape
            sal_logits = self.sal_head(h_t)
            sal_probs = F.softmax(sal_logits.view(b, 1, g * g), dim=-1).view(b, 1, g, g)
            flow_vec = self.flow_head(h_t)
            conf_map = self.conf_head(h_t)
            clarity = conf_map.mean(dim=(1, 2, 3))
            next_gaze_logits = self.next_gaze_head(h_t)
            next_gaze_probs = F.softmax(next_gaze_logits.view(b, 1, g * g), dim=-1).view(b, 1, g, g)

            out = {
                "h_t": h_t,
                "sal_logits": sal_logits,
                "sal_probs": sal_probs,
                "flow_vec": flow_vec,
                "conf_map": conf_map,
                "clarity": clarity,
                "next_gaze_logits": next_gaze_logits,
                "next_gaze_probs": next_gaze_probs,
            }
            return out, h_t

    class JiangtunUnifiedV7(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.cfg = cfg
            self.ret_size = V7_RET_SIZE
            self.retina = MultiScaleSpatialRetina(ret_dim)
            self.eye_gaze_head = nn.Sequential(
                nn.Conv2d(ret_dim + FEEDBACK_CH, 32, kernel_size=3, padding=1),
                nn.GroupNorm(4, 32),
                nn.GELU(),
                nn.Conv2d(32, 16, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Conv2d(16, 1, kernel_size=1),
            )
            if cfg.use_tiny_encoder:
                self.fovea_vision = TinyFoveaEncoder(FOVEA_DIM, cfg.fovea_grid)
            else:
                self.fovea_vision = SharedVisionCore(use_pretrained=pretrained)
            self.field = UnifiedFieldCore()

        def init_brain_state(self, batch_size: int, device: Any) -> Any:
            return torch.zeros((batch_size, c_dim, STREAM_SAL_GRID, STREAM_SAL_GRID), device=device)

        def eye_scan(self, rgb_128: Any, feedback_map: Any) -> tuple[Any, Any]:
            r_t = self.retina(rgb_128)
            eye_gaze_logits = self.eye_gaze_head(torch.cat([r_t, feedback_map], dim=1))
            return r_t, eye_gaze_logits

        def encode_fovea(self, fov_rgb: Any) -> Any:
            return self.fovea_vision(fov_rgb, self.cfg.fovea_grid)

        def brain_step(
            self,
            r_t: Any,
            f_fov_canvas: Any,
            fov_mask: Any,
            h_prev: Any,
        ) -> tuple[dict[str, Any], Any]:
            return self.field(r_t, f_fov_canvas, fov_mask, h_prev)

    return JiangtunUnifiedV7()


def migrate_v12_to_v7(model_v7: Any, v12_ckpt_path: Path | str) -> dict[str, Any]:
    """Strictly migrate `v12_complex_fovea` vision core + compatible `sal_head`."""
    import torch

    ckpt_p = Path(v12_ckpt_path)
    if not ckpt_p.is_file():
        raise FileNotFoundError(f"v12 checkpoint not found: {ckpt_p}")
    raw = torch.load(str(ckpt_p), map_location="cpu", weights_only=False)
    sd = raw.get("model", raw.get("model_state_dict", raw.get("state_dict", raw))) if isinstance(raw, dict) else raw

    vision_sd = {k[len("vision.") :]: v for k, v in sd.items() if k.startswith("vision.")}
    if not vision_sd:
        raise KeyError(f"No `vision.*` keys found in {ckpt_p}")
    model_v7.fovea_vision.load_state_dict(vision_sd, strict=True)

    target_sd = model_v7.state_dict()
    migrated_aux: list[str] = []
    for k, v in sd.items():
        if k.startswith("cortex.sal_head."):
            dst_k = "field." + k[len("cortex.") :]
            if dst_k in target_sd and tuple(target_sd[dst_k].shape) == tuple(v.shape):
                target_sd[dst_k] = v
                migrated_aux.append(dst_k)
    model_v7.load_state_dict(target_sd, strict=True)
    return {
        "checkpoint": str(ckpt_p),
        "migrated_vision_count": len(vision_sd),
        "migrated_aux_count": len(migrated_aux),
    }


def make_feedback_from_out(frame_id: int, out: dict[str, Any]) -> FieldFeedback:
    sal = out["sal_probs"][0, 0].detach().cpu().numpy()
    flow = out["flow_vec"][0].detach().cpu().numpy()
    conf = out["conf_map"][0, 0].detach().cpu().numpy()
    ng = out["next_gaze_probs"][0, 0].detach().cpu().numpy()
    packed = np.stack([sal, flow[0], flow[1], conf, ng], axis=0).astype(np.float32).copy()
    packed.setflags(write=False)
    return FieldFeedback(frame_id=frame_id, feedback_map=packed)


class PipelinedUnifiedRuntime:
    """True 2-thread concurrent Eye->Brain runtime with zero shared mutable tensors."""

    def __init__(self, model: Any, device: Any = "cpu", max_queue: int = 2) -> None:
        import torch

        self.model = model.to(device).eval()
        self.device = torch.device(device)
        self.cfg = model.cfg
        self.max_queue = max_queue

    def run_stream(self, frames: Sequence[Image.Image]) -> tuple[list[dict[str, Any]], float]:
        import torch

        in_q: queue.Queue[tuple[int, Image.Image] | None] = queue.Queue(maxsize=self.max_queue)
        mid_q: queue.Queue[UnifiedPerceptPacket | None] = queue.Queue(maxsize=self.max_queue)
        out_q: queue.Queue[dict[str, Any] | None] = queue.Queue()

        fb_lock = threading.Lock()
        latest_fb = [make_empty_field_feedback(STREAM_SAL_GRID)]
        errors: list[BaseException] = []

        def eye_worker() -> None:
            try:
                with torch.inference_mode():
                    while True:
                        item = in_q.get()
                        if item is None:
                            mid_q.put(None)
                            return
                        fid, pil = item
                        lb, _ = letterbox_rgb_pil(pil, size=self.model.ret_size)
                        rgb_np = (np.asarray(lb, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
                        rgb_t = torch.from_numpy(rgb_np).to(self.device)
                        with fb_lock:
                            fb = latest_fb[0]
                        fb_t = torch.from_numpy(fb.feedback_map[None, ...].copy()).to(self.device)
                        r_t, eye_gaze_logits = self.model.eye_scan(rgb_t, fb_t)

                        cx_cy, crop_orig, crop_lb = argmax_gaze_to_boxes_np(
                            eye_gaze_logits[0, 0].cpu().numpy(),
                            pil.size,
                            ret_size=self.model.ret_size,
                            crop_frac=self.cfg.crop_frac,
                        )
                        patch = crop_fovea_pil(pil, crop_orig, out_size=self.cfg.patch_size)
                        p_arr = (np.asarray(patch, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
                        f_fov = self.model.encode_fovea(torch.from_numpy(p_arr).to(self.device))
                        c_np, m_np = paste_stream_fovea_np(f_fov.cpu().numpy(), [crop_lb], grid=STREAM_SAL_GRID)

                        pkt = UnifiedPerceptPacket(
                            frame_id=fid,
                            orig_wh=pil.size,
                            r_t=r_t.detach().clone(),
                            eye_gaze_logits=eye_gaze_logits.detach().clone(),
                            f_fov_canvas=torch.from_numpy(c_np).to(self.device),
                            fov_mask=torch.from_numpy(m_np).to(self.device),
                            gaze_xy=cx_cy,
                            crop_orig=crop_orig,
                            crop_lb=crop_lb,
                        )
                        mid_q.put(pkt)
            except BaseException as err:
                errors.append(err)
                mid_q.put(None)

        def brain_worker() -> None:
            try:
                h = self.model.init_brain_state(1, self.device)
                with torch.inference_mode():
                    while True:
                        pkt = mid_q.get()
                        if pkt is None:
                            out_q.put(None)
                            return
                        out, h = self.model.brain_step(pkt.r_t, pkt.f_fov_canvas, pkt.fov_mask, h)
                        fb_new = make_feedback_from_out(pkt.frame_id, out)
                        with fb_lock:
                            latest_fb[0] = fb_new
                        out_q.put(
                            {
                                "frame_id": pkt.frame_id,
                                "pkt_id": id(pkt),
                                "gaze_xy": pkt.gaze_xy,
                                "sal_32": fb_new.feedback_map[0],
                                "flow_32": fb_new.feedback_map[1:3],
                                "clarity": float(out["clarity"].item()),
                            }
                        )
            except BaseException as err:
                errors.append(err)
                out_q.put(None)

        t0 = time.perf_counter()
        t_eye = threading.Thread(target=eye_worker, name="v7-eye", daemon=True)
        t_brain = threading.Thread(target=brain_worker, name="v7-brain", daemon=True)
        t_eye.start()
        t_brain.start()
        for i, pil in enumerate(frames):
            in_q.put((i, pil))
        in_q.put(None)

        results: list[dict[str, Any]] = []
        while True:
            res = out_q.get()
            if res is None:
                break
            results.append(res)
        t_eye.join(timeout=10.0)
        t_brain.join(timeout=10.0)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if errors:
            raise errors[0]
        return results, dt_ms / max(1, len(frames))

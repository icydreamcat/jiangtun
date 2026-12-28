"""Jiangtun-Stream v4 (v13): Fixed-Bandwidth Predictive Coding Streaming Eye.

Eliminates the v12 "heavy-periphery shortcut" where a 3.4M peripheral CNN read
97% of a static image in t=0 and turned saccades into a 5x static crop budget.

Key architectural principles:
1. **Low-Bandwidth Retina Only (`80x80`)**: periphery sees ONLY coarse luminance,
   color opponency, Sobel edges, and frame delta (`[L, RG, BY, Edge, |dL|, dL]`).
   Physically cannot read fine text or facial features without foveating.
2. **Migrated `v12` Foveal Recognizer (`convnext_atto + FPN`)**: processes ONE
   narrow high-resolution foveal glimpse per tick (constant O(1) bandwidth `B`).
3. **Predictive Coding & Precision Erosion (NO `reset_memory()`)**:
   - Cortex predicts next tick's coarse retina `r_pred_t` and measures live
     prediction error `surprise_t = |r_t - r_pred_{t-1}|`.
   - Static scenes: `surprise -> 0`, precision accumulates, bandwidth flows to
     secondary/fine islands so complex designs naturally take more ticks.
   - Local edits: localized `surprise` spikes and pulls the next tick right onto
     the edited patch while preserving unedited cortex memory.
   - Rapid motion / abrupt cuts: global `surprise` erodes old `precision` and
     `h`, forcing the fixed bandwidth cap to re-anchor on dominant stimuli first.
4. **Conserved Attention Capacity (`capacity_budget`)**: spatial mean of
   `precision` is hard-capped at `capacity_budget` every tick.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image

from jiangtun.fovea_model import crop_fovea_pil, make_luma_256_np
from jiangtun.v2_model import letterbox_box_params

STREAM_SAL_GRID = 32
STREAM_PERIPH_SIZE = 80
FOVEA_DIM = 96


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
# Pure-NumPy / PIL Saccade Planner & Canvas Helpers (zero torch dependency)
# ---------------------------------------------------------------------------


def select_next_stream_saccade_np(
    sal_32: np.ndarray,
    precision_32: np.ndarray,
    surprise_32: np.ndarray,
    visited_32: np.ndarray,
    orig_wh: tuple[int, int],
    periph_size: int = STREAM_PERIPH_SIZE,
    crop_frac: float = 0.26,
    prev_centers_orig: Sequence[tuple[float, float]] | None = None,
    repulsion_sigma: float = 0.14,
) -> tuple[tuple[float, float], tuple[float, float, float, float], tuple[float, float, float, float]]:
    """Choose next single-tick foveal glimpse from epistemic uncertainty + surprise.

    Returns ``((cx_orig, cy_orig), crop_orig, crop_lb)`` normalized in ``[0, 1]``.
    """
    sal = np.maximum(np.asarray(sal_32, dtype=np.float32), 0.0)
    prec = np.clip(np.asarray(precision_32, dtype=np.float32), 0.0, 1.0)
    surp = np.maximum(np.asarray(surprise_32, dtype=np.float32), 0.0)
    vis = np.clip(np.asarray(visited_32, dtype=np.float32), 0.0, 1.0)
    for arr_name, arr in (("sal", sal), ("prec", prec), ("surp", surp), ("vis", vis)):
        if arr.ndim == 3:
            if arr_name == "sal":
                sal = arr[0]
            elif arr_name == "prec":
                prec = arr[0]
            elif arr_name == "surp":
                surp = arr[0]
            else:
                vis = arr[0]

    g = sal.shape[0]
    ox, oy, nw, nh = letterbox_box_params(orig_wh[0], orig_wh[1], size=periph_size)
    lx0 = ox / float(periph_size)
    ly0 = oy / float(periph_size)
    lw = nw / float(periph_size)
    lh = nh / float(periph_size)

    gx0 = max(0, min(g - 1, int(math.floor(lx0 * g))))
    gy0 = max(0, min(g - 1, int(math.floor(ly0 * g))))
    gx1 = max(gx0 + 1, min(g, int(math.ceil((lx0 + lw) * g))))
    gy1 = max(gy0 + 1, min(g, int(math.ceil((ly0 + lh) * g))))

    s_norm = sal[gy0:gy1, gx0:gx1]
    s_max = float(s_norm.max())
    s_rel = (s_norm / s_max) if s_max > 1e-7 else np.full_like(s_norm, 0.5)

    u_norm = surp[gy0:gy1, gx0:gx1]
    u_rel = np.clip(u_norm / 0.25, 0.0, 2.5)

    # Active-inference style epistemic score: value uncertain/surprising salient zones
    uncertainty = (1.0 - 0.85 * prec[gy0:gy1, gx0:gx1]) * (1.0 - 0.45 * vis[gy0:gy1, gx0:gx1])
    score = (s_rel + 0.65 * u_rel) * np.maximum(uncertainty, 0.05) + 1.25 * np.maximum(u_rel - 0.6, 0.0)

    if prev_centers_orig:
        # Mild recent-center repulsion so static foraging explores distinct islands
        # while a genuine surprise spike can still override repulsion.
        yy_g, xx_g = np.mgrid[gy0:gy1, gx0:gx1].astype(np.float32)
        ox_g = np.clip(((xx_g + 0.5) / float(g) - lx0) / max(1e-6, lw), 0.0, 1.0)
        oy_g = np.clip(((yy_g + 0.5) / float(g) - ly0) / max(1e-6, lh), 0.0, 1.0)
        inv_2s2 = 1.0 / (2.0 * max(1e-4, float(repulsion_sigma)) ** 2)
        rep = np.ones_like(score, dtype=np.float32)
        for pcx, pcy in prev_centers_orig[-3:]:
            d2 = (ox_g - float(pcx)) ** 2 + (oy_g - float(pcy)) ** 2
            rep *= (1.0 - 0.72 * np.exp(-d2 * inv_2s2)).astype(np.float32)
        # Allow strong surprise to bypass repulsion
        bypass = np.clip((u_rel - 0.45) / 0.55, 0.0, 1.0)
        score = score * (rep * (1.0 - bypass) + bypass)

    masked = np.full_like(sal, -1.0)
    masked[gy0:gy1, gx0:gx1] = score
    flat_idx = int(np.argmax(masked))
    py, px = divmod(flat_idx, g)
    cx_lb = (px + 0.5) / float(g)
    cy_lb = (py + 0.5) / float(g)
    cx_orig = float(np.clip((cx_lb - lx0) / max(1e-6, lw), 0.0, 1.0))
    cy_orig = float(np.clip((cy_lb - ly0) / max(1e-6, lh), 0.0, 1.0))

    w_px, h_px = float(max(1, orig_wh[0])), float(max(1, orig_wh[1]))
    side_px = float(crop_frac) * min(w_px, h_px)
    hw = min(0.5, 0.5 * side_px / w_px)
    hh = min(0.5, 0.5 * side_px / h_px)
    c_x = float(np.clip(cx_orig, hw, 1.0 - hw))
    c_y = float(np.clip(cy_orig, hh, 1.0 - hh))

    crop_orig = (c_x - hw, c_y - hh, c_x + hw, c_y + hh)
    crop_lb = (
        max(0.0, min(1.0, lx0 + crop_orig[0] * lw)),
        max(0.0, min(1.0, ly0 + crop_orig[1] * lh)),
        max(0.0, min(1.0, lx0 + crop_orig[2] * lw)),
        max(0.0, min(1.0, ly0 + crop_orig[3] * lh)),
    )
    return (cx_orig, cy_orig), crop_orig, crop_lb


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
# PyTorch Model: JiangtunStreamV4
# ---------------------------------------------------------------------------


def build_stream_v4_net(tier: str = "b2_balanced", pretrained: bool = False) -> Any:
    """Construct ``JiangtunStreamV4`` for the requested bandwidth tier."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    cfg = get_stream_tier(tier)

    def _sobel_kernels() -> tuple[Any, Any]:
        kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]).view(1, 1, 3, 3) / 4.0
        ky = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]).view(1, 1, 3, 3) / 4.0
        return kx, ky

    class LowBandwidthRetina(nn.Module):
        """Ultra-cheap 80x80 coarse periphery: [L, RG, BY, Edge, |dL|, dL] -> r_t."""

        def __init__(self, ret_dim: int) -> None:
            super().__init__()
            kx, ky = _sobel_kernels()
            self.register_buffer("sobel_x", kx)
            self.register_buffer("sobel_y", ky)
            mid = max(16, ret_dim // 2)
            self.enc = nn.Sequential(
                nn.Conv2d(6, mid, kernel_size=3, stride=2, padding=1),
                nn.GroupNorm(4, mid),
                nn.GELU(),
                nn.Conv2d(mid, ret_dim, kernel_size=3, padding=1),
                nn.GroupNorm(4 if ret_dim % 4 == 0 else 1, ret_dim),
                nn.GELU(),
            )

        def forward(self, rgb_80: Any, prev_luma_80: Any) -> Any:
            r, g, b = rgb_80[:, 0:1], rgb_80[:, 1:2], rgb_80[:, 2:3]
            luma = 0.2126 * r + 0.7152 * g + 0.0722 * b
            rg = r - g
            by = b - 0.5 * (r + g)
            gx = F.conv2d(luma, self.sobel_x, padding=1)
            gy = F.conv2d(luma, self.sobel_y, padding=1)
            edge = torch.sqrt(gx * gx + gy * gy + 1e-6)
            dl = luma - prev_luma_80
            ret_in = torch.cat([luma, rg, by, edge, torch.abs(dl), dl], dim=1)
            out = self.enc(ret_in)
            return F.interpolate(out, size=(STREAM_SAL_GRID, STREAM_SAL_GRID), mode="bilinear", align_corners=False)

    class TinyFoveaEncoder(nn.Module):
        """Zero-timm tiny foveal encoder for fast unit proof."""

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
        """Matches v12 `JiangtunFoveaNet.vision` layout identically for strict weight migration."""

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

    class PredictiveBandwidthCortex(nn.Module):
        """Predictive-coding ConvGRU cortex with fixed attention capacity budget `B`."""

        def __init__(self, ret_dim: int, fov_dim: int, cortex_dim: int, capacity_budget: float) -> None:
            super().__init__()
            self.ret_dim = ret_dim
            self.cortex_dim = cortex_dim
            self.capacity_budget = float(capacity_budget)

            self.fov_proj = nn.Sequential(
                nn.Conv2d(fov_dim, cortex_dim, kernel_size=1),
                nn.GroupNorm(8, cortex_dim),
                nn.GELU(),
            )
            # Inputs: r_t, err(r_t - r_pred), surprise(1), f_fov_canvas, fov_mask(1), prec_d(1), vis_d(1), prev_sal(1)
            in_ch = ret_dim * 2 + fov_dim + 5
            self.in_proj = nn.Sequential(
                nn.Conv2d(in_ch, cortex_dim, kernel_size=1),
                nn.GroupNorm(8, cortex_dim),
                nn.GELU(),
            )
            gru_ch = cortex_dim * 2
            self.gate_z = nn.Sequential(
                nn.Conv2d(gru_ch, gru_ch, kernel_size=3, padding=1, groups=gru_ch),
                nn.Conv2d(gru_ch, cortex_dim, kernel_size=1),
            )
            self.gate_r = nn.Sequential(
                nn.Conv2d(gru_ch, gru_ch, kernel_size=3, padding=1, groups=gru_ch),
                nn.Conv2d(gru_ch, cortex_dim, kernel_size=1),
            )
            self.cand_h = nn.Sequential(
                nn.Conv2d(gru_ch, gru_ch, kernel_size=3, padding=1, groups=gru_ch),
                nn.Conv2d(gru_ch, cortex_dim, kernel_size=1),
            )

            # Learnable decay & surprise-erosion dynamics (initialized to clean biological priors)
            self.decay_logit = nn.Parameter(torch.tensor(2.75))  # sigmoid ~ 0.94
            self.erosion_tau = nn.Parameter(torch.tensor(0.22))
            self.erosion_log_scale = nn.Parameter(torch.tensor(2.3))  # exp ~ 10.0
            self.surprise_sal_gain = nn.Parameter(torch.tensor(1.5))

            # Predict next tick's coarse retina r_{t+1} from cortex state
            self.pred_head = nn.Sequential(
                nn.Conv2d(cortex_dim, ret_dim, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Conv2d(ret_dim, ret_dim, kernel_size=1),
            )

            # Saliency readout from cortex working memory + bottom-up surprise popout ONLY
            self.sal_head = nn.Sequential(
                nn.Conv2d(cortex_dim, 64, kernel_size=3, padding=1),
                nn.GroupNorm(8, 64),
                nn.GELU(),
                nn.Conv2d(64, 32, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Conv2d(32, 1, kernel_size=1),
            )
            self.sem_gate = nn.Conv2d(cortex_dim, 16, kernel_size=1)
            self.driver_head = nn.Sequential(
                nn.Conv2d(ret_dim + 16, 48, kernel_size=3, padding=1),
                nn.GroupNorm(8, 48),
                nn.GELU(),
                nn.Conv2d(48, 4, kernel_size=1),
            )
            self.dens_head = nn.Sequential(
                nn.Linear((cortex_dim + ret_dim) * 2, 64),
                nn.GELU(),
                nn.Linear(64, 2),
                nn.Sigmoid(),
            )

        def forward(
            self,
            r_t: Any,
            f_fov_canvas: Any,
            fov_mask: Any,
            h_in: Any,
            precision_in: Any,
            r_pred_in: Any,
            visited_in: Any,
            prev_sal: Any,
        ) -> dict[str, Any]:
            # 1) Predictive coding error & surprise-driven erosion (replaces reset_memory!)
            err = r_t - r_pred_in
            surprise = err.abs().mean(dim=1, keepdim=True)
            e_scale = torch.clamp(torch.exp(self.erosion_log_scale), 2.0, 25.0)
            erosion = torch.sigmoid(e_scale * (surprise - torch.clamp(self.erosion_tau, 0.05, 1.5)))

            gamma = torch.clamp(torch.sigmoid(self.decay_logit), 0.75, 0.99)
            precision_decayed = precision_in * gamma * (1.0 - erosion)
            h_decayed = h_in * (1.0 - 0.85 * erosion)
            visited_decayed = visited_in * 0.92 * (1.0 - erosion)

            # 2) Explicit single-glimpse foveal write
            fov_write = self.fov_proj(f_fov_canvas)
            h_seeded = h_decayed * (1.0 - 0.60 * fov_mask) + fov_write * (0.60 * fov_mask)

            x = self.in_proj(
                torch.cat(
                    [r_t, err, surprise, f_fov_canvas, fov_mask, precision_decayed, visited_decayed, prev_sal],
                    dim=1,
                )
            )
            xh = torch.cat([x, h_seeded], dim=1)
            z = torch.sigmoid(self.gate_z(xh))
            r = torch.sigmoid(self.gate_r(xh))
            cand = torch.tanh(self.cand_h(torch.cat([x, r * h_seeded], dim=1)))
            h_out = (1.0 - z) * h_seeded + z * cand

            # 3) Conserved attention capacity budget `B`
            precision_raw = torch.clamp(precision_decayed + 0.80 * fov_mask, 0.0, 1.0)
            p_mean = precision_raw.mean(dim=(2, 3), keepdim=True)
            budget_scale = torch.clamp(self.capacity_budget / (p_mean + 1e-6), max=1.0)
            precision_out = precision_raw * budget_scale

            visited_out = torch.clamp(visited_decayed + fov_mask, 0.0, 1.0)
            r_pred_out = self.pred_head(h_out)

            # 4) Readouts (saliency combines cortex memory + bottom-up surprise popout)
            sal_logits = self.sal_head(h_out) + F.softplus(self.surprise_sal_gain) * surprise
            b, _, g, _ = sal_logits.shape
            sal_probs = F.softmax(sal_logits.view(b, 1, g * g), dim=-1).view(b, 1, g, g)

            drv_in = torch.cat([r_t, self.sem_gate(h_out.detach())], dim=1)
            driver_logits = self.driver_head(drv_in)
            driver_maps = F.softmax(driver_logits, dim=1)

            dens_in = torch.cat([h_out, r_t], dim=1)
            dens_pred = self.dens_head(torch.cat([dens_in.mean(dim=(2, 3)), dens_in.amax(dim=(2, 3))], dim=1))
            clarity = precision_out.mean(dim=(1, 2, 3))

            return {
                "h_out": h_out,
                "precision_out": precision_out,
                "r_pred_out": r_pred_out,
                "visited_out": visited_out,
                "sal_logits": sal_logits,
                "sal_probs": sal_probs,
                "driver_logits": driver_logits,
                "driver_maps": driver_maps,
                "dens_pred": dens_pred,
                "surprise": surprise,
                "erosion": erosion,
                "clarity": clarity,
            }

    class JiangtunStreamV4(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.cfg = cfg
            self.retina = LowBandwidthRetina(cfg.ret_dim)
            if cfg.use_tiny_encoder:
                self.fovea_vision = TinyFoveaEncoder(FOVEA_DIM, cfg.fovea_grid)
            else:
                self.fovea_vision = SharedVisionCore(use_pretrained=pretrained)
            self.cortex = PredictiveBandwidthCortex(
                ret_dim=cfg.ret_dim,
                fov_dim=FOVEA_DIM,
                cortex_dim=cfg.cortex_dim,
                capacity_budget=cfg.capacity_budget,
            )

        def encode_retina(self, rgb_80: Any, prev_luma_80: Any) -> Any:
            return self.retina(rgb_80, prev_luma_80)

        def encode_fovea(self, fov_rgb: Any) -> Any:
            return self.fovea_vision(fov_rgb, self.cfg.fovea_grid)

        def init_state(self, batch_size: int, device: Any) -> dict[str, Any]:
            g = STREAM_SAL_GRID
            return {
                "h": torch.zeros((batch_size, self.cfg.cortex_dim, g, g), device=device),
                "precision": torch.zeros((batch_size, 1, g, g), device=device),
                "r_pred": torch.zeros((batch_size, self.cfg.ret_dim, g, g), device=device),
                "visited": torch.zeros((batch_size, 1, g, g), device=device),
                "sal": torch.full((batch_size, 1, g, g), 1.0 / (g * g), device=device),
            }

        def step_tick(
            self,
            r_t: Any,
            f_fov_canvas: Any,
            fov_mask: Any,
            state: dict[str, Any],
        ) -> tuple[dict[str, Any], dict[str, Any]]:
            out = self.cortex(
                r_t,
                f_fov_canvas,
                fov_mask,
                state["h"],
                state["precision"],
                state["r_pred"],
                state["visited"],
                state["sal"],
            )
            next_state = {
                "h": out["h_out"],
                "precision": out["precision_out"],
                "r_pred": out["r_pred_out"],
                "visited": out["visited_out"],
                "sal": out["sal_probs"],
            }
            return out, next_state

    return JiangtunStreamV4()


def migrate_v12_base_to_stream_v4(model_v4: Any, v12_ckpt_path: Path | str) -> dict[str, Any]:
    """Migrate `v12_complex_fovea` pretrained weights into `JiangtunStreamV4`."""
    import torch

    ckpt_p = Path(v12_ckpt_path)
    if not ckpt_p.is_file():
        raise FileNotFoundError(f"v12 checkpoint not found: {ckpt_p}")

    raw = torch.load(str(ckpt_p), map_location="cpu", weights_only=False)
    sd = raw.get("model", raw.get("model_state_dict", raw.get("state_dict", raw))) if isinstance(raw, dict) else raw

    # 1) Strict migration of 100% of `vision.*` into `fovea_vision.*`
    vision_sd = {k[len("vision.") :]: v for k, v in sd.items() if k.startswith("vision.")}
    if not vision_sd:
        raise KeyError(f"No `vision.*` keys found in {ckpt_p}")
    model_v4.fovea_vision.load_state_dict(vision_sd, strict=True)

    # 2) Optional migration of shape-compatible cortex readout heads
    target_sd = model_v4.state_dict()
    migrated_aux: list[str] = []
    skipped_aux: list[str] = []
    for k, v in sd.items():
        if not k.startswith("cortex."):
            continue
        if k.startswith(("cortex.sal_head.", "cortex.sem_gate.", "cortex.driver_head.", "cortex.dens_head.")):
            if k in target_sd and tuple(target_sd[k].shape) == tuple(v.shape):
                target_sd[k] = v
                migrated_aux.append(k)
            else:
                skipped_aux.append(k)
    model_v4.load_state_dict(target_sd, strict=True)

    migrated_vision_keys = sorted(f"fovea_vision.{k}" for k in vision_sd.keys())
    all_keys = set(target_sd.keys())
    new_keys = sorted(all_keys - set(migrated_vision_keys) - set(migrated_aux))
    return {
        "checkpoint": str(ckpt_p),
        "migrated_vision_count": len(migrated_vision_keys),
        "migrated_aux_count": len(migrated_aux),
        "migrated_aux_keys": migrated_aux,
        "skipped_aux_keys": skipped_aux,
        "newly_initialized_count": len(new_keys),
    }


def export_stream_v4_onnx(
    model: Any,
    out_dir: Path | str,
    tier_name: str,
    quantize_int8: bool = True,
) -> dict[str, str]:
    """Export 3 clean opset-17 ONNX graphs (retina, patch, tick_cortex) + optional INT8."""
    import torch

    cfg = get_stream_tier(tier_name)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    m_cpu = model.cpu().eval()

    class _RetinaWrap(torch.nn.Module):
        def __init__(self, m: Any) -> None:
            super().__init__()
            self.m = m

        def forward(self, rgb_80: Any, prev_luma_80: Any) -> Any:
            return self.m.encode_retina(rgb_80, prev_luma_80)

    class _PatchWrap(torch.nn.Module):
        def __init__(self, m: Any) -> None:
            super().__init__()
            self.m = m

        def forward(self, fov_rgb: Any) -> Any:
            return self.m.encode_fovea(fov_rgb)

    class _TickWrap(torch.nn.Module):
        def __init__(self, m: Any) -> None:
            super().__init__()
            self.m = m

        def forward(
            self,
            r_t: Any,
            f_fov_canvas: Any,
            fov_mask: Any,
            h_in: Any,
            precision_in: Any,
            r_pred_in: Any,
            visited_in: Any,
            prev_sal: Any,
        ) -> tuple[Any, ...]:
            out = self.m.cortex(
                r_t, f_fov_canvas, fov_mask, h_in, precision_in, r_pred_in, visited_in, prev_sal
            )
            return (
                out["sal_probs"],
                out["driver_maps"],
                out["dens_pred"],
                out["surprise"],
                out["clarity"],
                out["h_out"],
                out["precision_out"],
                out["r_pred_out"],
                out["visited_out"],
            )

    p_ret = out_dir / "jiangtun-stream-retina.onnx"
    p_pat = out_dir / "jiangtun-stream-patch.onnx"
    p_tick = out_dir / "jiangtun-stream-tick.onnx"
    ps = cfg.periph_size
    fs = cfg.patch_size
    g = STREAM_SAL_GRID

    torch.onnx.export(
        _RetinaWrap(m_cpu),
        (torch.zeros(1, 3, ps, ps), torch.zeros(1, 1, ps, ps)),
        str(p_ret),
        input_names=["rgb_80", "prev_luma_80"],
        output_names=["r_t"],
        dynamic_axes={"rgb_80": {0: "batch"}, "prev_luma_80": {0: "batch"}, "r_t": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    torch.onnx.export(
        _PatchWrap(m_cpu),
        torch.zeros(1, 3, fs, fs),
        str(p_pat),
        input_names=["fov_rgb"],
        output_names=["f_fov"],
        dynamic_axes={"fov_rgb": {0: "batch"}, "f_fov": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    torch.onnx.export(
        _TickWrap(m_cpu),
        (
            torch.zeros(1, cfg.ret_dim, g, g),
            torch.zeros(1, FOVEA_DIM, g, g),
            torch.zeros(1, 1, g, g),
            torch.zeros(1, cfg.cortex_dim, g, g),
            torch.zeros(1, 1, g, g),
            torch.zeros(1, cfg.ret_dim, g, g),
            torch.zeros(1, 1, g, g),
            torch.zeros(1, 1, g, g),
        ),
        str(p_tick),
        input_names=[
            "r_t",
            "f_fov_canvas",
            "fov_mask",
            "h_in",
            "precision_in",
            "r_pred_in",
            "visited_in",
            "prev_sal",
        ],
        output_names=[
            "sal_probs",
            "driver_maps",
            "dens_pred",
            "surprise",
            "clarity",
            "h_out",
            "precision_out",
            "r_pred_out",
            "visited_out",
        ],
        dynamic_axes={
            "r_t": {0: "batch"},
            "f_fov_canvas": {0: "batch"},
            "fov_mask": {0: "batch"},
            "h_in": {0: "batch"},
            "precision_in": {0: "batch"},
            "r_pred_in": {0: "batch"},
            "visited_in": {0: "batch"},
            "prev_sal": {0: "batch"},
        },
        opset_version=17,
        dynamo=False,
    )

    exported = {
        "retina": str(p_ret),
        "patch": str(p_pat),
        "tick": str(p_tick),
    }

    if quantize_int8:
        try:
            from onnxruntime.quantization import QuantType, quantize_dynamic

            for k, src_s in list(exported.items()):
                src = Path(src_s)
                dst = src.with_name(src.stem + "-int8.onnx")
                quantize_dynamic(str(src), str(dst), weight_type=QuantType.QUInt8)
                exported[f"{k}_int8"] = str(dst)
        except Exception as err:
            print(f"[stream_v4_onnx] INT8 quantization skipped: {err}", flush=True)

    return exported

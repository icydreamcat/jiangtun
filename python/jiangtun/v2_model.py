#!/usr/bin/env python3
"""Jiangtun v2 Pro Architecture: Pretrained backbone + 384x384 Letterbox + Multi-Horizon + Decoupled Heads.

Top-level pure-NumPy/PIL letterbox & physics-calibration helpers are importable
WITHOUT ``torch`` or ``timm``. PyTorch and ``timm`` are lazy-imported strictly
inside ``build_model_v2`` and ``export_onnx_v2_pro``.

Contains ZERO hardcoded local Windows paths.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

V2_INPUT_SIZE: int = 384
V2_SAL_GRID: int = 32
V2_PAD_VAL: int = 20


# ---------------------------------------------------------------------------
# Pure-NumPy / PIL Aspect-Preserving Letterbox Geometry Helpers
# ---------------------------------------------------------------------------


def letterbox_box_params(orig_w: int, orig_h: int, size: int = V2_INPUT_SIZE) -> tuple[int, int, int, int]:
    """Return ``(ox, oy, nw, nh)`` integer placement inside a ``size x size`` square."""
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
    size: int = V2_INPUT_SIZE,
    pad_val: int = V2_PAD_VAL,
) -> tuple[Image.Image, tuple[int, int, int, int]]:
    """Resize RGB image preserving aspect ratio onto a neutral ``size x size`` canvas."""
    rgb = img.convert("RGB")
    ox, oy, nw, nh = letterbox_box_params(rgb.width, rgb.height, size=size)
    resized = rgb.resize((nw, nh), Image.BILINEAR)
    canvas = Image.new("RGB", (size, size), (pad_val, pad_val, pad_val))
    canvas.paste(resized, (ox, oy))
    return canvas, (ox, oy, nw, nh)


def letterbox_heatmap_np(
    hmap_2d: np.ndarray,
    orig_wh: tuple[int, int],
    grid: int = V2_SAL_GRID,
    size: int = V2_INPUT_SIZE,
) -> np.ndarray:
    """Place a grayscale saliency heatmap into the exact active letterbox region on a ``grid x grid`` map."""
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


def letterbox_bbox_norm(
    bbox: list[float] | tuple[float, ...],
    orig_wh: tuple[int, int],
    size: int = V2_INPUT_SIZE,
) -> list[float]:
    """Map normalized ``[x, y, w, h]`` from original image coords into letterbox coords."""
    ox, oy, nw, nh = letterbox_box_params(orig_wh[0], orig_wh[1], size=size)
    x, y, w, h = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
    lx = (ox + x * nw) / float(size)
    ly = (oy + y * nh) / float(size)
    lw = (w * nw) / float(size)
    lh = (h * nh) / float(size)
    return [
        max(0.0, min(1.0, lx)),
        max(0.0, min(1.0, ly)),
        max(0.0, min(1.0, lw)),
        max(0.0, min(1.0, lh)),
    ]


def unletterbox_saliency_np(
    sal_grid: np.ndarray,
    orig_wh: tuple[int, int],
    size: int = V2_INPUT_SIZE,
    out_grid: int = V2_SAL_GRID,
) -> np.ndarray:
    """Crop the active letterbox region from ``sal_grid`` and resize back to original aspect coords."""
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
        Image.fromarray(crop.astype(np.float32), mode="F").resize((out_grid, out_grid), Image.BILINEAR),
        dtype=np.float32,
    )
    resized = np.maximum(resized, 0.0)
    s = float(resized.sum())
    if s > 1e-8:
        resized = resized / np.float32(s)
    return resized


def compute_physics_targets_np(
    rgb_u8: np.ndarray,
    orig_wh: tuple[int, int],
    grid: int = V2_SAL_GRID,
    size: int = V2_INPUT_SIZE,
) -> dict[str, np.ndarray]:
    """Compute deterministic physical ``driver_prior`` ``[4, G, G]`` and ``dens_target`` ``[2]``.

    Calculated strictly inside the active non-padded letterbox region so border
    padding never biases edge clutter or luminance contrast.
    """
    rgb_f = np.asarray(rgb_u8, dtype=np.float32) / 255.0
    # Resize letterboxed RGB directly to (grid, grid) via area-like PIL resize
    pil_g = Image.fromarray(np.clip(rgb_u8, 0, 255).astype(np.uint8), mode="RGB").resize((grid, grid), Image.BILINEAR)
    g_rgb = np.asarray(pil_g, dtype=np.float32) / 255.0

    r, g, b = g_rgb[:, :, 0], g_rgb[:, :, 1], g_rgb[:, :, 2]
    luma = 0.2126 * r + 0.7152 * g + 0.0722 * b
    rg = r - g
    by = b - 0.5 * (r + g)

    ox, oy, nw, nh = letterbox_box_params(orig_wh[0], orig_wh[1], size=size)
    x0 = max(0, min(grid - 1, int(round(ox * grid / float(size)))))
    y0 = max(0, min(grid - 1, int(round(oy * grid / float(size)))))
    x1 = max(x0 + 1, min(grid, int(round((ox + nw) * grid / float(size)))))
    y1 = max(y0 + 1, min(grid, int(round((oy + nh) * grid / float(size)))))

    active_luma = luma[y0:y1, x0:x1]
    luma_bg = float(np.median(active_luma)) if active_luma.size else 0.5
    L_map = np.abs(luma - luma_bg)

    C_map = np.sqrt(rg * rg + by * by)

    # Simple Sobel-like gradient magnitude for structure/edge driver K
    gx = np.zeros_like(luma)
    gy = np.zeros_like(luma)
    gx[:, 1:-1] = luma[:, 2:] - luma[:, :-2]
    gy[1:-1, :] = luma[2:, :] - luma[:-2, :]
    K_map = np.sqrt(gx * gx + gy * gy)

    eps = 1e-6
    driver_prior = np.zeros((4, grid, grid), dtype=np.float32)
    denom = L_map + C_map + K_map + eps
    # Emphasize strong chroma vs contrast cleanly without letting K dominate solid color blocks
    L_e = np.power(np.clip(L_map, 0.0, 1.0), 1.0)
    C_e = np.power(np.clip(C_map * 1.45, 0.0, 1.0), 1.0)
    K_e = np.power(np.clip(K_map * 0.75, 0.0, 1.0), 1.0)
    s_tot = L_e + C_e + K_e + eps
    driver_prior[0] = L_e / s_tot
    driver_prior[1] = C_e / s_tot
    driver_prior[2] = K_e / s_tot
    driver_prior[3] = 0.0

    # Zero out padded bars on driver prior
    mask = np.zeros((grid, grid), dtype=np.float32)
    mask[y0:y1, x0:x1] = 1.0
    driver_prior[0] *= mask
    driver_prior[1] *= mask
    driver_prior[2] *= mask

    # Local high-frequency edge energy inside active image (mirrors WorkingGrid clutter)
    hi_h, hi_w = min(128, rgb_f.shape[0]), min(128, rgb_f.shape[1])
    pil_hi = Image.fromarray(np.clip(rgb_u8, 0, 255).astype(np.uint8), mode="RGB").resize((hi_w, hi_h), Image.BILINEAR)
    hi_l = np.asarray(pil_hi, dtype=np.float32) / 255.0
    hl = 0.2126 * hi_l[:, :, 0] + 0.7152 * hi_l[:, :, 1] + 0.0722 * hi_l[:, :, 2]
    hx0 = max(0, min(hi_w - 1, int(round(ox * hi_w / float(size)))))
    hy0 = max(0, min(hi_h - 1, int(round(oy * hi_h / float(size)))))
    hx1 = max(hx0 + 2, min(hi_w, int(round((ox + nw) * hi_w / float(size)))))
    hy1 = max(hy0 + 2, min(hi_h, int(round((oy + nh) * hi_h / float(size)))))
    act_hl = hl[hy0:hy1, hx0:hx1]
    dx = np.abs(np.diff(act_hl, axis=1, prepend=act_hl[:, :1]))
    dy = np.abs(np.diff(act_hl, axis=0, prepend=act_hl[:1, :]))
    edge_mag = np.sqrt(dx * dx + dy * dy)
    info_density = float(np.clip(edge_mag.mean() * 4.2, 0.0, 1.0))
    clutter = float(np.clip((edge_mag > 0.14).mean() * 2.2, 0.0, 1.0))

    return {
        "driver_prior": driver_prior,
        "dens_target": np.array([info_density, clutter], dtype=np.float32),
        "active_mask": mask,
    }


# ---------------------------------------------------------------------------
# PyTorch Jiangtun v2 Pro Model & ONNX Export (lazy-imported torch & timm)
# ---------------------------------------------------------------------------


def build_model_v2(
    backbone_name: str = "convnext_atto",
    pretrained: bool = True,
    grid_dim: int = 128,
    ret_dim: int = 48,
    sal_grid: int = V2_SAL_GRID,
) -> Any:
    """Build Jiangtun v2 Pro with pretrained semantic backbone + decoupled retinal heads."""
    import timm
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class BioRetinalBranch(nn.Module):
        """Differentiable opponent-color + Sobel edge retinal encoder."""

        def __init__(self, out_ch: int = ret_dim) -> None:
            super().__init__()
            kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]).view(1, 1, 3, 3) / 4.0
            ky = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]).view(1, 1, 3, 3) / 4.0
            self.register_buffer("sobel_x", kx)
            self.register_buffer("sobel_y", ky)
            self.enc = nn.Sequential(
                nn.Conv2d(4, out_ch // 2, kernel_size=3, stride=2, padding=1),
                nn.GroupNorm(4, out_ch // 2),
                nn.GELU(),
                nn.Conv2d(out_ch // 2, out_ch, kernel_size=3, stride=2, padding=1),
                nn.GroupNorm(8, out_ch),
                nn.GELU(),
                nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
                nn.GroupNorm(8, out_ch),
                nn.GELU(),
            )

        def forward(self, rgb: Any) -> Any:
            r, g, b = rgb[:, 0:1], rgb[:, 1:2], rgb[:, 2:3]
            luma = 0.2126 * r + 0.7152 * g + 0.0722 * b
            rg = r - g
            by = b - 0.5 * (r + g)
            gx = F.conv2d(luma, self.sobel_x, padding=1)
            gy = F.conv2d(luma, self.sobel_y, padding=1)
            edge = torch.sqrt(gx * gx + gy * gy + 1e-6)
            ret = torch.cat([luma, rg, by, edge], dim=1)
            feat = self.enc(ret)
            return F.interpolate(feat, size=(sal_grid, sal_grid), mode="bilinear", align_corners=False)

    class JiangtunProNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("im_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
            self.register_buffer("im_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

            self.backbone = timm.create_model(backbone_name, pretrained=pretrained, features_only=True)
            in_chs = list(self.backbone.feature_info.channels())
            # Take up to last 4 stages for FPN fusion
            self.num_stages = min(4, len(in_chs))
            chs = in_chs[-self.num_stages :]
            self.lats = nn.ModuleList([nn.Conv2d(c, grid_dim, kernel_size=1) for c in chs])
            self.fpn_refine = nn.Sequential(
                nn.Conv2d(grid_dim, grid_dim, kernel_size=3, padding=1, groups=grid_dim),
                nn.Conv2d(grid_dim, grid_dim, kernel_size=1),
                nn.GroupNorm(8, grid_dim),
                nn.GELU(),
            )
            self.retinal = BioRetinalBranch(ret_dim)

            # Head 1: Primary saliency (semantic + retinal)
            self.sal_head = nn.Sequential(
                nn.Conv2d(grid_dim + ret_dim, 96, kernel_size=3, padding=1),
                nn.GroupNorm(8, 96),
                nn.GELU(),
                nn.Conv2d(96, 48, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Conv2d(48, 1, kernel_size=1),
            )
            # Head 2: Temporal viewing horizons [1s, 3s, 7s]
            self.horizon_head = nn.Sequential(
                nn.Conv2d(grid_dim + ret_dim, 96, kernel_size=3, padding=1),
                nn.GroupNorm(8, 96),
                nn.GELU(),
                nn.Conv2d(96, 3, kernel_size=1),
            )
            # Head 3: Decoupled driver attribution [L, C, K, M]
            # Primarily driven by retinal opponent-color/edge cues + detached shallow semantic context
            self.sem_gate = nn.Conv2d(grid_dim, 16, kernel_size=1)
            self.driver_head = nn.Sequential(
                nn.Conv2d(ret_dim + 16, 48, kernel_size=3, padding=1),
                nn.GroupNorm(8, 48),
                nn.GELU(),
                nn.Conv2d(48, 4, kernel_size=1),
            )
            # Head 4: Calibrated global density & clutter [info_density, clutter]
            self.dens_head = nn.Sequential(
                nn.Linear((grid_dim + ret_dim) * 2, 64),
                nn.GELU(),
                nn.Linear(64, 2),
                nn.Sigmoid(),
            )

        def forward(self, rgb: Any) -> dict[str, Any]:
            x_norm = (rgb - self.im_mean) / self.im_std
            feats = self.backbone(x_norm)[-self.num_stages :]
            p = self.lats[-1](feats[-1])
            for i in range(self.num_stages - 2, -1, -1):
                cur = self.lats[i](feats[i])
                p = cur + F.interpolate(p, size=cur.shape[-2:], mode="bilinear", align_corners=False)
            sem = self.fpn_refine(
                F.interpolate(p, size=(sal_grid, sal_grid), mode="bilinear", align_corners=False)
            )
            ret = self.retinal(rgb)
            fused = torch.cat([sem, ret], dim=1)

            sal_logits = self.sal_head(fused)  # [B, 1, G, G]
            b, _, g, _ = sal_logits.shape
            sal_probs = F.softmax(sal_logits.view(b, 1, g * g), dim=-1).view(b, 1, g, g)

            hor_logits = self.horizon_head(fused)  # [B, 3, G, G]
            sal_horizons = F.softmax(hor_logits.view(b, 3, g * g), dim=-1).view(b, 3, g, g)

            # Detach semantic features inside driver head so human saliency KL never corrupts L/C/K
            drv_in = torch.cat([ret, self.sem_gate(sem.detach())], dim=1)
            drv_logits = self.driver_head(drv_in)
            driver_maps = F.softmax(drv_logits, dim=1)

            g_avg = fused.mean(dim=(2, 3))
            g_max = fused.amax(dim=(2, 3))
            dens_pred = self.dens_head(torch.cat([g_avg, g_max], dim=1))

            return {
                "sal_logits": sal_logits,
                "sal_probs": sal_probs,
                "sal_horizons_logits": hor_logits,
                "sal_horizons": sal_horizons,
                "driver_logits": drv_logits,
                "driver_maps": driver_maps,
                "dens_pred": dens_pred,
            }

    return JiangtunProNet()


def export_onnx_v2_pro(model: Any, onnx_path: Path, input_size: int = V2_INPUT_SIZE) -> Path:
    """Export ``JiangtunProNet`` to ONNX opset 17 (CPU eval) and verify output names."""
    import torch

    class _OnnxProWrapper(torch.nn.Module):
        def __init__(self, inner: Any) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, rgb: Any) -> tuple[Any, Any, Any, Any]:
            out = self.inner(rgb)
            return out["sal_probs"], out["driver_maps"], out["dens_pred"], out["sal_horizons"]

    onnx_path = Path(onnx_path)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    wrapper = _OnnxProWrapper(model).cpu().eval()
    dummy = torch.zeros(1, 3, input_size, input_size, dtype=torch.float32)
    torch.onnx.export(
        wrapper,
        dummy,
        str(onnx_path),
        input_names=["rgb"],
        output_names=["sal_probs", "driver_maps", "dens_pred", "sal_horizons"],
        dynamic_axes={
            "rgb": {0: "batch"},
            "sal_probs": {0: "batch"},
            "driver_maps": {0: "batch"},
            "dens_pred": {0: "batch"},
            "sal_horizons": {0: "batch"},
        },
        opset_version=17,
        dynamo=False,
    )
    return onnx_path

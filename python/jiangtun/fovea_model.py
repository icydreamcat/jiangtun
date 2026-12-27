"""Jiangtun-Fovea (v3.1): Biomimetic Foveated Streaming Eye (Weight-Shared Core).

Key v3.1 architectural upgrades eliminating shortcut collapse:
1. Coarse biological periphery (`PERIPH_SIZE=160`) + 6ch spatio-temporal retina
   (`[L, RG, BY, Edge, |dL|, dL]`) runs in ~5.5 ms CPU.
2. **Weight-shared pretrained `convnext_atto` + FPN (`PERIPH_DIM=96`)** serves BOTH
   periphery (`160x160`) and full-resolution foveal crops (`192x192`), producing
   rich semantic features in the **exact same feature space**.
3. **No `f_periph` shortcut in `sal_head`**: saliency reads ONLY cortex memory
   `h_out`; foveal crops write directly into `h_seeded` where `fov_mask > 0` while
   coarse `f_periph` is attenuated in visited zones (`1 - 0.70 * visited_in`).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image

from jiangtun.v2_model import letterbox_box_params

PERIPH_SIZE = 160
FOVEA_SIZE = 192
FOVEA_GRID = 12
SAL_GRID = 32
CORTEX_DIM = 64
PERIPH_DIM = 96
RET_DIM = 48
FOVEA_CROP_FRAC = 0.30
FOVEA_IOR_STRENGTH = 0.95
FOVEA_REPULSION_SIGMA = 0.16


# ---------------------------------------------------------------------------
# Pure-NumPy / PIL saccade geometry helpers (zero torch dependency)
# ---------------------------------------------------------------------------


def select_next_saccade_np(
    sal_32: np.ndarray,
    visited_32: np.ndarray,
    orig_wh: tuple[int, int],
    size: int = PERIPH_SIZE,
    crop_frac: float = FOVEA_CROP_FRAC,
    ior_strength: float = FOVEA_IOR_STRENGTH,
    prev_centers_orig: Sequence[tuple[float, float]] | None = None,
    repulsion_sigma: float = FOVEA_REPULSION_SIGMA,
) -> tuple[tuple[float, float], tuple[float, float, float, float], tuple[float, float, float, float]]:
    """Select next foveal fixation using explicit Inhibition-of-Return (IOR).

    When ``prev_centers_orig`` is provided, applies an explicit spatial
    repulsion envelope around previously fixated islands so multi-hop static
    scans explore distinct regions instead of re-fixating one cluster.

    Returns ``((cx_orig, cy_orig), crop_box_orig, crop_box_lb)`` where both
    boxes are normalized ``(x0, y0, x1, y1)`` in ``[0, 1]``.
    """
    sal = np.maximum(np.asarray(sal_32, dtype=np.float32), 0.0)
    vis = np.clip(np.asarray(visited_32, dtype=np.float32), 0.0, 1.0)
    if sal.ndim == 3:
        sal = sal[0]
    if vis.ndim == 3:
        vis = vis[0]
    g = sal.shape[0]
    ox, oy, nw, nh = letterbox_box_params(orig_wh[0], orig_wh[1], size=size)
    lx0 = ox / float(size)
    ly0 = oy / float(size)
    lw = nw / float(size)
    lh = nh / float(size)

    gx0 = max(0, min(g - 1, int(math.floor(lx0 * g))))
    gy0 = max(0, min(g - 1, int(math.floor(ly0 * g))))
    gx1 = max(gx0 + 1, min(g, int(math.ceil((lx0 + lw) * g))))
    gy1 = max(gy0 + 1, min(g, int(math.ceil((ly0 + lh) * g))))

    masked = np.full_like(sal, -1.0)
    active_score = sal[gy0:gy1, gx0:gx1] * (1.0 - float(ior_strength) * vis[gy0:gy1, gx0:gx1])
    if prev_centers_orig:
        yy_g, xx_g = np.mgrid[gy0:gy1, gx0:gx1].astype(np.float32)
        ox_g = np.clip(((xx_g + 0.5) / float(g) - lx0) / max(1e-6, lw), 0.0, 1.0)
        oy_g = np.clip(((yy_g + 0.5) / float(g) - ly0) / max(1e-6, lh), 0.0, 1.0)
        inv_2s2 = 1.0 / (2.0 * max(1e-4, float(repulsion_sigma)) ** 2)
        rep = np.ones_like(active_score, dtype=np.float32)
        for pcx, pcy in prev_centers_orig:
            d2 = (ox_g - float(pcx)) ** 2 + (oy_g - float(pcy)) ** 2
            rep *= (1.0 - 0.90 * np.exp(-d2 * inv_2s2)).astype(np.float32)
        active_score = active_score * rep
    masked[gy0:gy1, gx0:gx1] = active_score

    flat_idx = int(np.argmax(masked))
    py, px = divmod(flat_idx, g)
    cx_lb = (px + 0.5) / float(g)
    cy_lb = (py + 0.5) / float(g)
    cx_orig = float(np.clip((cx_lb - lx0) / max(1e-6, lw), 0.0, 1.0))
    cy_orig = float(np.clip((cy_lb - ly0) / max(1e-6, lh), 0.0, 1.0))

    w_px, h_px = float(max(1, orig_wh[0])), float(max(1, orig_wh[1]))
    side_px = float(crop_frac) * min(w_px, h_px)
    side_px = max(side_px, 0.25 * max(w_px, h_px) if max(w_px, h_px) <= 2.0 * min(w_px, h_px) else side_px)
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


def crop_fovea_pil(
    pil_rgb: Image.Image,
    crop_box_orig: tuple[float, float, float, float],
    out_size: int = FOVEA_SIZE,
) -> Image.Image:
    """Crop a high-resolution patch directly from original RGB and resize to ``out_size``."""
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


def paste_fovea_tensor(
    f_fov: Any,
    lb_boxes: Sequence[tuple[float, float, float, float]],
    grid: int = SAL_GRID,
    torch_mod: Any | None = None,
) -> tuple[Any, Any]:
    """Place batched foveal features ``[B, C, 12, 12]`` into ``[B, C, 32, 32]`` canvas."""
    import torch
    import torch.nn.functional as F

    t = torch_mod or torch
    b, c, _, _ = f_fov.shape
    canvas = f_fov.new_zeros((b, c, grid, grid))
    mask = f_fov.new_zeros((b, 1, grid, grid))

    for i in range(b):
        x0f, y0f, x1f, y1f = lb_boxes[i]
        x0 = max(0, min(grid - 1, int(round(x0f * grid))))
        y0 = max(0, min(grid - 1, int(round(y0f * grid))))
        x1 = max(x0 + 1, min(grid, int(round(x1f * grid))))
        y1 = max(y0 + 1, min(grid, int(round(y1f * grid))))
        tw, th = x1 - x0, y1 - y0
        patch = F.interpolate(f_fov[i : i + 1], size=(th, tw), mode="bilinear", align_corners=False)[0]
        win = t.from_numpy(_soft_window_2d_np(th, tw)).to(device=f_fov.device, dtype=f_fov.dtype).unsqueeze(0)
        canvas[i, :, y0:y1, x0:x1] = patch * win
        mask[i, 0, y0:y1, x0:x1] = win[0]
    return canvas, mask


def make_luma_256_np(rgb_u8: np.ndarray) -> np.ndarray:
    """Compute BT.709 luminance plane ``[1, H, W]`` float32 in ``[0, 1]``."""
    arr = np.asarray(rgb_u8, dtype=np.float32) / 255.0
    luma = 0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]
    return luma[np.newaxis, :, :].astype(np.float32)


# ---------------------------------------------------------------------------
# PyTorch JiangtunFoveaNet v3.1 (Shared-Pretrained Vision Core + No Shortcut)
# ---------------------------------------------------------------------------


def build_fovea_net(backbone_name: str = "convnext_atto", pretrained: bool = True) -> Any:
    """Construct ``JiangtunFoveaNet`` v3.1 with weight-shared pretrained backbone."""
    import timm
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    def _sobel_kernels() -> tuple[Any, Any]:
        kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]).view(1, 1, 3, 3) / 4.0
        ky = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]).view(1, 1, 3, 3) / 4.0
        return kx, ky

    class SharedVisionCore(nn.Module):
        """Weight-shared pretrained ConvNeXt + FPN serving periphery AND fovea."""

        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("im_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
            self.register_buffer("im_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
            self.backbone = timm.create_model(backbone_name, pretrained=pretrained, features_only=True)
            in_chs = list(self.backbone.feature_info.channels())
            self.num_stages = min(4, len(in_chs))
            chs = in_chs[-self.num_stages :]
            self.lats = nn.ModuleList([nn.Conv2d(c, PERIPH_DIM, kernel_size=1) for c in chs])
            self.fpn_refine = nn.Sequential(
                nn.Conv2d(PERIPH_DIM, PERIPH_DIM, kernel_size=3, padding=1, groups=PERIPH_DIM),
                nn.Conv2d(PERIPH_DIM, PERIPH_DIM, kernel_size=1),
                nn.GroupNorm(8, PERIPH_DIM),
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

    class SpatioTemporalRetina(nn.Module):
        """6-channel spatio-temporal retina: [luma, rg, by, edge, |dL|, dL]."""

        def __init__(self) -> None:
            super().__init__()
            kx, ky = _sobel_kernels()
            self.register_buffer("sobel_x", kx)
            self.register_buffer("sobel_y", ky)
            self.enc = nn.Sequential(
                nn.Conv2d(6, RET_DIM // 2, kernel_size=3, stride=2, padding=1),
                nn.GroupNorm(4, RET_DIM // 2),
                nn.GELU(),
                nn.Conv2d(RET_DIM // 2, RET_DIM, kernel_size=3, stride=2, padding=1),
                nn.GroupNorm(8, RET_DIM),
                nn.GELU(),
                nn.Conv2d(RET_DIM, RET_DIM, kernel_size=3, padding=1),
                nn.GroupNorm(8, RET_DIM),
                nn.GELU(),
            )

        def forward(self, rgb_periph: Any, prev_luma: Any) -> Any:
            r, g, b = rgb_periph[:, 0:1], rgb_periph[:, 1:2], rgb_periph[:, 2:3]
            luma = 0.2126 * r + 0.7152 * g + 0.0722 * b
            rg = r - g
            by = b - 0.5 * (r + g)
            gx = F.conv2d(luma, self.sobel_x, padding=1)
            gy = F.conv2d(luma, self.sobel_y, padding=1)
            edge = torch.sqrt(gx * gx + gy * gy + 1e-6)
            dl = luma - prev_luma
            ret_in = torch.cat([luma, rg, by, edge, torch.abs(dl), dl], dim=1)
            return F.interpolate(self.enc(ret_in), size=(SAL_GRID, SAL_GRID), mode="bilinear", align_corners=False)

    class CortexCore(nn.Module):
        """Recurrent ConvGRU visual cortex with explicit foveal write & NO f_periph shortcut."""

        def __init__(self) -> None:
            super().__init__()
            self.fov_proj = nn.Sequential(
                nn.Conv2d(PERIPH_DIM, CORTEX_DIM, kernel_size=1),
                nn.GroupNorm(8, CORTEX_DIM),
                nn.GELU(),
            )
            in_ch = PERIPH_DIM + RET_DIM + PERIPH_DIM + 3  # + fov_mask, visited_in, prev_sal
            self.in_proj = nn.Sequential(
                nn.Conv2d(in_ch, CORTEX_DIM, kernel_size=1),
                nn.GroupNorm(8, CORTEX_DIM),
                nn.GELU(),
            )
            gru_ch = CORTEX_DIM * 2
            self.gate_z = nn.Sequential(
                nn.Conv2d(gru_ch, gru_ch, kernel_size=3, padding=1, groups=gru_ch),
                nn.Conv2d(gru_ch, CORTEX_DIM, kernel_size=1),
            )
            self.gate_r = nn.Sequential(
                nn.Conv2d(gru_ch, gru_ch, kernel_size=3, padding=1, groups=gru_ch),
                nn.Conv2d(gru_ch, CORTEX_DIM, kernel_size=1),
            )
            self.cand_h = nn.Sequential(
                nn.Conv2d(gru_ch, gru_ch, kernel_size=3, padding=1, groups=gru_ch),
                nn.Conv2d(gru_ch, CORTEX_DIM, kernel_size=1),
            )

            # ZERO direct f_periph shortcut: sal_head reads ONLY cortex working memory h_out!
            self.sal_head = nn.Sequential(
                nn.Conv2d(CORTEX_DIM, 64, kernel_size=3, padding=1),
                nn.GroupNorm(8, 64),
                nn.GELU(),
                nn.Conv2d(64, 32, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Conv2d(32, 1, kernel_size=1),
            )
            # Detached semantic skip inside driver head [L, C, K, M]
            self.sem_gate = nn.Conv2d(CORTEX_DIM, 16, kernel_size=1)
            self.driver_head = nn.Sequential(
                nn.Conv2d(RET_DIM + 16, 48, kernel_size=3, padding=1),
                nn.GroupNorm(8, 48),
                nn.GELU(),
                nn.Conv2d(48, 4, kernel_size=1),
            )
            self.dens_head = nn.Sequential(
                nn.Linear((CORTEX_DIM + RET_DIM) * 2, 64),
                nn.GELU(),
                nn.Linear(64, 2),
                nn.Sigmoid(),
            )

        def forward(
            self,
            f_periph: Any,
            r_periph: Any,
            f_fov_canvas: Any,
            fov_mask: Any,
            h_in: Any,
            visited_in: Any,
            prev_sal: Any,
        ) -> dict[str, Any]:
            # Explicit high-acuity foveal memory write
            fov_write = self.fov_proj(f_fov_canvas)
            h_seeded = h_in * (1.0 - 0.55 * fov_mask) + fov_write * (0.55 * fov_mask)
            # Attenuate coarse periphery inside already-foveated zones
            fp_gated = f_periph * (1.0 - 0.70 * visited_in)

            x = self.in_proj(torch.cat([fp_gated, r_periph, f_fov_canvas, fov_mask, visited_in, prev_sal], dim=1))
            xh = torch.cat([x, h_seeded], dim=1)
            z = torch.sigmoid(self.gate_z(xh))
            r = torch.sigmoid(self.gate_r(xh))
            cand = torch.tanh(self.cand_h(torch.cat([x, r * h_seeded], dim=1)))
            h_out = (1.0 - z) * h_seeded + z * cand
            visited_out = torch.clamp(visited_in + fov_mask, 0.0, 1.0)

            sal_logits = self.sal_head(h_out)
            b, _, g, _ = sal_logits.shape
            sal_probs = F.softmax(sal_logits.view(b, 1, g * g), dim=-1).view(b, 1, g, g)

            drv_in = torch.cat([r_periph, self.sem_gate(h_out.detach())], dim=1)
            drv_logits = self.driver_head(drv_in)
            driver_maps = F.softmax(drv_logits, dim=1)

            dens_in = torch.cat([h_out, r_periph], dim=1)
            dens_pred = self.dens_head(torch.cat([dens_in.mean(dim=(2, 3)), dens_in.amax(dim=(2, 3))], dim=1))

            return {
                "h_out": h_out,
                "visited_out": visited_out,
                "sal_logits": sal_logits,
                "sal_probs": sal_probs,
                "driver_logits": drv_logits,
                "driver_maps": driver_maps,
                "dens_pred": dens_pred,
            }

    class JiangtunFoveaNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.vision = SharedVisionCore()
            self.retina = SpatioTemporalRetina()
            self.cortex = CortexCore()

        def encode_periph(self, rgb_160: Any, prev_luma_160: Any) -> tuple[Any, Any]:
            return self.vision(rgb_160, SAL_GRID), self.retina(rgb_160, prev_luma_160)

        def encode_fovea(self, fov_rgb_192: Any) -> Any:
            return self.vision(fov_rgb_192, FOVEA_GRID)

        def init_state(self, batch_size: int, device: Any) -> tuple[Any, Any, Any]:
            h = torch.zeros((batch_size, CORTEX_DIM, SAL_GRID, SAL_GRID), device=device)
            visited = torch.zeros((batch_size, 1, SAL_GRID, SAL_GRID), device=device)
            prev_sal = torch.full((batch_size, 1, SAL_GRID, SAL_GRID), 1.0 / (SAL_GRID * SAL_GRID), device=device)
            return h, visited, prev_sal

    return JiangtunFoveaNet()


def export_fovea_onnx(model: Any, out_dir: Path, quantize_int8: bool = True) -> dict[str, str]:
    """Export 3-graph opset-17 ONNX models (plus optional dynamic INT8)."""
    import torch

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_cpu = model.cpu().eval()

    class _PeriphWrap(torch.nn.Module):
        def __init__(self, m: Any) -> None:
            super().__init__()
            self.m = m

        def forward(self, rgb: Any, prev_luma: Any) -> tuple[Any, Any]:
            return self.m.encode_periph(rgb, prev_luma)

    class _PatchWrap(torch.nn.Module):
        def __init__(self, m: Any) -> None:
            super().__init__()
            self.m = m

        def forward(self, fov_rgb: Any) -> Any:
            return self.m.encode_fovea(fov_rgb)

    class _CortexWrap(torch.nn.Module):
        def __init__(self, m: Any) -> None:
            super().__init__()
            self.m = m

        def forward(
            self,
            f_periph: Any,
            r_periph: Any,
            f_fov_canvas: Any,
            fov_mask: Any,
            h_in: Any,
            visited_in: Any,
            prev_sal: Any,
        ) -> tuple[Any, Any, Any, Any, Any]:
            out = self.m(f_periph, r_periph, f_fov_canvas, fov_mask, h_in, visited_in, prev_sal)
            return out["sal_probs"], out["driver_maps"], out["dens_pred"], out["h_out"], out["visited_out"]

    periph_p = out_dir / "jiangtun-fovea-periph.onnx"
    patch_p = out_dir / "jiangtun-fovea-patch.onnx"
    cortex_p = out_dir / "jiangtun-fovea-cortex.onnx"

    torch.onnx.export(
        _PeriphWrap(model_cpu),
        (torch.zeros(1, 3, PERIPH_SIZE, PERIPH_SIZE), torch.zeros(1, 1, PERIPH_SIZE, PERIPH_SIZE)),
        str(periph_p),
        input_names=["rgb", "prev_luma"],
        output_names=["f_periph", "r_periph"],
        dynamic_axes={"rgb": {0: "batch"}, "prev_luma": {0: "batch"}, "f_periph": {0: "batch"}, "r_periph": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    torch.onnx.export(
        _PatchWrap(model_cpu),
        torch.zeros(1, 3, FOVEA_SIZE, FOVEA_SIZE),
        str(patch_p),
        input_names=["fov_rgb"],
        output_names=["f_fov"],
        dynamic_axes={"fov_rgb": {0: "batch"}, "f_fov": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    torch.onnx.export(
        _CortexWrap(model_cpu.cortex),
        (
            torch.zeros(1, PERIPH_DIM, SAL_GRID, SAL_GRID),
            torch.zeros(1, RET_DIM, SAL_GRID, SAL_GRID),
            torch.zeros(1, PERIPH_DIM, SAL_GRID, SAL_GRID),
            torch.zeros(1, 1, SAL_GRID, SAL_GRID),
            torch.zeros(1, CORTEX_DIM, SAL_GRID, SAL_GRID),
            torch.zeros(1, 1, SAL_GRID, SAL_GRID),
            torch.zeros(1, 1, SAL_GRID, SAL_GRID),
        ),
        str(cortex_p),
        input_names=["f_periph", "r_periph", "f_fov_canvas", "fov_mask", "h_in", "visited_in", "prev_sal"],
        output_names=["sal_probs", "driver_maps", "dens_pred", "h_out", "visited_out"],
        dynamic_axes={
            "f_periph": {0: "batch"},
            "r_periph": {0: "batch"},
            "f_fov_canvas": {0: "batch"},
            "fov_mask": {0: "batch"},
            "h_in": {0: "batch"},
            "visited_in": {0: "batch"},
            "prev_sal": {0: "batch"},
            "sal_probs": {0: "batch"},
            "driver_maps": {0: "batch"},
            "dens_pred": {0: "batch"},
            "h_out": {0: "batch"},
            "visited_out": {0: "batch"},
        },
        opset_version=17,
        dynamo=False,
    )

    exported = {
        "periph": str(periph_p),
        "patch": str(patch_p),
        "cortex": str(cortex_p),
    }

    if quantize_int8:
        try:
            from onnxruntime.quantization import QuantType, quantize_dynamic

            for key, src_s in list(exported.items()):
                src = Path(src_s)
                dst = src.with_name(src.stem + "-int8.onnx")
                quantize_dynamic(str(src), str(dst), weight_type=QuantType.QUInt8)
                exported[f"{key}_int8"] = str(dst)
        except Exception as err:
            print(f"[fovea_onnx] INT8 quantization skipped: {err}", flush=True)

    return exported

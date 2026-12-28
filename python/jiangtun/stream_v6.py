"""Jiangtun-Stream v6: Independent 2-Stage Pipelined Eye & Brain Architecture.

Key design principles:
1. **Zero Shared Mutable Memory**: Eye and Brain communicate strictly through
   immutable snapshots (`PerceptPacket` forward, `BrainFeedback` backward).
   Neither stage stalls waiting for the other or mutates the other's buffers.
2. **Independent EyeStage (0-Lag Superior Colliculus Reflex)**:
   - Upgraded `MultiScaleSpatialRetina` (`128x128`, 4-ch spatial `[L, RG, BY, Edge]`,
     dilated pyramid `d=1,2,4` on `32x32` -> large receptive field, ~150-220 KB).
   - Private `r_eye_prev` buffer computes local motion energy `m_t`.
   - `reflex_head` computes 0-lag bottom-up saliency on THIS frame `t` before
     picking the foveal crop coordinate -> eliminates the 1-tick blind lag on
     pans, moving subjects, and scene cuts!
   - Migrated `v12` `convnext_atto + FPN` fovea crops one `160x160` (`26%`)
     glimpse per frame and emits an immutable `PerceptPacket`.
3. **Independent BrainStage (Perceive-First, Then Think + Global Cut Takeover)**:
   - Private state `(h, precision, r_prev, visited, sal, has_history)`.
   - Stage 1: solves clean floor percept `h_now` with zero prior interference.
   - Stage 2: `LocalShiftAligner` (zero-blur static identity + `5x5` smooth
     pursuit) -> apples-to-apples divergence `delta_t` -> local + global
     scene-cut erosion -> smooth fusion `h_out = keep * h_fused + (1 - keep) * h_now`
     -> conserved capacity `B = 0.52` on `precision_out`.
   - Emits atomic immutable `BrainFeedback` snapshot.
4. **True 2-Thread Concurrent Runtime (`PipelinedJiangtunRuntime`)**:
   - Eye worker and Brain worker run simultaneously on separate queues.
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

from jiangtun.fovea_model import crop_fovea_pil
from jiangtun.stream_v4 import (
    FOVEA_DIM,
    STREAM_SAL_GRID,
    build_stream_v4_net,
    get_stream_tier,
    paste_stream_fovea_np,
)
from jiangtun.v2_model import letterbox_box_params, letterbox_rgb_pil

V6_RET_SIZE = 128


@dataclass(frozen=True)
class BrainFeedback:
    """Immutable read-only feedback snapshot published atomically by Brain."""

    frame_id: int
    sal_32: np.ndarray
    precision_32: np.ndarray
    visited_32: np.ndarray
    delta_32: np.ndarray


@dataclass(frozen=True)
class PerceptPacket:
    """Immutable percept packet passed from Eye to Brain (zero aliasing)."""

    frame_id: int
    orig_wh: tuple[int, int]
    r_t: Any
    reflex_logits_t: Any
    reflex_probs_t: Any
    eye_motion_t: Any
    f_fov_canvas: Any
    fov_mask: Any
    gaze_xy: tuple[float, float]
    crop_orig: tuple[float, float, float, float]
    crop_lb: tuple[float, float, float, float]


def make_empty_feedback(grid: int = STREAM_SAL_GRID) -> BrainFeedback:
    sal = np.full((grid, grid), 1.0 / (grid * grid), dtype=np.float32)
    z = np.zeros((grid, grid), dtype=np.float32)
    sal.setflags(write=False)
    z.setflags(write=False)
    return BrainFeedback(frame_id=-1, sal_32=sal, precision_32=z, visited_32=z, delta_32=z)


def select_eye_gaze_np(
    reflex_probs_32: np.ndarray,
    eye_motion_32: np.ndarray,
    feedback: BrainFeedback,
    orig_wh: tuple[int, int],
    *,
    ret_size: int = V6_RET_SIZE,
    crop_frac: float = 0.26,
    prev_centers_orig: Sequence[tuple[float, float]] | None = None,
    repulsion_sigma: float = 0.14,
) -> tuple[tuple[float, float], tuple[float, float, float, float], tuple[float, float, float, float]]:
    """0-lag gaze arbitration combining THIS frame's reflex + async Brain feedback."""
    ref = np.maximum(np.asarray(reflex_probs_32, dtype=np.float32), 0.0)
    mot = np.maximum(np.asarray(eye_motion_32, dtype=np.float32), 0.0)
    b_sal = np.maximum(np.asarray(feedback.sal_32, dtype=np.float32), 0.0)
    b_prec = np.clip(np.asarray(feedback.precision_32, dtype=np.float32), 0.0, 1.0)
    b_vis = np.clip(np.asarray(feedback.visited_32, dtype=np.float32), 0.0, 1.0)
    b_del = np.maximum(np.asarray(feedback.delta_32, dtype=np.float32), 0.0)

    g = ref.shape[0]
    ox, oy, nw, nh = letterbox_box_params(orig_wh[0], orig_wh[1], size=ret_size)
    lx0, ly0 = ox / float(ret_size), oy / float(ret_size)
    lw, lh = nw / float(ret_size), nh / float(ret_size)
    gx0 = max(0, min(g - 1, int(math.floor(lx0 * g))))
    gy0 = max(0, min(g - 1, int(math.floor(ly0 * g))))
    gx1 = max(gx0 + 1, min(g, int(math.ceil((lx0 + lw) * g))))
    gy1 = max(gy0 + 1, min(g, int(math.ceil((ly0 + lh) * g))))

    def _norm(arr: np.ndarray) -> np.ndarray:
        sub = arr[gy0:gy1, gx0:gx1]
        mx = float(sub.max())
        return (sub / mx) if mx > 1e-7 else np.full_like(sub, 0.5)

    r_rel = _norm(ref)
    m_sub = mot[gy0:gy1, gx0:gx1]
    m_rel = np.clip(m_sub / 0.20, 0.0, 2.0)
    motion_level = float(np.clip(float(m_sub.mean()) / 0.18, 0.0, 1.0)) if feedback.frame_id >= 0 else 1.0

    b_rel = _norm(b_sal)
    d_rel = np.clip(b_del[gy0:gy1, gx0:gx1] / 0.25, 0.0, 2.5)
    uncertainty = (1.0 - 0.85 * b_prec[gy0:gy1, gx0:gx1]) * (1.0 - 0.45 * b_vis[gy0:gy1, gx0:gx1])
    epistemic_score = (b_rel + 0.65 * d_rel) * np.maximum(uncertainty, 0.05) + 1.25 * np.maximum(d_rel - 0.6, 0.0)
    reflex_score = r_rel + 0.80 * m_rel

    # Static -> follow Brain epistemic foraging; Moving/Cut -> snap immediately to 0-lag reflex!
    w_reflex = 0.25 + 0.75 * motion_level
    score = w_reflex * reflex_score + (1.0 - w_reflex) * epistemic_score

    if prev_centers_orig:
        yy_g, xx_g = np.mgrid[gy0:gy1, gx0:gx1].astype(np.float32)
        ox_g = np.clip(((xx_g + 0.5) / float(g) - lx0) / max(1e-6, lw), 0.0, 1.0)
        oy_g = np.clip(((yy_g + 0.5) / float(g) - ly0) / max(1e-6, lh), 0.0, 1.0)
        inv_2s2 = 1.0 / (2.0 * max(1e-4, float(repulsion_sigma)) ** 2)
        rep = np.ones_like(score, dtype=np.float32)
        for pcx, pcy in prev_centers_orig[-3:]:
            d2 = (ox_g - float(pcx)) ** 2 + (oy_g - float(pcy)) ** 2
            rep *= (1.0 - 0.72 * np.exp(-d2 * inv_2s2)).astype(np.float32)
        # Bypass stale repulsion under strong motion or surprise
        bypass = np.clip(max(motion_level, 0.0) + np.clip((d_rel - 0.45) / 0.55, 0.0, 1.0), 0.0, 1.0)
        score = score * (rep * (1.0 - bypass) + bypass)

    masked = np.full((g, g), -1.0, dtype=np.float32)
    masked[gy0:gy1, gx0:gx1] = score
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


def build_stream_v6_net(tier: str = "b2_balanced", pretrained: bool = False) -> Any:
    """Construct `JiangtunStreamV6` (Independent EyeStage + BrainStage)."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    cfg = get_stream_tier(tier)
    ret_dim = cfg.ret_dim

    def _sobel_kernels() -> tuple[Any, Any]:
        kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]).view(1, 1, 3, 3) / 4.0
        ky = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]).view(1, 1, 3, 3) / 4.0
        return kx, ky

    class MultiScaleSpatialRetina(nn.Module):
        """128x128 pure-spatial retina with dilated pyramid (d=1,2,4) on 32x32."""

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
            # 3 parallel depthwise-separable dilated branches for large receptive field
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

    class SuperiorColliculusReflex(nn.Module):
        """Ultra-fast 0-lag bottom-up localization head inside EyeStage."""

        def __init__(self, r_dim: int = 32) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(r_dim + 1, 32, kernel_size=3, padding=1),
                nn.GroupNorm(4, 32),
                nn.GELU(),
                nn.Conv2d(32, 16, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Conv2d(16, 1, kernel_size=1),
            )

        def forward(self, r_t: Any, motion_map: Any) -> tuple[Any, Any]:
            logits = self.net(torch.cat([r_t, motion_map], dim=1))
            b, _, g, _ = logits.shape
            probs = F.softmax(logits.view(b, 1, g * g), dim=-1).view(b, 1, g, g)
            return logits, probs

    class LocalShiftAligner(nn.Module):
        """Zero-blur static identity + sharp 5x5 local shift alignment for smooth pursuit."""

        def __init__(self, radius: int = 2) -> None:
            super().__init__()
            self.radius = int(radius)
            self.k = 2 * self.radius + 1
            self.num_offsets = self.k * self.k
            self.center_idx = self.radius * self.k + self.radius
            self.log_temp = nn.Parameter(torch.tensor(3.0))
            prior = torch.zeros(self.num_offsets, dtype=torch.float32)
            prior[self.center_idx] = 0.25
            self.register_buffer("offset_prior", prior)

        def forward(
            self,
            r_now: Any,
            r_prev: Any,
            h_prev: Any,
            prec_prev: Any,
            vis_prev: Any,
        ) -> tuple[Any, Any, Any, Any, Any]:
            _, _, g, _ = r_now.shape
            r, k = self.radius, self.k
            rn = F.normalize(r_now, p=2, dim=1, eps=1e-6)
            rp = F.normalize(r_prev, p=2, dim=1, eps=1e-6)
            rp_pad = F.pad(rp, (r, r, r, r), mode="replicate")
            hp_pad = F.pad(h_prev, (r, r, r, r), mode="replicate")
            pp_pad = F.pad(prec_prev, (r, r, r, r), mode="replicate")
            vp_pad = F.pad(vis_prev, (r, r, r, r), mode="replicate")

            sims = []
            for dy in range(k):
                for dx in range(k):
                    sims.append((rn * rp_pad[:, :, dy : dy + g, dx : dx + g]).sum(dim=1, keepdim=True))
            sim_stack = torch.cat(sims, dim=1)
            temp = torch.clamp(torch.exp(self.log_temp), 2.0, 40.0)
            weights = F.softmax(temp * sim_stack + self.offset_prior.view(1, -1, 1, 1), dim=1)

            def _warp(x_pad: Any) -> Any:
                out = torch.zeros_like(x_pad[:, :, r : r + g, r : r + g])
                idx = 0
                for dy in range(k):
                    for dx in range(k):
                        out = out + weights[:, idx : idx + 1] * x_pad[:, :, dy : dy + g, dx : dx + g]
                        idx += 1
                return out

            r_warped = _warp(F.pad(r_prev, (r, r, r, r), mode="replicate"))
            h_warped = _warp(hp_pad)
            p_warped = _warp(pp_pad)
            v_warped = _warp(vp_pad)

            center_sim = sim_stack[:, self.center_idx : self.center_idx + 1]
            static_blend = torch.clamp((center_sim - 0.985) / 0.014, 0.0, 1.0)
            return (
                static_blend * r_prev + (1.0 - static_blend) * r_warped,
                static_blend * h_prev + (1.0 - static_blend) * h_warped,
                static_blend * prec_prev + (1.0 - static_blend) * p_warped,
                static_blend * vis_prev + (1.0 - static_blend) * v_warped,
                weights,
            )

    class JiangtunStreamV6(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.cfg = cfg
            self.ret_size = V6_RET_SIZE
            v4 = build_stream_v4_net(tier, pretrained=pretrained)

            # Eye-owned submodules
            self.retina = MultiScaleSpatialRetina(ret_dim)
            self.reflex_head = SuperiorColliculusReflex(ret_dim)
            self.fovea_vision = v4.fovea_vision

            # Brain-owned submodules
            self.cortex = v4.cortex
            self.aligner = LocalShiftAligner(radius=2)
            self.div_r_log_w = nn.Parameter(torch.tensor(0.0))
            self.div_h_log_w = nn.Parameter(torch.tensor(-1.2))
            self.keep_tau = nn.Parameter(torch.tensor(0.18))
            self.keep_log_scale = nn.Parameter(torch.tensor(2.9))
            self.keep_gamma_logit = nn.Parameter(torch.tensor(3.0))
            self.global_cut_tau = nn.Parameter(torch.tensor(0.24))
            self.global_cut_log_scale = nn.Parameter(torch.tensor(3.0))  # exp ~ 20.0
            self.reflex_skip = nn.Parameter(torch.tensor(0.25))
            self.clarity_boost = nn.Parameter(torch.tensor(0.0))

        # --- Eye Stage API (independent private state) ---
        def init_eye_state(self, batch_size: int, device: Any) -> dict[str, Any]:
            g = STREAM_SAL_GRID
            return {
                "r_eye_prev": torch.zeros((batch_size, ret_dim, g, g), device=device),
                "has_prev": torch.zeros((batch_size,), device=device),
            }

        def eye_scan_periphery(
            self,
            rgb_128: Any,
            eye_state: dict[str, Any],
        ) -> tuple[Any, Any, Any, Any, dict[str, Any]]:
            r_t = self.retina(rgb_128)
            b = r_t.shape[0]
            has_p = (eye_state["has_prev"].view(b, 1, 1, 1) > 0.5).to(r_t.dtype)
            eye_motion = (r_t - eye_state["r_eye_prev"]).abs().mean(dim=1, keepdim=True) * has_p
            reflex_logits, reflex_probs = self.reflex_head(r_t, eye_motion)
            next_eye = {
                "r_eye_prev": r_t.detach(),
                "has_prev": torch.ones((b,), device=r_t.device, dtype=r_t.dtype),
            }
            return r_t, reflex_logits, reflex_probs, eye_motion, next_eye

        def encode_fovea(self, fov_rgb: Any) -> Any:
            return self.fovea_vision(fov_rgb, self.cfg.fovea_grid)

        # --- Brain Stage API (independent private state) ---
        def init_brain_state(self, batch_size: int, device: Any) -> dict[str, Any]:
            g = STREAM_SAL_GRID
            return {
                "h": torch.zeros((batch_size, self.cfg.cortex_dim, g, g), device=device),
                "precision": torch.zeros((batch_size, 1, g, g), device=device),
                "r_prev": torch.zeros((batch_size, ret_dim, g, g), device=device),
                "visited": torch.zeros((batch_size, 1, g, g), device=device),
                "sal": torch.full((batch_size, 1, g, g), 1.0 / (g * g), device=device),
                "has_history": torch.zeros((batch_size,), device=device),
            }

        def _cortex_core(
            self,
            r_t: Any,
            f_fov_canvas: Any,
            fov_mask: Any,
            h_in: Any,
            precision_in: Any,
            r_pred_in: Any,
            visited_in: Any,
            prev_sal: Any,
        ) -> tuple[Any, Any, Any]:
            c = self.cortex
            err = r_t - r_pred_in
            surprise = err.abs().mean(dim=1, keepdim=True)
            fov_write = c.fov_proj(f_fov_canvas)
            h_seeded = h_in * (1.0 - 0.60 * fov_mask) + fov_write * (0.60 * fov_mask)
            x = c.in_proj(
                torch.cat(
                    [r_t, err, surprise, f_fov_canvas, fov_mask, precision_in, visited_in, prev_sal],
                    dim=1,
                )
            )
            xh = torch.cat([x, h_seeded], dim=1)
            z = torch.sigmoid(c.gate_z(xh))
            r = torch.sigmoid(c.gate_r(xh))
            cand = torch.tanh(c.cand_h(torch.cat([x, r * h_seeded], dim=1)))
            h_out = (1.0 - z) * h_seeded + z * cand
            return h_out, err, surprise

        def brain_think(
            self,
            r_t: Any,
            reflex_logits_t: Any,
            f_fov_canvas: Any,
            fov_mask: Any,
            brain_state: dict[str, Any],
        ) -> tuple[dict[str, Any], dict[str, Any]]:
            c = self.cortex
            b, _, g, _ = r_t.shape
            device, dtype = r_t.device, r_t.dtype

            # Stage 1: Clean current-frame floor percept (zero prior interference)
            z_h = torch.zeros_like(brain_state["h"])
            z_p = torch.zeros_like(brain_state["precision"])
            z_v = torch.zeros_like(brain_state["visited"])
            uni_sal = torch.full((b, 1, g, g), 1.0 / (g * g), device=device, dtype=dtype)
            h_now, _, _ = self._cortex_core(r_t, f_fov_canvas, fov_mask, z_h, z_p, r_t, z_v, uni_sal)

            # Stage 2: Align -> Apples-to-Apples Divergence -> Local + Global Cut Gate
            has_hist = (brain_state["has_history"].view(b, 1, 1, 1) > 0.5).to(dtype)
            r_al, h_al, p_al, v_al, shift_w = self.aligner(
                r_t, brain_state["r_prev"], brain_state["h"], brain_state["precision"], brain_state["visited"]
            )

            div_r = (r_t - r_al).abs().mean(dim=1, keepdim=True)
            overlap = fov_mask * p_al
            div_h_ov = (h_now - h_al).abs().mean(dim=1, keepdim=True) * overlap
            w_r = torch.clamp(torch.exp(self.div_r_log_w), 0.1, 4.0)
            w_h = torch.clamp(torch.exp(self.div_h_log_w), 0.05, 4.0)
            delta = (w_r * div_r + w_h * div_h_ov) * has_hist

            k_scale = torch.clamp(torch.exp(self.keep_log_scale), 2.0, 25.0)
            k_tau = torch.clamp(self.keep_tau, 0.05, 1.5)
            gamma = torch.clamp(torch.sigmoid(self.keep_gamma_logit), 0.70, 0.99)
            erosion_local = torch.sigmoid(k_scale * (delta - k_tau)) * torch.clamp(delta / 0.04, 0.0, 1.0) * has_hist

            global_div = delta.mean(dim=(2, 3), keepdim=True)
            gc_scale = torch.clamp(torch.exp(self.global_cut_log_scale), 4.0, 35.0)
            gc_tau = torch.clamp(self.global_cut_tau, 0.08, 1.0)
            global_cut = torch.sigmoid(gc_scale * (global_div - gc_tau)) * torch.clamp(global_div / 0.04, 0.0, 1.0) * has_hist

            erosion_total = torch.clamp(erosion_local + global_cut, 0.0, 1.0)
            keep = gamma * (1.0 - erosion_total) * has_hist

            h_fused, _, _ = self._cortex_core(
                r_t, f_fov_canvas, fov_mask, h_al * keep, p_al * keep, r_al, v_al * 0.92 * keep, brain_state["sal"]
            )
            h_out = keep * h_fused + (1.0 - keep) * h_now

            write_gain = torch.clamp(0.80 + self.clarity_boost, 0.60, 1.0)
            precision_raw = torch.clamp(p_al * keep + write_gain * fov_mask, 0.0, 1.0)
            p_mean = precision_raw.mean(dim=(2, 3), keepdim=True)
            precision_out = precision_raw * torch.clamp(c.capacity_budget / (p_mean + 1e-6), max=1.0)
            visited_out = torch.clamp(v_al * 0.92 * keep + fov_mask, 0.0, 1.0)
            r_pred_out = c.pred_head(h_out)

            # Readouts: Brain memory + bottom-up 0-lag reflex skip + post-perception delta
            r_skip = torch.clamp(self.reflex_skip, 0.0, 1.5)
            sal_logits = c.sal_head(h_out) + r_skip * reflex_logits_t + F.softplus(c.surprise_sal_gain) * delta
            sal_probs = F.softmax(sal_logits.view(b, 1, g * g), dim=-1).view(b, 1, g, g)
            sal_now_probs = F.softmax((c.sal_head(h_now) + r_skip * reflex_logits_t).view(b, 1, g * g), dim=-1).view(b, 1, g, g)

            clarity = precision_out.mean(dim=(1, 2, 3))
            out = {
                "h_out": h_out,
                "h_now": h_now,
                "precision_out": precision_out,
                "r_pred_out": r_pred_out,
                "visited_out": visited_out,
                "sal_logits": sal_logits,
                "sal_probs": sal_probs,
                "sal_now_probs": sal_now_probs,
                "surprise": delta,
                "erosion": erosion_total,
                "global_cut": global_cut,
                "keep": keep,
                "clarity": clarity,
                "shift_w": shift_w,
            }
            next_brain = {
                "h": h_out,
                "precision": precision_out,
                "r_prev": r_t,
                "visited": visited_out,
                "sal": sal_probs,
                "has_history": torch.ones((b,), device=device, dtype=dtype),
            }
            return out, next_brain

    return JiangtunStreamV6()


def migrate_v12_to_v6(model_v6: Any, v12_ckpt_path: Path | str) -> dict[str, Any]:
    """Strictly migrate `v12_complex_fovea` vision core + compatible cortex heads into `v6`."""
    import torch

    ckpt_p = Path(v12_ckpt_path)
    if not ckpt_p.is_file():
        raise FileNotFoundError(f"v12 checkpoint not found: {ckpt_p}")
    raw = torch.load(str(ckpt_p), map_location="cpu", weights_only=False)
    sd = raw.get("model", raw.get("model_state_dict", raw.get("state_dict", raw))) if isinstance(raw, dict) else raw

    vision_sd = {k[len("vision.") :]: v for k, v in sd.items() if k.startswith("vision.")}
    if not vision_sd:
        raise KeyError(f"No `vision.*` keys found in {ckpt_p}")
    model_v6.fovea_vision.load_state_dict(vision_sd, strict=True)

    target_sd = model_v6.state_dict()
    migrated_aux: list[str] = []
    for k, v in sd.items():
        if k.startswith(("cortex.sal_head.", "cortex.sem_gate.", "cortex.driver_head.", "cortex.dens_head.")):
            if k in target_sd and tuple(target_sd[k].shape) == tuple(v.shape):
                target_sd[k] = v
                migrated_aux.append(k)
    model_v6.load_state_dict(target_sd, strict=True)
    return {
        "checkpoint": str(ckpt_p),
        "migrated_vision_count": len(vision_sd),
        "migrated_aux_count": len(migrated_aux),
    }


def _make_readonly_feedback(frame_id: int, out: dict[str, Any]) -> BrainFeedback:
    sal = out["sal_probs"][0, 0].detach().cpu().numpy().copy()
    prec = out["precision_out"][0, 0].detach().cpu().numpy().copy()
    vis = out["visited_out"][0, 0].detach().cpu().numpy().copy()
    delt = out["surprise"][0, 0].detach().cpu().numpy().copy()
    for arr in (sal, prec, vis, delt):
        arr.setflags(write=False)
    return BrainFeedback(frame_id=frame_id, sal_32=sal, precision_32=prec, visited_32=vis, delta_32=delt)


class PipelinedJiangtunRuntime:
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
        mid_q: queue.Queue[PerceptPacket | None] = queue.Queue(maxsize=self.max_queue)
        out_q: queue.Queue[dict[str, Any] | None] = queue.Queue()

        fb_lock = threading.Lock()
        latest_fb = [make_empty_feedback(STREAM_SAL_GRID)]
        errors: list[BaseException] = []

        def eye_worker() -> None:
            try:
                eye_state = self.model.init_eye_state(1, self.device)
                prev_centers: list[tuple[float, float]] = []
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
                        r_t, ref_logits, ref_probs, eye_mot, eye_state = self.model.eye_scan_periphery(rgb_t, eye_state)

                        with fb_lock:
                            fb = latest_fb[0]

                        cx_cy, crop_orig, crop_lb = select_eye_gaze_np(
                            ref_probs[0, 0].cpu().numpy(),
                            eye_mot[0, 0].cpu().numpy(),
                            fb,
                            pil.size,
                            ret_size=self.model.ret_size,
                            crop_frac=self.cfg.crop_frac,
                            prev_centers_orig=prev_centers,
                        )
                        prev_centers.append(cx_cy)
                        patch = crop_fovea_pil(pil, crop_orig, out_size=self.cfg.patch_size)
                        p_arr = (np.asarray(patch, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
                        f_fov = self.model.encode_fovea(torch.from_numpy(p_arr).to(self.device))
                        c_np, m_np = paste_stream_fovea_np(f_fov.cpu().numpy(), [crop_lb], grid=STREAM_SAL_GRID)

                        pkt = PerceptPacket(
                            frame_id=fid,
                            orig_wh=pil.size,
                            r_t=r_t.detach().clone(),
                            reflex_logits_t=ref_logits.detach().clone(),
                            reflex_probs_t=ref_probs.detach().clone(),
                            eye_motion_t=eye_mot.detach().clone(),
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
                brain_state = self.model.init_brain_state(1, self.device)
                with torch.inference_mode():
                    while True:
                        pkt = mid_q.get()
                        if pkt is None:
                            out_q.put(None)
                            return
                        out, brain_state = self.model.brain_think(
                            pkt.r_t, pkt.reflex_logits_t, pkt.f_fov_canvas, pkt.fov_mask, brain_state
                        )
                        fb_new = _make_readonly_feedback(pkt.frame_id, out)
                        with fb_lock:
                            latest_fb[0] = fb_new
                        out_q.put(
                            {
                                "frame_id": pkt.frame_id,
                                "pkt_id": id(pkt),
                                "gaze_xy": pkt.gaze_xy,
                                "sal_32": fb_new.sal_32,
                                "clarity": float(out["clarity"].item()),
                                "keep": float(out["keep"].mean().item()),
                            }
                        )
            except BaseException as err:
                errors.append(err)
                out_q.put(None)

        t0 = time.perf_counter()
        t_eye = threading.Thread(target=eye_worker, name="jiangtun-eye", daemon=True)
        t_brain = threading.Thread(target=brain_worker, name="jiangtun-brain", daemon=True)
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

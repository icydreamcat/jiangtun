"""Jiangtun-Stream v5 ("Perceive-First, Then Think Over Time").

Flips the execution order of `stream_v4` ("Residual-First") into a true
two-stage biomimetic eye:
  1. Stage 1 (`perceive_now`): purely spatial retina (`dl = 0`) + single
     constant-bandwidth `v12` foveal glimpse solve the current frame FIRST
     with zero prior-memory interference (`h_now`, `sal_now`). Every frame
     always has a clean perceptual floor -> eliminates secondary collapse
     ("二次回落") on cuts and camera motion.
  2. Stage 2 (`think_temporal`):
     - Differentiable 5x5 local shift alignment (cosine correlation over
       r=2 cells on the 32x32 grid, covering +/-6.25%/tick pan/motion)
       warps `(h_prev, precision_prev, visited_prev, r_prev)` to track
       smooth pursuit smoothly without scattering attention.
     - Representation-space temporal divergence `delta_t` compares the
       already-solved `(h_now, r_t)` against aligned history
       `(h_prev_aligned, r_prev_aligned)` AFTER perception.
     - Smooth fusion `h_out = keep_t * h_fused + (1 - keep_t) * h_now`
       guarantees seamless cut takeover (`keep_t -> 0 => h_out -> h_now`)
       and multi-tick accumulation on static / tracked frames (`keep_t` high).
     - Conserved attention capacity budget `B` (`0.52` on `b2_balanced`)
       constrains long-term working memory without corrupting `h_now`.

Strictly zero-shot compatible with `stream_v4` `b2_balanced` checkpoints!
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from jiangtun.stream_v4 import (
    FOVEA_DIM,
    STREAM_SAL_GRID,
    build_stream_v4_net,
    get_stream_tier,
)


def build_stream_v5_net(tier: str = "b2_balanced", pretrained: bool = False) -> Any:
    """Construct `JiangtunStreamV5` wrapping `stream_v4` weights cleanly."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    cfg = get_stream_tier(tier)

    class LocalShiftAligner(nn.Module):
        """Fast differentiable 5x5 local shift matcher for smooth pursuit."""

        def __init__(self, radius: int = 2) -> None:
            super().__init__()
            self.radius = int(radius)
            self.k = 2 * self.radius + 1
            self.num_offsets = self.k * self.k
            # Learnable softmax temperature (sharp enough to track smooth pans cleanly)
            self.log_temp = nn.Parameter(torch.tensor(3.0))  # exp ~ 20.0
            self.center_idx = self.radius * self.k + self.radius
            # Mild center prior so flat/textureless zones default to (0, 0) identity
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
            b, c_r, g, _ = r_now.shape
            r = self.radius
            k = self.k

            rn = F.normalize(r_now, p=2, dim=1, eps=1e-6)
            rp = F.normalize(r_prev, p=2, dim=1, eps=1e-6)

            rp_pad = F.pad(rp, (r, r, r, r), mode="replicate")
            hp_pad = F.pad(h_prev, (r, r, r, r), mode="replicate")
            pp_pad = F.pad(prec_prev, (r, r, r, r), mode="replicate")
            vp_pad = F.pad(vis_prev, (r, r, r, r), mode="replicate")

            sims = []
            for dy in range(k):
                for dx in range(k):
                    rp_s = rp_pad[:, :, dy : dy + g, dx : dx + g]
                    sims.append((rn * rp_s).sum(dim=1, keepdim=True))
            # [B, 25, G, G]
            sim_stack = torch.cat(sims, dim=1)
            temp = torch.clamp(torch.exp(self.log_temp), 2.0, 40.0)
            logits = temp * sim_stack + self.offset_prior.view(1, -1, 1, 1)
            weights = F.softmax(logits, dim=1)

            def _warp(x_pad: Any) -> Any:
                out = torch.zeros_like(x_pad[:, :, r : r + g, r : r + g])
                idx = 0
                for dy in range(k):
                    for dx in range(k):
                        w_k = weights[:, idx : idx + 1, :, :]
                        out = out + w_k * x_pad[:, :, dy : dy + g, dx : dx + g]
                        idx += 1
                return out

            r_warped = _warp(F.pad(r_prev, (r, r, r, r), mode="replicate"))
            h_warped = _warp(hp_pad)
            p_warped = _warp(pp_pad)
            v_warped = _warp(vp_pad)

            # Zero-blur static identity when frame is unchanged at (0, 0)
            center_sim = sim_stack[:, self.center_idx : self.center_idx + 1, :, :]
            static_blend = torch.sigmoid(40.0 * (center_sim - 0.992))
            r_aligned = static_blend * r_prev + (1.0 - static_blend) * r_warped
            h_aligned = static_blend * h_prev + (1.0 - static_blend) * h_warped
            p_aligned = static_blend * prec_prev + (1.0 - static_blend) * p_warped
            v_aligned = static_blend * vis_prev + (1.0 - static_blend) * v_warped
            return r_aligned, h_aligned, p_aligned, v_aligned, weights

    class JiangtunStreamV5(nn.Module):
        """Perceive-First, Then Think Over Time wrapper around `stream_v4` modules."""

        def __init__(self) -> None:
            super().__init__()
            self.cfg = cfg
            # Keep exact `stream_v4` submodule names for 100% strict weight migration
            v4 = build_stream_v4_net(tier, pretrained=pretrained)
            self.retina = v4.retina
            self.fovea_vision = v4.fovea_vision
            self.cortex = v4.cortex

            # Stage-2 temporal reconciliation modules (lightweight, learnable)
            self.aligner = LocalShiftAligner(radius=2)
            self.div_r_log_w = nn.Parameter(torch.tensor(0.0))   # exp = 1.0
            self.div_h_log_w = nn.Parameter(torch.tensor(-1.2))  # exp ~ 0.30
            self.keep_tau = nn.Parameter(torch.tensor(0.18))
            self.keep_log_scale = nn.Parameter(torch.tensor(2.9))  # exp ~ 18.2
            self.keep_gamma_logit = nn.Parameter(torch.tensor(3.0))  # sigmoid ~ 0.953
            self.clarity_boost = nn.Parameter(torch.tensor(0.0))

        def encode_retina_spatial(self, rgb_80: Any) -> Any:
            """Pure spatial periphery: zero frame-difference contamination."""
            r, g, b = rgb_80[:, 0:1], rgb_80[:, 1:2], rgb_80[:, 2:3]
            cur_luma = 0.2126 * r + 0.7152 * g + 0.0722 * b
            return self.retina(rgb_80, cur_luma)

        def encode_fovea(self, fov_rgb: Any) -> Any:
            return self.fovea_vision(fov_rgb, self.cfg.fovea_grid)

        def init_state(self, batch_size: int, device: Any) -> dict[str, Any]:
            g = STREAM_SAL_GRID
            return {
                "h": torch.zeros((batch_size, self.cfg.cortex_dim, g, g), device=device),
                "precision": torch.zeros((batch_size, 1, g, g), device=device),
                "r_prev": torch.zeros((batch_size, self.cfg.ret_dim, g, g), device=device),
                "r_pred": torch.zeros((batch_size, self.cfg.ret_dim, g, g), device=device),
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
            """Run cortex ConvGRU core with explicit prior state (no erosion applied here)."""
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

        def step_tick(
            self,
            r_t: Any,
            f_fov_canvas: Any,
            fov_mask: Any,
            state: dict[str, Any],
        ) -> tuple[dict[str, Any], dict[str, Any]]:
            c = self.cortex
            b, _, g, _ = r_t.shape
            device = r_t.device
            dtype = r_t.dtype

            # -----------------------------------------------------------------
            # Stage 1: Pure Current-Frame Perception (zero prior interference)
            # -----------------------------------------------------------------
            z_h = torch.zeros_like(state["h"])
            z_p = torch.zeros_like(state["precision"])
            z_v = torch.zeros_like(state["visited"])
            uni_sal = torch.full((b, 1, g, g), 1.0 / (g * g), device=device, dtype=dtype)

            h_now, _, _ = self._cortex_core(
                r_t,
                f_fov_canvas,
                fov_mask,
                z_h,
                z_p,
                r_t,  # zero prediction error -> pure current-frame percept
                z_v,
                uni_sal,
            )

            # -----------------------------------------------------------------
            # Stage 2: Think Over Time (Align -> Measure Divergence -> Fuse)
            # -----------------------------------------------------------------
            has_hist = (state["has_history"].view(b, 1, 1, 1) > 0.5).to(dtype)

            r_prev_aligned, h_prev_aligned, p_prev_aligned, v_prev_aligned, shift_w = self.aligner(
                r_t,
                state["r_prev"],
                state["h"],
                state["precision"],
                state["visited"],
            )

            # Apples-to-apples representation-space divergence AFTER current frame is perceived
            div_r = (r_t - r_prev_aligned).abs().mean(dim=1, keepdim=True)
            overlap = fov_mask * p_prev_aligned
            div_h_overlap = (h_now - h_prev_aligned).abs().mean(dim=1, keepdim=True) * overlap
            w_r = torch.clamp(torch.exp(self.div_r_log_w), 0.1, 4.0)
            w_h = torch.clamp(torch.exp(self.div_h_log_w), 0.05, 4.0)
            delta = (w_r * div_r + w_h * div_h_overlap) * has_hist

            k_scale = torch.clamp(torch.exp(self.keep_log_scale), 2.0, 25.0)
            k_tau = torch.clamp(self.keep_tau, 0.05, 1.5)
            gamma = torch.clamp(torch.sigmoid(self.keep_gamma_logit), 0.70, 0.99)
            erosion = torch.sigmoid(k_scale * (delta - k_tau)) * torch.clamp(delta / 0.04, 0.0, 1.0) * has_hist
            keep = gamma * (1.0 - erosion) * has_hist

            # Integrated temporal hypothesis from aligned, gated memory
            h_fused, _, _ = self._cortex_core(
                r_t,
                f_fov_canvas,
                fov_mask,
                h_prev_aligned * keep,
                p_prev_aligned * keep,
                r_prev_aligned,
                v_prev_aligned * 0.92 * keep,
                state["sal"],
            )

            # Smooth takeover: keep -> 0 => h_out == h_now (ZERO secondary collapse!)
            h_out = keep * h_fused + (1.0 - keep) * h_now

            # Conserved attention capacity budget `B` on temporal working memory
            write_gain = torch.clamp(0.80 + self.clarity_boost, 0.60, 1.0)
            precision_raw = torch.clamp(p_prev_aligned * keep + write_gain * fov_mask, 0.0, 1.0)
            p_mean = precision_raw.mean(dim=(2, 3), keepdim=True)
            budget_scale = torch.clamp(c.capacity_budget / (p_mean + 1e-6), max=1.0)
            precision_out = precision_raw * budget_scale

            visited_out = torch.clamp(v_prev_aligned * 0.92 * keep + fov_mask, 0.0, 1.0)
            r_pred_out = c.pred_head(h_out)

            # Readouts (saliency combines reconciled state + post-perception divergence popout)
            sal_logits = c.sal_head(h_out) + F.softplus(c.surprise_sal_gain) * delta
            sal_probs = F.softmax(sal_logits.view(b, 1, g * g), dim=-1).view(b, 1, g, g)

            sal_now_logits = c.sal_head(h_now)
            sal_now_probs = F.softmax(sal_now_logits.view(b, 1, g * g), dim=-1).view(b, 1, g, g)

            drv_in = torch.cat([r_t, c.sem_gate(h_out.detach())], dim=1)
            driver_logits = c.driver_head(drv_in)
            driver_maps = F.softmax(driver_logits, dim=1)

            dens_in = torch.cat([h_out, r_t], dim=1)
            dens_pred = c.dens_head(torch.cat([dens_in.mean(dim=(2, 3)), dens_in.amax(dim=(2, 3))], dim=1))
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
                "driver_logits": driver_logits,
                "driver_maps": driver_maps,
                "dens_pred": dens_pred,
                "surprise": delta,
                "erosion": erosion,
                "keep": keep,
                "clarity": clarity,
                "shift_w": shift_w,
            }
            next_state = {
                "h": h_out,
                "precision": precision_out,
                "r_prev": r_t,
                "r_pred": r_pred_out,
                "visited": visited_out,
                "sal": sal_probs,
                "has_history": torch.ones((b,), device=device, dtype=dtype),
            }
            return out, next_state

    return JiangtunStreamV5()


def migrate_v4_to_v5(model_v5: Any, v4_ckpt_path: Path | str) -> dict[str, Any]:
    """Load 100% of `stream_v4` trained weights into `JiangtunStreamV5`."""
    import torch

    ckpt_p = Path(v4_ckpt_path)
    if not ckpt_p.is_file():
        raise FileNotFoundError(f"v4 checkpoint not found: {ckpt_p}")
    raw = torch.load(str(ckpt_p), map_location="cpu", weights_only=False)
    sd = raw.get("model", raw.get("model_state_dict", raw.get("state_dict", raw))) if isinstance(raw, dict) else raw

    target_sd = model_v5.state_dict()
    loaded = 0
    skipped: list[str] = []
    for k, v in sd.items():
        if k in target_sd and tuple(target_sd[k].shape) == tuple(v.shape):
            target_sd[k] = v
            loaded += 1
        else:
            skipped.append(k)
    model_v5.load_state_dict(target_sd, strict=True)

    return {
        "checkpoint": str(ckpt_p),
        "loaded_keys": loaded,
        "skipped_keys": skipped,
        "total_v5_keys": len(target_sd),
    }

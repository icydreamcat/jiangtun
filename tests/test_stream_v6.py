"""Unit tests for Jiangtun-Stream v6 (Independent Pipelined Eye & Brain)."""

from __future__ import annotations

import time
import unittest

import numpy as np
import torch
from PIL import Image, ImageDraw

from jiangtun.stream_v6 import (
    STREAM_SAL_GRID,
    V6_RET_SIZE,
    PipelinedJiangtunRuntime,
    build_stream_v6_net,
    make_empty_feedback,
    select_eye_gaze_np,
)


def _make_test_image(color: tuple[int, int, int], box_xy: tuple[int, int]) -> Image.Image:
    img = Image.new("RGB", (320, 240), (18, 22, 32))
    d = ImageDraw.Draw(img)
    x, y = box_xy
    d.rounded_rectangle([x, y, x + 70, y + 70], radius=8, fill=color)
    return img


class TestStreamV6(unittest.TestCase):
    def test_multiscale_retina_size_and_shapes(self) -> None:
        m = build_stream_v6_net("tiny", pretrained=False).eval()
        ret_params = sum(p.numel() for p in m.retina.parameters())
        self.assertLess(ret_params, 80_000, f"Retina too heavy: {ret_params}")
        x = torch.zeros((1, 3, V6_RET_SIZE, V6_RET_SIZE))
        r = m.retina(x)
        self.assertEqual(tuple(r.shape), (1, m.cfg.ret_dim, STREAM_SAL_GRID, STREAM_SAL_GRID))
        print(f"   [v6] retina_params={ret_params:,} (~{ret_params * 4 / 1024:.1f} KB FP32)")

    def test_static_identity_and_global_cut_takeover(self) -> None:
        m = build_stream_v6_net("tiny", pretrained=False).eval()
        eye_s = m.init_eye_state(1, "cpu")
        brain_s = m.init_brain_state(1, "cpu")

        rgb_a = torch.zeros((1, 3, V6_RET_SIZE, V6_RET_SIZE))
        rgb_a[:, :, 20:60, 20:60] = 0.9
        rgb_b = torch.zeros((1, 3, V6_RET_SIZE, V6_RET_SIZE))
        rgb_b[:, :, 70:115, 70:115] = 0.95
        f_can = torch.zeros((1, 96, STREAM_SAL_GRID, STREAM_SAL_GRID))
        f_msk = torch.zeros((1, 1, STREAM_SAL_GRID, STREAM_SAL_GRID))

        with torch.inference_mode():
            r_a, rl_a, _, _, eye_s = m.eye_scan_periphery(rgb_a, eye_s)
            _, brain_s = m.brain_think(r_a, rl_a, f_can, f_msk, brain_s)

            # Exact static repeat -> delta == 0, erosion == 0
            r_a2, rl_a2, _, em_a2, eye_s = m.eye_scan_periphery(rgb_a, eye_s)
            out_static, brain_s = m.brain_think(r_a2, rl_a2, f_can, f_msk, brain_s)
            self.assertLess(float(out_static["surprise"].mean().item()), 1e-4)
            self.assertLess(float(out_static["erosion"].mean().item()), 1e-4)
            self.assertAlmostEqual(float(em_a2.mean().item()), 0.0, places=5)

            # Force strong cut divergence via global_cut_tau check
            m.global_cut_tau.data.fill_(0.08)
            r_b, rl_b, _, em_b, eye_s = m.eye_scan_periphery(rgb_b, eye_s)
            out_cut, _ = m.brain_think(r_b, rl_b, f_can, f_msk, brain_s)
            self.assertGreater(float(em_b.mean().item()), 0.01)
            self.assertLess(float(out_cut["keep"].mean().item()), 0.50)

    def test_pipelined_runtime_order_and_zero_aliasing(self) -> None:
        m = build_stream_v6_net("tiny", pretrained=False).eval()
        rt = PipelinedJiangtunRuntime(m, device="cpu", max_queue=2)
        frames = [_make_test_image((240, 90, 50), (20 + i * 18, 60)) for i in range(12)]
        results, ms_per_frame = rt.run_stream(frames)
        self.assertEqual(len(results), 12)
        self.assertEqual([r["frame_id"] for r in results], list(range(12)))
        self.assertEqual(len({r["pkt_id"] for r in results}), 12, "Packet aliasing detected!")
        print(f"   [v6] 2-thread tiny pipeline: {ms_per_frame:.2f} ms/frame across 12 frames")


if __name__ == "__main__":
    unittest.main()

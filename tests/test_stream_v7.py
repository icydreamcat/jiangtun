"""Unit tests for Jiangtun-Stream v7 (Unified Spatiotemporal Field)."""

from __future__ import annotations

import unittest
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from jiangtun.stream_v7_unified import (
    FEEDBACK_CH,
    STREAM_SAL_GRID,
    V7_RET_SIZE,
    PipelinedUnifiedRuntime,
    build_stream_v7_net,
    migrate_v12_to_v7,
)

V12_CKPT = Path(r"D:\DSH_UDE\output\research\jiangtun-runs\v12_complex_fovea\best_v12_complex.pt")


def _make_img(color: tuple[int, int, int], x: int) -> Image.Image:
    im = Image.new("RGB", (320, 240), (16, 20, 30))
    ImageDraw.Draw(im).rounded_rectangle([x, 60, x + 70, 140], radius=8, fill=color)
    return im


class TestStreamV7(unittest.TestCase):
    def test_pure_unified_field_shapes_and_single_state(self) -> None:
        m = build_stream_v7_net("tiny", pretrained=False).eval()
        h = m.init_brain_state(1, "cpu")
        self.assertIsInstance(h, torch.Tensor, "Brain state must be a single unified tensor h_t")
        rgb = torch.zeros((1, 3, V7_RET_SIZE, V7_RET_SIZE))
        fb = torch.zeros((1, FEEDBACK_CH, STREAM_SAL_GRID, STREAM_SAL_GRID))
        f_can = torch.zeros((1, 96, STREAM_SAL_GRID, STREAM_SAL_GRID))
        f_msk = torch.zeros((1, 1, STREAM_SAL_GRID, STREAM_SAL_GRID))

        with torch.inference_mode():
            r_t, e_gaze = m.eye_scan(rgb, fb)
            out, h_next = m.brain_step(r_t, f_can, f_msk, h)
        self.assertEqual(tuple(e_gaze.shape), (1, 1, STREAM_SAL_GRID, STREAM_SAL_GRID))
        self.assertEqual(tuple(out["sal_probs"].shape), (1, 1, STREAM_SAL_GRID, STREAM_SAL_GRID))
        self.assertEqual(tuple(out["flow_vec"].shape), (1, 2, STREAM_SAL_GRID, STREAM_SAL_GRID))
        self.assertEqual(tuple(out["conf_map"].shape), (1, 1, STREAM_SAL_GRID, STREAM_SAL_GRID))
        self.assertEqual(tuple(out["next_gaze_probs"].shape), (1, 1, STREAM_SAL_GRID, STREAM_SAL_GRID))
        self.assertEqual(tuple(h_next.shape), tuple(h.shape))

    def test_v12_migration_strict(self) -> None:
        if not V12_CKPT.is_file():
            self.skipTest("v12 checkpoint missing")
        m = build_stream_v7_net("b2_balanced", pretrained=False).eval()
        info = migrate_v12_to_v7(m, V12_CKPT)
        self.assertEqual(info["migrated_vision_count"], 140)
        self.assertGreater(info["migrated_aux_count"], 0)
        print(f"   [v7 migrate] {info}")

    def test_pipelined_runtime_order_and_zero_aliasing(self) -> None:
        m = build_stream_v7_net("tiny", pretrained=False).eval()
        rt = PipelinedUnifiedRuntime(m, device="cpu", max_queue=2)
        frames = [_make_img((235, 90, 52), 20 + i * 18) for i in range(12)]
        res, ms = rt.run_stream(frames)
        self.assertEqual(len(res), 12)
        self.assertEqual([r["frame_id"] for r in res], list(range(12)))
        self.assertEqual(len({r["pkt_id"] for r in res}), 12)
        print(f"   [v7] 2-thread tiny unified pipeline: {ms:.2f} ms/frame")


if __name__ == "__main__":
    unittest.main()

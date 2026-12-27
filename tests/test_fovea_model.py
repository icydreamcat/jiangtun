"""Offline unit tests for Jiangtun-Fovea (v3.1) shared-pretrained streaming eye."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from jiangtun.fovea_model import (
    FOVEA_GRID,
    FOVEA_SIZE,
    PERIPH_DIM,
    PERIPH_SIZE,
    SAL_GRID,
    build_fovea_net,
    crop_fovea_pil,
    export_fovea_onnx,
    make_luma_256_np,
    paste_fovea_tensor,
    select_next_saccade_np,
)


class FoveaModelTests(unittest.TestCase):
    def test_saccade_ior_shifts_second_fixation(self) -> None:
        sal = np.zeros((SAL_GRID, SAL_GRID), dtype=np.float32)
        sal[8, 8] = 1.0
        sal[22, 24] = 0.85
        vis = np.zeros((SAL_GRID, SAL_GRID), dtype=np.float32)

        c1, orig1, lb1 = select_next_saccade_np(sal, vis, (1280, 720))
        self.assertLess(c1[0], 0.45)

        vis[4:14, 4:14] = 1.0
        c2, _orig2, _lb2 = select_next_saccade_np(sal, vis, (1280, 720))
        self.assertGreater(c2[0], 0.55)
        self.assertEqual(len(orig1), 4)
        self.assertEqual(len(lb1), 4)

    def test_fovea_v31_shared_rollout_motion_and_onnx_export(self) -> None:
        import onnxruntime as ort
        import torch

        torch.manual_seed(7)
        model = build_fovea_net(pretrained=False).eval()

        rgb_u8 = np.full((PERIPH_SIZE, PERIPH_SIZE, 3), 40, dtype=np.uint8)
        rgb_u8[30:90, 20:80] = [240, 60, 40]
        pil = Image.fromarray(rgb_u8, mode="RGB")
        rgb_t = torch.from_numpy(np.transpose(rgb_u8.astype(np.float32) / 255.0, (2, 0, 1))[None])
        luma_still = torch.from_numpy(make_luma_256_np(rgb_u8)[None])
        luma_moved = torch.zeros_like(luma_still)

        with torch.no_grad():
            fp0, rp0 = model.encode_periph(rgb_t, luma_still)
            fp1, rp1 = model.encode_periph(rgb_t, luma_moved)
            self.assertEqual(tuple(fp0.shape), (1, PERIPH_DIM, SAL_GRID, SAL_GRID))
            self.assertGreater(float((rp0 - rp1).abs().max()), 1e-4)

            h, vis, prev_sal = model.init_state(1, rgb_t.device)
            zero_fov = torch.zeros((1, PERIPH_DIM, SAL_GRID, SAL_GRID))
            zero_msk = torch.zeros((1, 1, SAL_GRID, SAL_GRID))
            out0 = model.cortex(fp0, rp0, zero_fov, zero_msk, h, vis, prev_sal)

            _, crop_orig, crop_lb = select_next_saccade_np(out0["sal_probs"][0, 0].numpy(), out0["visited_out"][0, 0].numpy(), pil.size)
            fov_pil = crop_fovea_pil(pil, crop_orig, out_size=FOVEA_SIZE)
            fov_t = torch.from_numpy(np.transpose(np.asarray(fov_pil, dtype=np.float32) / 255.0, (2, 0, 1))[None])
            f_fov = model.encode_fovea(fov_t)
            self.assertEqual(tuple(f_fov.shape), (1, PERIPH_DIM, FOVEA_GRID, FOVEA_GRID))

            canvas, msk = paste_fovea_tensor(f_fov, [crop_lb], grid=SAL_GRID)
            out1 = model.cortex(fp0, rp0, canvas, msk, out0["h_out"], out0["visited_out"], out0["sal_probs"])
            self.assertGreater(float(out1["visited_out"].sum()), float(out0["visited_out"].sum()))
            self.assertAlmostEqual(float(out1["sal_probs"].sum()), 1.0, places=5)

            with tempfile.TemporaryDirectory(prefix="jt_fovea_onnx_") as td:
                paths = export_fovea_onnx(model, Path(td), quantize_int8=False)
                s_p = ort.InferenceSession(paths["periph"], providers=["CPUExecutionProvider"])
                s_f = ort.InferenceSession(paths["patch"], providers=["CPUExecutionProvider"])
                s_c = ort.InferenceSession(paths["cortex"], providers=["CPUExecutionProvider"])

                o_fp, o_rp = s_p.run(None, {"rgb": rgb_t.numpy(), "prev_luma": luma_still.numpy()})
                self.assertLess(float(np.max(np.abs(o_fp - fp0.numpy()))), 1e-3)
                self.assertLess(float(np.max(np.abs(o_rp - rp0.numpy()))), 1e-3)

                o_fov = s_f.run(None, {"fov_rgb": fov_t.numpy()})[0]
                self.assertLess(float(np.max(np.abs(o_fov - f_fov.numpy()))), 1e-3)

                o_sal, _, _, _, _ = s_c.run(
                    None,
                    {
                        "f_periph": fp0.numpy(),
                        "r_periph": rp0.numpy(),
                        "f_fov_canvas": canvas.numpy(),
                        "fov_mask": msk.numpy(),
                        "h_in": out0["h_out"].numpy(),
                        "visited_in": out0["visited_out"].numpy(),
                        "prev_sal": out0["sal_probs"].numpy(),
                    },
                )
                self.assertLess(float(np.max(np.abs(o_sal - out1["sal_probs"].numpy()))), 1e-3)


if __name__ == "__main__":
    unittest.main()

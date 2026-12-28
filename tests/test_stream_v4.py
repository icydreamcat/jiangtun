"""Unit & migration tests for Jiangtun-Stream v4 (fixed-bandwidth predictive eye)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from jiangtun.fovea_model import build_fovea_net, crop_fovea_pil, make_luma_256_np
from jiangtun.stream_v4 import (
    STREAM_SAL_GRID,
    build_stream_v4_net,
    export_stream_v4_onnx,
    get_stream_tier,
    migrate_v12_base_to_stream_v4,
    paste_stream_fovea_np,
    select_next_stream_saccade_np,
)
from jiangtun.v2_model import letterbox_rgb_pil


def _prep_frame(pil_rgb: Image.Image, periph_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    lb, _ = letterbox_rgb_pil(pil_rgb, size=periph_size)
    u8 = np.asarray(lb, dtype=np.uint8)
    rgb = torch.from_numpy((u8.astype(np.float32) / 255.0).transpose(2, 0, 1)).unsqueeze(0)
    lum = torch.from_numpy(make_luma_256_np(u8)).unsqueeze(0)
    return rgb, lum


class TestStreamV4(unittest.TestCase):
    def test_tiny_stream_v4_loop_budget_and_surprise(self) -> None:
        torch.manual_seed(0)
        cfg = get_stream_tier("tiny")
        model = build_stream_v4_net("tiny").eval()
        n_params = sum(p.numel() for p in model.parameters())
        self.assertGreater(n_params, 50_000)
        self.assertLess(n_params, 600_000)
        print(f"   [tiny] params={n_params:,}")

        img = Image.new("RGB", (320, 480), (16, 22, 36))
        draw = ImageDraw.Draw(img)
        draw.rectangle([100, 100, 220, 220], fill=(235, 190, 140))

        rgb_t, lum_t = _prep_frame(img, cfg.periph_size)
        prev_lum = lum_t
        state = model.init_state(1, torch.device("cpu"))
        prev_centers: list[tuple[float, float]] = []

        with torch.inference_mode():
            clarities = []
            for _ in range(8):
                r_t = model.encode_retina(rgb_t, prev_lum)
                cx_cy, crop_orig, crop_lb = select_next_stream_saccade_np(
                    state["sal"][0, 0].numpy(),
                    state["precision"][0, 0].numpy(),
                    np.zeros((STREAM_SAL_GRID, STREAM_SAL_GRID), dtype=np.float32),
                    state["visited"][0, 0].numpy(),
                    img.size,
                    periph_size=cfg.periph_size,
                    crop_frac=cfg.crop_frac,
                    prev_centers_orig=prev_centers,
                )
                prev_centers.append(cx_cy)
                patch = crop_fovea_pil(img, crop_orig, out_size=cfg.patch_size)
                p_arr = (np.asarray(patch, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
                f_fov = model.encode_fovea(torch.from_numpy(p_arr)).numpy()
                c_np, m_np = paste_stream_fovea_np(f_fov, [crop_lb], grid=STREAM_SAL_GRID)
                out, state = model.step_tick(r_t, torch.from_numpy(c_np), torch.from_numpy(m_np), state)
                prev_lum = lum_t
                self.assertLessEqual(float(out["clarity"].item()), cfg.capacity_budget + 1e-4)
                clarities.append(float(out["clarity"].item()))

            self.assertGreater(clarities[-1], clarities[0], f"precision should grow on static scene: {clarities}")
            print(f"   [tiny] clarity t0->t7: {clarities[0]:.4f} -> {clarities[-1]:.4f} (cap={cfg.capacity_budget})")

            edited = img.copy()
            ImageDraw.Draw(edited).rectangle([250, 390, 310, 460], fill=(255, 60, 40))
            rgb_e, _ = _prep_frame(edited, cfg.periph_size)
            r_edit = model.encode_retina(rgb_e, prev_lum)
            err_edit = (r_edit - state["r_pred"]).abs().mean(dim=1)[0].numpy()
            br_s = float(err_edit[24:32, 18:24].mean())
            tl_s = float(err_edit[2:10, 8:14].mean())
            self.assertGreater(br_s, tl_s, f"expected surprise spike in BR (BR={br_s:.4f}, TL={tl_s:.4f})")
            print(f"   [tiny] local edit surprise: BR={br_s:.4f} vs TL={tl_s:.4f}")

    def test_tiny_stream_v4_onnx_export_and_run(self) -> None:
        try:
            import onnxruntime as ort
        except ImportError:
            self.skipTest("onnxruntime not installed")

        cfg = get_stream_tier("tiny")
        model = build_stream_v4_net("tiny").eval()
        with tempfile.TemporaryDirectory() as td:
            paths = export_stream_v4_onnx(model, Path(td) / "onnx", "tiny", quantize_int8=True)
            for k in ("retina", "patch", "tick"):
                self.assertTrue(Path(paths[k]).is_file())

            opts = ort.SessionOptions()
            opts.log_severity_level = 3
            s_ret = ort.InferenceSession(paths["retina"], opts, providers=["CPUExecutionProvider"])
            s_pat = ort.InferenceSession(paths["patch"], opts, providers=["CPUExecutionProvider"])
            s_tick = ort.InferenceSession(paths["tick"], opts, providers=["CPUExecutionProvider"])

            rgb = np.zeros((1, 3, cfg.periph_size, cfg.periph_size), dtype=np.float32)
            lum = np.zeros((1, 1, cfg.periph_size, cfg.periph_size), dtype=np.float32)
            (r_t,) = s_ret.run(None, {"rgb_80": rgb, "prev_luma_80": lum})
            (f_fov,) = s_pat.run(None, {"fov_rgb": np.zeros((1, 3, cfg.patch_size, cfg.patch_size), dtype=np.float32)})
            c_np, m_np = paste_stream_fovea_np(f_fov, [(0.3, 0.3, 0.5, 0.5)])
            g = STREAM_SAL_GRID
            outs = s_tick.run(
                None,
                {
                    "r_t": r_t,
                    "f_fov_canvas": c_np,
                    "fov_mask": m_np,
                    "h_in": np.zeros((1, cfg.cortex_dim, g, g), dtype=np.float32),
                    "precision_in": np.zeros((1, 1, g, g), dtype=np.float32),
                    "r_pred_in": np.zeros((1, cfg.ret_dim, g, g), dtype=np.float32),
                    "visited_in": np.zeros((1, 1, g, g), dtype=np.float32),
                    "prev_sal": np.full((1, 1, g, g), 1.0 / (g * g), dtype=np.float32),
                },
            )
            self.assertEqual(outs[0].shape, (1, 1, g, g))
            self.assertLessEqual(float(outs[4][0]), cfg.capacity_budget + 1e-4)
            sizes = {k: round(Path(v).stat().st_size / 1024, 1) for k, v in paths.items()}
            print(f"   [tiny onnx KB] {sizes}")

    def test_v12_base_model_migration_exact_features(self) -> None:
        ckpt = Path(r"D:\DSH_UDE\output\research\jiangtun-runs\v12_complex_fovea\best_v12_complex.pt")
        if not ckpt.is_file():
            self.skipTest("best_v12_complex.pt not present on this host")

        v12 = build_fovea_net(pretrained=False).eval()
        raw = torch.load(str(ckpt), map_location="cpu", weights_only=False)
        v12.load_state_dict(raw.get("model", raw.get("model_state_dict", raw)), strict=True)

        v4 = build_stream_v4_net("b2_balanced", pretrained=False).eval()
        report = migrate_v12_base_to_stream_v4(v4, ckpt)
        self.assertGreater(report["migrated_vision_count"], 50)
        self.assertGreater(report["migrated_aux_count"], 0)
        print(f"   [migrate v12 -> b2] vision={report['migrated_vision_count']} aux={report['migrated_aux_count']} new={report['newly_initialized_count']}")

        x = torch.rand(1, 3, 160, 160)
        with torch.inference_mode():
            f_v12 = v12.vision(x, 10).flatten()
            f_v4 = v4.encode_fovea(x).flatten()
            cos = float(torch.nn.functional.cosine_similarity(f_v12.unsqueeze(0), f_v4.unsqueeze(0)).item())
        self.assertGreaterEqual(cos, 0.9999)
        print(f"   [migrate v12 -> b2] fovea cosine similarity = {cos:.6f}")


if __name__ == "__main__":
    unittest.main(verbosity=2)

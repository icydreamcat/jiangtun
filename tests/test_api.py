"""Tests for the standard `jiangtun` Python model-package API."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from jiangtun import (
    FrameObservation,
    ImageObservation,
    JiangtunConfig,
    JiangtunModel,
    __version__,
)

V7_CKPT = Path(r"D:\DSH_UDE\output\research\jiangtun-runs\v15_unified_field\best_v7_unified.pt")
V4_CKPT = Path(r"D:\DSH_UDE\output\research\jiangtun-runs\v13_stream\b2_balanced\best_stream.pt")


def _sample_img(w: int = 320, h: int = 240, x: int = 80) -> Image.Image:
    im = Image.new("RGB", (w, h), (18, 22, 34))
    ImageDraw.Draw(im).rounded_rectangle([x, 60, x + 70, 140], radius=8, fill=(242, 102, 58))
    return im


class TestJiangtunAPI(unittest.TestCase):
    def test_version_and_tiny_v7_predict_stream_save_load_onnx(self) -> None:
        self.assertEqual(__version__, "0.2.0")
        model = JiangtunModel(JiangtunConfig(architecture="v7", tier="tiny", device="cpu"))

        pil = _sample_img()
        obs = model.predict(pil, ticks=4)
        self.assertIsInstance(obs, ImageObservation)
        self.assertEqual(len(obs.trajectory), 4)
        self.assertEqual(obs.saliency.shape, (240, 320))
        self.assertIsNotNone(obs.flow)
        assert obs.flow is not None
        self.assertEqual(obs.flow.shape, (2, 32, 32))
        d = obs.to_dict(top_k=3)
        self.assertEqual(d["ticks"], 4)
        self.assertEqual(len(d["final"]["top_hotspots"]), 3)

        # NumPy input support
        obs_np = model.predict(np.asarray(pil), ticks=2)
        self.assertEqual(obs_np.saliency.shape, (240, 320))

        # Stream session
        sess = model.start_stream()
        f0 = sess.step(pil)
        self.assertIsInstance(f0, FrameObservation)
        self.assertEqual(f0.frame_id, 0)

        # Pipelined video API
        frames = [_sample_img(x=30 + i * 25) for i in range(6)]
        vres = model.predict_video(frames, pipelined=True)
        self.assertEqual([r.frame_id for r in vres], list(range(6)))

        with tempfile.TemporaryDirectory() as td:
            save_dir = Path(td) / "saved_v7"
            model.save_pretrained(save_dir)
            reloaded = JiangtunModel.from_pretrained(save_dir, device="cpu")
            self.assertEqual(reloaded.config.architecture, "v7")
            self.assertEqual(reloaded.config.tier, "tiny")

            onnx_dir = Path(td) / "onnx_v7"
            exported = reloaded.export_onnx(onnx_dir, quantize_int8=False)
            self.assertIn("eye", exported)
            self.assertIn("fovea", exported)
            self.assertIn("field", exported)
            for p in exported.values():
                self.assertTrue(Path(p).is_file(), f"Missing ONNX: {p}")

            import onnxruntime as ort

            s_eye = ort.InferenceSession(exported["eye"], providers=["CPUExecutionProvider"])
            s_fov = ort.InferenceSession(exported["fovea"], providers=["CPUExecutionProvider"])
            s_fld = ort.InferenceSession(exported["field"], providers=["CPUExecutionProvider"])
            r_t, _ = s_eye.run(None, {"rgb_128": np.zeros((1, 3, 128, 128), np.float32), "feedback_map": np.zeros((1, 5, 32, 32), np.float32)})
            f_fov = s_fov.run(None, {"fov_rgb": np.zeros((1, 3, 96, 96), np.float32)})[0]
            self.assertEqual(tuple(f_fov.shape), (1, 96, 8, 8))
            sal, flow, conf, ng, h_next = s_fld.run(
                None,
                {
                    "r_t": r_t,
                    "f_fov_canvas": np.zeros((1, 96, 32, 32), np.float32),
                    "fov_mask": np.zeros((1, 1, 32, 32), np.float32),
                    "h_prev": np.zeros((1, 32, 32, 32), np.float32),
                },
            )
            self.assertEqual(tuple(sal.shape), (1, 1, 32, 32))
            self.assertEqual(tuple(flow.shape), (1, 2, 32, 32))
            self.assertEqual(tuple(conf.shape), (1, 1, 32, 32))
            self.assertEqual(tuple(ng.shape), (1, 1, 32, 32))
            self.assertEqual(tuple(h_next.shape), (1, 32, 32, 32))

    def test_from_pretrained_auto_detects_real_checkpoints(self) -> None:
        if V7_CKPT.is_file():
            m7 = JiangtunModel.from_pretrained(V7_CKPT, device="cpu")
            self.assertEqual(m7.config.architecture, "v7")
            self.assertEqual(m7.config.tier, "b2_balanced")
        if V4_CKPT.is_file():
            m4 = JiangtunModel.from_pretrained(V4_CKPT, device="cpu")
            self.assertEqual(m4.config.architecture, "v4")
            self.assertEqual(m4.config.tier, "b2_balanced")


if __name__ == "__main__":
    unittest.main()

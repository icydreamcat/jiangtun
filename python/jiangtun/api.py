"""Image inference, streaming sessions and ONNX export for Jiangtun v7."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image

from .stream_v7_unified import (
    FEEDBACK_CH,
    FOVEA_DIM,
    STREAM_SAL_GRID,
    V7_RET_SIZE,
    PipelinedUnifiedRuntime,
    argmax_gaze_to_boxes_np,
    build_stream_v7_net,
    crop_fovea_pil,
    get_stream_tier,
    letterbox_rgb_pil,
    make_empty_field_feedback,
    make_feedback_from_out,
    paste_stream_fovea_np,
    unletterbox_saliency_np,
)

ImageInput = str | Path | Image.Image | np.ndarray


def _to_pil_rgb(image: ImageInput) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, (str, Path)):
        with Image.open(image) as im:
            return im.convert("RGB").copy()
    if isinstance(image, np.ndarray):
        arr = image
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        if arr.dtype != np.uint8:
            arr = np.clip(arr * (255.0 if arr.max() <= 1.0 else 1.0), 0.0, 255.0).astype(np.uint8)
        return Image.fromarray(arr, mode="RGB")
    raise TypeError(f"Unsupported image input type: {type(image)!r}")


def _resolve_device(device: str) -> Any:
    import torch

    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _upsample_prob_to_wh(prob_32: np.ndarray, orig_wh: tuple[int, int]) -> np.ndarray:
    w, h = orig_wh
    m = np.maximum(np.asarray(prob_32, dtype=np.float32), 0.0)
    pil = Image.fromarray(m, mode="F").resize((w, h), Image.BILINEAR)
    out = np.maximum(np.asarray(pil, dtype=np.float32), 0.0)
    s = float(out.sum())
    return (out / s) if s > 1e-8 else np.full((h, w), 1.0 / float(max(1, w * h)), dtype=np.float32)


@dataclass
class JiangtunConfig:
    """Configuration for a `JiangtunModel` (`v7` Unified Spatiotemporal Field)."""

    tier: str = "b2_balanced"  # "tiny" | "b1_narrow" | "b2_balanced" | "b3_wide"
    device: str = "auto"  # "auto" | "cpu" | "cuda"

    def to_dict(self) -> dict[str, Any]:
        return {"architecture": "v7", **asdict(self)}


@dataclass
class FrameObservation:
    """One observation from a stream or an image trajectory."""

    frame_id: int
    saliency: np.ndarray  # [H, W] normalized probability map in original aspect ratio
    saliency_grid: np.ndarray  # [32, 32] normalized grid probability map
    flow: np.ndarray  # [2, 32, 32] unified direction trend field (vx, vy)
    confidence_map: np.ndarray  # [32, 32] learned confidence/bandwidth field in [0, 1]
    clarity: float
    gaze_xy: tuple[float, float]
    crop_box: tuple[float, float, float, float]

    def top_hotspots(self, k: int = 5) -> list[dict[str, float]]:
        g = self.saliency_grid.shape[0]
        flat = self.saliency_grid.reshape(-1)
        idx = np.argsort(flat)[::-1][: max(1, int(k))]
        out: list[dict[str, float]] = []
        for i in idx:
            py, px = divmod(int(i), g)
            out.append(
                {
                    "x": round((px + 0.5) / float(g), 4),
                    "y": round((py + 0.5) / float(g), 4),
                    "weight": round(float(flat[i]), 6),
                }
            )
        return out

    def render_heatmap(self, image: ImageInput, *, alpha: float = 0.55) -> Image.Image:
        """Overlay a peak-normalized color heatmap on `image` (optional visualization post-processor).

        This is a deterministic NumPy/PIL helper external to the Jiangtun neural core.
        """
        base = _to_pil_rgb(image)
        w, h = base.size
        m = np.maximum(np.asarray(self.saliency, dtype=np.float32), 0.0)
        if m.shape != (h, w):
            m = np.asarray(Image.fromarray(m, mode="F").resize((w, h), Image.BILINEAR), dtype=np.float32)
        mx = float(m.max())
        norm = (m / mx) if mx > 1e-8 else np.zeros_like(m)
        r = np.clip(1.5 - np.abs(4.0 * norm - 3.0), 0.0, 1.0)
        g = np.clip(1.5 - np.abs(4.0 * norm - 2.0), 0.0, 1.0)
        b = np.clip(1.5 - np.abs(4.0 * norm - 1.0), 0.0, 1.0)
        cmap = np.stack([r, g, b], axis=-1) * 255.0
        base_f = np.asarray(base, dtype=np.float32)
        mask = (norm[..., None] ** 0.7) * float(np.clip(alpha, 0.0, 1.0))
        return Image.fromarray(np.clip(base_f * (1.0 - mask) + cmap * mask, 0.0, 255.0).astype(np.uint8), mode="RGB")

    def to_dict(self, top_k: int = 5) -> dict[str, Any]:
        mv = self.flow.mean(axis=(1, 2))
        return {
            "frame_id": self.frame_id,
            "clarity": round(float(self.clarity), 4),
            "gaze_xy": [round(float(self.gaze_xy[0]), 4), round(float(self.gaze_xy[1]), 4)],
            "crop_box": [round(float(v), 4) for v in self.crop_box],
            "mean_flow": [round(float(mv[0]), 4), round(float(mv[1]), 4)],
            "top_hotspots": self.top_hotspots(top_k),
        }


@dataclass
class ImageObservation:
    """Trajectory and final observation for repeated updates on one image."""

    final: FrameObservation
    trajectory: list[FrameObservation]
    gaze_path: list[tuple[float, float]]

    @property
    def saliency(self) -> np.ndarray:
        return self.final.saliency

    @property
    def flow(self) -> np.ndarray:
        return self.final.flow

    @property
    def confidence_map(self) -> np.ndarray:
        return self.final.confidence_map

    @property
    def clarity(self) -> float:
        return self.final.clarity

    def render_heatmap(self, image: ImageInput, *, alpha: float = 0.55) -> Image.Image:
        """Overlay the final tick's saliency heatmap on `image` (optional visualization helper)."""
        return self.final.render_heatmap(image, alpha=alpha)

    def to_dict(self, top_k: int = 5) -> dict[str, Any]:
        return {
            "ticks": len(self.trajectory),
            "final": self.final.to_dict(top_k=top_k),
            "gaze_path": [[round(float(x), 4), round(float(y), 4)] for x, y in self.gaze_path],
            "clarity_curve": [round(float(o.clarity), 4) for o in self.trajectory],
        }


class JiangtunStreamSession:
    """Stateful streaming session over consecutive images or video frames."""

    def __init__(self, wrapper: JiangtunModel) -> None:
        self._w = wrapper
        self.reset()

    def reset(self) -> None:
        self._frame_id = 0
        self._h = self._w._net.init_brain_state(1, self._w.device)
        self._fb = make_empty_field_feedback(STREAM_SAL_GRID)

    def step(self, frame: ImageInput) -> FrameObservation:
        import torch

        pil = _to_pil_rgb(frame)
        m = self._w._net
        dev = self._w.device
        fid = self._frame_id
        self._frame_id += 1

        with torch.inference_mode():
            lb, _ = letterbox_rgb_pil(pil, size=V7_RET_SIZE)
            rgb_t = torch.from_numpy((np.asarray(lb, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None, ...]).to(dev)
            fb_t = torch.from_numpy(self._fb.feedback_map[None, ...].copy()).to(dev)
            r_t, eye_g = m.eye_scan(rgb_t, fb_t)
            cx_cy, crop_orig, crop_lb = argmax_gaze_to_boxes_np(
                eye_g[0, 0].cpu().numpy(), pil.size, ret_size=V7_RET_SIZE, crop_frac=m.cfg.crop_frac
            )
            patch = crop_fovea_pil(pil, crop_orig, out_size=m.cfg.patch_size)
            f_fov = m.encode_fovea(
                torch.from_numpy((np.asarray(patch, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None, ...]).to(dev)
            )
            c_np, m_np = paste_stream_fovea_np(f_fov.cpu().numpy(), [crop_lb], grid=STREAM_SAL_GRID)
            out, self._h = m.brain_step(r_t, torch.from_numpy(c_np).to(dev), torch.from_numpy(m_np).to(dev), self._h)
            self._fb = make_feedback_from_out(fid, out)
            sal_32 = unletterbox_saliency_np(out["sal_probs"][0, 0].cpu().numpy(), pil.size, size=V7_RET_SIZE)
            conf_32 = out["conf_map"][0, 0].cpu().numpy().copy()
            flow_32 = out["flow_vec"][0].cpu().numpy().copy()
            clar = float(out["clarity"].item())

        return FrameObservation(
            frame_id=fid,
            saliency=_upsample_prob_to_wh(sal_32, pil.size),
            saliency_grid=sal_32.astype(np.float32),
            flow=flow_32.astype(np.float32),
            confidence_map=conf_32.astype(np.float32),
            clarity=clar,
            gaze_xy=cx_cy,
            crop_box=crop_orig,
        )


class JiangtunModel:
    """Recurrent saliency model. Use `from_pretrained` to load trained weights."""

    def __init__(self, config: JiangtunConfig | None = None, *, _net: Any = None) -> None:
        self.config = config or JiangtunConfig()
        self.device = _resolve_device(self.config.device)
        if _net is None:
            self._net = build_stream_v7_net(self.config.tier, pretrained=False).to(self.device).eval()
        else:
            self._net = _net.to(self.device).eval()

    @classmethod
    def from_pretrained(
        cls,
        path_or_dir: str | Path,
        *,
        tier: str = "auto",
        device: str = "auto",
    ) -> JiangtunModel:
        import torch

        p = Path(path_or_dir)
        cfg_meta: dict[str, Any] = {}
        if p.is_dir():
            cfg_p = p / "config.json"
            if cfg_p.is_file():
                cfg_meta = json.loads(cfg_p.read_text(encoding="utf-8"))
            ckpt_p = p / "model.pt"
            if not ckpt_p.is_file():
                pts = sorted(p.glob("*.pt"))
                if not pts:
                    raise FileNotFoundError(f"No model.pt found in {p}")
                ckpt_p = pts[0]
        else:
            ckpt_p = p
            if not ckpt_p.is_file():
                raise FileNotFoundError(f"Checkpoint not found: {ckpt_p}")

        raw = torch.load(str(ckpt_p), map_location="cpu", weights_only=False)
        sd = raw.get("model", raw.get("state_dict", raw)) if isinstance(raw, dict) else raw
        t_name = tier if tier != "auto" else cfg_meta.get("tier") or (raw.get("tier") if isinstance(raw, dict) else None) or "b2_balanced"
        net = build_stream_v7_net(t_name, pretrained=False)
        net.load_state_dict(sd, strict=True)
        return cls(JiangtunConfig(tier=t_name, device=device), _net=net)

    def save_pretrained(self, save_dir: str | Path) -> Path:
        import torch

        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "config.json").write_text(json.dumps(self.config.to_dict(), indent=2), encoding="utf-8")
        torch.save({"model": self._net.state_dict(), "tier": self.config.tier, "architecture": "v7"}, out / "model.pt")
        return out

    def start_stream(self) -> JiangtunStreamSession:
        return JiangtunStreamSession(self)

    def predict(self, image: ImageInput, *, ticks: int = 6) -> ImageObservation:
        if ticks < 1:
            raise ValueError("ticks must be >= 1")
        pil = _to_pil_rgb(image)
        sess = self.start_stream()
        traj = [sess.step(pil) for _ in range(ticks)]
        return ImageObservation(final=traj[-1], trajectory=traj, gaze_path=[o.gaze_xy for o in traj])

    def predict_video(self, frames: Iterable[ImageInput], *, pipelined: bool = False) -> list[FrameObservation]:
        """Materialize all frames and return observations in input order.

        In pipelined mode the confidence map is filled with the mean confidence
        and the crop box spans the full frame. Use sequential mode for both
        spatial measurements.
        """
        pils = [_to_pil_rgb(f) for f in frames]
        if not pils:
            return []
        if pipelined:
            rt = PipelinedUnifiedRuntime(self._net, device=self.device)
            raw_res, _ = rt.run_stream(pils)
            out: list[FrameObservation] = []
            for r, pil in zip(raw_res, pils):
                sal_32 = unletterbox_saliency_np(r["sal_32"], pil.size, size=V7_RET_SIZE)
                out.append(
                    FrameObservation(
                        frame_id=r["frame_id"],
                        saliency=_upsample_prob_to_wh(sal_32, pil.size),
                        saliency_grid=sal_32.astype(np.float32),
                        flow=r["flow_32"].astype(np.float32),
                        confidence_map=np.full((STREAM_SAL_GRID, STREAM_SAL_GRID), r["clarity"], dtype=np.float32),
                        clarity=r["clarity"],
                        gaze_xy=r["gaze_xy"],
                        crop_box=(0.0, 0.0, 1.0, 1.0),
                    )
                )
            return out
        sess = self.start_stream()
        return [sess.step(p) for p in pils]

    def export_onnx(self, out_dir: str | Path, *, quantize_int8: bool = True) -> dict[str, str]:
        import torch

        out_p = Path(out_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        cfg = get_stream_tier(self.config.tier)
        m_cpu = self._net.cpu().eval()
        g = STREAM_SAL_GRID

        class _EyeWrap(torch.nn.Module):
            def __init__(self, m: Any) -> None:
                super().__init__()
                self.m = m

            def forward(self, rgb_128: Any, feedback_map: Any) -> tuple[Any, Any]:
                return self.m.eye_scan(rgb_128, feedback_map)

        class _FoveaWrap(torch.nn.Module):
            def __init__(self, m: Any) -> None:
                super().__init__()
                self.m = m

            def forward(self, fov_rgb: Any) -> Any:
                return self.m.encode_fovea(fov_rgb)

        class _FieldWrap(torch.nn.Module):
            def __init__(self, m: Any) -> None:
                super().__init__()
                self.m = m

            def forward(self, r_t: Any, f_fov_canvas: Any, fov_mask: Any, h_prev: Any) -> tuple[Any, ...]:
                out, h_next = self.m.brain_step(r_t, f_fov_canvas, fov_mask, h_prev)
                return out["sal_probs"], out["flow_vec"], out["conf_map"], out["next_gaze_probs"], h_next

        p_eye = out_p / "jiangtun-v7-eye.onnx"
        p_fov = out_p / "jiangtun-v7-fovea.onnx"
        p_fld = out_p / "jiangtun-v7-field.onnx"

        torch.onnx.export(
            _EyeWrap(m_cpu),
            (torch.zeros(1, 3, V7_RET_SIZE, V7_RET_SIZE), torch.zeros(1, FEEDBACK_CH, g, g)),
            str(p_eye),
            input_names=["rgb_128", "feedback_map"],
            output_names=["r_t", "eye_gaze_logits"],
            opset_version=17,
            dynamo=False,
        )
        torch.onnx.export(
            _FoveaWrap(m_cpu),
            torch.zeros(1, 3, cfg.patch_size, cfg.patch_size),
            str(p_fov),
            input_names=["fov_rgb"],
            output_names=["f_fov"],
            opset_version=17,
            dynamo=False,
        )
        torch.onnx.export(
            _FieldWrap(m_cpu),
            (
                torch.zeros(1, cfg.ret_dim, g, g),
                torch.zeros(1, FOVEA_DIM, g, g),
                torch.zeros(1, 1, g, g),
                torch.zeros(1, cfg.cortex_dim, g, g),
            ),
            str(p_fld),
            input_names=["r_t", "f_fov_canvas", "fov_mask", "h_prev"],
            output_names=["sal_probs", "flow_vec", "conf_map", "next_gaze_probs", "h_next"],
            opset_version=17,
            dynamo=False,
        )
        exported = {"eye": str(p_eye), "fovea": str(p_fov), "field": str(p_fld)}
        if quantize_int8:
            try:
                from onnxruntime.quantization import QuantType, quantize_dynamic

                for k, src_s in list(exported.items()):
                    src = Path(src_s)
                    dst = src.with_name(src.stem + "-int8.onnx")
                    quantize_dynamic(str(src), str(dst), weight_type=QuantType.QUInt8)
                    exported[f"{k}_int8"] = str(dst)
            except Exception:
                pass
        return exported

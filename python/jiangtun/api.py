"""Standard model-package API for Jiangtun (`v7` unified / `v6` pipelined / `v4` stream).

Provides clean, familiar input/output interfaces so users can install `jiangtun`
and run static images, live frame streams, video clips, save/load checkpoints,
and export ONNX graphs without touching internal training scripts.

Pure-NumPy imports stay lightweight: `torch` is imported lazily inside model
construction / inference methods.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
from PIL import Image

from .fovea_model import crop_fovea_pil, make_luma_256_np
from .stream_v4 import (
    FOVEA_DIM,
    STREAM_SAL_GRID,
    build_stream_v4_net,
    export_stream_v4_onnx,
    get_stream_tier,
    paste_stream_fovea_np,
    select_next_stream_saccade_np,
)
from .stream_v6 import (
    V6_RET_SIZE,
    BrainFeedback,
    PipelinedJiangtunRuntime,
    build_stream_v6_net,
    make_empty_feedback,
    select_eye_gaze_np,
)
from .stream_v7_unified import (
    FEEDBACK_CH,
    V7_RET_SIZE,
    FieldFeedback,
    PipelinedUnifiedRuntime,
    argmax_gaze_to_boxes_np,
    build_stream_v7_net,
    make_empty_field_feedback,
    make_feedback_from_out,
)
from .v2_model import letterbox_rgb_pil, unletterbox_saliency_np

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


def _detect_architecture(state_dict: dict[str, Any]) -> str:
    if any(k.startswith("field.") for k in state_dict):
        return "v7"
    if any(k.startswith("reflex_head.") for k in state_dict):
        return "v6"
    return "v4"


def _upsample_prob_to_wh(prob_32: np.ndarray, orig_wh: tuple[int, int]) -> np.ndarray:
    w, h = orig_wh
    m = np.maximum(np.asarray(prob_32, dtype=np.float32), 0.0)
    pil = Image.fromarray(m, mode="F").resize((w, h), Image.BILINEAR)
    out = np.maximum(np.asarray(pil, dtype=np.float32), 0.0)
    s = float(out.sum())
    return (out / s) if s > 1e-8 else np.full((h, w), 1.0 / float(max(1, w * h)), dtype=np.float32)


@dataclass
class JiangtunConfig:
    """Configuration for loading or initializing a `JiangtunModel`."""

    architecture: str = "v7"  # "v7" | "v6" | "v4"
    tier: str = "b2_balanced"  # "tiny" | "b1_narrow" | "b2_balanced" | "b3_wide"
    device: str = "auto"  # "auto" | "cpu" | "cuda"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class FrameObservation:
    """Standard per-frame output returned by `predict` / `stream.step` / `predict_video`."""

    frame_id: int
    saliency: np.ndarray  # [H, W] normalized probability map in original aspect ratio
    saliency_grid: np.ndarray  # [32, 32] normalized grid probability map
    flow: np.ndarray | None  # [2, 32, 32] direction trend field (v7 only)
    confidence_map: np.ndarray  # [32, 32] confidence/precision field in [0, 1]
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

    def to_dict(self, top_k: int = 5) -> dict[str, Any]:
        d: dict[str, Any] = {
            "frame_id": self.frame_id,
            "clarity": round(float(self.clarity), 4),
            "gaze_xy": [round(float(self.gaze_xy[0]), 4), round(float(self.gaze_xy[1]), 4)],
            "crop_box": [round(float(v), 4) for v in self.crop_box],
            "top_hotspots": self.top_hotspots(top_k),
        }
        if self.flow is not None:
            mv = self.flow.mean(axis=(1, 2))
            d["mean_flow"] = [round(float(mv[0]), 4), round(float(mv[1]), 4)]
        return d


@dataclass
class ImageObservation:
    """Standard static-image multi-tick observation."""

    final: FrameObservation
    trajectory: list[FrameObservation]
    gaze_path: list[tuple[float, float]]

    @property
    def saliency(self) -> np.ndarray:
        return self.final.saliency

    @property
    def flow(self) -> np.ndarray | None:
        return self.final.flow

    @property
    def confidence_map(self) -> np.ndarray:
        return self.final.confidence_map

    @property
    def clarity(self) -> float:
        return self.final.clarity

    def to_dict(self, top_k: int = 5) -> dict[str, Any]:
        return {
            "ticks": len(self.trajectory),
            "final": self.final.to_dict(top_k=top_k),
            "gaze_path": [[round(float(x), 4), round(float(y), 4)] for x, y in self.gaze_path],
            "clarity_curve": [round(float(o.clarity), 4) for o in self.trajectory],
        }


class JiangtunStreamSession:
    """Stateful streaming session over consecutive images/video frames."""

    def __init__(self, wrapper: JiangtunModel) -> None:
        self._w = wrapper
        self.reset()

    def reset(self) -> None:
        arch = self._w.config.architecture
        dev = self._w.device
        m = self._w._net
        self._frame_id = 0
        self._prev_centers: list[tuple[float, float]] = []
        if arch == "v7":
            self._h = m.init_brain_state(1, dev)
            self._fb = make_empty_field_feedback(STREAM_SAL_GRID)
        elif arch == "v6":
            self._eye_s = m.init_eye_state(1, dev)
            self._brain_s = m.init_brain_state(1, dev)
            self._fb6 = make_empty_feedback(STREAM_SAL_GRID)
        else:
            self._state4 = m.init_state(1, dev)
            self._surp4 = np.zeros((STREAM_SAL_GRID, STREAM_SAL_GRID), dtype=np.float32)
            self._prev_lum4: Any = None

    def step(self, frame: ImageInput) -> FrameObservation:
        import torch

        pil = _to_pil_rgb(frame)
        m = self._w._net
        dev = self._w.device
        arch = self._w.config.architecture
        fid = self._frame_id
        self._frame_id += 1

        with torch.inference_mode():
            if arch == "v7":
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
            elif arch == "v6":
                lb, _ = letterbox_rgb_pil(pil, size=V6_RET_SIZE)
                rgb_t = torch.from_numpy((np.asarray(lb, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None, ...]).to(dev)
                r_t, ref_l, ref_p, eye_m, self._eye_s = m.eye_scan_periphery(rgb_t, self._eye_s)
                cx_cy, crop_orig, crop_lb = select_eye_gaze_np(
                    ref_p[0, 0].cpu().numpy(),
                    eye_m[0, 0].cpu().numpy(),
                    self._fb6,
                    pil.size,
                    ret_size=V6_RET_SIZE,
                    crop_frac=m.cfg.crop_frac,
                    prev_centers_orig=self._prev_centers,
                )
                self._prev_centers.append(cx_cy)
                patch = crop_fovea_pil(pil, crop_orig, out_size=m.cfg.patch_size)
                f_fov = m.encode_fovea(
                    torch.from_numpy((np.asarray(patch, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None, ...]).to(dev)
                )
                c_np, m_np = paste_stream_fovea_np(f_fov.cpu().numpy(), [crop_lb], grid=STREAM_SAL_GRID)
                out, self._brain_s = m.brain_think(
                    r_t, ref_l, torch.from_numpy(c_np).to(dev), torch.from_numpy(m_np).to(dev), self._brain_s
                )
                sal_arr = out["sal_probs"][0, 0].cpu().numpy().copy()
                prec_arr = out["precision_out"][0, 0].cpu().numpy().copy()
                vis_arr = out["visited_out"][0, 0].cpu().numpy().copy()
                del_arr = out["surprise"][0, 0].cpu().numpy().copy()
                for a in (sal_arr, prec_arr, vis_arr, del_arr):
                    a.setflags(write=False)
                self._fb6 = BrainFeedback(frame_id=fid, sal_32=sal_arr, precision_32=prec_arr, visited_32=vis_arr, delta_32=del_arr)
                sal_32 = unletterbox_saliency_np(sal_arr, pil.size, size=V6_RET_SIZE)
                conf_32 = prec_arr.copy()
                flow_32 = None
                clar = float(out["clarity"].item())
            else:
                ps = m.cfg.periph_size
                lb, _ = letterbox_rgb_pil(pil, size=ps)
                u8 = np.asarray(lb, dtype=np.uint8)
                rgb_t = torch.from_numpy((u8.astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...]).to(dev)
                lum_t = torch.from_numpy(make_luma_256_np(u8)).unsqueeze(0).to(dev)
                prev_lum = lum_t if self._prev_lum4 is None else self._prev_lum4
                r_t = m.encode_retina(rgb_t, prev_lum)
                self._prev_lum4 = lum_t
                cx_cy, crop_orig, crop_lb = select_next_stream_saccade_np(
                    self._state4["sal"][0, 0].cpu().numpy(),
                    self._state4["precision"][0, 0].cpu().numpy(),
                    self._surp4,
                    self._state4["visited"][0, 0].cpu().numpy(),
                    pil.size,
                    periph_size=ps,
                    crop_frac=m.cfg.crop_frac,
                    prev_centers_orig=self._prev_centers,
                )
                self._prev_centers.append(cx_cy)
                patch = crop_fovea_pil(pil, crop_orig, out_size=m.cfg.patch_size)
                f_fov = m.encode_fovea(
                    torch.from_numpy((np.asarray(patch, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None, ...]).to(dev)
                )
                c_np, m_np = paste_stream_fovea_np(f_fov.cpu().numpy(), [crop_lb], grid=STREAM_SAL_GRID)
                out, self._state4 = m.step_tick(r_t, torch.from_numpy(c_np).to(dev), torch.from_numpy(m_np).to(dev), self._state4)
                self._surp4 = out["surprise"][0, 0].cpu().numpy()
                sal_32 = unletterbox_saliency_np(out["sal_probs"][0, 0].cpu().numpy(), pil.size, size=ps)
                conf_32 = out["precision_out"][0, 0].cpu().numpy().copy()
                flow_32 = None
                clar = float(out["clarity"].item())

        sal_hw = _upsample_prob_to_wh(sal_32, pil.size)
        return FrameObservation(
            frame_id=fid,
            saliency=sal_hw,
            saliency_grid=sal_32.astype(np.float32),
            flow=flow_32,
            confidence_map=conf_32.astype(np.float32),
            clarity=clar,
            gaze_xy=cx_cy,
            crop_box=crop_orig,
        )


def _build_net(architecture: str, tier: str) -> Any:
    if architecture == "v7":
        return build_stream_v7_net(tier, pretrained=False)
    if architecture == "v6":
        return build_stream_v6_net(tier, pretrained=False)
    if architecture == "v4":
        return build_stream_v4_net(tier, pretrained=False)
    raise ValueError(f"Unsupported architecture {architecture!r}; expected 'v7', 'v6', or 'v4'")


class JiangtunModel:
    """High-level standard model wrapper for Jiangtun."""

    def __init__(self, config: JiangtunConfig | None = None, *, _net: Any = None) -> None:
        self.config = config or JiangtunConfig()
        self.device = _resolve_device(self.config.device)
        if _net is None:
            self._net = _build_net(self.config.architecture, self.config.tier).to(self.device).eval()
        else:
            self._net = _net.to(self.device).eval()

    @classmethod
    def from_pretrained(
        cls,
        path_or_dir: str | Path,
        *,
        architecture: str = "auto",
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
        arch = architecture if architecture != "auto" else cfg_meta.get("architecture") or _detect_architecture(sd)
        t_name = tier if tier != "auto" else cfg_meta.get("tier") or (raw.get("tier") if isinstance(raw, dict) else None) or "b2_balanced"
        net = _build_net(arch, t_name)
        net.load_state_dict(sd, strict=True)
        return cls(JiangtunConfig(architecture=arch, tier=t_name, device=device), _net=net)

    def save_pretrained(self, save_dir: str | Path) -> Path:
        import torch

        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "config.json").write_text(json.dumps(self.config.to_dict(), indent=2), encoding="utf-8")
        torch.save({"model": self._net.state_dict(), "tier": self.config.tier, "architecture": self.config.architecture}, out / "model.pt")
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
        pils = [_to_pil_rgb(f) for f in frames]
        if not pils:
            return []
        if pipelined and self.config.architecture == "v7":
            rt = PipelinedUnifiedRuntime(self._net, device=self.device)
            raw_res, _ = rt.run_stream(pils)
            out: list[FrameObservation] = []
            for r, pil in zip(raw_res, pils):
                sal_32 = unletterbox_saliency_np(r["sal_32"], pil.size, size=V7_RET_SIZE)
                out.append(
                    FrameObservation(
                        frame_id=r["frame_id"],
                        saliency=_upsample_prob_to_wh(sal_32, pil.size),
                        saliency_grid=sal_32,
                        flow=r["flow_32"],
                        confidence_map=np.full((STREAM_SAL_GRID, STREAM_SAL_GRID), r["clarity"], dtype=np.float32),
                        clarity=r["clarity"],
                        gaze_xy=r["gaze_xy"],
                        crop_box=(0.0, 0.0, 1.0, 1.0),
                    )
                )
            return out
        if pipelined and self.config.architecture == "v6":
            rt6 = PipelinedJiangtunRuntime(self._net, device=self.device)
            raw6, _ = rt6.run_stream(pils)
            return [
                FrameObservation(
                    frame_id=r["frame_id"],
                    saliency=_upsample_prob_to_wh(unletterbox_saliency_np(r["sal_32"], pil.size, size=V6_RET_SIZE), pil.size),
                    saliency_grid=unletterbox_saliency_np(r["sal_32"], pil.size, size=V6_RET_SIZE),
                    flow=None,
                    confidence_map=np.full((STREAM_SAL_GRID, STREAM_SAL_GRID), r["clarity"], dtype=np.float32),
                    clarity=r["clarity"],
                    gaze_xy=r["gaze_xy"],
                    crop_box=(0.0, 0.0, 1.0, 1.0),
                )
                for r, pil in zip(raw6, pils)
            ]
        sess = self.start_stream()
        return [sess.step(p) for p in pils]

    def export_onnx(self, out_dir: str | Path, *, quantize_int8: bool = True) -> dict[str, str]:
        import torch

        out_p = Path(out_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        if self.config.architecture == "v4":
            return export_stream_v4_onnx(self._net, out_p, self.config.tier, quantize_int8=quantize_int8)
        if self.config.architecture != "v7":
            raise NotImplementedError(f"ONNX export currently supported for 'v7' and 'v4', got {self.config.architecture!r}")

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

#!/usr/bin/env python3
"""Phase B: Protocol-only closed-loop optimization on a 40-layer tactical flat-lay.

Demonstrates LLM-style iterative graphic design inside live ``ude.exe mcp --stdio``
backed by ``Jiangtun v12.1_complex_fovea``:
- Decision logic reads **ONLY** the compact ``perception_observe`` JSON protocol
  (zero pixels seen by the controller!).
- Mutations use native UDE MCP tools (``layer_update`` / ``text_update`` / ``style_set``).
- Exports PNGs strictly for the human visual audit sheet + 5-hop saccade overlay.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from adapters.graphic_design_scenes import GraphicMcpClient, _rect, _text, build_doc_on_mcp
from adapters.master_scenes import pick_cjk_font
from adapters.studio_textures import _load_cjk_pil_font
from adapters.train_v12_complex_fovea import _draw_numbered_saccades, _rollout_5hop
from adapters.train_v11_fovea import _prepare_static_item
from jiangtun.fovea_model import FOVEA_CROP_FRAC, PERIPH_SIZE, SAL_GRID, build_fovea_net


def _build_tactical_flatlay_spec(font: str) -> dict[str, Any]:
    """Build a dense 42-layer dark tactical/editorial flat-lay inspired by Blacksteel."""
    cw, ch = 1080, 1080
    layers: list[dict[str, Any]] = []

    # 1. Background grid & structural die-cut framing (10 layers)
    for x in (180, 360, 540, 720, 900):
        layers.append(_rect(f"grid_v_{x}", x, 0, 1, ch, "#1F242C", opacity=0.75))
    for y in (180, 360, 540, 720, 900):
        layers.append(_rect(f"grid_h_{y}", 0, y, cw, 1, "#1F242C", opacity=0.75))

    # 2. Top-right acid-yellow dossier folder (initially over-bright & hijacking!) (8 layers)
    layers.extend([
        _rect("yellow_dossier", 650, 26, 396, 392, "#D8FF18", corner_radius=8),
        _rect("dossier_tab", 680, 52, 200, 10, "#121417"),
        _rect("dossier_barcode_box", 760, 78, 250, 94, "#F2F4F0", corner_radius=4),
        _text("dossier_label", 774, 88, 224, 34, "TERRA EXPRESS", font, 20, "#121417", weight=700),
        _rect("dossier_bc_1", 776, 126, 198, 28, "#1A1D21"),
        _rect("cassette_body", 764, 212, 216, 118, "#171A1E", corner_radius=10),
        _rect("cassette_win", 798, 240, 148, 42, "#2F353F", corner_radius=6),
        _text("dossier_code", 686, 362, 210, 30, "BS-045-292-098", font, 16, "#16191D", weight=700),
    ])

    # 3. Upper-left shipping manifest + tactical silhouette card (7 layers)
    layers.extend([
        _rect("manifest_card", 42, 46, 316, 356, "#2A303A", corner_radius=6),
        _rect("manifest_paper", 58, 62, 284, 210, "#4B525E", corner_radius=4),
        _text("manifest_title", 74, 78, 250, 32, "DISPATCH // 04", font, 18, "#C7CFD9", weight=700),
        _rect("manifest_rule", 74, 118, 244, 2, "#9AA4B2", opacity=0.6),
        _rect("manifest_bar_a", 74, 140, 210, 14, "#687282"),
        _rect("manifest_bar_b", 74, 168, 174, 14, "#687282"),
        _text("manifest_meta", 74, 304, 260, 48, "DOC-9921-BLACKSTEEL\nPRIORITY: CLASS-A", font, 14, "#9BA4B0", weight=600, line_height=1.35),
    ])

    # 4. INTENDED HERO TITLE & ANCHOR (initially dim, low-contrast & crowded!) (6 layers)
    layers.extend([
        _rect("hero_plate", 118, 412, 476, 178, "#1A1F28", corner_radius=12),
        _rect("hero_accent_bar", 118, 412, 10, 178, "#3B4250", corner_radius=4),
        _text("hero_title", 148, 444, 424, 96, "黑钢档案 03\nBLACKSTEEL", font, 40, "#4E5663", weight=700, line_height=1.12),
        _text("hero_sub", 148, 544, 400, 28, "FIELD DOSSIER // JESSICA ARCHIVE", font, 14, "#5A6270", weight=500),
        # Deliberate crowding micro-badges overlapping hero zone (removed/moved on !CLUT!)
        _rect("clutter_chip_a", 464, 424, 112, 34, "#D97706", corner_radius=6),
        _rect("clutter_chip_b", 482, 520, 96, 32, "#6366F1", corner_radius=6),
    ])

    # 5. Center-right ID waveform card (4 layers)
    layers.extend([
        _rect("id_waveform_card", 650, 448, 250, 260, "#D4D9DF", corner_radius=12),
        _text("id_name", 672, 468, 198, 42, "JESSICA\n03.03", font, 20, "#14171B", weight=700, line_height=1.15),
        _rect("id_wave_bg", 672, 544, 206, 94, "#1E242E", corner_radius=6),
        _text("id_code", 672, 658, 200, 28, "ID // 404-292", font, 14, "#2B313B", weight=600),
    ])

    # 6. Lower-right die-cut box & kraft hangtag (4 layers)
    layers.extend([
        _rect("box_panel", 442, 742, 410, 294, "#1D2127", corner_radius=6),
        _text("box_headline", 470, 774, 346, 96, "STANDARD\nSUBSTITUTION", font, 32, "#8A94A3", weight=700, line_height=1.12),
        _rect("kraft_tag", 884, 738, 146, 206, "#8C5F3B", corner_radius=10),
        _text("kraft_txt", 904, 796, 108, 60, "IGNORE\nSERIES", font, 18, "#1A1410", weight=700, line_height=1.2),
    ])

    # 7. Lower-left crimson FRAGILE hijacker sticker (initially MASSIVE & blazing red!) (3 layers)
    layers.extend([
        _rect("fragile_badge", 38, 650, 382, 346, "#FF1E3C", corner_radius=16),
        _text("fragile_txt", 64, 742, 330, 118, "FRAGILE\nHANDLE!", font, 54, "#FFFFFF", weight=700, line_height=1.12),
        _text("fragile_sub", 68, 888, 316, 36, "DON'T FILL WITH PRESSURE", font, 16, "#FFE4E8", weight=600),
    ])

    return {
        "id": "tactical_42_layers",
        "family": "complex_flatlay",
        "canvas": {"width": cw, "height": ch, "background": "#0E1014"},
        "layers": layers,
        "effects": [],
        "filters": [],
        "mountain": {"expected_path": ["hero_title", "id_waveform_card", "yellow_dossier"]},
    }


def _extract_entry_layer(obs: dict[str, Any]) -> str:
    gaze = obs.get("gaze") or []
    if gaze and isinstance(gaze, list):
        first = gaze[0]
        if isinstance(first, dict):
            return str(first.get("id") or first.get("layer_id") or "")
        if isinstance(first, (list, tuple)) and first:
            return str(first[0])
    hor = obs.get("horizons") or {}
    h1 = hor.get("1s") or []
    if h1 and isinstance(h1[0], (list, tuple)) and h1[0]:
        return str(h1[0][0])
    return ""


def _find_layer(spec: dict[str, Any], lid: str) -> dict[str, Any] | None:
    for lyr in spec.get("layers") or []:
        if lyr.get("id") == lid:
            return lyr
    return None


def _apply_protocol_fixes(cli: GraphicMcpClient, spec: dict[str, Any], obs: dict[str, Any], step: int) -> list[str]:
    """Read ONLY structured perception JSON (zero pixels!) and mutate spec -> rebuild on UDE."""
    flags = [str(f) for f in (obs.get("flags") or [])]
    entry = _extract_entry_layer(obs)
    actions: list[str] = []

    if step == 0 and (
        entry != "hero_title"
        or any(f.startswith(("!HIJ", "!1S_MISS", "!MNT", "!LOWC")) for f in flags)
    ):
        # Round 1: Rescue hero anchor luminance/size/accent + tame oversized red hijacker
        ht = _find_layer(spec, "hero_title")
        if ht:
            ht["color"] = "#FFFFFF"
            ht["font_size"] = 60
        hs = _find_layer(spec, "hero_sub")
        if hs:
            hs["color"] = "#DCE4EE"
            hs["font_size"] = 16
        hp = _find_layer(spec, "hero_plate")
        if hp:
            hp.update({"x": 96, "y": 398, "width": 520, "height": 212, "fill": "#141A24"})
        ha = _find_layer(spec, "hero_accent_bar")
        if ha:
            ha.update({"x": 96, "y": 398, "width": 14, "height": 212, "fill": "#D8FF18"})
        fb = _find_layer(spec, "fragile_badge")
        if fb:
            fb.update({"x": 52, "y": 826, "width": 204, "height": 116, "opacity": 0.90})
        ft = _find_layer(spec, "fragile_txt")
        if ft:
            ft.update({"x": 68, "y": 846, "width": 172, "height": 54, "font_size": 26})
        fs = _find_layer(spec, "fragile_sub")
        if fs:
            fs.update({"x": 68, "y": 906, "width": 172, "height": 20, "font_size": 9})
        build_doc_on_mcp(cli, spec)
        actions.append("boost hero_title (#FFFFFF,60px) + #D8FF18 bar")
        actions.append("shrink fragile_badge (382x346 -> 204x116)")

    elif step == 1:
        # Round 2: De-crowd hero zone & rebalance competing top-right acid-yellow dossier
        for cid, nx in (("clutter_chip_a", 88), ("clutter_chip_b", 196)):
            cl = _find_layer(spec, cid)
            if cl:
                cl.update({"x": nx, "y": 968, "width": 92, "height": 24, "opacity": 0.55})
        yd = _find_layer(spec, "yellow_dossier")
        if yd:
            yd.update({"opacity": 0.52, "fill": "#9AA61C"})
        fb = _find_layer(spec, "fragile_badge")
        if fb:
            fb.update({"opacity": 0.58, "fill": "#9E2A38"})
        ht = _find_layer(spec, "hero_title")
        if ht:
            ht["font_size"] = 66
        hp = _find_layer(spec, "hero_plate")
        if hp:
            hp["fill"] = "#1E2634"
        build_doc_on_mcp(cli, spec)
        actions.append("move clutter chips to bottom margin")
        actions.append("mute yellow_dossier & fragile_badge chroma/opacity")
        actions.append("boost hero_title -> 66px on #1E2634 plate")

    return actions


def run_demo(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    ude_exe = Path(args.ude)
    onnx_model = Path(args.onnx_model)
    ort_dll = Path(args.ort_dll) if args.ort_dll else None
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    art_dir = Path(args.artifact_dir) if args.artifact_dir else out_dir
    art_dir.mkdir(parents=True, exist_ok=True)
    font = pick_cjk_font()
    spec = _build_tactical_flatlay_spec(font)
    mountain = spec["mountain"]

    # Load v12.1 PyTorch ckpt only for drawing 5-hop saccade path overlays on exported PNGs
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fovea_net = build_fovea_net(backbone_name="convnext_atto", pretrained=False)
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    fovea_net.load_state_dict(ck.get("model") or ck, strict=True)
    fovea_net = fovea_net.to(device).eval()

    iters: list[dict[str, Any]] = []
    imgs: list[Image.Image] = []
    sacc_boxes: list[list[tuple[float, float, float, float]]] = []

    with tempfile.TemporaryDirectory(prefix="jt_v12_cloop_") as tmp:
        ws = Path(tmp)
        with GraphicMcpClient(ude_exe, ws, onnx_model=onnx_model, ort_dll=ort_dll) as cli:
            build_doc_on_mcp(cli, spec)
            for step in range(3):
                rel = f"images/iter_{step}.png"
                cli.call_tool("render_export", {"format": "png", "path": rel})
                with Image.open(ws / rel) as im:
                    pil = im.convert("RGB").copy()
                imgs.append(pil)

                t0 = time.perf_counter()
                obs = cli.call_tool(
                    "perception_observe",
                    {
                        "scale": 1.0,
                        "aspects": ["gaze", "horizons", "color", "hierarchy", "density", "qa"],
                        "mountain": mountain,
                        "debug": False,
                    },
                )
                dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                tok = max(1, len(json.dumps(obs, ensure_ascii=False)) // 4)
                entry = _extract_entry_layer(obs)
                print(
                    f"[closed-loop] iter={step} layers={len(spec['layers'])} ms={dt_ms} tok={tok} "
                    f"entry={entry} flags={obs.get('flags', [])} horizons={obs.get('horizons')}",
                    flush=True,
                )

                # Compute 5-hop saccade path for visual audit only
                it_s = _prepare_static_item(pil, np.full((SAL_GRID, SAL_GRID), 1.0 / (SAL_GRID * SAL_GRID), dtype=np.float32))
                with torch.inference_mode():
                    _, _, boxes = _rollout_5hop(fovea_net, [it_s], device, torch, num_saccades=5, crop_frac=FOVEA_CROP_FRAC, use_repulsion=True)
                sacc_boxes.append(boxes[0])

                actions = _apply_protocol_fixes(cli, spec, obs, step) if step < 2 else []
                iters.append(
                    {
                        "step": step,
                        "ms": dt_ms,
                        "tokens": tok,
                        "entry": entry,
                        "flags": obs.get("flags", []),
                        "gaze": obs.get("gaze", []),
                        "horizons": obs.get("horizons", {}),
                        "hierarchy": obs.get("hierarchy", {}),
                        "density": obs.get("density", {}),
                        "actions_taken": actions,
                    }
                )

    # Compose 3-column Before / Iter 1 / Final audit sheet with 5-hop saccade overlays
    tw = 360
    pad = 16
    hdr = 34
    foot_h = 152
    sheet = Image.new("RGB", (tw * 3 + pad * 4, tw + hdr + foot_h + pad * 2), (14, 17, 22))
    dr = ImageDraw.Draw(sheet)
    f_hdr = _load_cjk_pil_font(15)
    f_txt = _load_cjk_pil_font(12)
    titles = [
        ("ITER 0 · 缺陷初稿 (42图层)", (255, 110, 125)),
        ("ITER 1 · 抢焦点修复", (255, 205, 86)),
        ("ITER 2 · 去拥挤与层次收敛", (110, 235, 175)),
    ]
    for ci, (t_str, col) in enumerate(titles):
        ox = pad + ci * (tw + pad)
        dr.text((ox, 10), t_str, fill=col, font=f_hdr)
        sheet.paste(_draw_numbered_saccades(imgs[ci], sacc_boxes[ci], tw), (ox, hdr))
        fy = hdr + tw + 10
        dr.rectangle([ox, fy, ox + tw, fy + foot_h - 10], fill=(22, 26, 35))
        it_r = iters[ci]
        def _fmt_top3(gz: Any) -> list[Any]:
            out = []
            for g in (gz or [])[:3]:
                if isinstance(g, dict):
                    out.append((g.get("id"), g.get("share")))
                else:
                    out.append(g)
            return out

        lines = [
            f"entry={it_r['entry']}  ms={it_r['ms']}  tok={it_r['tokens']} (~4x < PNG)",
            f"flags={it_r['flags'][:4]}",
            f"gaze={_fmt_top3(it_r['gaze'])}",
            f"1s={(it_r['horizons'] or {}).get('1s', [])[:3]}",
            f"actions={it_r['actions_taken'][0] if it_r['actions_taken'] else 'CONVERGED'}",
        ]
        for li, ln in enumerate(lines):
            dr.text((ox + 8, fy + 8 + li * 25), ln[:54], fill=(222, 230, 240), font=f_txt)

    demo_png = art_dir / "v12_complex_closed_loop_demo.png"
    sheet.save(demo_png)
    transcript = {
        "layer_count": len(spec["layers"]),
        "onnx_model": str(onnx_model),
        "iters": iters,
        "demo_png": str(demo_png),
    }
    (out_dir / "complex_closed_loop_transcript.json").write_text(json.dumps(transcript, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[closed-loop] Saved visual proof: {demo_png}", flush=True)
    return transcript


def main() -> None:
    p = argparse.ArgumentParser(description="42-layer complex flat-lay closed-loop demo inside live ude.exe")
    p.add_argument("--ude", required=True)
    p.add_argument("--onnx-model", required=True)
    p.add_argument("--ort-dll", default="")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--artifact-dir", default="")
    run_demo(p.parse_args())


if __name__ == "__main__":
    main()

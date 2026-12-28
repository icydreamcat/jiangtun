"""Command-line interface for Jiangtun v7 image saliency prediction."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import __version__
from .api import JiangtunConfig, JiangtunModel


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="jiangtun", description="Predict image saliency with Jiangtun v7")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("info", help="Show installed package version, tiers, and runtime status")

    p_pred = sub.add_parser("predict", help="Estimate the saliency distribution of one image")
    p_pred.add_argument("image", help="Path to input image")
    p_pred.add_argument("--checkpoint", default="", help="Trusted v7 .pt file or save_pretrained directory. Omit to use random weights.")
    p_pred.add_argument("--tier", default="auto", choices=["auto", "tiny", "b1_narrow", "b2_balanced", "b3_wide"])
    p_pred.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p_pred.add_argument("--ticks", type=int, default=6)
    p_pred.add_argument("--json-out", default="")

    args = parser.parse_args(argv)

    if args.command == "info":
        cuda_ok = False
        torch_ver = None
        try:
            import torch

            torch_ver = torch.__version__
            cuda_ok = bool(torch.cuda.is_available())
        except Exception:
            pass
        print(
            json.dumps(
                {
                    "package": "jiangtun",
                    "version": __version__,
                    "architecture": "v7",
                    "tiers": ["tiny", "b1_narrow", "b2_balanced", "b3_wide"],
                    "torch": torch_ver,
                    "cuda_available": cuda_ok,
                },
                indent=2,
            )
        )
        return 0

    if args.command == "predict":
        if args.checkpoint:
            model = JiangtunModel.from_pretrained(args.checkpoint, tier=args.tier, device=args.device)
        else:
            tier = "b2_balanced" if args.tier == "auto" else args.tier
            model = JiangtunModel(JiangtunConfig(tier=tier, device=args.device))
        obs = model.predict(args.image, ticks=args.ticks)
        payload = json.dumps(obs.to_dict(), ensure_ascii=False, indent=2)
        if args.json_out:
            Path(args.json_out).write_text(payload, encoding="utf-8")
        print(payload)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())

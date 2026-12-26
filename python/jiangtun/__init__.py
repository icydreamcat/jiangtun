"""Jiangtun-Net pure-NumPy helpers and lazy-PyTorch curriculum training API."""

from .train import (
    DRIVER_TO_IDX,
    IDX_TO_DRIVER,
    build_arg_parser,
    build_model,
    driver_disentanglement_loss,
    evaluate_onnx,
    evaluate_predictions_batch,
    group_pairs,
    kl_cc_loss,
    load_jsonl,
    noise_invariance_kl_loss,
    pairwise_region_ranking_loss,
    pool_region_scores,
    rasterize_targets,
)

__all__ = [
    "DRIVER_TO_IDX",
    "IDX_TO_DRIVER",
    "build_arg_parser",
    "build_model",
    "driver_disentanglement_loss",
    "evaluate_onnx",
    "evaluate_predictions_batch",
    "group_pairs",
    "kl_cc_loss",
    "load_jsonl",
    "noise_invariance_kl_loss",
    "pairwise_region_ranking_loss",
    "pool_region_scores",
    "rasterize_targets",
]

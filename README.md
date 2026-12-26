# jiangtun

Standalone visual perception crate and progressive curriculum trainer implementing **JIANGTUN v1**.

## Layout

- `src/lib.rs` — Engine-agnostic Rust crate (`jiangtun` v0.1.0) containing the `JIANGTUN v1` data model, L0–L3 `ObservationStore` state machine, aspect slicing, Mountain alignment, calibrated `classical-v0` saliency backend, and optional `--features onnx` inference backend. Zero dependency on UDE internals.
- `python/jiangtun/` — Pure-NumPy dataset/evaluation helpers and lazy-PyTorch progressive curriculum trainer (`train.py`) supporting `--stage notan|color|real` with KL/CC metrics and ONNX export.
- `adapters/ude_synth.py` — Stdlib-only synthetic scene generator (`--stage all|notan|color|layout`, including `poster_typography` with `text_add` / `effect_add`) and optional `ude mcp --stdio` evaluation harness.
- `adapters/heatmap_dataset.py` — Converter from `(images_dir, maps_dir)` human eye-tracking / importance heatmap datasets (Imp1k, SALICON, MIT1003, or optional `--hf-dataset`) to Stage 3 `train.jsonl` / `val.jsonl`.
- `tests/` — Unit tests for the Python trainer helpers, synthetic generator, and heatmap dataset adapter.
- `docs/protocol-v1.md` — Active `JIANGTUN v1` observation protocol specification.

## JIANGTUN v1 ONNX I/O Contract

Input:
- `rgb`: `float32[batch, 3, 256, 256]` in `[0, 1]` (NCHW)

Outputs:
- `sal_probs`: `float32[batch, 1, 32, 32]` normalized spatial attention distribution
- `driver_maps`: `float32[batch, 4, 32, 32]` non-negative driver maps ordered `[L, C, K, M]`
- `dens_pred`: `float32[batch, 2]` normalized `[info_density, clutter]` proxy

## Stage 3 & Layout Commands

```powershell
# Generate layout poster typography specs (uses text_add & optional effect_add)
python adapters/ude_synth.py --stage layout --count 24 --out out/layout --dry-run

# Convert Imp1k / SALICON / custom (images_dir, maps_dir) heatmaps to Stage 3 JSONL
python adapters/heatmap_dataset.py --images-dir data/images --maps-dir data/maps --out out/real --val-ratio 0.15

# Or pull from HuggingFace (requires optional `pip install datasets pillow`)
python adapters/heatmap_dataset.py --hf-dataset TPagent/salicon --limit 500 --out out/salicon

# Stage 3 training with replay mixing
python python/jiangtun/train.py --stage real --train-jsonl out/real/train.jsonl --val-jsonl out/real/val.jsonl --replay-jsonl out/color/train.jsonl --export-onnx
```

## Consuming from UDE

Mount this repository as a Git submodule at `deps/jiangtun` and depend on it from Cargo via a relative path dependency:

```toml
[dependencies]
jiangtun = { path = "../../deps/jiangtun" }
# Or enable the optional ONNX runtime backend:
# jiangtun = { path = "../../deps/jiangtun", features = ["onnx"] }
```

## Verification

```powershell
# Rust crate (default classical-v0 or with optional ONNX feature)
cargo test
cargo test --features onnx

# Python pure-NumPy, synthetic adapter & heatmap adapter tests
python -m unittest discover -s tests -v
```

For training and ONNX export, install optional Python dependencies from `requirements.txt`.

## License

Dual-licensed under `MIT OR Apache-2.0`. See [LICENSE-MIT](LICENSE-MIT) and [LICENSE-APACHE](LICENSE-APACHE).

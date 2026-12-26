# jiangtun

Standalone visual perception crate and progressive curriculum trainer implementing **JIANGTUN v1**.

## Layout

- `src/lib.rs` — Engine-agnostic Rust crate (`jiangtun` v0.1.0) containing the `JIANGTUN v1` data model, L0–L3 `ObservationStore` state machine, aspect slicing, Mountain alignment, and calibrated `classical-v0` saliency backend. Zero dependency on UDE internals.
- `python/jiangtun/` — Pure-NumPy dataset/evaluation helpers and lazy-PyTorch progressive curriculum trainer (`train.py`) with ONNX export.
- `adapters/ude_synth.py` — Stdlib-only synthetic scene generator and optional `ude mcp --stdio` evaluation harness.
- `tests/` — Unit tests for the Python trainer helpers and synthetic generator.
- `docs/protocol-v1.md` — Active `JIANGTUN v1` observation protocol specification.

## JIANGTUN v1 ONNX I/O Contract

Input:
- `rgb`: `float32[batch, 3, 256, 256]` in `[0, 1]` (NCHW)

Outputs:
- `sal_probs`: `float32[batch, 1, 32, 32]` normalized spatial attention distribution
- `driver_maps`: `float32[batch, 4, 32, 32]` non-negative driver maps ordered `[L, C, K, M]`
- `dens_pred`: `float32[batch, 2]` normalized `[info_density, clutter]` proxy

## Consuming from UDE

Mount this repository as a Git submodule at `deps/jiangtun` and depend on it from Cargo via a relative path dependency:

```toml
[dependencies]
jiangtun = { path = "../../deps/jiangtun" }
```

## Verification

```powershell
# Rust crate
cargo test

# Python pure-NumPy & synthetic adapter tests
python -m unittest discover -s tests -v
```

For training and ONNX export, install optional Python dependencies from `requirements.txt`.

## License

Dual-licensed under `MIT OR Apache-2.0`. See [LICENSE-MIT](LICENSE-MIT) and [LICENSE-APACHE](LICENSE-APACHE).

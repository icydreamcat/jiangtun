# jiangtun (`v0.2.0` · v7 Unified Spatiotemporal Field)

**江豚（Jiangtun v7）** 是一个超轻量仿生统一时空场视觉感知模型包（`~3.6M` 参数、CPU 单帧 `~26 ms`），同时提供：

1. **纯净 `v7` 标准 Python 模型包与 CLI**（零手写物理规则、单一持久隐场 `h_t`、双线程眼脑流水线）；
2. **独立 Rust 引擎无关感知 Crate**（`JIANGTUN v1` 协议、L0–L3 状态机、可选 `--features onnx` 后端）。

完整架构设计、演进对比与学术参考来源见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)。历史版本（`v2/v4/v5/v6`）保留在 Git 提交历史中。

---

## 安装

```powershell
# 最小安装（纯 NumPy / Pillow）
pip install -e .

# 标准推理（PyTorch + timm）
pip install -e ".[inference]"

# 完整安装（含 ONNX 导出与 ONNX Runtime）
pip install -e ".[train]"
```

---

## 标准 Python 调用方式

### 1. 静态图多步凝视预测

```python
from jiangtun import JiangtunModel

# 支持标准模型目录（config.json + model.pt）或裸 .pt 权重
model = JiangtunModel.from_pretrained("path/to/best_v7_unified.pt", device="auto")

obs = model.predict("poster.png", ticks=6)
sal_hw = obs.saliency          # [H, W] 归一化显著性概率图
flow = obs.flow                # [2, 32, 32] 统一方向趋势场 (vx, vy)
clarity = obs.clarity          # float 置信/清晰度
print(obs.to_dict(top_k=5))    # 紧凑 JSON 摘要（含 gaze_path 与 top_hotspots）
```

### 2. 连续流式 / 实时视频

```python
session = model.start_stream()
for frame in video_frames:
    res = session.step(frame)
    print(res.frame_id, res.gaze_xy, res.clarity, res.top_hotspots(3))

# 双线程眼脑流水线（零共享可变内存）
results = model.predict_video(video_frames, pipelined=True)
```

### 3. 保存标准模型目录与导出 ONNX

```python
model.save_pretrained("exports/jiangtun-v7")
onnx_paths = model.export_onnx("exports/v7_onnx", quantize_int8=True)
```

### 4. CLI 命令行

```powershell
jiangtun info
jiangtun predict poster.png --checkpoint path/to/best_v7_unified.pt --ticks 6 --json-out obs.json
```

---

## Rust Crate 使用

```toml
[dependencies]
jiangtun = { path = "../../deps/jiangtun" }
# 开启 ONNX Runtime 后端:
# jiangtun = { path = "../../deps/jiangtun", features = ["onnx"] }
```

---

## 验证

```powershell
python -m unittest discover -s tests -v
cargo test --features onnx
```

## License

Dual-licensed under `MIT OR Apache-2.0`. See [LICENSE-MIT](LICENSE-MIT) and [LICENSE-APACHE](LICENSE-APACHE).

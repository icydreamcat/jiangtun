# jiangtun

**江豚（Jiangtun）** 是一个超轻量仿生视觉感知模型包（`~3.6M` 参数、FP32 权重 `~14 MB` / INT8 `~3.8 MB`、CPU 单帧 `~26 ms`），采用统一时空场架构（单一持久隐场 `h_t` + 独立眼/脑流水线），同时支持静态图片多步凝视与连续视频流实时感知。

> **本体与后处理边界**：江豚神经网络本体只负责「吃进像素帧 `RGB_t` → 演化隐场 `h_t` → 输出 `32×32` 原生场张量（注意力分布、方向趋势、置信度、下一注视点）」。原图尺寸插值放大、`render_heatmap()` 彩色热力图叠加，以及 UDE 引擎里的图层百分比/告警转译，均为**确定性的外部机械后处理壳**，不属于神经网络本体。

更多架构原理与学术参考文献见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)。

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

## 输入与输出

### 支持的输入类型

`predict()`、`stream.step()` 与 `predict_video()` 统一接受以下任意输入：

- 图片路径：`str` 或 `pathlib.Path`
- PIL 图像：`PIL.Image.Image`（自动转为 RGB）
- NumPy 数组：`np.ndarray`（灰度 `HW` 或彩色 `HWC`；`uint8 [0, 255]` 或 `float32 [0, 1]`）

任意长宽比都会自动做等比 letterbox 缩放，无需手动裁切。

### 输出对象与字段说明

- **静态图** `model.predict(image, ticks=6)` 返回 `ImageObservation`：
  - `final`: 最后一步的 `FrameObservation`
  - `trajectory`: 全部 `ticks` 步的 `list[FrameObservation]`
  - `gaze_path`: 每一步的注视中心轨迹 `list[tuple[float, float]]`
  - 快捷属性：`saliency`、`flow`、`confidence_map`、`clarity`、`render_heatmap(image)`、`to_dict(top_k=5)`
- **视频 / 流式** `session.step(frame)` 与 `model.predict_video(frames)` 返回逐帧 `FrameObservation`：

| 字段 / 方法 | 类型与形状 | 数值范围 | 含义 |
| :--- | :--- | :--- | :--- |
| `frame_id` | `int` | `0, 1, 2, ...` | 当前帧 / 时间步序号 |
| `saliency` | `np.ndarray [H, W]` | 非负，总和 `= 1.0` | 还原至原图尺寸的归一化显著性概率图（后处理插值） |
| `saliency_grid` | `np.ndarray [32, 32]` | 非负，总和 `= 1.0` | 模型原生输出的 `32×32` 注意力分布网格 |
| `flow` | `np.ndarray [2, 32, 32]` | `[-1.0, 1.0]` | 统一方向趋势场 `(vx, vy)`（静态为视觉动线势能，动态为运动趋势） |
| `confidence_map` | `np.ndarray [32, 32]` | `[0.0, 1.0]` | 表征置信 / 带宽分布图 |
| `clarity` | `float` | `[0.0, 1.0]` | 全局平均清晰度（`confidence_map.mean()`） |
| `gaze_xy` | `tuple[float, float]` | `[0.0, 1.0]` | 本步黄斑中心归一化坐标 `(x, y)` |
| `crop_box` | `tuple[float, float, float, float]` | `[0.0, 1.0]` | 本步黄斑高精裁剪框 `(x0, y0, x1, y1)` |
| `top_hotspots(k=5)` | `list[dict]` | — | 返回权重最高的前 `k` 个热点坐标与占比 |
| `render_heatmap(image, alpha=0.55)` | `PIL.Image.Image` | RGB | 可选机械后处理：将热力图叠回原图用于可视化 |
| `to_dict(top_k=5)` | `dict` | JSON 可序列化 | 紧凑摘要字典 |

### `to_dict()` JSON 返回样例

```json
{
  "ticks": 6,
  "final": {
    "frame_id": 5,
    "clarity": 0.1173,
    "gaze_xy": [0.4844, 0.4219],
    "crop_box": [0.3544, 0.2486, 0.6144, 0.5952],
    "mean_flow": [0.0214, -0.0138],
    "top_hotspots": [
      { "x": 0.4844, "y": 0.4219, "weight": 0.004215 },
      { "x": 0.2344, "y": 0.2344, "weight": 0.003108 }
    ]
  },
  "gaze_path": [[0.5, 0.45], [0.23, 0.23], [0.48, 0.42]],
  "clarity_curve": [0.0412, 0.0584, 0.0731, 0.0894, 0.1042, 0.1173]
}
```

---

## 资源占用与生命周期（会不会持续占用？）

- **不会后台偷跑**：`predict()` 与 `stream.step()` 均为**同步按需执行**，不创建任何常驻后台守护线程，调用返回即停止占用 CPU/GPU。
- **流水线线程随用随退**：`predict_video(frames, pipelined=True)` 仅在本次调用期间临时启动 2 条线程（Eye / Brain，零共享可变内存），处理完所有帧后立即 `join()` 退出并释放线程。
- **内存 / 显存恒定 `O(1)`**：
  - 模型权重常驻约 `~14 MB` FP32（INT8 ONNX 约 `~3.8 MB`）；
  - 每个 `JiangtunStreamSession` 仅维护唯一隐场状态 `h_t`（`[1, 64, 32, 32]`，约 `256 KB`）和一份只读反馈快照（约 `20 KB`）；
  - 推理期不保留梯度与计算图，**连续处理任意长度视频的内存占用恒定不增长**；调用 `session.reset()` 清空记忆，释放对象即可完全回收。
- **算力消耗**：仅在调用方主动循环喂帧时消耗算力（CPU 单帧约 `26 ms`，例如 `10 fps` 约占单核 `26%`；GPU 上为毫秒级）。

---

## 标准调用示例

### 1. 静态图片预测与热力图可视化

```python
from jiangtun import JiangtunModel

# 支持标准模型目录（config.json + model.pt）或裸 .pt 权重
model = JiangtunModel.from_pretrained("path/to/best_v7_unified.pt", device="auto")

obs = model.predict("poster.png", ticks=6)
sal_hw = obs.saliency          # [H, W] 归一化显著性概率图
flow = obs.flow                # [2, 32, 32] 统一方向趋势场 (vx, vy)
clarity = obs.clarity          # float 全局清晰度
print(obs.to_dict(top_k=5))

# 可选：生成彩色热力图叠加预览
obs.render_heatmap("poster.png", alpha=0.55).save("poster_heatmap.png")
```

### 2. 连续流式 / 视频预测

```python
session = model.start_stream()
for frame in video_frames:
    res = session.step(frame)
    print(res.frame_id, res.gaze_xy, res.clarity, res.top_hotspots(3))
session.reset()  # 切换独立视频时清空记忆

# 或一次性使用双线程眼脑流水线
results = model.predict_video(video_frames, pipelined=True)
```

### 3. 保存标准模型目录与导出 ONNX

```python
model.save_pretrained("exports/jiangtun")              # 写入 config.json + model.pt
onnx_paths = model.export_onnx("exports/onnx", quantize_int8=True)
```

### 4. 命令行 CLI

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

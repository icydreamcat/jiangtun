# 江豚（Jiangtun）

江豚用于研究静态图像与连续帧中的视觉显著性。给定一幅图像或一组已解码的帧，Python 模型在每一步选择一个局部区域，将局部特征与全局特征合并，并更新显著性分布。研究者可以据此分析重复观察、局部修改或场景切换前后的预测变化。

本仓库维护两套接口，版本号分别对应软件包、模型架构与观察协议。

| 实现 | 版本 | 输入与输出 |
| --- | --- | --- |
| [Python 模型](python/jiangtun/api.py) | 软件包 0.2.0，架构 v7 | 输入图像，输出显著性分布、采样位置、方向场和置信度图 |
| [Rust 库](src/lib.rs) | crate 0.1.0，协议 v1 | 输入 RGBA 帧、画布及图层信息，输出区域权重、预测浏览顺序和跨版本差量 |

[模型架构与实验结果](docs/ARCHITECTURE.md)说明训练目标、历史对照与证据局限。[观察协议](docs/protocol-v1.md)定义 Rust 端的字段、状态转换与缓存行为。

## 安装与首次运行

在仓库根目录使用 Python 3.11 或更高版本。基础安装仅包含 NumPy 和 Pillow。运行模型需安装 `inference` 依赖，训练、ONNX 导出与完整测试可使用 `train` 依赖。

```sh
python -m pip install -e ".[inference]"
jiangtun info
```

仓库不包含训练权重。下面的示例使用合成图像和随机初始化的 `tiny` 模型，检查输出形状与归一化。其数值仅用于验证接口。

```python
import numpy as np
from PIL import Image, ImageDraw
from jiangtun import JiangtunConfig, JiangtunModel

image = Image.new("RGB", (320, 240), "black")
ImageDraw.Draw(image).rectangle((80, 60, 150, 140), fill="white")
model = JiangtunModel(JiangtunConfig(tier="tiny", device="cpu"))
obs = model.predict(image, ticks=3)
assert obs.saliency.shape == (240, 320)
assert np.isclose(obs.saliency.sum(), 1.0)
assert len(obs.trajectory) == len(obs.gaze_path) == 3
```

## 使用训练权重

准备来源可信的 v7 检查点 `model.pt` 和输入图像 `poster.png`。以下 Python 和命令行示例均对同一幅图像迭代六次。`ticks` 是更新次数，最小值为 1，与物理时间没有固定换算关系。

```python
import json
from jiangtun import JiangtunModel

model = JiangtunModel.from_pretrained("model.pt", device="cpu")
obs = model.predict("poster.png", ticks=6)
print(json.dumps(obs.to_dict(top_k=5), ensure_ascii=False, indent=2))
obs.render_heatmap("poster.png", alpha=0.55).save("heatmap.png")
```

```sh
jiangtun predict poster.png --checkpoint model.pt --device cpu --ticks 6 --json-out obs.json
```

省略 `--checkpoint` 或直接调用 `JiangtunModel()` 会随机初始化模型。`device="auto"` 优先使用 CUDA，无法使用时选择 CPU。

`from_pretrained` 接受单个 `.pt` 文件，也可读取 `save_pretrained` 生成的目录。目录内优先读取 `model.pt`，若缺失则按文件名排序读取首个 `.pt` 文件。可选规格为 `tiny`、`b1_narrow`、`b2_balanced` 和 `b3_wide`。模型规格依次取自显式 `tier` 参数、`config.json`、检查点元数据，最后回退到 `b2_balanced`。加载时严格匹配参数名称和形状。

## 输入与输出

输入可以是路径、Pillow 图像或 NumPy 数组。路径和 Pillow 图像会转换为 RGB。数组可使用 `H × W` 灰度或 `H × W × 3` RGB 格式，建议使用 `uint8` 或取值在 [0, 1] 内的浮点数。`H` 和 `W` 分别表示原图高度和宽度。

`predict` 每次新建会话，返回 `ImageObservation`。其中 `trajectory` 保存各步的 `FrameObservation`，`final` 指向最后一步，`gaze_path` 按时间顺序记录采样点。`obs.saliency` 等便捷属性读取最后一步的结果。

| `FrameObservation` 字段 | 形状或取值 | 顺序推理中的含义 |
| --- | --- | --- |
| `frame_id` | 从 0 开始的整数 | 会话内的更新序号 |
| `saliency_grid` | 32 × 32 | 去除输入填充后，在原图范围内重新归一化的显著性分布 |
| `saliency` | H × W | 经双线性插值和归一化后的显著性分布，所有像素之和为 1 |
| `gaze_xy` | (x, y) | 当前步在原图中选择的采样点，坐标归一化到 [0, 1] |
| `crop_box` | (x₀, y₀, x₁, y₁) | 原图中的归一化裁剪框。靠近边界时裁剪框会平移，其中心可能偏离采样点 |
| `flow` | 2 × 32 × 32 | 水平和垂直方向的预测值，各分量在 [−1, 1] 内，未经像素位移或速度标定 |
| `confidence_map` | 32 × 32 | 置信度分支经 sigmoid 映射得到的数值 |
| `clarity` | [0, 1] 内的标量 | `confidence_map` 的空间均值，不能直接解释为光学清晰度或预测正确率 |

`flow` 和 `confidence_map` 保留填充后的模型坐标。对非正方形图像进行逐点比较前，需要将它们与 `saliency_grid` 对齐。模型采样点和显著性权重均为预测量，不能代替实测眼动数据。

`obs.final.top_hotspots(k)` 按权重选取网格单元，返回中心坐标与权重，相邻单元可能属于同一物体。`obs.to_dict()` 返回 `ticks`、`final`、`gaze_path` 和 `clarity_curve`，其中 `final` 包括平均方向与高权重单元，省略完整数组。热力图按单幅图像的最大值调整色阶，跨图比较应使用原始数值。

## 连续帧与会话状态

长序列宜逐帧调用 `step`。下例沿用已加载的 `model`，输入为按时间排序的帧。

```python
session = model.start_stream()
for frame in ["frame_001.png", "frame_002.png"]:
    result = session.step(frame)
    print(result.frame_id, result.gaze_xy, result.clarity)
session.reset()
```

`reset()` 清空递归状态和反馈，帧序号从 0 重新开始。固定模型规格下，会话保存的状态大小与序列长度无关。调用方保留的历史结果会额外占用内存。

`predict_video(frames, pipelined=False)` 接受已解码帧的可迭代对象，先转换全部输入，再返回结果列表。两种模式的内存占用均随帧数增长。启用 `pipelined=True` 后，两个线程可能读取不同时间步的反馈，且当前实现用 `clarity` 填充整幅 `confidence_map`，将 `crop_box` 固定为 `(0, 0, 1, 1)`。分析局部置信度或裁剪轨迹时请使用顺序模式。

## 保存与 ONNX 导出

```sh
python -m pip install -e ".[train]"
```

导出操作会把网络移到 CPU。以下示例使用独立实例，避免改变现有推理会话的设备。

```python
from jiangtun import JiangtunModel

export_model = JiangtunModel.from_pretrained("model.pt", device="cpu")
export_model.save_pretrained("exports/jiangtun")
paths = export_model.export_onnx("exports/onnx", quantize_int8=False)
print(paths)
```

导出结果包含 `eye`、`fovea`、`field` 三个计算图（opset 17）。宿主程序负责裁剪、特征回填、状态传递及输出映射。启用 `quantize_int8=True` 时，量化失败可能不会抛出异常，应检查返回字典中各个 `*_int8` 键及对应文件。Rust 后端使用不同的模型接口，无法直接加载这组三图。

## Rust 集成与验证

Rust 库要求 Rust 1.99 或更高版本。若调用方与本仓库位于同一父目录，可在调用方的 `Cargo.toml` 中声明路径依赖。需要动态加载 ONNX Runtime 时再启用 `onnx` 特性。

```toml
[dependencies]
jiangtun = { path = "../jiangtun" }
```

在仓库根目录安装 `train` 依赖后运行以下检查。

```sh
python -m unittest discover -s tests -v
cargo test
cargo test --features onnx
```

训练脚本和可选权重测试通过 `JIANGTUN_RUNS_DIR` 定位外部数据，默认使用相对于仓库根目录的 `../output/research/jiangtun-runs`。缺少对应检查点时，Python 测试会跳过相关用例。Rust 的实时 ONNX 测试另需配置运行库与兼容模型，详见[观察协议](docs/protocol-v1.md)。

## 许可

代码采用 [MIT](LICENSE-MIT) 或 [Apache-2.0](LICENSE-APACHE) 许可。

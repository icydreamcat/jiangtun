# JIANGTUN v1 观察协议

本协议定义 Rust 库如何将渲染帧和图层信息转换为区域级观察结果，并在文档修订之间记录差量。对应实现为 [`src/lib.rs`](../src/lib.rs)，`PERCEPTION_SCHEMA_VERSION` 为 1。Python v7 返回的 `FrameObservation` 使用[另一套字段](../README.md)。

## 1. 观察过程

1. 调用方构造 `PerceptionInput`，提供画布规格、投影后的图层边界、文档修订号、RGBA 像素及帧尺寸。可选的 `MountainExpectation` 表示预期的区域浏览顺序。
2. `PerceptionPort::observe` 生成 `PerceptionSnapshot`，记录区域权重、预测浏览顺序及相关统计量。默认的 `ClassicalPerceptionBackend` 使用亮度、色度和结构信息。预测顺序是模型对区域的排序，不能当作受试者的眼动记录。
3. `ObservationStore::record_and_decide` 比较相邻快照，结合请求模式与严重质量问题数量确定观察级别。`doc_revision` 由调用方提供，`obs_version` 由观察存储分配。
4. `format_aspect_payload` 根据请求字段生成紧凑 JSON。完整快照、级别决策和紧凑 JSON 是三种不同的数据结构。

以下示例在连续两次输入相同的情况下验证自动模式的级别变化。两次均写入快照，未使用缓存。

```rust
use jiangtun::{
    CanvasSpec, ClassicalPerceptionBackend, ObservationStore, PerceptionInput,
    PerceptionPort, format_aspect_payload, parse_aspects,
};

fn main() -> jiangtun::Result<()> {
    let rgba = [16, 16, 16, 255].repeat(64 * 64);
    let input = PerceptionInput {
        canvas: CanvasSpec { width: 64, height: 64, background: "#101010".into() },
        layers: &[],
        doc_revision: 1,
        rgba: &rgba,
        width: 64,
        height: 64,
        mountain: None,
    };
    let mut store = ObservationStore::new();
    let aspects = parse_aspects(None)?;
    for level in ["L2", "L0"] {
        let snapshot = ClassicalPerceptionBackend.observe(&input)?;
        let decision = store.record_and_decide(snapshot, "auto", 0)?;
        assert_eq!(decision.level, level);
        let snapshot = store.latest().unwrap();
        println!("{}", format_aspect_payload(&decision, snapshot, &aspects, None, false));
    }
    Ok(())
}
```

## 2. 观察级别与优先级

`mode` 接受 `auto`、`l1`、`l2`、`l3`。实现按下表从上至下判断，采用第一条满足的规则。表中的 `snapshot` 和 `delta` 指 `ObservationDecision` 内部字段。

| 级别 | 判定条件 | 决策内容 | `wake` |
| --- | --- | --- | --- |
| L3 | 显式请求 `l3`，或自动模式下存在严重质量问题或预期顺序反转 | 首次观察携带快照，已有历史时携带差量，可附 `roi_hint` | `true` |
| L2 | 首次观察、显式请求 `l2`、已累计 5 次 L1，或区域增删数量超过阈值 | 完整快照，重置 L1 计数 | `true` |
| L0 | 自动模式下，区域权重差量为空，无增删，预测浏览顺序及其与预期顺序的对齐结果均未变 | 省略快照和差量 | `false` |
| L1 | 其余情况，包括未触发 L2 的显式 `l1` 请求 | 相对于前一观察版本的差量 | `true` |

- **权重差量。** 对同一标识符的区域计算当前权重减去前次权重，四舍五入到小数点后四位。绝对值至少为 0.015 时计入差量。新增与删除的区域分别记录。
- **区域增删。** 设上一版本的区域数为 `N`。当 `N > 0` 且新增数与删除数之和大于 `floor(0.5 × N)` 时，触发 L2。浏览顺序改变本身不会强制触发 L2。
- **预期顺序反转。** 预测首位与预期首位不一致，且顺序相关系数小于 0，两个条件须同时满足。严重质量问题由调用方传入的 `critical_qa_count > 0` 表示。
- **候选检查区域。** L3 优先选择顺序偏移最大且能匹配到的区域，否则选择权重最高的区域。`roi_hint` 沿用快照的归一化 `[x, y, w, h]`，没有候选区域时为空。

`wake` 供宿主决定是否继续处理。`format_aspect_payload` 不会自动加入 `roi_hint`、原图或图像句柄。宿主应用可在此基础上另行定义图像访问流程。

## 3. 紧凑 JSON

`parse_aspects` 接受字符串或字符串数组，去除首尾空白，按 ASCII 小写归一化并去重。未提供参数、传入 `null` 或空数组时，默认选择 `gaze`。未知名称和非字符串数组元素会返回错误。

公共字段为 `v`（观察版本）、`lvl`（级别）、`wake`（是否建议继续处理）和 `flags`（合并去重后的标记）。L1 另含 `b`（基准观察版本）。下面是两次连续响应的格式示例，数值仅用于说明编码。

```json
[
  {"v":1,"lvl":"L2","wake":true,"flags":[],"gaze":[["title",60,"L"],["button",40,"C"]]},
  {"v":2,"lvl":"L1","wake":true,"b":1,"flags":[],"d":{"title":-3,"button":3},"gaze":["title","button"]}
]
```

### 3.1 区域浏览顺序

当 `debug=false` 时，`gaze` 的数据类型取决于级别。

| 级别 | `gaze` 的表示 |
| --- | --- |
| L0 | 字符串 `"same"` |
| L1 | 当前区域标识符序列。另附 `d`，将区域权重变化乘以 100 后取整，单位为百分点 |
| L2、L3 | 按预测顺序排列的 `[区域标识符, 权重百分数, 主导因素]` 数组 |

经典后端的 `L`、`C`、`K` 分别表示亮度、色度与结构对比。对以 `hotspot-` 开头且有分区信息的标识符，完整行可附加 `@ZONE`。九宫格从上到下依次为 `TL/TC/TR`、`ML/MC/MR`、`BL/BC/BR`。

存在顺序对齐结果时，完整行可附 `mtn`。首位匹配且顺序相关系数至少为 0.99 时，`mtn.ok` 为真。`mtn.miss` 可记录首位差异和偏移最大的区域。L1 只在未达到上述匹配条件时附加该摘要。

`debug=true` 会加入 `debugSnapshot`，并在请求 `gaze` 时输出完整行。调试快照可包含区域边界。其余观察项按请求单独生成，即使级别为 L0 也可以读取。

### 3.2 其他观察项

| 名称 | 字段及含义 |
| --- | --- |
| `color` | `temp` 色温类别、`sat` 饱和度摘要、`dom` 主色与占比、`pop` 突出区域、`clash` 冲突色对 |
| `hierarchy` | `tiers` 权重层级、`sep` 分离程度、`flat` 区分度较低的区域对 |
| `density` | `info` 信息密度、`clutter` 拥挤程度、`crowded` 拥挤区域、`quiet` 低密度分区 |
| `qa` | `ok`、`criticalCount`、`flags` 来自外部质量报告。未提供报告时默认为 `true`、0 和空列表 |
| `motion` | 可用时返回 `status`、`delta`、`whiplash`、`moving`、`unread`、`deadZone`、`saccades`。缺失时返回 `{"status":"static_frame","segs":[]}` |
| `horizons` | `1s`、`3s`、`7s` 分别给出各时间范围内的区域与权重百分数。缺失时返回 `{"status":"unavailable"}` |

### 3.3 诊断标记

| 来源 | 标记及解释 |
| --- | --- |
| 顺序对齐 | `!HIJ:预测>预期` 表示首位不一致。总体首位匹配但 1 秒首位不同且其权重至少为 15% 时，生成 `!1S_MISS:预测>预期` |
| 密度 | `clutter` 至少为 35 时，对最多两个拥挤区域生成 `!CLUT:id` |
| 运动 | `whiplash` 至少为 45 时生成 `!WHIPLASH`。另可报告最多两个 `!UNREAD:id` 及 `!DEAD_ZONE` |
| 外部质量报告 | `!CLIP` 裁切或严重越界、`!OCC` 遮挡、`!LOWC` 文字对比度低、`!TINY` 文字过小、`!EMPTY` 图层几何为空、`!ASSET` 资源缺失 |

顶层 `flags` 合并感知标记与质量标记。`qa.flags` 仅包含质量报告产生的标记。标记数量不等同于触发 L3 的严重问题数量。

## 4. 缓存与历史

每次成功调用 `record_and_decide` 都会分配新版本，包括判定为 L0 的观察。存储保留最近 16 个快照。`diff(from, to)` 优先按观察版本查找，找不到时再按文档修订号查找最近的匹配快照。

调用方可通过 `set_cache_key` 保存最近的 `(doc_revision, mountain_hash)`。`cached_for` 只在这个键匹配时返回最新快照。直接复用缓存不会推进观察版本，响应级别由调用方处理。修改预期顺序后，应使用更新后的 `mountain_hash` 查询。

## 5. 可选 ONNX 后端

启用 `onnx` 特性后，[`OnnxPerceptionBackend`](../src/onnx.rs) 使用 `libloading` 动态加载 ONNX Runtime 的 C API 版本 17。`load` 接受运行库路径和兼容的单文件模型或三图模型目录。三图目录包含 `jiangtun-fovea-periph.onnx`、`jiangtun-fovea-patch.onnx` 和 `jiangtun-fovea-cortex.onnx`。这些输入输出约定与 [Python v7 的 ONNX 图](ARCHITECTURE.md)不同。

运行 `cargo test --features onnx` 时，只有同时配置 `ORT_DYLIB_PATH` 和 `UDE_JIANGTUN_ONNX` 才会执行实际模型加载与推理。前者指向运行库文件，后者指向兼容模型。缺少任一变量时，相关测试会提前返回。

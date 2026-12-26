# JIANGTUN v1 观察协议

> **状态：ACTIVE SPEC**
> 适用范围：`jiangtun` Rust crate、L0–L3 状态升级、方面切片载荷与合成评测基线。

## 1. 静态系统提示图例（5 行）

```text
Driver: L=亮度/尺度  C=色度跳出  K=边缘/结构对比  M=时序运动
Zone:   9宫格 TL|TC|TR|ML|MC|MR|BL|BC|BR（可作 id@ZONE 后缀）
Flags:  !HIJ=山脉路径劫持  !CLUT=过度拥挤  !CLIP=裁切/越界  !OCC=遮挡
        !LOWC=低对比  !TINY=过小元素  !EMPTY=空白/缺失  !ASSET=资产异常
Policy: 按 aspects 切片返回，默认不内联图像；仅在 L3 按需解锁原图/ROI。
```

## 2. Aspect 切片表与紧凑示例

| aspect | 职责 | 紧凑 JSON 示例 |
|---|---|---|
| `gaze` | 预测注视顺序、`weight%` 与主驱动因子 | `{"gaze":[["title@TC",62,"L"],["cta@BR",24,"C"]]}` |
| `color` | 显著色度/对比与灰阶关系摘要 | `{"color":{"temp":"warm","sat":72,"dom":[["#FF3311",60]],"pop":["cta"],"clash":[]}}` |
| `hierarchy` | 层级梯队与山脉路径对齐结果 | `{"hierarchy":{"tiers":[["title"],["cta"]],"sep":61,"flat":[]}}` |
| `density` | 区域拥挤度与留白比例 | `{"density":{"info":34,"clutter":18,"crowded":[],"quiet":["BL","BR","TR"]}}` |
| `qa` | 确定性引擎约束告警（裁切/遮挡/越界） | `{"qa":{"ok":true,"criticalCount":0,"flags":["!HIJ:decor>title"]}}` |
| `motion` | 帧间注意力迁移与时序突出度（v1.5 预留） | `{"motion":{"status":"static_frame","segs":[]}}` |

## 3. L0–L3 状态规则与逐修订缓存复用

| 级别 | 触发条件 | 返回载荷 | 是否唤醒代理 |
|---|---|---|---|
| **L0** | 同一 `(doc_revision, mountain_hash)` 缓存命中，或无显著感知变化 | 仅返回版本与复用标记 | 否 |
| **L1** | 区域权重/位置出现轻微变化且未改变主次顺序 | 仅追加相对 `base_version` 的结构 `delta` | 可选（低优先级） |
| **L2** | 主注视点变化、拓扑大幅变化或首次观察 | 返回按 `aspects` 切片的完整紧凑 JSON | 是 |
| **L3** | 山脉反转、严重 QA 问题或显式 `mode: "l3"` 请求 | 附带可选 `roi_hint` 并升级检查 | 是 |

缓存原则：
- 按 `(doc_revision, mountain_hash)` 复用最近快照；未发生修订时直接命中缓存。
- 历史观察保持前缀稳定，优先追加 L1 差量；周期性 L2 快照防止状态漂移。
- 默认载荷无像素坐标（不包含 `bbox`），仅在 L3 或 `debug=true` 时提供定位信息。

## 4. 统一联合架构与渐进训练路线

### 核心架构原则：Unified Joint Forward, Sliced Readout

亮度、色度、密度/杂乱度与时序运动在**同一套共享感知主干**内联合前向计算，共同塑造单一注意力场（attention field）。暴露的各个 aspects（`gaze` / `color` / `hierarchy` / `density` / `motion`）只是该联合表征上的轻量单向量投影/切片读出，而非彼此割裂、孤立训练的子工具。

### 渐进联合课程（Progressive Joint Curriculum）

1. **Stage 1 — 灰阶 / Notan 注视力学**（`python/jiangtun/train.py --stage notan`）：聚焦尺度、亮度对比、空间层级与高频噪声不变性，建立稳固的 Notan 灰阶注意力底座。
2. **Stage 2 — 解冻并注入色度调制**（`python/jiangtun/train.py --stage color --resume <stage1-best.pt>`）：联合微调主干，配合回放样本学习色度（chroma）如何偏移或劫持 Notan 灰阶注视顺序。
3. **Stage 3 — 注入密度/杂乱度与真实版面**：引入多元素真实版面，联合校准 `color` / `hierarchy` / `density` 切片读出。
4. **Stage 4 — 注入时序运动调制**：接入轻量 ConvGRU 时序模块，补齐 `motion` aspect 与动态镜头注意力迁移预测。

> 经典确定性基线 `classical-v0`（CPU 全局背景对比 + 对立色 + 结构张量显著性）持续作为协议闭环、缓存命中与合成评测的参照锚点。

## 5. 合成评测与训练命令（输出到外部目录）

```powershell
# 仅生成 specs.json，不启动引擎
python adapters/ude_synth.py --dry-run --out <external-out-dir> --count 18

# 连接 ude mcp --stdio 执行渲染、观察与评测
python adapters/ude_synth.py --ude <path-to-ude-exe> --out <external-out-dir> --count 36 --seed 42

# Stage 1 Notan 训练并导出 ONNX
python python/jiangtun/train.py --stage notan --train-jsonl <train.jsonl> --val-jsonl <val.jsonl> --out-dir <runs-dir> --export-onnx
```

> 生成的图片、`specs.json`、`dataset.jsonl`、`eval_summary.json`、`*.pt` 与 `*.onnx` 必须写入仓库外目录或保持被 `.gitignore` 忽略。

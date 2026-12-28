# 江豚（Jiangtun）技术报告：定位、架构演进、统一时空场设计与参考来源

> 版本：`jiangtun v0.2.0`（涵盖 `v12 → v4 → v5 → v6 → v7` 完整演进）
> 仓库：`jiangtun`（Python 标准模型包 + 独立 Rust crate `jiangtun`）

---

## 1. 项目定位与核心作用

**江豚（Jiangtun）** 是一个面向平面设计、交互式画布与实时视频流的**超轻量仿生视觉感知协处理器**，目标是解决当前视觉 AI 管线里的两个极端痛点：

- **大模型 VLM 方案**：参数量动辄几十 B，靠高分辨率切片硬看，Token 开销大、响应慢，不适合在实时编辑循环里高频驻留；
- **传统显著性模型（如 DeepGaze IIE）**：`30M+` 参数、依赖 GPU、单帧静态前向，没有时间记忆、带宽概念和眼动闭环，难以接入创作引擎。

江豚将核心视觉感知压入 **`~3.6M` 参数（FP32 `~14 MB` / INT8 `~3.8 MB`）**、CPU 单帧 **`~26 ms`**，并以两种标准形态交付：

1. **UDE 视觉感知协处理器（Rust + ONNX + MCP 协议）**
   - 经 `perception_observe` 提供 `L0–L3` 分层缓存与无坐标语义切片（`gaze / horizons 1s·3s·7s / color / hierarchy / density / qa` + `!HIJ / !OCC / !CLUT / !CLIP` 告警）；
   - 单次 MCP 感知载荷仅 **`393–593 B（约 123–185 tokens）`**，L3 前不回传位图。
   - 在 Haruka 商业海报三组对照实验中已实测验证能够显著压缩视觉上下文开销并捕获真实视觉劫持（`!HIJ:title-lockup>haruka-hero`）。
2. **独立可安装的标准 Python 模型包（`jiangtun v0.2.0`）**
   - 提供 `JiangtunModel.from_pretrained()`、`predict(image)`、`start_stream().step(frame)`、`predict_video(frames, pipelined=True)`、`export_onnx()` 及 `jiangtun` CLI，支持开箱即用的静态图渐进凝视与连续视频流感知。

---

## 2. 架构演进与 `v7` 统一时空场设计

### 2.1 五代关键演进脉络

| 版本 | 核心范式 | 解决的问题 | 遗留短板 |
| :--- | :--- | :--- | :--- |
| **`v12`** (`fovea_model.py`) | 重外周单帧基模（`convnext_atto + FPN`） | 具备强商业主体与排版显著性定位能力 | `3.4M` 外周 CNN 首帧读穿 ~97% 画面，多步循环增益仅 `Δ+0.0022` |
| **`v4`** (`stream_v4.py`) | 残差先行 · 固定带宽预测编码 | 剥离重外周（仅留 `32 KB` 6ch 视网膜），Blind16 循环精化提升 33×（`Δ+0.0724`） | 先减帧差冲刷再读图；`clarity` 卡死 `~0.017`；局部改图命中慢（`5.42t`） |
| **`v5`** (`stream_v5.py`) | 先感知、后思考（两阶段） | 消除帧差硬冲刷，局部改图惊奇比 `9.65×`、命中率 `100%`，切镜清晰度真实下跌 `-46%` | 选点仍滞后 1 拍；外周 2 层卷积感受野过小 |
| **`v6`** (`stream_v6.py`) | 独立双线程眼脑流水线 + 上丘反射 + B 站真实视频 | `128×128` 多尺度视网膜 + 零延迟反射选点，B 站盲测视频飙至 **`0.8119`**，静态达 **`0.7342`** | 模型前向里堆砌了 6 套硬编码规则（对齐器、冲刷门、切镜门、扫视公式等） |
| **`v7`** (`stream_v7_unified.py`) | **零手写物理规则统一时空场** | 单一持久隐场 `h_t` + 通用神经算子 + 规则退回训练期教师引导；真 GT 运镜四版第一（**`0.6147`**），CPU 再快 **`25.4%`** | 仅训 12 轮，静态上限、`conf_head` 切镜回落与 `flow_head` 趋势方向仍待加轮拉满 |

### 2.2 `v7` 端到端技术架构图

```mermaid
flowchart LR
  IN["连续帧 / 静态图像 RGB_t"] --> EYE

  subgraph EYE["独立 EyeSensor 线程 (零共享可变内存)"]
    RET["MultiScaleSpatialRetina (128x128 4ch [L,RG,BY,Edge] -> d=1,2,4 扩张金字塔 -> r_t 32x32x32)"]
    GAZE["Learned eye_gaze_head (cat[r_t, feedback_map] -> argmax 注视点)"]
    FOV["SharedVisionCore (迁移自 v12 convnext_atto+FPN · 单次 160x160/26% 黄斑)"]
    RET --> GAZE --> FOV
  end

  PKT["不可变快照 UnifiedPerceptPacket (r_t, f_fov_canvas, fov_mask)"]
  EYE --> PKT --> BRAIN

  subgraph BRAIN["独立 UnifiedFieldCore 线程 (单一持久隐场 h_t)"]
    MIX["多尺度空间上下文混合 (h_t-1 扩张卷积 d=1,2,4)"]
    GRU["通用 ConvGRU 场演化 (纯视觉输入 x_t + h_ctx)"]
    ATT["全局场自注意力 (8x8=64 token, 4 heads)"]
    MIX --> GRU --> ATT
    ATT -->|"单一持久状态 h_t [B,64,32,32]"| MIX
  end

  ATT --> O1["sal_probs (注意力势能场)"]
  ATT --> O2["flow_vec (统一方向趋势场 vx,vy)"]
  ATT --> O3["conf_map / clarity (置信与带宽场)"]
  ATT --> O4["next_gaze_probs (原生下一注视策略)"]

  FB["不可变只读反馈 FieldFeedback (5x32x32)"]
  O1 --> FB
  O2 --> FB
  O3 --> FB
  O4 --> FB
  FB -.->|"异步非阻塞反馈"| GAZE
```

### 2.3 三项核心设计原则

1. **规则全面退回训练期教师引导**（前向推理零硬编码物理规则）：
   - 原 `LocalShiftAligner`、`erosion_local`、`global_cut`、`static_blend`、`precision_raw` 容量公式、`w_reflex` 仲裁、NumPy 排斥扫视公式**全部从模型前向移除**；
   - 改为仅在 `adapters/train_v7_unified.py` 中作为教师目标（`static/pan/video flow_gt`、`conf_gt` 容量与切镜重置、`gaze_teacher` 探索引导，随 epoch 从 `eps=0.55` 退火至 `eps=0.00` 纯原生眼动）。
2. **静态设计动线与动态运动趋势统一场**：
   - 静态设计稿的视觉阅读势能（`h1 → h7` 渐变方向）与动态视频/运镜的位移趋势（`(vx, vy)`）共享同一个输出头 `flow_vec` 与同一个隐场 `h_t`。
3. **严格不打断的动态↔静态交替训练**：
   - 每轮固定 `16` 个完整 6-episode 周期（`B站真实视频 → 静态精化 → 真GT运镜 → 局部改图 → B站真实视频 → 急切镜`），每个 episode 完整跑完再切换，评估仅在 epoch 边界执行。

### 2.4 UDE 引擎与 MCP 协议桥接

- **`ude-service/src/perception.rs`**：`extract_perception_layers` 递归计算可见 `Group` 的紧致联合包围盒，保留水生命语义 ID（如 `haruka-hero`、`title-lockup`、`tactical-reading`），跳过全幅背景组。
- **`jiangtun/src/onnx.rs`**：对全幅烘焙底图（`is_media && area >= 92%`）自动切换为前景叠加层 + 未覆盖 `3×3` 九宫格热点（`zone:TL..BR`, 占比 `>= 6%`），杜绝单层 `100%` 假阳性 `!HIJ`。
- **`perception_observe`（MCP）**：维护 L0–L3 状态机，按需返回紧凑切片与告警标记。

---

## 3. 实测基准与客观局限

### 3.1 四模型 × 五套件统一对照（`b2_balanced`，`S2` 为逐帧重算真 GT 运镜）

| 套件 / 指标 | `v4` 残差先行 | `v5` 先感知后思考 | `v6` 双线程流水线 | `v7` 统一场 (12轮) |
| :--- | :---: | :---: | :---: | :---: |
| **S1 静态** `CC@t1 → t10` | `0.6400 → 0.7124` (`+0.0724`) | `0.6544 → 0.6880` (`+0.0336`) | **`0.6824 → 0.7342`** (`+0.0518`) | `0.6331 → 0.6583` (`+0.0252`) |
| **S1 静态** `clarity@t10` | `0.0173` | `0.0854` | `0.1087` | **`0.1173`** |
| **S2 真GT运镜** `mean / min / late` | `0.5819 / 0.4881 / 0.6411` | `0.5630 / 0.4948 / 0.6098` | `0.5868 / 0.5434 / 0.6125` | **`0.6147 / 0.5525 / 0.6571`** |
| **S3 切镜** `freshB → cut@t5 (drop)` | `0.6252 → 0.6631 (+0.0379)` | `0.6451 → 0.6250 (-0.0201)` | **`0.6925 → 0.6816`** (`-0.0109`) | `0.6166 → 0.6067` (**`-0.0099`**) |
| **S3 切镜** 清晰度 `pre → post` | `0.0184 → 0.0182` | `0.0533 → 0.0290` (`-46%`) | **`0.0624 → 0.0137`** (`-78%`) | `0.0684 → 0.0749` |
| **S4 局部改图** 命中步数 / 2跳率 / `postCC` | `5.42t / 25% / 0.4460` | `1.92t / 100% / 0.8153` | **`1.50t / 100% / 0.8754`** | `2.00t / 83.3% / 0.7665` |
| **S5 B站盲测视频** `mean / min / hi_mot` | `0.6780 / 0.6301 / 0.6413` | `0.6321 / 0.5932 / 0.5956` | **`0.8119 / 0.7584 / 0.7828`** | `0.7811 / 0.7483 / 0.7789` |
| **CPU 单帧延迟（顺序）** | — | — | `34.79 ms/帧` | **`25.96 ms/帧`** (`-25.4%`) |

### 3.2 当前缺点与工程局限

1. **`v7` 当前权重仍是 12 轮初版原型**：`S1` 静态绝对分（`0.6583`）落后 `v6`（`0.7342`）；`conf_head` 尚未在切镜帧学会清晰度回落（`0.0684 → 0.0749`）；`flow_head` 方向余弦刚翻正（静态 `+0.0236`、运镜 `+0.0136`），仍需加轮和强化方向权重。
2. **蒸馏天花板与空间粒度**：教师依赖 `DeepGaze IIE + v8_pro` 与粗运动能量，非大规模真实人类眼动仪标注，因此只擅长「注视点与视觉层级」，不理解文字拼写和高级审美语义；`32×32` 网格对 4K 超高密度排版里的极小字号依然偏粗。
3. **双线程并发尚受 Python GIL 约束**：`v7` 的 Python 双线程（`32.65 ms`）慢于单线程（`25.96 ms`），真正的无 GIL 并行加速需等 ONNX 导出并接入 Rust `jiangtun` crate 运行时；当前 UDE 生产二进制默认挂载的仍是 `v12`。
4. **尚无任务条件引导**：当前为纯无条件凝视，尚不支持接收文本/任务向量以执行「定向找某区域」的主动巡检。

---

## 4. 技术参考来源

### 4.1 神经科学、预测编码与主动推理
- Rao, R. P., & Ballard, D. H. (1999). *Predictive coding in the visual cortex: a functional interpretation of some extra-classical receptive-field effects.* **Nature Neuroscience**, 2(1), 79–87.
- Friston, K. (2010). *The free-energy principle: a unified brain theory?* **Nature Reviews Neuroscience**, 11(2), 127–138.
- Goodale, M. A., & Milner, A. D. (1992). *Separate visual pathways for perception and action.* **Trends in Neurosciences**, 15(1), 20–25.
- Krauzlis, R. J., Lovejoy, L. P., & Zénon, A. (2013). *Superior colliculus and visual spatial attention.* **Annual Review of Neuroscience**, 36, 165–182.
- Born, R. T., & Bradley, D. C. (2005). *Structure and function of visual area MT.* **Annual Review of Neuroscience**, 28, 157–189.

### 4.2 视觉显著性与眼动基准
- Itti, L., Koch, C., & Niebur, E. (1998). *A model of saliency-based visual attention for rapid scene analysis.* **IEEE TPAMI**, 20(11), 1254–1259.
- Kümmerer, M., Wallis, T. S. A., & Bethge, M. (2021). *DeepGaze IIE: Calibrated prediction in and out-of-domain for state-of-the-art saliency modeling.* **ICCV 2021**.
- Jiang, M., Huang, S., Duan, J., & Zhao, Q. (2015). *SALICON: Saliency in context.* **CVPR 2015**.
- Fosco, C., Casser, V., Bedi, A. K., O'Donovan, P., Hertzmann, A., & Bylinskii, Z. (2020). *Predicting visual importance across graphic design types (Imp1k).* **ECCV 2020**.
- BethgeLab `video_saliency` (SalTempto): 多被试 500 Hz 视频眼动数据集。

### 4.3 主动注视与神经网络基座
- Mnih, V., Heess, N., Graves, A., & Kavukcuoglu, K. (2014). *Recurrent models of visual attention (RAM).* **NeurIPS 2014**.
- Ballas, N., Yao, L., Pal, C., & Courville, A. (2016). *Delving deeper into convolutional networks for learning video representations (ConvGRU).* **ICLR 2016**.
- Liu, Z., Mao, H., Wu, C.-Y., Feichtenhofer, C., Darrell, T., & Xie, S. (2022). *A ConvNet for the 2020s (ConvNeXt).* **CVPR 2022**.
- Lin, T.-Y., Dollár, P., Girshick, R., He, K., Hariharan, B., & Belongie, S. (2017). *Feature pyramid networks for object detection (FPN).* **CVPR 2017**.
- Vaswani, A., et al. (2017). *Attention is all you need.* **NeurIPS 2017**.

### 4.4 工程与协议栈
- **PyTorch** & **`timm`**（`convnext_atto` 轻量骨干迁移）
- **ONNX / ONNX Runtime**（opset-17 三图拆分与 INT8 动态量化）
- **Rust `ort`**（无 GIL 生产推理后端，`--features onnx`）
- **Model Context Protocol (MCP)**（`perception_observe` 分层感知工具接口）

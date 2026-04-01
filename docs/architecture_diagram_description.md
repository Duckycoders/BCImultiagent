# BCI-MACA Architecture Diagram — Detailed Text Description

> 本文件提供架构图 (`fig_architecture.png`) 的详细文字描述，可用于 AI 绘图工具（如 DALL·E、Midjourney、draw.io）生成更精美的版本。

---

## 整体布局

一个自上而下的层次化流程图，共 5 层，背景为白色，整体风格简洁学术。

---

## 顶部输入层

一个**灰色圆角矩形**，标注 **"Raw EEG Signal (C channels × T samples)"**，代表原始 EEG 信号输入。位于图的最顶部居中位置。

---

## 第 1 层 — Signal Agent

- **浅蓝色 (#4FC3F7) 圆角矩形**
- 主标题：**"Signal Agent (SA)"**
- 副标题（斜体灰色小字）：*"Filtering · ICA · Quality Assessment"*
- 从输入层有一条**向下的黑色实线箭头**连接到此 Agent
- 功能说明：负责带通滤波（0.5–45 Hz）、陷波滤波（50 Hz）、ICA 伪迹去除、通道质量评估

---

## 第 2 层 — Feature Agent

- **浅绿色 (#81C784) 圆角矩形**
- 主标题：**"Feature Agent (FA)"**
- 副标题：*"Temporal · Spectral · Spatial Features"*
- 从 Signal Agent 有一条**向下的黑色实线箭头**连接
- 功能说明：提取时域特征（均值、方差、Hjorth 参数等）、频域特征（5 个频段功率、频谱熵）、空域特征（通道间相关性）

---

## 第 3 层 — 并行双 Agent（Decode + Cognitive）

从 Feature Agent **分叉为两条箭头**，分别指向左右两个并行 Agent：

### 左侧 — Decode Agent
- **橙色 (#FFB74D) 圆角矩形**
- 主标题：**"Decode Agent (DA)"**
- 副标题：*"EEGNet · Classification · Confidence"*
- 功能说明：使用 EEGNet 进行运动想象 4 分类，输出预测类别、类别概率和置信度

### 右侧 — Cognitive Agent
- **紫色 (#CE93D8) 圆角矩形**
- 主标题：**"Cognitive Agent (CA)"**
- 副标题：*"Attention · Cognitive Load · Fatigue"*
- 功能说明：评估认知负荷（theta/alpha 比）、注意力状态（beta/theta 比）、疲劳水平（(theta+alpha)/beta 比）

### 额外连线
- Signal Agent 有一条**灰色虚线箭头**直接连接到第 4 层的 Coordinator Agent，旁边标注 *"signal quality"*，表示信号质量评分直接传递给协调器

---

## 第 4 层 — Coordinator Agent

- **红色 (#EF5350) 圆角矩形**
- 主标题：**"Coordinator Agent (CoA)"**
- 副标题：*"Weighted Fusion · Conflict Resolution · Decision"*
- Decode Agent 和 Cognitive Agent 各有一条**向下汇聚的黑色实线箭头**连接到此
- 功能说明：加权融合多 Agent 输出、冲突检测与消解、认知感知调整、最终决策输出

---

## 第 5 层 — Feedback Agent

- **黄色 (#FFD54F) 圆角矩形**
- 主标题：**"Feedback Agent (FBA)"**
- 副标题：*"Shapley Value · Co-Evolution · Update"*
- 从 Coordinator Agent 有一条**向下的黑色实线箭头**连接
- 功能说明：基于 Shapley Value 计算各 Agent 贡献度、生成参数更新信号、在线协同进化

---

## 反馈环路

从 Feedback Agent 有**橙色点线箭头**分别回连到：
1. **Signal Agent** — 更新滤波参数和质量阈值
2. **Decode Agent** — 更新分类器权重

箭头旁标注 *"feedback loops"*，表示自适应参数更新闭环。

---

## 底部通信层

三个并排的**浅灰色小圆角矩形**，分别标注：
1. **"Pub/Sub Bus"** — 发布-订阅消息总线
2. **"Blackboard Memory"** — 共享黑板记忆
3. **"Direct Messaging"** — 直接点对点消息

下方总标题（加粗灰色）：**"Hybrid Communication Architecture"**

---

## 右上角图例

6 种颜色色块分别对应：
| 颜色 | 含义 |
|------|------|
| 浅蓝 #4FC3F7 | Signal Processing |
| 浅绿 #81C784 | Feature Extraction |
| 橙色 #FFB74D | Intent Decoding |
| 紫色 #CE93D8 | Cognitive Assessment |
| 红色 #EF5350 | Decision Fusion |
| 黄色 #FFD54F | Adaptive Feedback |

---

## 配色与字体建议

- 背景：纯白 (#FFFFFF)
- 边框：深灰 (#37474F)，线宽 1.5pt
- 主标题字体：9pt 加粗，颜色 #212121
- 副标题字体：6.5pt 斜体，颜色 #555555
- 箭头：黑色实线 (#546E7A)，1.5pt
- 虚线箭头：灰色 (#90A4AE)，1.0pt
- 反馈箭头：橙色点线 (#FFA726)，1.0pt

# BCI-MACA: Brain-Computer Interface Multi-Agent Collaborative Architecture

## 架构设计文档 v1.0

---

## 一、研究背景与动机

### 1.1 问题陈述

脑-机接口（Brain-Computer Interface, BCI）通过解码大脑神经信号实现人脑与外部设备的直接通信，在神经康复、辅助通信、认知增强等领域具有巨大潜力。然而，当前BCI系统面临以下核心瓶颈：

- **信息传输率低**：非侵入式BCI（如EEG）的信号空间分辨率低、信噪比差，导致解码速度和准确率受限
- **跨被试泛化差**：脑信号存在显著的个体间差异，系统需要大量用户特定的校准
- **单任务孤岛**：现有模型多为特定任务设计（如运动想象分类、P300检测），缺乏统一的多任务处理能力
- **缺乏认知上下文理解**：传统BCI仅做信号→命令的映射，无法理解用户的高层认知意图和上下文语境
- **适应性不足**：脑信号具有非平稳性，系统难以在线自适应调整

### 1.2 核心创新点

本架构提出 **BCI-MACA（BCI Multi-Agent Collaborative Architecture）**，核心创新在于：

> **将BCI系统中的信号处理、特征提取、意图解码、认知理解、反馈生成等环节，分解为多个专业化的智能Agent，通过Multi-Agent协作机制实现端到端的自适应脑信号解码与认知增强。**

区别于现有工作：
| 维度 | 传统BCI | EEGAgent (AAAI'25) | BAC (NeurIPS'25) | **BCI-MACA (Ours)** |
|------|---------|---------------------|-------------------|---------------------|
| 架构范式 | 流水线式 | 单Agent+工具调度 | 单Agent协作 | **多Agent协作** |
| Agent数量 | 无 | 1个LLM Agent | 1个LLM Agent | **6个专业化Agent** |
| 协作机制 | 无 | 工具调用 | 人-Agent协作 | **Agent间协商+共享记忆+冲突消解** |
| 自适应性 | 离线校准 | 静态工具选择 | 有限适应 | **在线多Agent协同进化** |
| 认知建模 | 无 | 无 | 初步 | **专用Cognitive Agent** |
| 可解释性 | 低 | 中（LLM生成报告） | 中 | **高（Agent决策链路透明）** |

---

## 二、整体架构设计

### 2.1 架构总览

```
┌─────────────────────────────────────────────────────────────────────┐
│                        BCI-MACA Architecture                        │
│                                                                     │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐           │
│  │  Signal   │  │ Feature  │  │  Decode  │  │Cognitive │           │
│  │  Agent    │──│  Agent   │──│  Agent   │──│  Agent   │           │
│  │ (SA)      │  │ (FA)     │  │ (DA)     │  │ (CA)     │           │
│  └────┬─────┘  └────┬─────┘  └────┬─────┘  └────┬─────┘           │
│       │              │              │              │                 │
│       └──────────────┴──────┬───────┴──────────────┘                │
│                             │                                       │
│                    ┌────────▼────────┐                              │
│                    │  Coordinator    │                              │
│                    │  Agent (CoA)    │                              │
│                    └────────┬────────┘                              │
│                             │                                       │
│                    ┌────────▼────────┐                              │
│                    │   Feedback      │                              │
│                    │   Agent (FBA)   │                              │
│                    └─────────────────┘                              │
│                                                                     │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │              Shared Memory & Communication Bus               │   │
│  │  ┌──────────┐  ┌──────────────┐  ┌───────────────────┐     │   │
│  │  │Blackboard│  │Message Queue │  │Knowledge Base     │     │   │
│  │  │  Memory  │  │  (Pub/Sub)   │  │(Domain + Context) │     │   │
│  │  └──────────┘  └──────────────┘  └───────────────────┘     │   │
│  └─────────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────┘
```

### 2.2 数据流架构

```
Raw EEG Signal
      │
      ▼
┌─────────────┐    Cleaned Signal    ┌─────────────┐
│ Signal Agent │ ──────────────────▶  │Feature Agent│
│ • 滤波去噪   │                      │ • 时频特征   │
│ • 伪迹检测   │                      │ • 空间特征   │
│ • 信号质量评估│                      │ • 深度特征   │
└─────────────┘                      └──────┬──────┘
                                            │
                                     Feature Vector
                                            │
                    ┌───────────────────────┼───────────────────────┐
                    ▼                       ▼                       ▼
            ┌──────────────┐    ┌──────────────┐    ┌──────────────┐
            │ Decode Agent │    │Cognitive Agent│    │  Coordinator │
            │ • 意图分类    │    │ • 认知负荷评估 │    │  Agent       │
            │ • 运动想象解码 │    │ • 注意力状态   │    │ • 结果融合   │
            │ • P300/SSVEP │    │ • 情绪识别     │    │ • 冲突消解   │
            └──────┬───────┘    └──────┬───────┘    │ • 置信度评估 │
                   │                   │            └──────┬───────┘
                   └───────────┬───────┘                   │
                               ▼                           │
                    ┌──────────────────┐                   │
                    │  Fusion & Decision│◀──────────────────┘
                    └────────┬─────────┘
                             │
                             ▼
                    ┌──────────────┐
                    │Feedback Agent│
                    │ • 自适应更新  │
                    │ • 用户反馈    │
                    │ • 模型进化    │
                    └──────────────┘
```

---

## 三、Agent详细设计

### 3.1 Signal Agent (SA) — 信号感知与预处理Agent

**职责**：作为系统的"感知前端"，负责原始脑信号的采集接入、质量评估、预处理和去噪。

**核心能力**：
- **信号接入**：支持多模态信号源（EEG、fNIRS、EMG等），统一数据格式
- **实时去噪**：自适应滤波（带通滤波、陷波滤波）、ICA伪迹去除
- **伪迹检测与标注**：眼电伪迹、肌电伪迹、运动伪迹的自动检测
- **信号质量评估**：实时评估各通道信号质量，输出质量置信度分数
- **异常告警**：检测到信号异常时主动通知Coordinator Agent

**内部模块**：
```python
class SignalAgent:
    modules = {
        "preprocessor": AdaptivePreprocessor,      # 自适应预处理器
        "artifact_detector": ArtifactDetector,      # 伪迹检测器
        "quality_assessor": SignalQualityAssessor,   # 信号质量评估器
        "channel_selector": ChannelSelector,         # 通道选择器
    }
```

**输出**：
- 清洁后的多通道EEG信号矩阵
- 各通道信号质量评分 (0-1)
- 伪迹检测报告
- 信号元数据（采样率、通道配置、时间戳等）

---

### 3.2 Feature Agent (FA) — 特征提取与选择Agent

**职责**：从预处理后的信号中提取多维度特征，并根据任务需求动态选择最优特征组合。

**核心能力**：
- **时域特征**：均值、方差、峰峰值、Hjorth参数、过零率等
- **频域特征**：功率谱密度（PSD）、各频段能量（δ/θ/α/β/γ）、频谱熵
- **时频特征**：小波变换系数、短时傅里叶变换、希尔伯特-黄变换
- **空间特征**：共空间模式（CSP）、脑地形图特征、通道间相关性
- **深度特征**：基于预训练模型（EEGNet、ShallowConvNet等）的表征学习
- **动态特征选择**：根据Coordinator Agent的任务指令，动态调整特征提取策略

**创新设计 — 多粒度特征金字塔**：
```
Level 3 (粗粒度): 全局脑状态特征 (整段信号统计)
    ▲
Level 2 (中粒度): 事件相关特征 (时间窗口级)
    ▲
Level 1 (细粒度): 瞬时特征 (采样点级)
```

Feature Agent根据Decode Agent和Cognitive Agent的需求，在不同粒度层级提供特征，实现"按需提取"。

---

### 3.3 Decode Agent (DA) — 意图解码Agent

**职责**：基于提取的特征，执行BCI核心解码任务——将脑信号映射为用户意图或命令。

**核心能力**：
- **运动想象解码**：左手/右手/脚/舌头等运动想象分类
- **P300检测**：事件相关电位的目标检测
- **SSVEP解码**：稳态视觉诱发电位的频率识别
- **语言解码**：脑信号到文本的解码（结合LLM）
- **多范式融合**：支持混合BCI范式的联合解码
- **在线学习**：基于Feedback Agent的反馈进行增量学习

**模型架构**：
```
Input Features
      │
      ▼
┌─────────────────┐
│ Ensemble Decoder │
│ ┌─────┐ ┌─────┐│
│ │CNN  │ │Trans││
│ │Model│ │former│
│ └──┬──┘ └──┬──┘│
│    └────┬───┘   │
│    ┌────▼────┐  │
│    │ Fusion  │  │
│    │ Layer   │  │
│    └────┬────┘  │
│         │       │
│    ┌────▼────┐  │
│    │Confidence│  │
│    │Estimator │  │
│    └─────────┘  │
└─────────────────┘
      │
      ▼
Decoded Intent + Confidence Score
```

---

### 3.4 Cognitive Agent (CA) — 认知状态Agent

**职责**：评估用户的高层认知状态，为解码提供上下文语义增强。这是本架构区别于传统BCI的关键创新。

**核心能力**：
- **认知负荷评估**：实时评估用户的认知负荷水平（低/中/高）
- **注意力状态监测**：检测用户是否处于专注、分心、疲劳状态
- **情绪状态识别**：基于EEG的效价-唤醒度情绪分类
- **意图上下文推理**：结合历史交互序列，推理用户的高层意图
- **LLM增强理解**：利用LLM的语义理解能力，将解码结果放入认知上下文中解释

**创新设计 — 认知状态图谱**：
```python
class CognitiveStateGraph:
    """
    维护用户认知状态的动态图谱，包含：
    - 当前认知负荷水平
    - 注意力时间序列
    - 情绪轨迹
    - 意图历史链
    - 用户个性化认知模型
    """
    states = {
        "cognitive_load": ContinuousState(0, 1),
        "attention": CategoricalState(["focused", "distracted", "fatigued"]),
        "emotion": DimensionalState(valence=(-1,1), arousal=(-1,1)),
        "intent_history": SequentialState(max_length=50),
        "user_profile": PersonalizedModel()
    }
```

Cognitive Agent的输出会反馈给Coordinator Agent，用于：
1. 当用户疲劳时，降低系统对解码置信度的要求阈值
2. 当用户高度专注时，启用更精细的解码模式
3. 根据情绪状态调整交互策略

---

### 3.5 Coordinator Agent (CoA) — 协调调度Agent

**职责**：作为Multi-Agent系统的"大脑"，负责Agent间的任务调度、信息路由、冲突消解和决策融合。

**核心能力**：
- **任务分解与分配**：将高层BCI任务分解为子任务，分配给各专业Agent
- **动态调度**：根据实时信号质量和认知状态，动态调整处理流水线
- **冲突消解**：当多个Agent的输出存在矛盾时，执行仲裁机制
- **结果融合**：加权融合多个Agent的输出，生成最终决策
- **资源管理**：管理计算资源分配，确保实时性要求

**协调机制设计**：

#### 3.5.1 基于黑板模型的共享记忆

```python
class Blackboard:
    """
    所有Agent共享的黑板记忆系统
    """
    sections = {
        "signal_status": {},      # Signal Agent写入的信号状态
        "features": {},           # Feature Agent写入的特征
        "decode_results": {},     # Decode Agent写入的解码结果
        "cognitive_state": {},    # Cognitive Agent写入的认知状态
        "coordinator_directives": {},  # Coordinator发出的指令
        "feedback_history": {},   # Feedback Agent写入的反馈历史
    }
```

#### 3.5.2 多Agent协商协议

```
协商流程:
1. Coordinator 发布任务 → 广播到所有相关Agent
2. 各Agent独立处理 → 将结果+置信度写入Blackboard
3. Coordinator 读取所有结果 → 执行冲突检测
4. 若存在冲突:
   a. 基于置信度加权投票
   b. 若置信度差异不大，请求相关Agent提供更多证据
   c. 结合Cognitive Agent的认知上下文做最终裁决
5. 输出最终融合决策
```

#### 3.5.3 自适应调度策略

| 场景 | 信号质量 | 认知状态 | 调度策略 |
|------|---------|---------|---------|
| 理想状态 | 高 | 专注 | 全Agent并行，精细解码 |
| 信号退化 | 低 | 专注 | 增强Signal Agent权重，降低解码粒度 |
| 用户疲劳 | 高 | 疲劳 | 降低解码频率，增强Cognitive Agent监控 |
| 恶劣条件 | 低 | 疲劳 | 最小化处理，仅保留核心解码，主动提示用户 |

---

### 3.6 Feedback Agent (FBA) — 反馈与自适应Agent

**职责**：闭环系统的关键组件，负责收集用户反馈、评估系统表现、驱动各Agent的在线自适应学习。

**核心能力**：
- **用户反馈收集**：通过显式反馈（按键确认）和隐式反馈（ErrP错误相关电位检测）
- **性能评估**：实时计算解码准确率、信息传输率（ITR）、用户满意度
- **自适应更新**：基于反馈信号，触发各Agent的参数微调
- **长期学习**：维护用户个性化模型，实现跨会话的持续学习
- **异常检测**：检测系统性能退化，触发重新校准

**自适应学习机制**：
```
User Feedback (Explicit/Implicit)
         │
         ▼
┌─────────────────┐
│ Performance      │
│ Evaluator        │
└────────┬────────┘
         │
    ┌────┴────┐
    ▼         ▼
┌────────┐ ┌────────┐
│ Short  │ │ Long   │
│ Term   │ │ Term   │
│ Update │ │ Update │
└───┬────┘ └───┬────┘
    │          │
    ▼          ▼
┌────────────────────┐
│ Agent-Specific     │
│ Update Dispatcher  │
│ • SA: 滤波参数调整  │
│ • FA: 特征权重更新  │
│ • DA: 分类器微调    │
│ • CA: 认知模型校准  │
└────────────────────┘
```

---

## 四、Multi-Agent协作机制（核心创新）

### 4.1 通信机制

采用**混合通信架构**：

1. **发布-订阅模式（Pub/Sub）**：用于Agent间的异步事件通知
   - Signal Agent发布"信号质量变化"事件
   - Cognitive Agent发布"认知状态切换"事件
   - 其他Agent订阅感兴趣的事件并响应

2. **黑板模型（Blackboard）**：用于共享中间结果
   - 所有Agent可读写共享黑板
   - Coordinator Agent负责黑板的一致性管理

3. **直接消息传递（Direct Message）**：用于Agent间的紧急通信
   - Signal Agent检测到严重伪迹时直接通知Coordinator

### 4.2 协同进化机制

**核心创新**：各Agent不是独立学习的，而是通过协同进化机制共同优化。

```
┌─────────────────────────────────────────────┐
│           Co-Evolution Framework             │
│                                             │
│  Round t:                                   │
│  1. 各Agent基于当前参数独立处理               │
│  2. Coordinator收集所有Agent输出              │
│  3. 与Ground Truth/User Feedback对比         │
│  4. 计算各Agent的贡献度(Shapley Value)        │
│  5. 基于贡献度分配梯度信号                    │
│  6. 各Agent更新参数                          │
│                                             │
│  Round t+1:                                 │
│  重复上述过程，Agent间形成正反馈循环           │
└─────────────────────────────────────────────┘
```

**Shapley Value贡献度计算**：
- 通过排列组合不同Agent的参与情况，计算每个Agent对最终解码准确率的边际贡献
- 贡献度高的Agent获得更多的学习资源和更大的决策权重
- 贡献度低的Agent被触发重新校准或策略调整

### 4.3 冲突消解机制

当Decode Agent和Cognitive Agent的输出存在矛盾时（例如：Decode Agent解码为"左手运动想象"，但Cognitive Agent判断用户处于分心状态）：

```python
def resolve_conflict(decode_result, cognitive_state, signal_quality):
    """
    冲突消解策略
    """
    if cognitive_state.attention == "distracted":
        # 用户分心时，降低解码结果的置信度
        decode_result.confidence *= DISTRACTION_PENALTY
    
    if signal_quality < QUALITY_THRESHOLD:
        # 信号质量差时，增加不确定性
        decode_result.confidence *= signal_quality
    
    if decode_result.confidence < DECISION_THRESHOLD:
        # 置信度不足时，请求更多证据或延迟决策
        return RequestMoreEvidence()
    
    return decode_result
```

---

## 五、技术栈选型

### 5.1 核心框架

| 组件 | 技术选型 | 说明 |
|------|---------|------|
| Agent框架 | LangGraph / AutoGen | Multi-Agent编排与通信 |
| LLM后端 | Qwen / GPT-4 / DeepSeek | Cognitive Agent的语义理解 |
| 信号处理 | MNE-Python | EEG信号预处理标准库 |
| 深度学习 | PyTorch | 模型训练与推理 |
| 特征提取 | scikit-learn + tsfresh | 传统特征工程 |
| 消息队列 | Redis Pub/Sub | Agent间异步通信 |
| 数据存储 | HDF5 + SQLite | EEG数据与元数据存储 |
| 可视化 | Matplotlib + MNE | 脑地形图与信号可视化 |

### 5.2 开发语言

- **主语言**：Python 3.10+
- **配置管理**：YAML
- **接口定义**：Protocol Buffers (Agent间通信)

---

## 六、评估框架

### 6.1 技术指标

| 指标 | 说明 | 目标 |
|------|------|------|
| 解码准确率 | 各BCI范式的分类准确率 | ≥ 85% (运动想象4类) |
| 信息传输率 (ITR) | bits/min | ≥ 25 bits/min |
| 系统延迟 | 从信号采集到输出的端到端延迟 | ≤ 500ms |
| 跨被试泛化 | Leave-one-subject-out准确率 | ≥ 70% |
| 自适应收敛速度 | 达到稳定性能所需的校准试次 | ≤ 20 trials |

### 6.2 Multi-Agent协作指标（创新评估维度）

| 指标 | 说明 |
|------|------|
| Agent协作增益 | 多Agent协作 vs 单Agent的性能提升 |
| 冲突消解成功率 | 冲突场景下正确决策的比例 |
| 协同进化效率 | 多Agent联合优化 vs 独立优化的收敛速度比 |
| Agent贡献度分布 | 各Agent的Shapley Value分布是否合理 |
| 通信开销 | Agent间通信的带宽和延迟开销 |

---

## 七、与现有工作的对比分析

### 7.1 vs EEGAgent (AAAI 2025)

EEGAgent是单Agent架构，使用一个LLM Agent调度多个工具。BCI-MACA的优势：
- **专业化分工**：每个Agent专注于特定领域，避免单Agent的能力瓶颈
- **并行处理**：多Agent可并行工作，提高实时性
- **容错性**：单个Agent故障不影响整体系统

### 7.2 vs BAC (NeurIPS 2025)

BAC提出了Brain-Agent Collaboration的概念框架，但缺乏具体的Multi-Agent实现。BCI-MACA的优势：
- **具体实现**：提供了完整的Multi-Agent架构设计和协作机制
- **协同进化**：Agent间不仅协作，还能协同学习和进化
- **认知增强**：专用的Cognitive Agent提供深层认知理解

### 7.3 vs Multi-agent co-adaptation (NeurIPS Classic)

经典的多Agent BCI协同适应框架主要关注用户-解码器的双Agent协同。BCI-MACA的优势：
- **更细粒度的Agent分工**：6个专业化Agent vs 2个Agent
- **LLM增强**：引入LLM的语义理解能力
- **动态调度**：Coordinator Agent实现智能任务调度

---

## 八、论文创新点总结

1. **Multi-Agent协作范式**：首次将Multi-Agent系统引入BCI全流程，实现信号处理→特征提取→意图解码→认知理解的端到端协作
2. **协同进化机制**：基于Shapley Value的Agent贡献度评估与协同学习，实现Agent间的正反馈进化
3. **认知增强解码**：专用Cognitive Agent提供认知上下文，增强解码的鲁棒性和语义理解
4. **自适应调度策略**：Coordinator Agent根据信号质量和认知状态动态调整处理策略
5. **混合通信架构**：Pub/Sub + Blackboard + Direct Message的三层通信机制，平衡实时性与灵活性

---

*文档版本: v1.0*
*创建日期: 2026-04-01*
*作者: BCI-MACA Research Team*

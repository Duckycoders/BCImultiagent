# BCI-MACA AI规约文档

## AI Specification Document v1.0

---

## 一、文档目的

本文档定义了BCI-MACA（Brain-Computer Interface Multi-Agent Collaborative Architecture）项目中所有AI组件的技术规约，包括各Agent的AI模型规格、训练规范、推理约束、伦理准则和安全要求。本规约旨在确保系统中所有AI组件的行为可预测、可解释、可审计。

---

## 二、AI系统总体规约

### 2.1 设计原则

| 原则 | 说明 | 实施方式 |
|------|------|---------|
| **可解释性** | 所有AI决策必须可追溯和可解释 | 每个Agent输出附带决策理由链（Decision Rationale Chain） |
| **可靠性** | AI输出必须附带不确定性估计 | 所有分类输出附带置信度分数，低置信度时触发人工确认 |
| **公平性** | 系统不应对特定被试群体产生偏见 | 跨被试评估、公平性指标监控 |
| **隐私保护** | 脑信号数据属于高度敏感个人数据 | 数据匿名化、本地处理优先、最小数据原则 |
| **安全性** | AI行为不应对用户造成伤害 | 输出范围限制、异常行为检测、紧急停止机制 |
| **透明性** | 系统行为对用户和研究者透明 | 完整的Agent行为日志、决策审计轨迹 |

### 2.2 AI组件清单

| Agent | AI组件 | 模型类型 | 是否使用LLM | 实时性要求 |
|-------|--------|---------|------------|-----------|
| Signal Agent | 伪迹检测器 | 二分类CNN | 否 | ≤ 50ms |
| Signal Agent | 信号质量评估器 | 回归模型 | 否 | ≤ 50ms |
| Feature Agent | 深度特征提取器 | EEGNet/Conformer | 否 | ≤ 100ms |
| Feature Agent | 动态特征选择器 | 强化学习策略网络 | 否 | ≤ 50ms |
| Decode Agent | 运动想象解码器 | CNN+Transformer集成 | 否 | ≤ 200ms |
| Decode Agent | P300检测器 | 时序分类网络 | 否 | ≤ 150ms |
| Decode Agent | SSVEP解码器 | CCA+深度学习 | 否 | ≤ 100ms |
| Decode Agent | 置信度估计器 | MC Dropout集成 | 否 | ≤ 50ms |
| Cognitive Agent | 认知负荷评估器 | 多任务学习网络 | 否 | ≤ 200ms |
| Cognitive Agent | 注意力状态分类器 | LSTM分类器 | 否 | ≤ 200ms |
| Cognitive Agent | 认知上下文推理器 | LLM Agent | 是 | ≤ 2000ms |
| Coordinator Agent | 任务调度器 | 规则引擎+LLM | 是 | ≤ 100ms |
| Coordinator Agent | 冲突消解器 | 贝叶斯决策网络 | 否 | ≤ 50ms |
| Feedback Agent | ErrP检测器 | 时序分类网络 | 否 | ≤ 100ms |
| Feedback Agent | 自适应更新器 | 在线学习算法 | 否 | ≤ 500ms |

---

## 三、各Agent AI模型规约

### 3.1 Signal Agent 模型规约

#### 3.1.1 伪迹检测模型

```yaml
model_name: "ArtifactDetector"
model_type: "1D-CNN Binary Classifier"
architecture:
  input_shape: [1, 256]  # 单通道, 1秒窗口 @ 256Hz
  layers:
    - Conv1D(filters=32, kernel_size=7, activation=ReLU)
    - BatchNorm1D
    - MaxPool1D(pool_size=2)
    - Conv1D(filters=64, kernel_size=5, activation=ReLU)
    - BatchNorm1D
    - MaxPool1D(pool_size=2)
    - Conv1D(filters=128, kernel_size=3, activation=ReLU)
    - GlobalAveragePooling1D
    - Dense(64, activation=ReLU)
    - Dropout(0.5)
    - Dense(4, activation=Softmax)  # clean/eye/muscle/other
  output: "4-class probability distribution"
  
training:
  optimizer: "AdamW"
  learning_rate: 0.001
  weight_decay: 0.01
  batch_size: 64
  max_epochs: 100
  early_stopping_patience: 10
  loss_function: "CrossEntropyLoss with class weights"
  data_augmentation:
    - "Gaussian noise injection (σ=0.1)"
    - "Time shift (±10 samples)"
    - "Amplitude scaling (0.8-1.2x)"

inference:
  max_latency: "50ms"
  batch_inference: false
  quantization: "FP16 (optional for edge deployment)"

evaluation:
  metrics:
    - "F1-score (macro) ≥ 0.85"
    - "Sensitivity (artifact detection) ≥ 0.90"
    - "Specificity ≥ 0.85"
  validation: "5-fold cross-validation"
  test_set: "held-out 20% data"
```

#### 3.1.2 信号质量评估模型

```yaml
model_name: "SignalQualityAssessor"
model_type: "Multi-feature Regression"
architecture:
  input_features:
    - signal_to_noise_ratio: "float, computed via RMS ratio"
    - kurtosis: "float, signal distribution shape"
    - line_noise_power: "float, 50/60Hz power ratio"
    - flatline_ratio: "float, proportion of constant segments"
    - high_frequency_noise: "float, >45Hz power ratio"
  model: "Gradient Boosting Regressor (LightGBM)"
  output: "float in [0, 1], quality score"

training:
  labels: "Expert-annotated quality scores (3 annotators, averaged)"
  loss_function: "Mean Squared Error"
  cross_validation: "Leave-one-subject-out"

inference:
  max_latency: "10ms (feature computation) + 5ms (prediction)"
  update_frequency: "per 1-second window"

evaluation:
  metrics:
    - "Pearson correlation with expert scores ≥ 0.80"
    - "Mean Absolute Error ≤ 0.10"
```

---

### 3.2 Feature Agent 模型规约

#### 3.2.1 深度特征提取器

```yaml
model_name: "DeepFeatureExtractor"
model_type: "EEGNet-based Encoder"
architecture:
  # 基于EEGNet架构的特征编码器（去掉分类头）
  input_shape: [1, n_channels, n_samples]
  layers:
    - TemporalConv:
        filters: 8
        kernel_size: [1, 64]  # 覆盖250ms @ 256Hz
    - DepthwiseConv:
        depth_multiplier: 2
        kernel_size: [n_channels, 1]
    - BatchNorm + ELU
    - AveragePool2D(1, 4)
    - SeparableConv:
        filters: 16
        kernel_size: [1, 16]
    - BatchNorm + ELU
    - AveragePool2D(1, 8)
    - Flatten
  output_dim: 128  # 特征向量维度

training:
  pretrain_strategy: "Self-supervised contrastive learning on large EEG corpus"
  finetune_strategy: "Task-specific supervised fine-tuning"
  optimizer: "AdamW (lr=0.001, weight_decay=0.01)"
  batch_size: 32
  augmentation:
    - "Channel dropout (p=0.1)"
    - "Time masking (max_length=20 samples)"
    - "Frequency masking (max_width=2 Hz)"

inference:
  max_latency: "100ms"
  output_format: "torch.Tensor of shape [batch_size, 128]"
```

#### 3.2.2 动态特征选择器

```yaml
model_name: "DynamicFeatureSelector"
model_type: "Reinforcement Learning Policy Network"
architecture:
  state_space:
    - current_signal_quality: "[0, 1]"
    - current_task_type: "categorical (MI/P300/SSVEP)"
    - cognitive_state: "categorical (focused/distracted/fatigued)"
    - available_features: "binary vector of length N_features"
  action_space: "binary vector selecting feature subset"
  policy_network:
    - Dense(256, activation=ReLU)
    - Dense(128, activation=ReLU)
    - Dense(N_features, activation=Sigmoid)  # 每个特征的选择概率
  reward_function: |
    reward = α * decode_accuracy + β * (1 - feature_ratio) + γ * speed_bonus
    # α=0.7: 解码准确率权重
    # β=0.2: 特征精简奖励
    # γ=0.1: 速度奖励

training:
  algorithm: "PPO (Proximal Policy Optimization)"
  episodes: 10000
  learning_rate: 0.0003
  gamma: 0.99
  clip_epsilon: 0.2

inference:
  max_latency: "50ms"
  selection_threshold: 0.5  # 概率 > 0.5 的特征被选中
```

---

### 3.3 Decode Agent 模型规约

#### 3.3.1 运动想象解码器

```yaml
model_name: "MotorImageryDecoder"
model_type: "Ensemble (CNN + Transformer)"
architecture:
  branch_1_cnn:
    name: "ShallowConvNet"
    input_shape: [1, n_channels, n_samples]
    layers:
      - TemporalConv(40, kernel_size=25)
      - SpatialConv(40, kernel_size=[n_channels, 1])
      - BatchNorm
      - SquareActivation  # x -> x^2
      - AveragePool(kernel_size=75, stride=15)
      - LogActivation  # x -> log(x)
      - Dropout(0.5)
      - Flatten
    output_dim: 256

  branch_2_transformer:
    name: "EEGTransformer"
    input_shape: [n_channels, n_samples]
    layers:
      - PatchEmbedding(patch_size=50, embed_dim=128)
      - PositionalEncoding(max_len=100)
      - TransformerEncoder(num_layers=4, num_heads=8, dim_feedforward=256, dropout=0.1)
      - CLSTokenPooling
    output_dim: 128

  fusion:
    method: "Concatenation + Attention Fusion"
    layers:
      - Concat([branch_1_output, branch_2_output])  # dim=384
      - MultiHeadAttention(num_heads=4, embed_dim=384)
      - Dense(128, activation=ReLU)
      - Dropout(0.3)
      - Dense(4, activation=Softmax)  # 4类运动想象

training:
  optimizer: "AdamW"
  learning_rate: 0.0005
  weight_decay: 0.05
  scheduler: "CosineAnnealingWarmRestarts(T_0=10)"
  batch_size: 32
  max_epochs: 200
  early_stopping_patience: 20
  loss_function: "Label Smoothing Cross Entropy (smoothing=0.1)"
  regularization:
    - "Mixup (alpha=0.2)"
    - "CutMix on temporal dimension"

inference:
  max_latency: "200ms"
  ensemble_strategy: "Weighted average of branch outputs"
  confidence_estimation: "MC Dropout (T=10 forward passes)"

evaluation:
  primary_dataset: "BCI Competition IV Dataset 2a"
  metrics:
    - "Subject-specific accuracy ≥ 85%"
    - "Cross-subject accuracy ≥ 70%"
    - "Cohen's Kappa ≥ 0.80 (subject-specific)"
    - "F1-score (macro) ≥ 0.83"
  protocol: "Session-to-session transfer (train on session 1, test on session 2)"
```

#### 3.3.2 置信度估计器

```yaml
model_name: "ConfidenceEstimator"
model_type: "Uncertainty Quantification Module"
methods:
  mc_dropout:
    description: "Monte Carlo Dropout for epistemic uncertainty"
    forward_passes: 10
    dropout_rate: 0.3
    output: "mean prediction + predictive variance"
    
  temperature_scaling:
    description: "Post-hoc calibration via temperature scaling"
    temperature: "learned on validation set"
    optimization: "NLL minimization on validation logits"
    
  ensemble_disagreement:
    description: "Disagreement between CNN and Transformer branches"
    metric: "Jensen-Shannon Divergence between branch predictions"

confidence_score_computation: |
  confidence = w1 * (1 - mc_variance) + w2 * calibrated_max_prob + w3 * (1 - ensemble_disagreement)
  # w1=0.4, w2=0.4, w3=0.2
  # 归一化到 [0, 1]

thresholds:
  high_confidence: "> 0.85 → 直接输出决策"
  medium_confidence: "0.5 - 0.85 → 输出决策 + 标记需确认"
  low_confidence: "< 0.5 → 延迟决策，请求更多数据或用户确认"

evaluation:
  metrics:
    - "Expected Calibration Error (ECE) ≤ 0.05"
    - "Brier Score ≤ 0.15"
    - "AUROC for misclassification detection ≥ 0.85"
```

---

### 3.4 Cognitive Agent 模型规约

#### 3.4.1 认知负荷评估器

```yaml
model_name: "CognitiveLoadEstimator"
model_type: "Multi-task Learning Network"
architecture:
  shared_encoder:
    input: "EEG features (PSD + temporal statistics)"
    input_dim: 64  # 拼接后的特征维度
    layers:
      - Dense(128, activation=ReLU)
      - BatchNorm
      - Dropout(0.3)
      - Dense(64, activation=ReLU)
  
  task_heads:
    classification_head:
      - Dense(32, activation=ReLU)
      - Dense(3, activation=Softmax)  # Low/Medium/High
    regression_head:
      - Dense(32, activation=ReLU)
      - Dense(1, activation=Sigmoid)  # 连续值 [0, 1]

training:
  loss: "0.5 * CrossEntropy(classification) + 0.5 * MSE(regression)"
  optimizer: "Adam (lr=0.001)"
  batch_size: 32
  epochs: 100

key_features:
  - "Frontal theta power (Fz, F3, F4)"
  - "Parietal alpha power (Pz, P3, P4)"
  - "Theta/Alpha ratio"
  - "P300 amplitude variation"
  - "Pupil diameter (if available, via eye tracker)"

evaluation:
  metrics:
    - "Classification accuracy ≥ 75% (3-class)"
    - "Pearson correlation with NASA-TLX ≥ 0.70"
    - "Spearman correlation ≥ 0.65"
```

#### 3.4.2 注意力状态分类器

```yaml
model_name: "AttentionStateClassifier"
model_type: "Bidirectional LSTM Classifier"
architecture:
  input_shape: [sequence_length=10, feature_dim=32]
  # 输入为最近10个时间窗口的特征序列
  layers:
    - BiLSTM(hidden_size=64, num_layers=2, dropout=0.3)
    - Attention(hidden_size=128)
    - Dense(64, activation=ReLU)
    - Dropout(0.3)
    - Dense(3, activation=Softmax)  # Focused/Distracted/Fatigued
  
key_features:
  - "Alpha power (8-13 Hz) temporal dynamics"
  - "Theta/Beta ratio trend"
  - "Blink frequency (from EOG channel)"
  - "Alpha asymmetry (frontal)"
  - "Spectral entropy trend"

training:
  optimizer: "Adam (lr=0.0005)"
  loss: "Focal Loss (gamma=2.0, alpha=[0.3, 0.4, 0.3])"
  sequence_stride: 1  # 滑动窗口步长
  batch_size: 16
  epochs: 80

evaluation:
  metrics:
    - "Accuracy ≥ 80% (3-class)"
    - "F1-score (macro) ≥ 0.78"
    - "Transition detection latency ≤ 3 seconds"
```

#### 3.4.3 认知上下文推理器（LLM组件）

```yaml
model_name: "CognitiveContextReasoner"
model_type: "LLM-based Reasoning Agent"
llm_backend:
  primary: "Qwen2.5-72B / DeepSeek-V3"
  fallback: "Qwen2.5-7B (本地部署)"
  api_timeout: "2000ms"

system_prompt: |
  你是一个BCI系统中的认知状态分析专家。你的任务是基于以下信息推理用户的高层认知意图：
  1. 最近N次解码结果序列
  2. 当前认知负荷水平
  3. 当前注意力状态
  4. 历史交互模式
  
  你需要输出：
  - 用户可能的高层意图（如：用户正在尝试拼写单词、用户想要控制光标移动到某个位置）
  - 意图置信度（0-1）
  - 推理依据
  
  注意：
  - 你的推理必须基于提供的数据，不得臆测
  - 当数据不足以支持推理时，明确表示不确定
  - 输出必须为结构化JSON格式

input_template: |
  {
    "recent_decode_results": [
      {"timestamp": "...", "decoded_class": "...", "confidence": 0.0}
    ],
    "cognitive_load": {"level": "...", "score": 0.0},
    "attention_state": "...",
    "interaction_history": ["..."],
    "task_context": "..."
  }

output_schema:
  type: "object"
  properties:
    high_level_intent:
      type: "string"
      description: "推理出的用户高层意图"
    intent_confidence:
      type: "number"
      minimum: 0
      maximum: 1
    reasoning_chain:
      type: "array"
      items:
        type: "string"
      description: "推理步骤链"
    suggested_action:
      type: "string"
      description: "建议的系统响应动作"

constraints:
  max_input_tokens: 2048
  max_output_tokens: 512
  temperature: 0.3  # 低温度确保输出稳定性
  top_p: 0.9
  frequency_penalty: 0.0
  presence_penalty: 0.0

safety_rules:
  - "禁止输出任何医疗诊断建议"
  - "禁止对用户的心理状态做出非数据支持的判断"
  - "当置信度低于0.3时，必须输出'无法确定'而非猜测"
  - "所有输出必须可追溯到输入数据"

fallback_strategy:
  - condition: "LLM API超时或不可用"
    action: "使用基于规则的简单推理引擎"
  - condition: "LLM输出格式异常"
    action: "重试一次，若仍失败则使用默认输出"
  - condition: "LLM输出违反安全规则"
    action: "过滤违规内容，记录日志，使用安全默认输出"
```

---

### 3.5 Coordinator Agent 模型规约

#### 3.5.1 任务调度器

```yaml
model_name: "TaskScheduler"
model_type: "Rule Engine + LLM Planner"

rule_engine:
  description: "基于预定义规则的快速调度决策"
  rules:
    - name: "signal_quality_degradation"
      condition: "signal_quality < 0.3"
      action: "增强Signal Agent预处理强度，降低Decode Agent解码粒度"
      priority: "HIGH"
      
    - name: "user_fatigue_detected"
      condition: "attention_state == 'fatigued' AND duration > 300s"
      action: "降低解码频率至50%，增强Cognitive Agent监控频率"
      priority: "HIGH"
      
    - name: "high_confidence_mode"
      condition: "signal_quality > 0.8 AND attention_state == 'focused'"
      action: "全Agent并行，启用精细解码模式"
      priority: "MEDIUM"
      
    - name: "conflict_detected"
      condition: "decode_confidence < 0.5 AND cognitive_state.intent != decode_result"
      action: "触发冲突消解流程，请求Feature Agent提供更多特征"
      priority: "HIGH"

llm_planner:
  description: "处理规则引擎无法覆盖的复杂调度场景"
  trigger_condition: "规则引擎无匹配规则 OR 多条规则冲突"
  llm_backend: "Qwen2.5-7B (本地部署，确保低延迟)"
  max_latency: "500ms"
  
  prompt_template: |
    当前系统状态：
    - 信号质量: {signal_quality}
    - 认知状态: {cognitive_state}
    - 各Agent负载: {agent_loads}
    - 待处理任务: {pending_tasks}
    - 历史调度决策: {recent_decisions}
    
    请决定下一步的调度策略，输出JSON格式：
    {
      "agent_directives": [{"agent": "...", "action": "...", "priority": "..."}],
      "reasoning": "..."
    }
```

#### 3.5.2 冲突消解器

```yaml
model_name: "ConflictResolver"
model_type: "Bayesian Decision Network"

conflict_types:
  - type: "decode_cognitive_mismatch"
    description: "Decode Agent解码结果与Cognitive Agent的认知状态评估矛盾"
    resolution_strategy: |
      1. 获取两个Agent的置信度分数
      2. 计算加权决策: decision = w_decode * P(decode) + w_cognitive * P(cognitive)
         其中 w_decode = decode_confidence * signal_quality
              w_cognitive = cognitive_confidence * attention_reliability
      3. 若加权差异 < 0.1，延迟决策并请求更多数据
      4. 否则选择加权分数更高的Agent输出

  - type: "multi_decode_disagreement"
    description: "Decode Agent内部多个模型（CNN vs Transformer）输出不一致"
    resolution_strategy: |
      1. 计算模型间的Jensen-Shannon散度
      2. 若JS散度 < 0.1，取加权平均
      3. 若JS散度 ≥ 0.1，选择历史准确率更高的模型输出
      4. 记录分歧事件用于后续模型优化

  - type: "feature_quality_conflict"
    description: "Feature Agent报告特征质量差，但Decode Agent仍给出高置信度"
    resolution_strategy: |
      1. 这通常表明Decode Agent过拟合
      2. 强制降低Decode Agent置信度: adjusted_conf = conf * feature_quality
      3. 触发Feedback Agent记录此异常模式

bayesian_network:
  nodes:
    - "signal_quality"
    - "feature_quality"
    - "decode_confidence"
    - "cognitive_confidence"
    - "historical_accuracy"
    - "final_decision"
  edges:
    - ["signal_quality", "feature_quality"]
    - ["feature_quality", "decode_confidence"]
    - ["signal_quality", "decode_confidence"]
    - ["decode_confidence", "final_decision"]
    - ["cognitive_confidence", "final_decision"]
    - ["historical_accuracy", "final_decision"]
  
  inference_method: "Variable Elimination"
  max_latency: "50ms"
```

---

### 3.6 Feedback Agent 模型规约

#### 3.6.1 ErrP检测器

```yaml
model_name: "ErrPDetector"
model_type: "Temporal CNN Classifier"
architecture:
  input_shape: [n_channels, 256]  # 1秒窗口 @ 256Hz
  # 聚焦于FCz, Cz, CPz等中线电极
  selected_channels: ["FCz", "Cz", "CPz", "Fz", "Pz"]
  layers:
    - Conv1D(32, kernel_size=15, activation=ReLU)
    - BatchNorm1D
    - Conv1D(64, kernel_size=10, activation=ReLU)
    - BatchNorm1D
    - MaxPool1D(2)
    - Conv1D(128, kernel_size=5, activation=ReLU)
    - GlobalAveragePooling1D
    - Dense(64, activation=ReLU)
    - Dropout(0.5)
    - Dense(2, activation=Softmax)  # ErrP / No-ErrP

training:
  class_imbalance_handling: "SMOTE oversampling + Focal Loss"
  optimizer: "Adam (lr=0.001)"
  batch_size: 32
  epochs: 100
  time_window: "200ms - 800ms post-feedback"

evaluation:
  metrics:
    - "Accuracy ≥ 80%"
    - "F1-score ≥ 0.75"
    - "False Positive Rate ≤ 0.15"
```

#### 3.6.2 自适应更新策略

```yaml
model_name: "AdaptiveUpdater"
model_type: "Online Learning Controller"

update_strategies:
  short_term_update:
    trigger: "每次用户反馈（显式或隐式）"
    scope: "Decode Agent分类器的最后一层权重"
    method: "Online Gradient Descent with small learning rate"
    learning_rate: 0.0001
    momentum: 0.9
    max_update_magnitude: 0.01  # 限制单次更新幅度，防止灾变
    
  long_term_update:
    trigger: "累积50次反馈 OR 每个session结束"
    scope: "所有Agent的可训练参数"
    method: "Elastic Weight Consolidation (EWC)"
    ewc_lambda: 5000  # Fisher信息矩阵正则化强度
    fine_tune_epochs: 5
    fine_tune_lr: 0.00005
    
  emergency_recalibration:
    trigger: "连续10次解码错误 OR 准确率下降超过20%"
    scope: "完整模型重新校准"
    method: "从最近的checkpoint重新fine-tune"
    notification: "通知用户系统正在重新校准"

update_safety_constraints:
  - "单次更新后性能不得下降超过5%（在验证集上）"
  - "若更新后性能下降，自动回滚到更新前的参数"
  - "所有参数更新记录完整日志，支持审计和回滚"
  - "更新过程中系统仍可正常运行（热更新）"
```

---

## 四、Multi-Agent协作AI规约

### 4.1 协同进化规约

```yaml
co_evolution:
  mechanism: "Shapley Value-based Contribution Assessment"
  
  shapley_computation:
    description: |
      通过排列组合不同Agent的参与情况，计算每个Agent对最终解码准确率的边际贡献。
      由于精确计算Shapley Value的复杂度为O(2^N)，采用Monte Carlo近似。
    sampling_iterations: 1000
    evaluation_metric: "decode_accuracy"
    update_frequency: "每100个trial计算一次"
    
  contribution_based_learning:
    high_contribution_agent:
      action: "增加决策权重，分配更多计算资源"
      weight_boost: 1.2
    low_contribution_agent:
      action: "触发重新校准，降低决策权重"
      weight_penalty: 0.8
      recalibration_threshold: "Shapley Value < 0.1"
    
  co_evolution_constraints:
    - "所有Agent的权重之和归一化为1"
    - "任何单个Agent的权重不得超过0.5（防止过度依赖）"
    - "权重更新采用指数移动平均（EMA, α=0.1）平滑"
```

### 4.2 通信协议规约

```yaml
agent_communication_protocol:
  message_format:
    header:
      message_id: "UUID"
      sender_agent: "string (SA/FA/DA/CA/CoA/FBA)"
      receiver_agent: "string or 'BROADCAST'"
      timestamp: "float (Unix timestamp)"
      message_type: "enum (DATA/COMMAND/QUERY/RESPONSE/EVENT/HEARTBEAT)"
      priority: "int (0-9, 9=highest)"
      sequence_number: "int (for ordering)"
    body:
      payload: "dict (message-type-specific content)"
      metadata: "dict (optional additional info)"
    
  message_types:
    DATA:
      description: "传递处理结果数据"
      required_fields: ["data_type", "data_content", "confidence"]
    COMMAND:
      description: "Coordinator发出的指令"
      required_fields: ["command_type", "parameters", "deadline"]
    QUERY:
      description: "Agent间的信息查询"
      required_fields: ["query_type", "query_content"]
    RESPONSE:
      description: "对QUERY的回复"
      required_fields: ["query_id", "response_content"]
    EVENT:
      description: "异步事件通知"
      required_fields: ["event_type", "event_data", "severity"]
    HEARTBEAT:
      description: "Agent存活检测"
      required_fields: ["agent_status", "load_level"]

  reliability:
    message_delivery: "At-least-once delivery"
    ordering: "FIFO within same sender-receiver pair"
    timeout: "1000ms (auto-retry once)"
    max_retries: 2
    dead_letter_queue: true  # 无法投递的消息进入死信队列
```

---

## 五、数据处理与隐私规约

### 5.1 数据分类

| 数据类别 | 敏感等级 | 示例 | 处理要求 |
|---------|---------|------|---------|
| 原始脑信号 | **极高** | EEG原始波形 | 本地处理，禁止未加密传输 |
| 解码结果 | 高 | 运动想象分类结果 | 匿名化后可传输 |
| 认知状态 | **极高** | 情绪、注意力状态 | 本地处理，用户可选择是否记录 |
| 系统日志 | 中 | Agent行为日志 | 脱敏后可存储 |
| 模型参数 | 低 | 训练好的模型权重 | 可正常存储和传输 |

### 5.2 隐私保护措施

```yaml
privacy_measures:
  data_minimization:
    principle: "仅收集和处理完成任务所必需的最少数据"
    implementation:
      - "原始EEG数据在特征提取后可选择丢弃"
      - "认知状态数据默认不持久化存储"
      - "用户可配置数据保留策略"

  anonymization:
    principle: "所有存储的数据必须去除个人身份信息"
    implementation:
      - "被试ID使用随机哈希替代"
      - "时间戳进行偏移处理"
      - "元数据中的个人信息（姓名、年龄等）加密存储"

  local_processing:
    principle: "脑信号数据优先在本地处理"
    implementation:
      - "Signal Agent和Feature Agent必须在本地运行"
      - "Decode Agent的推理在本地GPU上执行"
      - "仅Cognitive Agent的LLM推理可选择云端API（需用户授权）"
      - "发送到云端的数据必须经过特征级抽象，禁止发送原始信号"

  user_consent:
    principle: "所有数据处理需获得用户明确同意"
    implementation:
      - "首次使用时展示数据处理说明"
      - "用户可随时查看、导出、删除自己的数据"
      - "用户可选择退出认知状态记录"
```

---

## 六、安全与可靠性规约

### 6.1 AI安全约束

```yaml
safety_constraints:
  output_bounds:
    description: "所有AI输出必须在预定义的合理范围内"
    rules:
      - "解码输出仅限于预定义的类别集合"
      - "置信度分数严格在[0, 1]范围内"
      - "认知负荷评分严格在[0, 1]范围内"
      - "禁止输出任何医疗诊断或治疗建议"

  anomaly_detection:
    description: "检测AI组件的异常行为"
    monitors:
      - name: "output_distribution_monitor"
        check: "输出分布是否偏离训练时的分布"
        method: "KL散度监控，阈值=0.5"
        action: "告警 + 降级到安全模式"
      - name: "latency_monitor"
        check: "推理延迟是否超过阈值"
        action: "超时则使用缓存的上一次有效输出"
      - name: "confidence_calibration_monitor"
        check: "置信度是否仍然校准良好"
        method: "滑动窗口ECE计算"
        action: "ECE > 0.1时触发重新校准"

  emergency_stop:
    description: "紧急停止机制"
    triggers:
      - "用户主动触发"
      - "连续20次低置信度输出"
      - "系统检测到Agent行为异常"
    action: "立即停止所有Agent处理，保存当前状态，通知用户"
```

### 6.2 模型可靠性要求

```yaml
reliability_requirements:
  model_versioning:
    description: "所有模型必须版本化管理"
    implementation:
      - "每个模型有唯一的版本号 (semantic versioning)"
      - "模型更新前保存checkpoint"
      - "支持一键回滚到任意历史版本"

  reproducibility:
    description: "实验结果必须可复现"
    implementation:
      - "固定随机种子 (seed=42 for all experiments)"
      - "记录完整的训练配置和超参数"
      - "记录数据集版本和划分方式"
      - "记录运行环境（Python版本、库版本、GPU型号）"

  graceful_degradation:
    description: "单个组件故障时系统优雅降级"
    strategies:
      - agent: "Signal Agent"
        failure_mode: "使用最小预处理（仅带通滤波）"
      - agent: "Feature Agent"
        failure_mode: "仅使用时域统计特征"
      - agent: "Decode Agent"
        failure_mode: "使用最近一次有效解码结果"
      - agent: "Cognitive Agent"
        failure_mode: "假设用户处于正常认知状态"
      - agent: "Coordinator Agent"
        failure_mode: "使用预定义的默认调度策略"
      - agent: "Feedback Agent"
        failure_mode: "暂停自适应更新，维持当前参数"
```

---

## 七、可解释性规约

### 7.1 决策解释要求

```yaml
explainability:
  agent_level:
    description: "每个Agent必须能解释自己的输出"
    requirements:
      signal_agent:
        - "标注每个被去除的伪迹成分及其类型"
        - "展示信号质量评估的各维度得分"
      feature_agent:
        - "输出被选择的特征列表及其重要性排序"
        - "可视化关键特征的时频分布"
      decode_agent:
        - "输出各类别的概率分布"
        - "提供Grad-CAM或注意力权重的空间可视化"
        - "标注对决策贡献最大的通道和时间段"
      cognitive_agent:
        - "输出认知状态判断的特征依据"
        - "LLM推理器输出完整的推理链"
      coordinator_agent:
        - "记录每次调度决策的触发规则或LLM推理过程"
        - "输出冲突消解的详细步骤"
      feedback_agent:
        - "记录每次参数更新的触发原因和更新幅度"
        - "展示性能变化趋势"

  system_level:
    description: "系统级别的端到端决策解释"
    requirements:
      - "提供从原始信号到最终输出的完整决策链路"
      - "标注每个Agent在决策中的贡献度（Shapley Value）"
      - "支持决策回溯：给定一个输出，追溯所有参与的Agent和中间结果"
```

### 7.2 审计日志规约

```yaml
audit_logging:
  log_format:
    timestamp: "ISO 8601"
    agent_id: "string"
    event_type: "enum (INPUT/OUTPUT/DECISION/UPDATE/ERROR/COMMUNICATION)"
    event_data:
      input_summary: "dict (输入数据摘要，非原始数据)"
      output_summary: "dict (输出数据摘要)"
      decision_rationale: "string (决策理由)"
      confidence: "float"
      latency_ms: "float"
    
  retention_policy:
    session_logs: "保留至session结束后7天"
    aggregated_metrics: "永久保留"
    model_update_logs: "永久保留"
    
  access_control:
    researcher: "可查看所有日志"
    user: "可查看自己session的日志摘要"
    system: "自动分析日志用于性能优化"
```

---

## 八、评估与验证规约

### 8.1 模型评估标准

```yaml
evaluation_standards:
  statistical_significance:
    method: "Paired t-test or Wilcoxon signed-rank test"
    significance_level: 0.05
    multiple_comparison_correction: "Bonferroni correction"
    
  cross_validation:
    within_subject: "5-fold stratified cross-validation"
    cross_subject: "Leave-one-subject-out cross-validation"
    
  baseline_comparisons:
    - "CSP + LDA (传统BCI基线)"
    - "EEGNet (深度学习基线)"
    - "单Agent系统 (消融实验)"
    - "无Cognitive Agent系统 (消融实验)"
    - "无协同进化系统 (消融实验)"

  ablation_studies:
    - "移除Cognitive Agent的影响"
    - "移除协同进化机制的影响"
    - "移除冲突消解机制的影响"
    - "移除动态特征选择的影响"
    - "各Agent独立运行 vs 协作运行"
```

### 8.2 Multi-Agent特有评估

```yaml
multi_agent_evaluation:
  collaboration_gain:
    definition: "多Agent协作相比最优单Agent的性能提升"
    formula: "gain = (accuracy_multi - accuracy_best_single) / accuracy_best_single"
    target: "≥ 5%"
    
  communication_efficiency:
    definition: "Agent间通信开销占总处理时间的比例"
    target: "≤ 15%"
    
  conflict_resolution_accuracy:
    definition: "冲突场景下正确决策的比例"
    target: "≥ 90%"
    
  agent_utilization:
    definition: "各Agent的平均利用率"
    target: "≥ 60% for all agents"
    
  scalability:
    definition: "增加Agent数量时的性能变化"
    test: "2-Agent, 4-Agent, 6-Agent配置对比"
```

---

## 九、技术债务与已知限制

### 9.1 已知限制

| 限制 | 影响 | 缓解措施 |
|------|------|---------|
| LLM推理延迟 | Cognitive Agent的上下文推理延迟较高（~2s） | 异步推理，不阻塞主解码流程 |
| Shapley Value计算开销 | 精确计算复杂度指数级 | Monte Carlo近似采样 |
| 跨被试泛化 | 脑信号个体差异大 | 迁移学习 + 在线自适应 |
| ErrP检测准确率 | 隐式反馈可能不够准确 | 结合显式反馈交叉验证 |
| 实时性约束 | 多Agent通信增加延迟 | 关键路径优化，非关键Agent异步执行 |

### 9.2 未来扩展方向

- 支持多模态信号融合（EEG + fNIRS + EMG）
- 引入更多专业化Agent（如Language Agent用于语言解码）
- 支持分布式部署（Agent分布在不同计算节点）
- 引入联邦学习实现跨用户的隐私保护协同训练
- 支持实时在线BCI实验（通过LSL协议）

---

*文档版本: v1.0*
*创建日期: 2026-04-01*
*最后更新: 2026-04-01*
*审核状态: 待审核*

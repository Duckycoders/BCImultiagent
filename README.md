# BCI-MACA: Brain-Computer Interface Multi-Agent Collaborative Architecture

A novel Multi-Agent collaborative framework for BCI data decoding and cognitive enhancement.

## Project Structure

```
BCIMULTIAGENT/
├── docs/                          # 文档
│   ├── architecture.md            # 架构设计文档
│   ├── requirements.md            # 需求文档
│   └── ai_specification.md        # AI规约文档
├── src/                           # 源代码
│   ├── agents/                    # Agent实现
│   │   ├── base_agent.py          # Agent基类
│   │   ├── signal_agent.py        # 信号预处理Agent
│   │   ├── feature_agent.py       # 特征提取Agent
│   │   ├── decode_agent.py        # 意图解码Agent
│   │   ├── cognitive_agent.py     # 认知状态Agent
│   │   ├── coordinator_agent.py   # 协调调度Agent
│   │   └── feedback_agent.py      # 反馈自适应Agent
│   ├── communication/             # Agent间通信
│   │   ├── blackboard.py          # 黑板共享记忆
│   │   ├── message.py             # 消息定义
│   │   └── pubsub.py              # 发布-订阅系统
│   ├── models/                    # AI模型
│   │   ├── artifact_detector.py   # 伪迹检测模型
│   │   ├── eegnet.py              # EEGNet特征提取
│   │   ├── mi_decoder.py          # 运动想象解码器
│   │   ├── cognitive_models.py    # 认知状态模型
│   │   └── errp_detector.py       # ErrP检测模型
│   ├── core/                      # 核心模块
│   │   ├── pipeline.py            # 系统流水线
│   │   ├── config.py              # 配置管理
│   │   └── logger.py              # 日志系统
│   └── utils/                     # 工具函数
│       ├── data_loader.py         # 数据加载
│       ├── metrics.py             # 评估指标
│       └── visualization.py       # 可视化
├── configs/                       # 配置文件
│   └── default_config.yaml        # 默认配置
├── experiments/                   # 实验脚本
│   └── run_experiment.py          # 实验入口
└── requirements.txt               # Python依赖
```

## Quick Start

```bash
pip install -r requirements.txt
python experiments/run_experiment.py --config configs/default_config.yaml
```

## Key Innovation

Multi-Agent collaborative decoding with 6 specialized agents:
- **Signal Agent**: Signal acquisition, preprocessing, artifact removal
- **Feature Agent**: Multi-granularity feature extraction and selection
- **Decode Agent**: Intent decoding with ensemble models
- **Cognitive Agent**: Cognitive state assessment and context reasoning
- **Coordinator Agent**: Task scheduling, conflict resolution, result fusion
- **Feedback Agent**: Adaptive learning from explicit/implicit feedback

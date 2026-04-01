"""
CognitiveAgent - 认知状态Agent
负责评估用户的认知状态，包括认知负荷和注意力状态
"""

import numpy as np
from typing import Dict, Any, List
from datetime import datetime
from dataclasses import dataclass
from .base_agent import BaseAgent, AgentStatus, AgentMessage

@dataclass
class CognitiveState:
    """认知状态数据类"""
    timestamp: datetime
    cognitive_load: str
    load_score: float
    attention_state: str
    state_confidence: float


class CognitiveAgent(BaseAgent):
    """
    认知状态Agent
    基于EEG特征评估认知负荷和注意力状态
    """
    
    def __init__(self, agent_id: str, agent_name: str, config: Dict[str, Any] = None):
        """
        初始化CognitiveAgent
        
        Args:
            agent_id: Agent唯一标识符
            agent_name: Agent名称
            config: 配置字典
        """
        super().__init__(agent_id, agent_name, config)
        self.cognitive_state_history: List[CognitiveState] = []
        self.max_history_length = config.get('max_history_length', 100) if config else 100
        self.sfreq = config.get('sfreq', 250) if config else 250
        
    def initialize(self, config: Dict[str, Any]) -> None:
        """
        初始化CognitiveAgent
        
        Args:
            config: 配置字典
        """
        super().initialize(config)
        self.max_history_length = self.config.get('max_history_length', 100)
        self.sfreq = self.config.get('sfreq', 250)
        
    def process(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        处理特征和解码结果，评估认知状态
        
        Args:
            input_data: 包含features和decode_results的字典
            
        Returns:
            包含cognitive_load, attention_state, state_confidence的字典
        """
        self._set_status(AgentStatus.PROCESSING)
        
        features = input_data.get('feature_vector')
        decode_results = input_data.get('decode_results', {})
        
        if features is None:
            self.logger.error("No features found in input")
            self._set_status(AgentStatus.ERROR)
            return {'error': 'No features provided'}
            
        # 评估认知负荷
        load_level, load_score = self._assess_cognitive_load(features)
        
        # 评估注意力状态
        attention_state = self._assess_attention_state(features)
        
        # 计算状态置信度
        state_confidence = self._compute_state_confidence(load_score, attention_state)
        
        # 记录历史状态
        cognitive_state = CognitiveState(
            timestamp=datetime.now(),
            cognitive_load=load_level,
            load_score=load_score,
            attention_state=attention_state,
            state_confidence=state_confidence
        )
        self.cognitive_state_history.append(cognitive_state)
        
        # 限制历史长度
        if len(self.cognitive_state_history) > self.max_history_length:
            self.cognitive_state_history.pop(0)
            
        self._set_status(AgentStatus.IDLE)
        
        return {
            'cognitive_load': load_level,
            'load_score': float(load_score),
            'attention_state': attention_state,
            'state_confidence': float(state_confidence),
            'history_length': len(self.cognitive_state_history)
        }
        
    def _assess_cognitive_load(self, features: np.ndarray) -> tuple[str, float]:
        """
        基于theta/alpha比值评估认知负荷
        
        Args:
            features: 特征向量
            
        Returns:
            (负荷等级, 负荷分数)
        """
        # 在实际应用中，需要从特征中提取theta和alpha功率
        # 这里使用特征的一部分来模拟
        
        # 假设特征中包含theta和alpha的相对功率
        # 使用特征的方差和均值作为替代指标
        feature_variance = np.var(features)
        feature_mean = np.mean(np.abs(features))
        
        # 计算认知负荷分数
        load_score = (feature_variance + feature_mean) / 2.0
        
        # 归一化到[0, 1]
        load_score = np.clip(load_score / 10.0, 0, 1)
        
        # 根据分数确定负荷等级
        if load_score < 0.33:
            load_level = "low"
        elif load_score < 0.67:
            load_level = "medium"
        else:
            load_level = "high"
            
        self.logger.debug(f"Cognitive load: {load_level} (score: {load_score:.3f})")
        return load_level, load_score
        
    def _assess_attention_state(self, features: np.ndarray) -> str:
        """
        基于alpha功率变化评估注意力状态
        
        Args:
            features: 特征向量
            
        Returns:
            注意力状态
        """
        # 使用特征的某些指标来评估注意力
        # 在实际应用中，应该使用alpha波段的功率
        
        # 计算特征的平稳性
        feature_diff = np.diff(features)
        stability = 1.0 / (1.0 + np.std(feature_diff))
        
        # 根据稳定性确定注意力状态
        if stability > 0.7:
            attention_state = "focused"
        elif stability > 0.4:
            attention_state = "moderate"
        else:
            attention_state = "distracted"
            
        self.logger.debug(f"Attention state: {attention_state} (stability: {stability:.3f})")
        return attention_state
        
    def _compute_state_confidence(self, load_score: float, attention_state: str) -> float:
        """
        计算状态评估的置信度
        
        Args:
            load_score: 认知负荷分数
            attention_state: 注意力状态
            
        Returns:
            置信度分数 [0-1]
        """
        # 基于历史状态的一致性计算置信度
        if len(self.cognitive_state_history) < 3:
            return 0.5  # 历史不足，返回中等置信度
            
        # 获取最近的几个状态
        recent_states = self.cognitive_state_history[-3:]
        
        # 计算负荷分数的方差
        load_scores = [state.load_score for state in recent_states]
        load_variance = np.var(load_scores)
        
        # 方差越小，置信度越高
        confidence = 1.0 / (1.0 + load_variance * 10.0)
        
        # 考虑注意力状态的一致性
        attention_states = [state.attention_state for state in recent_states]
        attention_consistency = len(set(attention_states)) / len(attention_states)
        
        # 综合置信度
        final_confidence = 0.7 * confidence + 0.3 * (1.0 - attention_consistency)
        
        self.logger.debug(f"State confidence: {final_confidence:.3f}")
        return final_confidence
        
    def get_cognitive_trend(self, window_size: int = 10) -> Dict[str, Any]:
        """
        获取认知状态趋势
        
        Args:
            window_size: 窗口大小
            
        Returns:
            趋势信息字典
        """
        if len(self.cognitive_state_history) < window_size:
            return {'error': 'Insufficient history'}
            
        recent_states = self.cognitive_state_history[-window_size:]
        
        load_scores = [state.load_score for state in recent_states]
        load_trend = np.polyfit(range(len(load_scores)), load_scores, 1)[0]
        
        attention_counts = {}
        for state in recent_states:
            attention_counts[state.attention_state] = attention_counts.get(state.attention_state, 0) + 1
            
        return {
            'load_trend': float(load_trend),
            'avg_load_score': float(np.mean(load_scores)),
            'attention_distribution': attention_counts,
            'window_size': window_size
        }
        
    def receive_message(self, message: AgentMessage) -> None:
        """
        接收消息
        
        Args:
            message: 接收到的消息对象
        """
        super().receive_message(message)
        
    def send_message(self, target: str, message: AgentMessage) -> None:
        """
        发送消息
        
        Args:
            target: 目标Agent ID
            message: 要发送的消息对象
        """
        super().send_message(target, message)
        
    def get_status(self) -> AgentStatus:
        """
        获取当前状态
        
        Returns:
            当前状态
        """
        return super().get_status()
        
    def update_parameters(self, feedback: Dict[str, Any]) -> None:
        """
        更新参数
        
        Args:
            feedback: 反馈信息
        """
        super().update_parameters(feedback)
        
    def shutdown(self) -> None:
        """
        关闭Agent
        """
        super().shutdown()
        self.cognitive_state_history.clear()

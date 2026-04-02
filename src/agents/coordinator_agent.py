"""
CoordinatorAgent - 协调调度Agent
负责协调多个Agent的输出，执行融合决策
"""

import numpy as np
from typing import Dict, Any, List
from datetime import datetime
from .base_agent import BaseAgent, AgentStatus, AgentMessage

class CoordinatorAgent(BaseAgent):
    """协调调度Agent，收集所有Agent的输出，执行融合决策和冲突解决。"""
    
    def __init__(self, agent_id: str, agent_name: str, config: Dict[str, Any] = None):
        """
        初始化CoordinatorAgent
        
        Args:
            agent_id: Agent唯一标识符
            agent_name: Agent名称
            config: 配置字典
        """
        super().__init__(agent_id, agent_name, config)
        self.agent_weights: Dict[str, float] = {
            'signal_agent': 0.2,
            'feature_agent': 0.2,
            'decode_agent': 0.3,
            'cognitive_agent': 0.3
        }
        self.decision_history: List[Dict[str, Any]] = []
        self.max_history_length = config.get('max_history_length', 50) if config else 50
        
    def initialize(self, config: Dict[str, Any]) -> None:
        """
        初始化CoordinatorAgent
        
        Args:
            config: 配置字典
        """
        super().initialize(config)
        self.agent_weights = self.config.get('agent_weights', self.agent_weights)
        self.max_history_length = self.config.get('max_history_length', 50)
        
    def process(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Collect outputs from all agents, fuse results and resolve conflicts.

        Supports two input formats:
        - Pipeline format: {signal_quality, decode_output, cognitive_output}
        - Legacy format: {signal_output, feature_output, decode_output, cognitive_output}

        Args:
            input_data: Dictionary containing agent outputs.

        Returns:
            Dictionary with final_decision (class label), decision_confidence,
            scheduling_strategy, and conflict_report.
        """
        self._set_status(AgentStatus.PROCESSING)

        # Support both pipeline and legacy input formats
        decode_output = input_data.get('decode_output', {})
        cognitive_output = input_data.get('cognitive_output', {})

        if 'signal_quality' in input_data:
            avg_signal_quality = float(input_data['signal_quality'])
        else:
            signal_output = input_data.get('signal_output', {})
            signal_quality = signal_output.get('channel_quality_scores', np.array([0.5]))
            avg_signal_quality = float(np.mean(signal_quality)) if len(signal_quality) > 0 else 0.5

        # Extract decode results
        decode_result = decode_output.get('predicted_class', 0)
        decode_confidence = decode_output.get('confidence_score', 0.5)

        # Extract cognitive state
        cognitive_state = cognitive_output.get('cognitive_load', 'medium')
        attention_state = cognitive_output.get('attention_state', 'focused')
        cognitive_confidence = cognitive_output.get('state_confidence', 0.5)

        # Fuse agent outputs
        agent_outputs = {
            'decode': decode_output,
            'cognitive': cognitive_output,
        }
        fused_result = self._fuse_results(agent_outputs)

        # Resolve conflicts
        conflict_report = self._resolve_conflicts(
            str(decode_result), attention_state, avg_signal_quality
        )

        # Determine scheduling strategy
        scheduling_strategy = self._determine_scheduling_strategy(
            avg_signal_quality, attention_state
        )

        # Compute final decision confidence
        decision_confidence = self._compute_decision_confidence(
            decode_confidence, cognitive_confidence, avg_signal_quality, conflict_report
        )

        # Apply conflict-based adjustments to the final prediction
        final_prediction = decode_result
        # Extract fatigue level from cognitive output
        fatigue_level = cognitive_output.get('fatigue_level', 'alert')

        if conflict_report['has_conflicts']:
            # If attention is distracted or user is fatigued, reduce confidence
            if attention_state == 'distracted' or fatigue_level == 'fatigued':
                decision_confidence *= 0.7

        # Record decision history
        decision_record = {
            'timestamp': datetime.now(),
            'prediction': final_prediction,
            'confidence': decision_confidence,
            'strategy': scheduling_strategy,
            'signal_quality': avg_signal_quality,
            'cognitive_state': cognitive_state,
            'attention_state': attention_state,
        }
        self.decision_history.append(decision_record)
        if len(self.decision_history) > self.max_history_length:
            self.decision_history.pop(0)

        self._set_status(AgentStatus.IDLE)

        return {
            'final_decision': final_prediction,
            'decision_confidence': float(decision_confidence),
            'scheduling_strategy': scheduling_strategy,
            'conflict_report': conflict_report,
            'fused_result': fused_result,
        }
        
    def _fuse_results(self, agent_outputs: Dict[str, Any]) -> Dict[str, Any]:
        """
        加权融合多Agent输出
        
        Args:
            agent_outputs: 各Agent的输出字典
            
        Returns:
            融合结果
        """
        fused = {}
        
        # 融合特征重要性
        feature_importance = agent_outputs.get('feature', {}).get('feature_importance', {})
        if feature_importance:
            fused['feature_importance'] = feature_importance
            
        # 融合质量指标
        signal_quality = agent_outputs.get('signal', {}).get('channel_quality_scores', np.array([]))
        if len(signal_quality) > 0:
            fused['avg_signal_quality'] = float(np.mean(signal_quality))
            
        # 融合置信度
        decode_conf = agent_outputs.get('decode', {}).get('confidence_score', 0.5)
        cognitive_conf = agent_outputs.get('cognitive', {}).get('state_confidence', 0.5)
        
        total_weight = decode_weight + cognitive_weight
        if total_weight < 1e-10:
            total_weight = 1.0
            self.logger.warning("Agent weights sum to zero, using equal weights")
        fused['weighted_confidence'] = (
            (decode_weight / total_weight) * decode_conf +
            (cognitive_weight / total_weight) * cognitive_conf
        )
        
        self.logger.debug(f"Fused results with weights: {self.agent_weights}")
        return fused
        
    def _resolve_conflicts(self, decode_result: str, cognitive_state: str, 
                          signal_quality: float) -> Dict[str, Any]:
        """
        解决Agent之间的冲突
        
        Args:
            decode_result: 解码结果
            cognitive_state: 认知状态
            signal_quality: 信号质量
            
        Returns:
            冲突报告
        """
        conflicts = []
        
        # 检查信号质量是否过低
        if signal_quality < 0.3:
            conflicts.append({
                'type': 'low_signal_quality',
                'severity': 'high',
                'description': 'Signal quality is too low for reliable decision',
                'action': 'increase_weight_for_signal_agent'
            })
            
        # 检查注意力状态与解码结果是否一致
        if cognitive_state == 'distracted' and decode_result not in ['rest', 'idle']:
            conflicts.append({
                'type': 'attention_decode_mismatch',
                'severity': 'medium',
                'description': 'Distracted attention state but decode result suggests high activity',
                'action': 'adjust_decode_threshold'
            })
            
        # 检查置信度是否过低
        decode_conf = self.agent_weights.get('decode_agent', 0.3)
        if decode_conf < 0.5:
            conflicts.append({
                'type': 'low_decode_confidence',
                'severity': 'low',
                'description': 'Decode confidence is below threshold',
                'action': 'request_more_samples'
            })
            
        conflict_report = {
            'has_conflicts': len(conflicts) > 0,
            'conflict_count': len(conflicts),
            'conflicts': conflicts,
            'resolution_strategy': self._determine_resolution_strategy(conflicts)
        }
        
        self.logger.debug(f"Conflict report: {len(conflicts)} conflicts detected")
        return conflict_report
        
    def _determine_resolution_strategy(self, conflicts: List[Dict[str, Any]]) -> str:
        """
        确定冲突解决策略
        
        Args:
            conflicts: 冲突列表
            
        Returns:
            解决策略
        """
        if not conflicts:
            return 'no_conflict'
            
        # 检查是否有高严重性冲突
        high_severity = any(c['severity'] == 'high' for c in conflicts)
        if high_severity:
            return 'prioritize_signal_quality'
            
        # 检查是否有中等严重性冲突
        medium_severity = any(c['severity'] == 'medium' for c in conflicts)
        if medium_severity:
            return 'weighted_voting'
            
        return 'ignore_minor_conflicts'
        
    def _determine_scheduling_strategy(self, signal_quality: float, 
                                      cognitive_state: str) -> str:
        """
        确定调度策略
        
        Args:
            signal_quality: 信号质量
            cognitive_state: 认知状态
            
        Returns:
            调度策略
        """
        # 基于信号质量和认知状态确定策略
        if signal_quality < 0.4:
            return 'signal_enhancement'
        elif cognitive_state == 'high':
            return 'cognitive_aware'
        elif cognitive_state == 'low':
            return 'fast_response'
        else:
            return 'standard'
            
    def _compute_decision_confidence(self, decode_confidence: float, 
                                    cognitive_confidence: float,
                                    signal_quality: float,
                                    conflict_report: Dict[str, Any]) -> float:
        """
        计算最终决策置信度
        
        Args:
            decode_confidence: 解码置信度
            cognitive_confidence: 认知状态置信度
            signal_quality: 信号质量
            conflict_report: 冲突报告
            
        Returns:
            决策置信度
        """
        # 基础置信度
        base_confidence = (
            self.agent_weights.get('decode_agent', 0.3) * decode_confidence +
            self.agent_weights.get('cognitive_agent', 0.3) * cognitive_confidence
        )
        
        # 信号质量调整
        quality_factor = 0.5 + 0.5 * signal_quality
        
        # 冲突惩罚
        conflict_penalty = 0.0
        if conflict_report['has_conflicts']:
            for conflict in conflict_report['conflicts']:
                if conflict['severity'] == 'high':
                    conflict_penalty += 0.2
                elif conflict['severity'] == 'medium':
                    conflict_penalty += 0.1
                elif conflict['severity'] == 'low':
                    conflict_penalty += 0.05
                    
        # 最终置信度
        final_confidence = base_confidence * quality_factor * (1.0 - conflict_penalty)
        final_confidence = np.clip(final_confidence, 0, 1)
        
        self.logger.debug(f"Decision confidence: {final_confidence:.3f}")
        return final_confidence
        
    def update_agent_weights(self, feedback: Dict[str, Any]) -> None:
        """
        根据反馈更新Agent权重
        
        Args:
            feedback: 反馈信息
        """
        agent_name = feedback.get('agent_name')
        weight_adjustment = feedback.get('weight_adjustment', 0.0)
        
        if agent_name in self.agent_weights:
            old_weight = self.agent_weights[agent_name]
            new_weight = np.clip(old_weight + weight_adjustment, 0, 1)
            self.agent_weights[agent_name] = new_weight
            
            # 重新归一化权重
            total = sum(self.agent_weights.values())
            for key in self.agent_weights:
                self.agent_weights[key] /= total
                
            self.logger.info(f"Updated {agent_name} weight: {old_weight:.3f} -> {new_weight:.3f}")
            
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
        self.decision_history.clear()

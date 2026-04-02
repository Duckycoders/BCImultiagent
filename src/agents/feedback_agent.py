"""
FeedbackAgent - 反馈自适应Agent
负责评估系统性能并触发参数更新
"""

import numpy as np
from typing import Dict, Any, List
from datetime import datetime
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from .base_agent import BaseAgent, AgentStatus, AgentMessage

class FeedbackAgent(BaseAgent):
    """
    反馈自适应Agent
    评估系统性能并根据反馈触发参数更新
    """
    
    def __init__(self, agent_id: str, agent_name: str, config: Dict[str, Any] = None):
        """
        初始化FeedbackAgent
        
        Args:
            agent_id: Agent唯一标识符
            agent_name: Agent名称
            config: 配置字典
        """
        super().__init__(agent_id, agent_name, config)
        self.performance_history: List[Dict[str, Any]] = []
        self.cumulative_feedback = 0
        self.max_history_length = config.get('max_history_length', 100) if config else 100
        self.performance_threshold = config.get('performance_threshold', 0.8) if config else 0.8
        
    def initialize(self, config: Dict[str, Any]) -> None:
        """
        初始化FeedbackAgent
        
        Args:
            config: 配置字典
        """
        super().initialize(config)
        self.max_history_length = self.config.get('max_history_length', 100)
        self.performance_threshold = self.config.get('performance_threshold', 0.8)
        
    def compute_shapley_values(self, agent_accuracies: Dict[str, float], overall_accuracy: float) -> Dict[str, float]:
        """
        使用 Monte Carlo 近似计算每个 Agent 的 Shapley Value
        
        Args:
            agent_accuracies: 各个 Agent 的准确率字典
            overall_accuracy: 系统整体准确率
            
        Returns:
            各个 Agent 的 Shapley Value 字典
        """
        agents = ["signal_agent", "feature_agent", "decode_agent", "cognitive_agent"]
        n_classes = 4
        chance_level = 1.0 / n_classes  # 0.25
        collaboration_gain = 1.05
        n_permutations = 100
        
        shapley_values = {agent: 0.0 for agent in agents}
        
        for _ in range(n_permutations):
            # 随机排列 agents
            permutation = np.random.permutation(agents)
            
            # 计算每个 agent 在当前排列中的边际贡献
            for i, agent in enumerate(permutation):
                # 计算加入该 agent 前的联盟价值 v(S)
                if i == 0:
                    # 空集
                    v_s = chance_level
                else:
                    # 前面的 agents 形成的联盟
                    previous_agents = permutation[:i]
                    if len(previous_agents) == 1:
                        # 单个 agent
                        v_s = agent_accuracies[previous_agents[0]]
                    else:
                        # 多个 agent：加权平均 * 协作增益因子
                        avg_acc = np.mean([agent_accuracies[a] for a in previous_agents])
                        v_s = avg_acc * collaboration_gain
                
                # 计算加入该 agent 后的联盟价值 v(S ∪ {i})
                if i == len(agents) - 1:
                    # 全集
                    v_s_union_i = overall_accuracy
                else:
                    # 加入当前 agent 后的联盟
                    current_agents = permutation[:i+1]
                    if len(current_agents) == 1:
                        # 单个 agent
                        v_s_union_i = agent_accuracies[agent]
                    else:
                        # 多个 agent：加权平均 * 协作增益因子
                        avg_acc = np.mean([agent_accuracies[a] for a in current_agents])
                        v_s_union_i = avg_acc * collaboration_gain
                
                # 边际贡献
                marginal_contribution = v_s_union_i - v_s
                
                # 累加到该 agent 的 Shapley Value
                shapley_values[agent] += marginal_contribution
        
        # 计算平均值
        for agent in agents:
            shapley_values[agent] /= n_permutations
            
        self.logger.debug(f"Shapley values computed: {shapley_values}")
        return shapley_values
        
    def process(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        处理用户反馈和系统输出，评估性能并触发更新
        
        Args:
            input_data: 包含user_feedback和system_output的字典
            
        Returns:
            包含performance_metrics, update_dispatched, update_details的字典
        """
        self._set_status(AgentStatus.PROCESSING)
        
        user_feedback = input_data.get('user_feedback', {})
        system_output = input_data.get('system_output', {})
        
        # 评估性能
        performance_metrics = self._evaluate_performance(
            system_output.get('predictions', []),
            user_feedback.get('ground_truth', [])
        )
        
        # 计算更新信号
        update_signal = self._compute_update_signal(user_feedback)
        
        # 决定是否需要更新
        update_dispatched = False
        update_details = {}
        
        # 检查性能是否低于阈值
        if performance_metrics.get('accuracy', 1.0) < self.performance_threshold:
            # 确定目标Agent
            target_agents = self._determine_target_agents(performance_metrics)
            
            # 分发更新
            update_details = self._dispatch_updates(update_signal, target_agents)
            update_dispatched = True
            
        # 记录性能历史
        performance_record = {
            'timestamp': datetime.now(),
            'metrics': performance_metrics,
            'feedback': user_feedback,
            'update_dispatched': update_dispatched
        }
        self.performance_history.append(performance_record)
        
        # 限制历史长度
        if len(self.performance_history) > self.max_history_length:
            self.performance_history.pop(0)
            
        # 更新累计反馈计数
        self.cumulative_feedback += 1
        
        # 如果 input_data 中包含 agent_accuracies，计算 Shapley Values
        shapley_values = {}
        if 'agent_accuracies' in input_data and 'overall_accuracy' in input_data:
            shapley_values = self.compute_shapley_values(
                input_data['agent_accuracies'],
                input_data['overall_accuracy']
            )
        
        self._set_status(AgentStatus.IDLE)
        
        return {
            'performance_metrics': performance_metrics,
            'update_dispatched': update_dispatched,
            'update_details': update_details,
            'cumulative_feedback': self.cumulative_feedback,
            'shapley_values': shapley_values
        }
        
    def _evaluate_performance(self, predictions: List[Any], 
                            ground_truth: List[Any]) -> Dict[str, float]:
        """
        评估系统性能
        
        Args:
            predictions: 预测结果列表
            ground_truth: 真实标签列表
            
        Returns:
            性能指标字典
        """
        if not predictions or not ground_truth or len(predictions) != len(ground_truth):
            return {
                'accuracy': 0.0,
                'precision': 0.0,
                'recall': 0.0,
                'f1_score': 0.0,
                'error': 'Invalid prediction or ground truth data'
            }
            
        try:
            accuracy = accuracy_score(ground_truth, predictions)
            precision = precision_score(ground_truth, predictions, average='weighted', zero_division=0)
            recall = recall_score(ground_truth, predictions, average='weighted', zero_division=0)
            f1 = f1_score(ground_truth, predictions, average='weighted', zero_division=0)
            
            metrics = {
                'accuracy': float(accuracy),
                'precision': float(precision),
                'recall': float(recall),
                'f1_score': float(f1)
            }
            
            self.logger.debug(f"Performance metrics: {metrics}")
            return metrics
            
        except Exception as e:
            self.logger.error(f"Error evaluating performance: {e}")
            return {
                'accuracy': 0.0,
                'precision': 0.0,
                'recall': 0.0,
                'f1_score': 0.0,
                'error': str(e)
            }
            
    def _compute_update_signal(self, feedback: Dict[str, Any]) -> Dict[str, Any]:
        """
        计算更新信号
        
        Args:
            feedback: 用户反馈
            
        Returns:
            更新信号字典
        """
        update_signal = {
            'timestamp': datetime.now().isoformat(),
            'feedback_type': feedback.get('type', 'implicit'),
            'feedback_value': feedback.get('value', 0.0),
            'adjustments': {}
        }
        
        # 根据反馈类型计算调整
        feedback_type = feedback.get('type', 'implicit')
        
        if feedback_type == 'explicit':
            # 显式反馈，直接使用用户提供的调整
            update_signal['adjustments'] = feedback.get('adjustments', {})
        elif feedback_type == 'implicit':
            # 隐式反馈，基于性能计算调整
            performance = feedback.get('performance', {})
            accuracy = performance.get('accuracy', 0.5)
            
            if accuracy < self.performance_threshold:
                # 性能低于阈值，增加学习率或调整权重
                update_signal['adjustments'] = {
                    'increase_learning_rate': True,
                    'adjust_agent_weights': True,
                    'retrain_model': accuracy < self.performance_threshold * 0.8
                }
            else:
                # 性能良好，保持当前配置
                update_signal['adjustments'] = {
                    'maintain_current_config': True
                }
                
        self.logger.debug(f"Update signal computed: {update_signal}")
        return update_signal
        
    def _determine_target_agents(self, performance_metrics: Dict[str, float]) -> List[str]:
        """
        确定需要更新的目标Agent
        
        Args:
            performance_metrics: 性能指标
            
        Returns:
            目标Agent列表
        """
        target_agents = []
        
        accuracy = performance_metrics.get('accuracy', 0.0)
        precision = performance_metrics.get('precision', 0.0)
        recall = performance_metrics.get('recall', 0.0)
        
        # 根据性能指标确定需要更新的Agent
        if accuracy < self.performance_threshold:
            target_agents.append('decode_agent')
            
        if precision < self.performance_threshold:
            target_agents.append('feature_agent')
            
        if recall < self.performance_threshold:
            target_agents.append('cognitive_agent')
            
        # 如果性能都很差，更新所有Agent
        if all(metric < self.performance_threshold for metric in [accuracy, precision, recall]):
            target_agents = ['signal_agent', 'feature_agent', 'decode_agent', 'cognitive_agent', 'coordinator_agent']
            
        self.logger.debug(f"Target agents for update: {target_agents}")
        return target_agents
        
    def _dispatch_updates(self, update_signal: Dict[str, Any], 
                         target_agents: List[str]) -> Dict[str, Any]:
        """
        分发更新到目标Agent
        
        Args:
            update_signal: 更新信号
            target_agents: 目标Agent列表
            
        Returns:
            更新详情
        """
        update_details = {
            'update_signal': update_signal,
            'target_agents': target_agents,
            'dispatch_status': {},
            'dispatched_at': datetime.now().isoformat()
        }
        
        # 为每个目标Agent准备更新
        for agent_name in target_agents:
            agent_update = self._prepare_agent_update(agent_name, update_signal)
            update_details['dispatch_status'][agent_name] = {
                'update': agent_update,
                'status': 'prepared'
            }
            
        self.logger.info(f"Updates dispatched to {len(target_agents)} agents")
        return update_details
        
    def _prepare_agent_update(self, agent_name: str, 
                            update_signal: Dict[str, Any]) -> Dict[str, Any]:
        """
        为特定Agent准备更新
        
        Args:
            agent_name: Agent名称
            update_signal: 更新信号
            
        Returns:
            Agent更新内容
        """
        adjustments = update_signal.get('adjustments', {})
        
        agent_update = {
            'agent_name': agent_name,
            'timestamp': update_signal['timestamp'],
            'parameters': {}
        }
        
        # 根据Agent类型准备不同的更新
        if agent_name == 'decode_agent':
            if adjustments.get('retrain_model', False):
                agent_update['parameters']['retrain'] = True
                agent_update['parameters']['increase_epochs'] = True
                
        elif agent_name == 'coordinator_agent':
            if adjustments.get('adjust_agent_weights', True):
                # 基于性能调整权重
                agent_update['parameters']['adjust_weights'] = True
                
        elif agent_name == 'signal_agent':
            agent_update['parameters']['optimize_filters'] = True
            
        elif agent_name == 'feature_agent':
            agent_update['parameters']['adjust_feature_selection'] = True
            
        return agent_update
        
    def get_performance_trend(self, window_size: int = 10) -> Dict[str, Any]:
        """
        获取性能趋势
        
        Args:
            window_size: 窗口大小
            
        Returns:
            趋势信息
        """
        if len(self.performance_history) < window_size:
            return {'error': 'Insufficient history'}
            
        recent_records = self.performance_history[-window_size:]
        
        accuracies = [record['metrics'].get('accuracy', 0.0) for record in recent_records]
        precisions = [record['metrics'].get('precision', 0.0) for record in recent_records]
        recalls = [record['metrics'].get('recall', 0.0) for record in recent_records]
        
        # 计算趋势（线性回归斜率）
        x = np.arange(len(accuracies))
        accuracy_trend = np.polyfit(x, accuracies, 1)[0]
        precision_trend = np.polyfit(x, precisions, 1)[0]
        recall_trend = np.polyfit(x, recalls, 1)[0]
        
        return {
            'accuracy_trend': float(accuracy_trend),
            'precision_trend': float(precision_trend),
            'recall_trend': float(recall_trend),
            'avg_accuracy': float(np.mean(accuracies)),
            'avg_precision': float(np.mean(precisions)),
            'avg_recall': float(np.mean(recalls)),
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
        self.performance_history.clear()

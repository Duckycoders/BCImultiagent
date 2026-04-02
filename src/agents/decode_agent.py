"""
DecodeAgent - 意图解码Agent
负责基于特征进行分类和意图识别
"""

import numpy as np
from typing import Dict, Any, List, Tuple
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix
import warnings
import torch
import torch.nn as nn
import torch.optim as optim
from .base_agent import BaseAgent, AgentStatus, AgentMessage

class DecodeAgent(BaseAgent):
    """
    意图解码Agent
    使用机器学习模型进行分类和意图识别
    """
    
    def __init__(self, agent_id: str, agent_name: str, config: Dict[str, Any] = None):
        """
        初始化DecodeAgent
        
        Args:
            agent_id: Agent唯一标识符
            agent_name: Agent名称
            config: 配置字典
        """
        super().__init__(agent_id, agent_name, config)
        
        # 根据配置选择模型类型
        self.model_type = self.config.get("model_type", "eegnet").lower()
        
        if self.model_type == "eegnet":
            # EEGNet 模式
            from src.models.eegnet import EEGNet
            n_channels = self.config.get("n_channels", 64)
            n_samples = self.config.get("n_samples", 1000)  # sfreq * 4 = 1000
            n_classes = self.config.get("n_classes", 4)
            
            self.model = EEGNet(n_channels=n_channels, n_samples=n_samples, n_classes=n_classes)
            self.scaler = None
            self.optimizer = None
            self.criterion = nn.CrossEntropyLoss()
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.model.to(self.device)
        else:
            # LDA 模式（默认/回退）
            self.model = LinearDiscriminantAnalysis()
            self.scaler = StandardScaler()
            self.optimizer = None
            self.criterion = None
            self.device = None
        
        self.is_trained = False
        self.class_names: List[str] = []
        self.n_classes = 0
        
    def initialize(self, config: Dict[str, Any]) -> None:
        """
        初始化DecodeAgent
        
        Args:
            config: 配置字典
        """
        super().initialize(config)
        self.class_names = self.config.get('class_names', [])
        self.n_classes = len(self.class_names)
        
    def process(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        处理输入数据，执行分类
        
        Args:
            input_data: 根据模型类型包含不同数据的字典
                - EEGNet模式: 包含cleaned_data [n_channels, n_samples]
                - LDA模式: 包含feature_vector
            
        Returns:
            包含predicted_class, class_probabilities, confidence_score, uncertainty的字典
        """
        self._set_status(AgentStatus.PROCESSING)
        
        if not self.is_trained:
            self.logger.warning("Model not trained, using random prediction")
            self._set_status(AgentStatus.ERROR)
            return {'error': 'Model not trained'}
        
        if self.model_type == "eegnet":
            # EEGNet 模式：使用 cleaned_data
            cleaned_data = input_data.get('cleaned_data')
            if cleaned_data is None:
                self.logger.error("No cleaned_data found in input")
                self._set_status(AgentStatus.ERROR)
                return {'error': 'No cleaned_data provided'}
            
            # 转换为 torch tensor: [1, 1, n_channels, n_samples]
            if isinstance(cleaned_data, np.ndarray):
                cleaned_data = torch.FloatTensor(cleaned_data)
            cleaned_data = cleaned_data.unsqueeze(0).unsqueeze(0).to(self.device)
            
            # 前向传播
            self.model.eval()
            with torch.no_grad():
                logits = self.model(cleaned_data)
                class_probabilities = torch.softmax(logits, dim=1).cpu().numpy()[0]
            
            # 预测
            predicted_idx = np.argmax(class_probabilities)
            predicted_class = self.class_names[predicted_idx] if self.class_names else str(predicted_idx)
            confidence_score = class_probabilities[predicted_idx]
            
        else:
            # LDA 模式：使用 feature_vector
            feature_vector = input_data.get('feature_vector')
            if feature_vector is None:
                self.logger.error("No feature_vector found in input")
                self._set_status(AgentStatus.ERROR)
                return {'error': 'No feature_vector provided'}
            
            # 标准化特征
            feature_scaled = self.scaler.transform(feature_vector.reshape(1, -1))
            
            # 预测
            predicted_class, class_probabilities, confidence_score = self._predict_with_confidence(feature_scaled)
        
        # 估计不确定性
        uncertainty = self._estimate_uncertainty(class_probabilities)
        
        self._set_status(AgentStatus.IDLE)
        
        return {
            'predicted_class': predicted_class,
            'class_probabilities': class_probabilities.tolist(),
            'confidence_score': float(confidence_score),
            'uncertainty': float(uncertainty),
            'n_classes': self.n_classes
        }
        
    def _predict_with_confidence(self, features: np.ndarray) -> Tuple[str, np.ndarray, float]:
        """
        带置信度的预测
        
        Args:
            features: 标准化后的特征向量
            
        Returns:
            (预测类别, 类别概率, 置信度)
        """
        # 获取预测概率
        probabilities = self.model.predict_proba(features)[0]
        
        # 获取预测类别
        predicted_idx = np.argmax(probabilities)
        predicted_class = self.class_names[predicted_idx] if self.class_names else str(predicted_idx)
        
        # 计算置信度（最大概率）
        confidence_score = probabilities[predicted_idx]
        
        self.logger.debug(f"Prediction: {predicted_class}, confidence: {confidence_score:.3f}")
        return predicted_class, probabilities, confidence_score
        
    def _estimate_uncertainty(self, probabilities: np.ndarray) -> float:
        """
        基于预测概率的熵估计不确定性
        
        Args:
            probabilities: 类别概率向量
            
        Returns:
            不确定性分数（熵）
        """
        # 避免log(0)
        eps = 1e-10
        probabilities = np.clip(probabilities, eps, 1 - eps)
        
        # 计算熵
        entropy = -np.sum(probabilities * np.log(probabilities))
        
        # 归一化到[0, 1]
        max_entropy = np.log(len(probabilities))
        normalized_entropy = entropy / (max_entropy + 1e-10)
        
        self.logger.debug(f"Uncertainty (entropy): {normalized_entropy:.3f}")
        return normalized_entropy
        
    def train(self, data: np.ndarray, labels: np.ndarray) -> Dict[str, Any]:
        """
        训练分类模型
        
        Args:
            data: 根据模型类型不同
                - EEGNet模式: cleaned_data_list [n_trials, n_channels, n_samples]
                - LDA模式: features [n_samples, n_features]
            labels: 标签向量 [n_samples]
            
        Returns:
            训练结果字典
        """
        self._set_status(AgentStatus.PROCESSING)
        
        if self.model_type == "eegnet":
            # EEGNet 模式：使用 cleaned_data_list
            if isinstance(data, np.ndarray):
                data = torch.FloatTensor(data)
            
            # 转换为 torch tensor: [n_trials, 1, n_channels, n_samples]
            data = data.unsqueeze(1).to(self.device)
            labels_tensor = torch.LongTensor(labels).to(self.device)
            
            # 设置模型为训练模式
            self.model.train()
            
            # 创建优化器
            if self.optimizer is None:
                self.optimizer = optim.Adam(self.model.parameters(), lr=0.001)
            
            # 训练
            n_epochs = 50
            batch_size = 16
            n_samples = len(data)
            
            for epoch in range(n_epochs):
                epoch_loss = 0.0
                for i in range(0, n_samples, batch_size):
                    batch_data = data[i:i+batch_size]
                    batch_labels = labels_tensor[i:i+batch_size]
                    
                    self.optimizer.zero_grad()
                    outputs = self.model(batch_data)
                    loss = self.criterion(outputs, batch_labels)
                    loss.backward()
                    self.optimizer.step()
                    
                    epoch_loss += loss.item()
                
                if (epoch + 1) % 10 == 0:
                    self.logger.debug(f"Epoch {epoch+1}/{n_epochs}, Loss: {epoch_loss/n_samples:.4f}")
            
            # 计算训练准确率
            self.model.eval()
            with torch.no_grad():
                outputs = self.model(data)
                predictions = torch.argmax(outputs, dim=1).cpu().numpy()
                train_accuracy = accuracy_score(labels, predictions)
            
            self.logger.info(f"EEGNet model trained with accuracy: {train_accuracy:.3f}")
            
        else:
            # LDA 模式：使用 features
            features = data
            
            # 标准化特征
            features_scaled = self.scaler.fit_transform(features)
            
            # 训练模型
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self.model.fit(features_scaled, labels)
            
            # 计算训练准确率
            predictions = self.model.predict(features_scaled)
            train_accuracy = accuracy_score(labels, predictions)
            
            self.logger.info(f"LDA model trained with accuracy: {train_accuracy:.3f}")
        
        self.is_trained = True
        
        # 获取类别名称
        unique_labels = np.unique(labels)
        self.class_names = [str(label) for label in unique_labels]
        self.n_classes = len(unique_labels)
        
        self._set_status(AgentStatus.IDLE)
        
        return {
            'train_accuracy': float(train_accuracy),
            'n_samples': len(data),
            'n_classes': self.n_classes,
            'class_names': self.class_names
        }
        
    def evaluate(self, data: np.ndarray, labels: np.ndarray) -> Dict[str, Any]:
        """
        评估模型性能
        
        Args:
            data: 根据模型类型不同
                - EEGNet模式: cleaned_data_list [n_trials, n_channels, n_samples]
                - LDA模式: features [n_samples, n_features]
            labels: 真实标签
            
        Returns:
            评估结果字典
        """
        if not self.is_trained:
            return {'error': 'Model not trained'}
        
        if self.model_type == "eegnet":
            # EEGNet 模式：使用 cleaned_data_list
            if isinstance(data, np.ndarray):
                data = torch.FloatTensor(data)
            
            # 转换为 torch tensor: [n_trials, 1, n_channels, n_samples]
            data = data.unsqueeze(1).to(self.device)
            
            # 设置模型为评估模式
            self.model.eval()
            
            # 预测
            with torch.no_grad():
                outputs = self.model(data)
                predictions = torch.argmax(outputs, dim=1).cpu().numpy()
                probabilities = torch.softmax(outputs, dim=1).cpu().numpy()
            
            # 计算指标
            accuracy = accuracy_score(labels, predictions)
            conf_matrix = confusion_matrix(labels, predictions).tolist()
            
            # 计算平均置信度
            confidences = np.max(probabilities, axis=1)
            avg_confidence = np.mean(confidences)
            
            return {
                'accuracy': float(accuracy),
                'confusion_matrix': conf_matrix,
                'avg_confidence': float(avg_confidence),
                'n_samples': len(data)
            }
        else:
            # LDA 模式：使用 features
            features = data
            
            # 标准化特征
            features_scaled = self.scaler.transform(features)
            
            # 预测
            predictions = self.model.predict(features_scaled)
            probabilities = self.model.predict_proba(features_scaled)
            
            # 计算指标
            accuracy = accuracy_score(labels, predictions)
            conf_matrix = confusion_matrix(labels, predictions).tolist()
            
            # 计算平均置信度
            confidences = np.max(probabilities, axis=1)
            avg_confidence = np.mean(confidences)
            
            return {
                'accuracy': float(accuracy),
                'confusion_matrix': conf_matrix,
                'avg_confidence': float(avg_confidence),
                'n_samples': len(features)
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
        self.model = None
        self.scaler = None
        self.optimizer = None
        self.criterion = None
        self.is_trained = False
        self.class_names.clear()

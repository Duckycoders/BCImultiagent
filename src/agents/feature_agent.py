"""
FeatureAgent - 特征提取Agent
负责从清洗后的EEG信号中提取多维特征
"""

import numpy as np
from typing import Dict, Any, List
from scipy import signal, stats
from scipy.fft import fft, fftfreq
from .base_agent import BaseAgent, AgentStatus, AgentMessage

class FeatureAgent(BaseAgent):
    """特征提取Agent，提取时域、频域和空域特征。"""
    
    def __init__(self, agent_id: str, agent_name: str, config: Dict[str, Any] = None):
        """
        初始化FeatureAgent
        
        Args:
            agent_id: Agent唯一标识符
            agent_name: Agent名称
            config: 配置字典
        """
        super().__init__(agent_id, agent_name, config)
        self.sfreq = config.get('sfreq', 250) if config else 250
        self.feature_names: List[str] = []
        
    def initialize(self, config: Dict[str, Any]) -> None:
        """
        初始化FeatureAgent
        
        Args:
            config: 配置字典
        """
        super().initialize(config)
        self.sfreq = self.config.get('sfreq', 250)
        
    def process(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        处理清洗后的EEG数据，提取特征
        
        Args:
            input_data: 包含cleaned_data的字典
            
        Returns:
            包含feature_vector, feature_names, feature_importance的字典
        """
        self._set_status(AgentStatus.PROCESSING)
        
        # Clear feature names to prevent accumulation across calls
        self.feature_names.clear()
        
        cleaned_data = input_data.get('cleaned_data')
        if cleaned_data is None:
            self.logger.error("No cleaned_data found in input")
            self._set_status(AgentStatus.ERROR)
            return {'error': 'No cleaned_data provided'}
            
        sfreq = input_data.get('sfreq', self.sfreq)
        
        # 提取时域特征
        temporal_features = self._extract_temporal_features(cleaned_data)
        
        # 提取频域特征
        spectral_features = self._extract_spectral_features(cleaned_data, sfreq)
        
        # 提取空域特征
        spatial_features = self._extract_spatial_features(cleaned_data)
        
        # 合并所有特征
        feature_vector = np.concatenate([
            temporal_features,
            spectral_features,
            spatial_features
        ])
        
        # 计算特征重要性
        feature_importance = self._compute_feature_importance(
            temporal_features, spectral_features, spatial_features
        )
        
        self._set_status(AgentStatus.IDLE)
        
        return {
            'feature_vector': feature_vector,
            'feature_names': self.feature_names,
            'feature_importance': feature_importance,
            'n_features': len(feature_vector)
        }
        
    def _extract_temporal_features(self, data: np.ndarray) -> np.ndarray:
        """
        提取时域特征
        
        Args:
            data: 输入数据 [n_channels, n_samples]
            
        Returns:
            时域特征向量
        """
        n_channels = data.shape[0]
        features = []
        
        for i in range(n_channels):
            channel_data = data[i, :]
            
            # 基本统计特征
            mean_val = np.mean(channel_data)
            std_val = np.std(channel_data)
            var_val = np.var(channel_data)
            skew_val = stats.skew(channel_data)
            kurt_val = stats.kurtosis(channel_data)
            
            # Hjorth parameters (Hjorth, 1970)
            activity = np.var(channel_data)
            dx = np.diff(channel_data)
            ddx = np.diff(dx)
            mobility = np.sqrt(np.var(dx) / (activity + 1e-10))
            # Complexity = Mobility(dx) / Mobility(x)
            mobility_dx = np.sqrt(np.var(ddx) / (np.var(dx) + 1e-10))
            complexity = mobility_dx / (mobility + 1e-10)
            
            # RMS
            rms = np.sqrt(np.mean(channel_data ** 2))
            
            # 峰值特征
            peak_to_peak = np.max(channel_data) - np.min(channel_data)
            
            channel_features = [
                mean_val, std_val, var_val, skew_val, kurt_val,
                activity, mobility, complexity, rms, peak_to_peak
            ]
            
            features.extend(channel_features)
            
            # 添加特征名称
            feature_prefix = f'ch{i}_temporal_'
            temporal_names = [
                'mean', 'std', 'var', 'skew', 'kurtosis',
                'activity', 'mobility', 'complexity', 'rms', 'peak_to_peak'
            ]
            for name in temporal_names:
                self.feature_names.append(f'{feature_prefix}{name}')
                
        self.logger.debug(f"Extracted {len(features)} temporal features")
        return np.array(features)
        
    def _extract_spectral_features(self, data: np.ndarray, sfreq: float) -> np.ndarray:
        """
        提取频域特征
        
        Args:
            data: 输入数据
            sfreq: 采样频率
            
        Returns:
            频域特征向量
        """
        n_channels = data.shape[0]
        features = []
        
        # 频段定义
        bands = {
            'delta': (0.5, 4),
            'theta': (4, 8),
            'alpha': (8, 13),
            'beta': (13, 30),
            'gamma': (30, 45)
        }
        
        for i in range(n_channels):
            channel_data = data[i, :]
            
            # Compute PSD via Welch's method (2-second window for ~0.5 Hz resolution)
            nperseg = min(int(2 * sfreq), len(channel_data))
            freqs, psd = signal.welch(channel_data, fs=sfreq, nperseg=nperseg,
                                      noverlap=nperseg // 2, window='hann')
            
            # Compute band powers (half-open intervals to avoid double-counting)
            band_powers = {}
            for band_name, (low, high) in bands.items():
                idx = np.logical_and(freqs >= low, freqs < high)
                band_power = np.mean(psd[idx])
                band_powers[band_name] = band_power
                
                # 相对功率
                total_power = np.mean(psd)
                relative_power = band_power / (total_power + 1e-10)
                
                features.append(band_power)
                features.append(relative_power)
                
                self.feature_names.append(f'ch{i}_spectral_{band_name}_power')
                self.feature_names.append(f'ch{i}_spectral_{band_name}_relative')
                
            # Spectral entropy (normalized to [0, 1] using log2)
            psd_norm = psd / (np.sum(psd) + 1e-10)
            max_entropy = np.log2(max(len(psd_norm), 2))
            spectral_entropy = -np.sum(psd_norm * np.log2(psd_norm + 1e-10))
            spectral_entropy = spectral_entropy / (max_entropy + 1e-10)
            features.append(spectral_entropy)
            self.feature_names.append(f'ch{i}_spectral_entropy')
            
            # 主频
            dominant_freq_idx = np.argmax(psd)
            dominant_freq = freqs[dominant_freq_idx]
            features.append(dominant_freq)
            self.feature_names.append(f'ch{i}_dominant_freq')
            
        self.logger.debug(f"Extracted {len(features)} spectral features")
        return np.array(features)
        
    def _extract_spatial_features(self, data: np.ndarray) -> np.ndarray:
        """
        提取空域特征（通道间相关性）
        
        Args:
            data: 输入数据
            
        Returns:
            空域特征向量
        """
        n_channels = data.shape[0]
        features = []
        
        # 计算通道间相关系数矩阵
        corr_matrix = np.corrcoef(data)
        
        # 提取上三角部分（不包括对角线）
        upper_tri_indices = np.triu_indices(n_channels, k=1)
        correlations = corr_matrix[upper_tri_indices]
        
        # 统计相关系数
        mean_corr = np.mean(correlations)
        std_corr = np.std(correlations)
        max_corr = np.max(correlations)
        min_corr = np.min(correlations)
        
        features.extend([mean_corr, std_corr, max_corr, min_corr])
        self.feature_names.extend([
            'spatial_mean_corr', 'spatial_std_corr',
            'spatial_max_corr', 'spatial_min_corr'
        ])
        
        # 相关系数的统计分布
        corr_hist, _ = np.histogram(correlations, bins=10, range=(-1, 1))
        corr_hist_norm = corr_hist / (np.sum(corr_hist) + 1e-10)
        features.extend(corr_hist_norm)
        
        for i in range(len(corr_hist_norm)):
            self.feature_names.append(f'spatial_corr_hist_bin{i}')
            
        self.logger.debug(f"Extracted {len(features)} spatial features")
        return np.array(features)
        
    def _compute_feature_importance(self, temporal: np.ndarray, 
                                   spectral: np.ndarray, 
                                   spatial: np.ndarray) -> Dict[str, float]:
        """
        计算特征重要性
        
        Args:
            temporal: 时域特征
            spectral: 频域特征
            spatial: 空域特征
            
        Returns:
            特征重要性字典
        """
        # 基于方差的重要性
        temporal_importance = np.var(temporal)
        spectral_importance = np.var(spectral)
        spatial_importance = np.var(spatial)
        
        total = temporal_importance + spectral_importance + spatial_importance
        
        importance = {
            'temporal': float(temporal_importance / (total + 1e-10)),
            'spectral': float(spectral_importance / (total + 1e-10)),
            'spatial': float(spatial_importance / (total + 1e-10))
        }
        
        self.logger.debug(f"Feature importance: {importance}")
        return importance
        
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
        self.feature_names.clear()

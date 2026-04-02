"""
SignalAgent - 信号预处理Agent
负责EEG信号的预处理，包括滤波、伪迹去除和质量评估
"""

import numpy as np
from typing import Dict, Any
from scipy import signal
from scipy.stats import kurtosis as scipy_kurtosis
import mne
from mne.preprocessing import ICA
from .base_agent import BaseAgent, AgentStatus, AgentMessage, MessageType, MessagePriority


class SignalAgent(BaseAgent):
    """
    信号预处理Agent
    执行带通滤波、陷波滤波、ICA伪迹去除和信号质量评估
    """
    
    def __init__(self, agent_id: str, agent_name: str, config: Dict[str, Any] = None):
        """
        初始化SignalAgent
        
        Args:
            agent_id: Agent唯一标识符
            agent_name: Agent名称
            config: 配置字典，包含采样频率、通道名称等
        """
        super().__init__(agent_id, agent_name, config)
        self.sfreq = config.get('sfreq', 250) if config else 250
        self.ch_names = config.get('ch_names', None) if config else None
        self.ica = None
        self.bandpass_low = 0.5
        self.bandpass_high = 45.0
        self.notch_freq = 50.0
        
    def initialize(self, config: Dict[str, Any]) -> None:
        """
        初始化SignalAgent
        
        Args:
            config: 配置字典
        """
        super().initialize(config)
        self.sfreq = self.config.get('sfreq', 250)
        self.ch_names = self.config.get('ch_names', None)
        self.bandpass_low = self.config.get('bandpass_low', 0.5)
        self.bandpass_high = self.config.get('bandpass_high', 45.0)
        self.notch_freq = self.config.get('notch_freq', 50.0)
        
    def process(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        处理原始EEG数据
        
        Args:
            input_data: 包含raw_data的字典
            
        Returns:
            包含cleaned_data, channel_quality_scores, artifact_report的字典
        """
        self._set_status(AgentStatus.PROCESSING)
        
        raw_data = input_data.get('raw_data')
        if raw_data is None:
            self.logger.error("No raw_data found in input")
            self._set_status(AgentStatus.ERROR)
            return {'error': 'No raw_data provided'}
            
        # 执行带通滤波
        bandpass_filtered = self._bandpass_filter(raw_data)
        
        # 执行陷波滤波
        notch_filtered = self._notch_filter(bandpass_filtered)
        
        # ICA伪迹去除
        ica_cleaned = self._detect_artifacts(notch_filtered)
        
        # 评估通道质量
        quality_scores = self._assess_channel_quality(ica_cleaned)
        
        # 生成伪迹报告
        artifact_report = self._generate_artifact_report(ica_cleaned)
        
        self._set_status(AgentStatus.IDLE)
        
        return {
            'cleaned_data': ica_cleaned,
            'channel_quality_scores': quality_scores,
            'artifact_report': artifact_report,
            'sfreq': self.sfreq
        }
        
    def _bandpass_filter(self, data: np.ndarray) -> np.ndarray:
        """
        执行带通滤波（0.5-45Hz）
        
        Args:
            data: 输入数据 [n_channels, n_samples]
            
        Returns:
            滤波后的数据
        """
        nyquist = self.sfreq / 2
        low = self.bandpass_low / nyquist
        high = self.bandpass_high / nyquist
        
        b, a = signal.butter(4, [low, high], btype='band')
        filtered = signal.filtfilt(b, a, data, axis=1)
        
        self.logger.debug(f"Applied bandpass filter: {self.bandpass_low}-{self.bandpass_high} Hz")
        return filtered
        
    def _notch_filter(self, data: np.ndarray) -> np.ndarray:
        """
        执行陷波滤波（50Hz）
        
        Args:
            data: 输入数据
            
        Returns:
            滤波后的数据
        """
        notch_freqs = np.arange(self.notch_freq, self.sfreq/2, self.notch_freq)
        filtered = data.copy()
        
        for freq in notch_freqs:
            q = 30.0
            b, a = signal.iirnotch(freq, q, self.sfreq)
            filtered = signal.filtfilt(b, a, filtered, axis=1)
            
        self.logger.debug(f"Applied notch filter at {self.notch_freq} Hz")
        return filtered
        
    def _detect_artifacts(self, data: np.ndarray) -> np.ndarray:
        """
        使用ICA检测并去除伪迹
        
        Args:
            data: 输入数据
            
        Returns:
            去除伪迹后的数据
        """
        n_channels, n_samples = data.shape
        
        # 创建MNE Raw对象
        if self.ch_names is None:
            self.ch_names = [f'ch{i}' for i in range(n_channels)]
            
        info = mne.create_info(ch_names=self.ch_names, sfreq=self.sfreq, ch_types='eeg')
        raw = mne.io.RawArray(data, info)
        
        # 拟合ICA
        n_components = min(10, n_channels - 1) if n_channels > 1 else 1
        self.ica = ICA(n_components=n_components, random_state=42, max_iter=200)
        self.ica.fit(raw)
        
        # 检测眼电伪迹（优雅降级：无EOG通道时跳过）
        artifact_indices = []
        try:
            eog_indices, _ = self.ica.find_bads_eog(raw)
            artifact_indices.extend(eog_indices)
        except RuntimeError:
            self.logger.debug("No EOG channels available, skipping EOG artifact detection")
        
        # 基于统计异常检测伪迹成分（作为EOG检测的补充/替代）
        ica_sources = self.ica.get_sources(raw).get_data()
        for comp_idx in range(ica_sources.shape[0]):
            comp_kurtosis = abs(scipy_kurtosis(ica_sources[comp_idx], fisher=True))
            if comp_kurtosis > 3.0 and comp_idx not in artifact_indices:
                artifact_indices.append(comp_idx)
        
        self.ica.exclude = artifact_indices
        
        # 应用ICA
        raw_cleaned = self.ica.apply(raw)
        
        self.logger.debug(f"ICA removed {len(artifact_indices)} artifact components")
        return raw_cleaned.get_data()
        
    def _assess_channel_quality(self, data: np.ndarray) -> np.ndarray:
        """
        评估每个通道的信号质量
        
        Args:
            data: 输入数据
            
        Returns:
            每个通道的质量分数 [0-1]
        """
        n_channels = data.shape[0]
        quality_scores = np.zeros(n_channels)
        
        # 计算所有通道的中位数方差，用于相对归一化
        all_variances = np.var(data, axis=1)
        median_variance = np.median(all_variances)
        
        for i in range(n_channels):
            channel_data = data[i, :]
            
            # 计算信号质量指标
            variance = np.var(channel_data)
            
            # 计算过零率 (Zero Crossing Rate)
            zero_crossings = np.sum(np.diff(np.sign(channel_data)) != 0)
            zcr = zero_crossings / len(channel_data)
            
            # 计算频谱熵 (Spectral Entropy)
            freqs, psd = signal.welch(channel_data, fs=self.sfreq)
            psd_norm = psd / (np.sum(psd) + 1e-10)
            spectral_entropy = -np.sum(psd_norm * np.log2(psd_norm + 1e-10))
            # 归一化频谱熵到 [0, 1]
            max_entropy = np.log2(len(psd_norm))
            entropy_score = spectral_entropy / max_entropy
            
            # 相对归一化（相对于中位数方差）
            variance_score = 1.0 / (1.0 + variance / (median_variance + 1e-10))
            
            # 归一化过零率（假设合理的ZCR范围是0-0.5）
            zcr_score = 1.0 / (1.0 + zcr * 10.0)
            
            # 综合评分公式：0.4 * variance_score + 0.3 * zcr_score + 0.3 * entropy_score
            quality_scores[i] = 0.4 * variance_score + 0.3 * zcr_score + 0.3 * entropy_score
            quality_scores[i] = np.clip(quality_scores[i], 0, 1)
            
        self.logger.debug(f"Channel quality scores: mean={np.mean(quality_scores):.3f}")
        return quality_scores
        
    def _generate_artifact_report(self, data: np.ndarray) -> Dict[str, Any]:
        """
        生成伪迹检测报告
        
        Args:
            data: 输入数据
            
        Returns:
            伪迹报告字典
        """
        n_channels, n_samples = data.shape
        
        # 检测异常值
        threshold = 5.0
        outlier_count = np.sum(np.abs(data) > threshold)
        
        # 计算信号质量指标
        snr = 10 * np.log10(np.var(data) / (np.var(data) * 0.01 + 1e-10))
        
        report = {
            'total_samples': n_samples,
            'outlier_count': int(outlier_count),
            'outlier_ratio': float(outlier_count / (n_channels * n_samples)),
            'estimated_snr': float(np.mean(snr)),
            'ica_components_removed': len(self.ica.exclude) if self.ica else 0
        }
        
        self.logger.debug(f"Artifact report: {report}")
        return report
        
    def receive_message(self, message: AgentMessage) -> None:
        """
        接收消息
        
        Args:
            message: 接收到的消息对象
        """
        super().receive_message(message)
        
        if message.message_type == MessageType.CONTROL:
            if message.payload.get('action') == 'update_filter_params':
                self.bandpass_low = message.payload.get('bandpass_low', self.bandpass_low)
                self.bandpass_high = message.payload.get('bandpass_high', self.bandpass_high)
                self.notch_freq = message.payload.get('notch_freq', self.notch_freq)
                self.logger.info("Filter parameters updated")
                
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
        self.ica = None

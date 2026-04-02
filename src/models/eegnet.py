"""
EEGNet - 深度学习模型用于EEG分类
基于EEGNet架构的PyTorch实现
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class EEGNet(nn.Module):
    """
    EEGNet模型
    紧凑的卷积神经网络用于EEG信号分类
    
    参考文献:
    Lawhern, V. J., Solon, A. J., Waytowich, N. R., et al. (2018).
    EEGNet: a compact convolutional neural network for EEG-based
    brain-computer interfaces.
    Journal of neural engineering, 15(5), 056013.
    """
    
    def __init__(self, n_channels: int, n_samples: int, n_classes: int, 
                 dropout_rate: float = 0.5):
        """
        初始化EEGNet模型
        
        Args:
            n_channels: EEG通道数
            n_samples: 每个样本的时间点数
            n_classes: 分类类别数
            dropout_rate: Dropout率
        """
        super(EEGNet, self).__init__()
        
        # EEGNet超参数
        self.F1 = 8  # 第一个卷积层的滤波器数量
        self.D = 2   # 深度乘数
        self.F2 = self.F1 * self.D  # 第二个卷积层的滤波器数量
        self.kernel_length = 64
        self.n_classes = n_classes
        
        # 第一层：时间卷积
        self.temporal_conv = nn.Conv2d(
            1, self.F1,
            kernel_size=(1, self.kernel_length),
            padding=(0, self.kernel_length // 2),
            bias=False
        )
        self.batch_norm1 = nn.BatchNorm2d(self.F1)
        
        # 第二层：深度卷积
        self.depthwise_conv = nn.Conv2d(
            self.F1, self.F1 * self.D,
            kernel_size=(n_channels, 1),
            groups=self.F1,
            bias=False
        )
        self.batch_norm2 = nn.BatchNorm2d(self.F1 * self.D)
        self.activation1 = nn.ELU()
        self.avg_pool1 = nn.AvgPool2d((1, 4))
        self.dropout1 = nn.Dropout(dropout_rate)
        
        # 第三层：可分离卷积
        self.separable_conv_depthwise = nn.Conv2d(
            self.F1 * self.D, self.F1 * self.D,
            kernel_size=(1, 16),
            padding=(0, 8),
            groups=self.F1 * self.D,
            bias=False
        )
        self.separable_conv_pointwise = nn.Conv2d(
            self.F1 * self.D, self.F2,
            kernel_size=(1, 1),
            bias=False
        )
        self.batch_norm3 = nn.BatchNorm2d(self.F2)
        self.activation2 = nn.ELU()
        self.avg_pool2 = nn.AvgPool2d((1, 8))
        self.dropout2 = nn.Dropout(dropout_rate)
        
        # 分类头将在第一次 forward 时动态创建
        self.classification_head = None
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入张量 [batch_size, 1, n_channels, n_samples]
            
        Returns:
            输出张量 [batch_size, n_classes]
        """
        # 第一层：时间卷积
        x = self.temporal_conv(x)
        x = self.batch_norm1(x)
        
        # 第二层：深度卷积
        x = self.depthwise_conv(x)
        x = self.batch_norm2(x)
        x = self.activation1(x)
        x = self.avg_pool1(x)
        x = self.dropout1(x)
        
        # 第三层：可分离卷积
        x = self.separable_conv_depthwise(x)
        x = self.separable_conv_pointwise(x)
        x = self.batch_norm3(x)
        x = self.activation2(x)
        x = self.avg_pool2(x)
        x = self.dropout2(x)
        
        # 展平
        x = x.reshape(x.size(0), -1)
        
        # 动态创建分类头（第一次运行时）
        if self.classification_head is None:
            flattened_dim = x.size(1)
            self.classification_head = nn.Linear(flattened_dim, self.n_classes).to(x.device)
        
        # 分类
        x = self.classification_head(x)
        
        return x
        
    def get_feature_maps(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        获取中间特征图用于可视化
        
        Args:
            x: 输入张量
            
        Returns:
            (第一层特征图, 第二层特征图, 第三层特征图)
        """
        # 第一层
        feat1 = self.temporal_conv(x)
        feat1 = self.batch_norm1(feat1)
        
        # 第二层
        feat2 = self.depthwise_conv(feat1)
        feat2 = self.batch_norm2(feat2)
        feat2 = self.activation1(feat2)
        
        # 第三层
        feat3 = self.separable_conv_depthwise(feat2)
        feat3 = self.separable_conv_pointwise(feat3)
        feat3 = self.batch_norm3(feat3)
        feat3 = self.activation2(feat3)
        
        return feat1, feat2, feat3


class TemporalConv(nn.Module):
    """
    时间卷积模块
    """
    
    def __init__(self, n_filters: int = 8, kernel_length: int = 64):
        """
        初始化时间卷积模块
        
        Args:
            n_filters: 滤波器数量
            kernel_length: 卷积核长度
        """
        super(TemporalConv, self).__init__()
        self.conv = nn.Conv2d(
            1, n_filters,
            kernel_size=(1, kernel_length),
            padding=(0, kernel_length // 2),
            bias=False
        )
        self.batch_norm = nn.BatchNorm2d(n_filters)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入张量
            
        Returns:
            输出张量
        """
        x = self.conv(x)
        x = self.batch_norm(x)
        return x


class DepthwiseConv(nn.Module):
    """
    深度卷积模块
    """
    
    def __init__(self, n_filters: int = 8, depth_multiplier: int = 2, 
                 n_channels: int = None):
        """
        初始化深度卷积模块
        
        Args:
            n_filters: 输入滤波器数量
            depth_multiplier: 深度乘数
            n_channels: 通道数
        """
        super(DepthwiseConv, self).__init__()
        self.conv = nn.Conv2d(
            n_filters, n_filters * depth_multiplier,
            kernel_size=(n_channels, 1),
            groups=n_filters,
            bias=False
        )
        self.batch_norm = nn.BatchNorm2d(n_filters * depth_multiplier)
        self.activation = nn.ELU()
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入张量
            
        Returns:
            输出张量
        """
        x = self.conv(x)
        x = self.batch_norm(x)
        x = self.activation(x)
        return x


class SeparableConv(nn.Module):
    """
    可分离卷积模块
    """
    
    def __init__(self, in_channels: int, out_channels: int = 16, 
                 kernel_size: Tuple[int, int] = (1, 16)):
        """
        初始化可分离卷积模块
        
        Args:
            in_channels: 输入通道数
            out_channels: 输出通道数
            kernel_size: 卷积核大小
        """
        super(SeparableConv, self).__init__()
        padding = (0, kernel_size[1] // 2)
        
        # 深度卷积
        self.depthwise = nn.Conv2d(
            in_channels, in_channels,
            kernel_size=kernel_size,
            padding=padding,
            groups=in_channels,
            bias=False
        )
        
        # 逐点卷积
        self.pointwise = nn.Conv2d(
            in_channels, out_channels,
            kernel_size=(1, 1),
            bias=False
        )
        
        self.batch_norm = nn.BatchNorm2d(out_channels)
        self.activation = nn.ELU()
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入张量
            
        Returns:
            输出张量
        """
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.batch_norm(x)
        x = self.activation(x)
        return x


class ClassificationHead(nn.Module):
    """
    分类头模块
    """
    
    def __init__(self, in_features: int, n_classes: int, dropout_rate: float = 0.5):
        """
        初始化分类头
        
        Args:
            in_features: 输入特征维度
            n_classes: 分类类别数
            dropout_rate: Dropout率
        """
        super(ClassificationHead, self).__init__()
        self.dropout = nn.Dropout(dropout_rate)
        self.linear = nn.Linear(in_features, n_classes)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入张量
            
        Returns:
            输出张量
        """
        x = self.dropout(x)
        x = self.linear(x)
        return x
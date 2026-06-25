"""
基准 CNN 模型（一维卷积 + 全局平均池化）
适用于原始振动/力信号的直接分类，不依赖 STFT 预处理

网络结构：
    输入 (B, C, T) → Conv1d × 4 → 全局平均池化 → Dropout → FC → 输出

参考文献：
    LeCun et al., "Gradient-Based Learning Applied to Document Recognition", 1998
    Li et al., "A CNN-Based Tool Condition Monitoring Using Vibration Signals", 2020
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class ConvBlock1D(nn.Module):
    """
    一维卷积基本块：Conv1d → BN → ReLU → MaxPool
    """
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        pool_size: int = 2,
    ):
        super().__init__()
        self.conv = nn.Conv1d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=kernel_size // 2, bias=False
        )
        self.bn = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool1d(pool_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(self.relu(self.bn(self.conv(x))))


class ToolWearCNN(nn.Module):
    """
    刀具磨损分类基准 CNN 模型（一维卷积）。

    Args:
        in_channels:  输入信号通道数（即传感器通道数）
        num_classes:  输出类别数（默认3：正常/轻度/严重）
        dropout:      全连接层 Dropout 比率
    """

    def __init__(
        self,
        in_channels: int = 6,
        num_classes: int = 3,
        dropout: float = 0.5,
    ):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock1D(in_channels, 64,  kernel_size=7, pool_size=4),
            ConvBlock1D(64,          128, kernel_size=5, pool_size=4),
            ConvBlock1D(128,         256, kernel_size=3, pool_size=2),
            ConvBlock1D(256,         256, kernel_size=3, pool_size=2),
        )
        self.gap = nn.AdaptiveAvgPool1d(1)   # 全局平均池化
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.6),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, T) 输入信号批次

        Returns:
            logits: (B, num_classes)
        """
        feat = self.features(x)    # (B, 256, T')
        feat = self.gap(feat)      # (B, 256, 1)
        return self.classifier(feat)

    def get_feature_dim(self) -> int:
        """返回特征维度（分类头输入维度）"""
        return 256


def build_cnn_model(in_channels: int = 6, num_classes: int = 3) -> ToolWearCNN:
    """工厂函数：创建并初始化 CNN 模型"""
    model = ToolWearCNN(in_channels=in_channels, num_classes=num_classes)
    _init_weights(model)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[CNN] 参数量: {n_params:,}")
    return model


def _init_weights(model: nn.Module) -> None:
    """He 初始化（适合 ReLU 激活）"""
    for m in model.modules():
        if isinstance(m, (nn.Conv1d, nn.Linear)):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.BatchNorm1d):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)


if __name__ == "__main__":
    # 快速自测
    model = build_cnn_model(in_channels=6, num_classes=3)
    x = torch.randn(8, 6, 1024)   # batch=8, 6通道, 1024采样点
    logits = model(x)
    print(f"输入: {x.shape} → 输出: {logits.shape}")
    assert logits.shape == (8, 3), "输出维度错误"
    print("CNN 模型自测通过 ✓")

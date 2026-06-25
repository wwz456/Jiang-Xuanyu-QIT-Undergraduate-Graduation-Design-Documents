"""
CNN-LSTM 混合模型
先用一维卷积提取局部频域特征，再用 LSTM 建模时间依赖关系

网络结构：
    输入 (B, C, T) → Conv1d 特征提取 → 调整维度 → BiLSTM → 注意力池化 → 分类头

优势：同时捕捉信号的频域局部特征和时序长程依赖，在刀具磨损识别中表现优秀

参考文献：
    Zhao et al., "Convolutional Neural Network Structures with LSTM for Fault Diagnosis", 2019
"""

import torch
import torch.nn as nn
from src.models.lstm_model import SelfAttention


class ToolWearCNNLSTM(nn.Module):
    """
    CNN-LSTM 混合模型。

    Args:
        in_channels:  输入信号通道数
        num_classes:  输出类别数
        cnn_channels: CNN 各层输出通道数列表
        lstm_hidden:  LSTM 隐层维度
        lstm_layers:  LSTM 层数
        dropout:      Dropout 比率
    """

    def __init__(
        self,
        in_channels: int = 6,
        num_classes: int = 3,
        cnn_channels: list = None,
        lstm_hidden: int = 128,
        lstm_layers: int = 2,
        dropout: float = 0.4,
    ):
        super().__init__()
        if cnn_channels is None:
            cnn_channels = [64, 128, 256]

        # ---- CNN 特征提取器 ----
        layers = []
        in_ch = in_channels
        for out_ch in cnn_channels:
            layers += [
                nn.Conv1d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm1d(out_ch),
                nn.ReLU(inplace=True),
                nn.MaxPool1d(2),
            ]
            in_ch = out_ch
        self.cnn = nn.Sequential(*layers)
        self.cnn_out_channels = cnn_channels[-1]  # 256

        # ---- BiLSTM 时序建模 ----
        self.lstm = nn.LSTM(
            input_size=self.cnn_out_channels,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
            bidirectional=True,
        )
        lstm_out_dim = lstm_hidden * 2  # 双向

        # ---- 自注意力 ----
        self.attention = SelfAttention(lstm_out_dim)

        # ---- 分类头 ----
        self.classifier = nn.Sequential(
            nn.LayerNorm(lstm_out_dim),
            nn.Dropout(dropout),
            nn.Linear(lstm_out_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, T)

        Returns:
            logits: (B, num_classes)
        """
        feat = self.cnn(x)               # (B, 256, T/8)
        feat = feat.permute(0, 2, 1)     # (B, T/8, 256) 调整为LSTM输入格式
        h, _ = self.lstm(feat)           # (B, T/8, lstm_hidden*2)
        context = self.attention(h)      # (B, lstm_hidden*2)
        return self.classifier(context)


def build_cnn_lstm_model(in_channels: int = 6, num_classes: int = 3) -> ToolWearCNNLSTM:
    """工厂函数"""
    model = ToolWearCNNLSTM(
        in_channels=in_channels,
        num_classes=num_classes,
        cnn_channels=[64, 128, 256],
        lstm_hidden=128,
        lstm_layers=2,
        dropout=0.4,
    )
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[CNN-LSTM] 参数量: {n_params:,}")
    return model


if __name__ == "__main__":
    model = build_cnn_lstm_model(in_channels=6, num_classes=3)
    x = torch.randn(8, 6, 1024)
    out = model(x)
    print(f"输入: {x.shape} → 输出: {out.shape}")
    assert out.shape == (8, 3)
    print("CNN-LSTM 模型自测通过 ✓")

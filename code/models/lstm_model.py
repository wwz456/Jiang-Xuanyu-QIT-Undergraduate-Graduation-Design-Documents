"""
LSTM 模型（双向 LSTM + 注意力机制）
适用于时序特征建模，捕捉刀具磨损信号的时间依赖关系

网络结构：
    输入 (B, T, C) → 双向LSTM × 2层 → 自注意力权重 → 加权池化 → Dropout → FC

参考文献：
    Hochreiter & Schmidhuber, "Long Short-Term Memory", Neural Computation, 1997
    Zhao et al., "Convolutional LSTM Network: A Machine Learning Approach for Tool Wear", 2019
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SelfAttention(nn.Module):
    """
    轻量级自注意力模块，为 LSTM 输出的每个时间步分配重要性权重。

    对 LSTM 输出做软注意力，突出与磨损状态最相关的时间帧。
    """
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.attn = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """
        Args:
            h: LSTM 输出, shape (B, T, H)

        Returns:
            context: 注意力加权上下文向量, shape (B, H)
        """
        scores = self.attn(h).squeeze(-1)           # (B, T)
        weights = torch.softmax(scores, dim=-1)      # (B, T) 归一化
        context = (weights.unsqueeze(-1) * h).sum(1) # (B, H)
        return context


class ToolWearLSTM(nn.Module):
    """
    刀具磨损分类 LSTM 模型（双向 + 注意力）。

    Args:
        in_channels:   输入通道数（特征维度）
        hidden_size:   LSTM 隐层维度
        num_layers:    LSTM 层数
        num_classes:   输出类别数
        dropout:       Dropout 比率
        bidirectional: 是否使用双向 LSTM
    """

    def __init__(
        self,
        in_channels: int = 6,
        hidden_size: int = 128,
        num_layers: int = 2,
        num_classes: int = 3,
        dropout: float = 0.5,
        bidirectional: bool = True,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.bidirectional = bidirectional
        self.directions = 2 if bidirectional else 1

        self.lstm = nn.LSTM(
            input_size=in_channels,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        lstm_out_dim = hidden_size * self.directions
        self.attention = SelfAttention(lstm_out_dim)
        self.classifier = nn.Sequential(
            nn.LayerNorm(lstm_out_dim),
            nn.Dropout(dropout),
            nn.Linear(lstm_out_dim, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, T) 多通道信号 → 内部转置为 (B, T, C) 输入LSTM

        Returns:
            logits: (B, num_classes)
        """
        x = x.permute(0, 2, 1)            # (B, T, C)
        h, _ = self.lstm(x)                # (B, T, H*directions)
        context = self.attention(h)        # (B, H*directions)
        return self.classifier(context)


def build_lstm_model(in_channels: int = 6, num_classes: int = 3) -> ToolWearLSTM:
    """工厂函数：创建双向LSTM模型"""
    model = ToolWearLSTM(
        in_channels=in_channels,
        hidden_size=128,
        num_layers=2,
        num_classes=num_classes,
        dropout=0.5,
        bidirectional=True,
    )
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[BiLSTM] 参数量: {n_params:,}")
    return model


if __name__ == "__main__":
    model = build_lstm_model(in_channels=6, num_classes=3)
    x = torch.randn(8, 6, 256)
    out = model(x)
    print(f"输入: {x.shape} → 输出: {out.shape}")
    assert out.shape == (8, 3)
    print("LSTM 模型自测通过 ✓")

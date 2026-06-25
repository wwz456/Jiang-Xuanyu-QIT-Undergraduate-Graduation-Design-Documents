"""
VGG-16 迁移学习模型
以 ImageNet 预训练权重为起点，对 STFT 时频图像进行特征提取与微调

迁移学习策略：
    1. 加载 VGG-16 的 ImageNet 预训练卷积特征提取器
    2. 冻结前 10 个卷积层（保留通用低层特征）
    3. 仅微调 block4/block5（适应时频图纹理特征）
    4. 替换原三层全连接为轻量化两层结构（减少过拟合）

相比 ResNet-18，VGG-16 参数量更大，感受野更宽，适合捕捉谱图中的宽频带特征

参考文献：
    Simonyan & Zisserman, "Very Deep Convolutional Networks for Large-Scale Image Recognition", ICLR 2015
"""

import torch
import torch.nn as nn
from torchvision.models import vgg16, VGG16_Weights
from typing import Optional


class ToolWearVGG16(nn.Module):
    """
    VGG-16 迁移学习分类/回归模型。

    Args:
        num_classes:    分类数（1 表示回归）
        pretrained:     是否加载 ImageNet 预训练权重
        freeze_until:   冻结特征提取器的前 N 层（按 features 索引）
        dropout:        全连接层 Dropout 率
    """

    def __init__(
        self,
        num_classes: int = 3,
        pretrained: bool = True,
        freeze_until: int = 24,   # VGG-16 features 共31层，冻结前24层
        dropout: float = 0.5,
    ):
        super().__init__()
        self.task = "regression" if num_classes == 1 else "classification"

        weights = VGG16_Weights.IMAGENET1K_V1 if pretrained else None
        vgg = vgg16(weights=weights)

        # 提取卷积特征提取器
        self.features = vgg.features
        self.avgpool = nn.AdaptiveAvgPool2d((7, 7))

        # 冻结前 freeze_until 层
        for i, layer in enumerate(self.features.children()):
            if i < freeze_until:
                for param in layer.parameters():
                    param.requires_grad = False

        in_features = 512 * 7 * 7   # VGG-16 特征维度

        # 轻量化全连接头（替代原始三层 4096-4096 全连接）
        if self.task == "classification":
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Linear(in_features, 1024),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(1024, 256),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout * 0.6),
                nn.Linear(256, num_classes),
            )
        else:
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Linear(in_features, 1024),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(1024, 128),
                nn.ReLU(inplace=True),
                nn.Linear(128, 1),
                nn.ReLU(),   # 磨损量非负
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 3, 224, 224) STFT 时频图像

        Returns:
            分类: (B, num_classes) | 回归: (B, 1)
        """
        feat = self.features(x)
        feat = self.avgpool(feat)
        return self.classifier(feat)

    def unfreeze_all(self) -> None:
        """全量解冻，用于第二阶段精细调优"""
        for param in self.parameters():
            param.requires_grad = True


def build_vgg16_classifier(num_classes: int = 3, pretrained: bool = True) -> ToolWearVGG16:
    """创建 VGG-16 分类模型"""
    model = ToolWearVGG16(num_classes=num_classes, pretrained=pretrained)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"[VGG-16] 总参数: {total:,} | 可训练参数: {trainable:,} "
          f"({trainable/total*100:.1f}%)")
    return model


def build_vgg16_regressor(pretrained: bool = True) -> ToolWearVGG16:
    """创建 VGG-16 回归模型"""
    model = ToolWearVGG16(num_classes=1, pretrained=pretrained)
    return model


if __name__ == "__main__":
    print("=== VGG-16 分类模型 ===")
    model = build_vgg16_classifier(num_classes=3, pretrained=False)
    x = torch.randn(2, 3, 224, 224)
    out = model(x)
    print(f"输入: {x.shape} → 输出: {out.shape}")
    assert out.shape == (2, 3)
    print("VGG-16 模型自测通过 ✓")

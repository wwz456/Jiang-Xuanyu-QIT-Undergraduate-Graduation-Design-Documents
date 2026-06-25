"""
ResNet-18 迁移学习模型
以 ImageNet 预训练权重为起点，对 STFT 时频图像进行微调训练

迁移学习策略：
    1. 加载 ImageNet 预训练的 ResNet-18 权重
    2. 冻结浅层特征提取层（layer1/layer2），保留底层纹理/边缘特征
    3. 解冻深层（layer3/layer4）进行领域适应微调
    4. 替换最终全连接层为三分类/回归输出

参考文献：
    He et al., "Deep Residual Learning for Image Recognition", CVPR 2016
    Yosinski et al., "How transferable are features in deep neural networks?", NeurIPS 2014
"""

import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights
from typing import Optional


class ToolWearResNet18(nn.Module):
    """
    ResNet-18 迁移学习分类/回归模型。

    Args:
        num_classes:    分类数；若为 1 则为回归模式
        pretrained:     是否加载 ImageNet 预训练权重
        freeze_layers:  冻结的层名前缀列表，默认冻结前两个残差块
        dropout:        分类头 Dropout 率
    """

    def __init__(
        self,
        num_classes: int = 3,
        pretrained: bool = True,
        freeze_layers: Optional[list] = None,
        dropout: float = 0.4,
    ):
        super().__init__()
        self.task = "regression" if num_classes == 1 else "classification"

        # 加载预训练骨干
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = resnet18(weights=weights)
        self.in_features = backbone.fc.in_features  # 512

        # 去掉原始分类头，仅保留特征提取部分
        self.backbone = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
            backbone.layer1,
            backbone.layer2,
            backbone.layer3,
            backbone.layer4,
            backbone.avgpool,
        )

        # 冻结指定层参数
        if freeze_layers is None:
            freeze_layers = ["0", "1", "2", "3", "4", "5"]  # conv1~layer2
        for name, param in self.backbone.named_parameters():
            if any(name.startswith(lyr) for lyr in freeze_layers):
                param.requires_grad = False

        # 自定义分类/回归头
        if self.task == "classification":
            self.head = nn.Sequential(
                nn.Flatten(),
                nn.Dropout(dropout),
                nn.Linear(self.in_features, 256),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout * 0.5),
                nn.Linear(256, num_classes),
            )
        else:
            self.head = nn.Sequential(
                nn.Flatten(),
                nn.Dropout(dropout),
                nn.Linear(self.in_features, 256),
                nn.ReLU(inplace=True),
                nn.Linear(256, 1),       # 回归输出单神经元
                nn.ReLU(),               # 磨损量非负约束
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: STFT 时频图像, shape (B, 3, 224, 224)

        Returns:
            分类: (B, num_classes) 未归一化 logits
            回归: (B, 1) 预测磨损量
        """
        feat = self.backbone(x)   # (B, 512, 1, 1)
        return self.head(feat)

    def unfreeze_all(self) -> None:
        """解冻全部参数（用于全量微调阶段）"""
        for param in self.parameters():
            param.requires_grad = True


def build_resnet18_classifier(num_classes: int = 3, pretrained: bool = True) -> ToolWearResNet18:
    """创建 ResNet-18 分类模型"""
    model = ToolWearResNet18(num_classes=num_classes, pretrained=pretrained)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"[ResNet-18] 总参数: {total:,} | 可训练参数: {trainable:,} "
          f"({trainable/total*100:.1f}%)")
    return model


def build_resnet18_regressor(pretrained: bool = True) -> ToolWearResNet18:
    """创建 ResNet-18 回归模型（磨损量预测）"""
    model = ToolWearResNet18(num_classes=1, pretrained=pretrained)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"[ResNet-18 回归] 总参数: {total:,} | 可训练参数: {trainable:,}")
    return model


if __name__ == "__main__":
    print("=== ResNet-18 分类模型 ===")
    cls_model = build_resnet18_classifier(num_classes=3, pretrained=False)
    x = torch.randn(4, 3, 224, 224)
    out = cls_model(x)
    print(f"输入: {x.shape} → 分类输出: {out.shape}")
    assert out.shape == (4, 3)

    print("\n=== ResNet-18 回归模型 ===")
    reg_model = build_resnet18_regressor(pretrained=False)
    out_reg = reg_model(x)
    print(f"输入: {x.shape} → 回归输出: {out_reg.shape}")
    assert out_reg.shape == (4, 1)
    print("ResNet-18 模型自测通过 ✓")

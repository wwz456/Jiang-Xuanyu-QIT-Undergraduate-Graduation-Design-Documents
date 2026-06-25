"""
PyTorch Dataset 封装模块
统一封装分类任务与回归任务的数据集，支持在线 STFT 变换与数据增强
"""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from typing import Tuple, Optional, Callable
from pathlib import Path


class ToolWearDataset(Dataset):
    """
    刀具磨损数据集封装（分类任务）。

    支持两种模式：
    1. 原始信号模式（task="1d"）：直接返回一维多通道信号，用于 CNN/LSTM
    2. 时频图像模式（task="2d"）：在线做 STFT 转图像，用于 ResNet/VGG

    Args:
        signals:    原始信号，np.ndarray, shape (N, C, T)
        labels:     分类标签，np.ndarray, shape (N,)
        task:       "1d" 或 "2d"
        transform:  可选的额外变换函数（用于数据增强）
        channel:    STFT 时使用的信号通道索引（task="2d" 时有效）
    """

    def __init__(
        self,
        signals: np.ndarray,
        labels: np.ndarray,
        task: str = "2d",
        transform: Optional[Callable] = None,
        channel: int = 0,
    ):
        assert task in ("1d", "2d"), "task 参数只能为 '1d' 或 '2d'"
        self.signals = torch.from_numpy(signals).float()  # (N, C, T)
        self.labels = torch.from_numpy(labels).long()     # (N,)
        self.task = task
        self.transform = transform
        self.channel = channel

        if task == "2d":
            from src.data_preprocessing.stft_transform import signal_to_image_tensor
            self._stft_fn = signal_to_image_tensor

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        sig = self.signals[idx]   # (C, T)
        label = self.labels[idx]

        if self.task == "1d":
            x = sig  # 直接返回 (C, T)
        else:
            # 取指定通道做 STFT → (3, 224, 224)
            x_np = sig[self.channel].numpy()
            img = self._stft_fn(x_np)          # np.ndarray (3, 224, 224)
            x = torch.from_numpy(img).float()

        if self.transform is not None:
            x = self.transform(x)

        return x, label


class ToolWearRegressionDataset(Dataset):
    """
    刀具磨损数据集封装（回归任务）。
    返回时频图像张量与磨损量（μm）。
    """

    def __init__(
        self,
        signals: np.ndarray,
        wear_values: np.ndarray,
        transform: Optional[Callable] = None,
        channel: int = 0,
    ):
        self.signals = torch.from_numpy(signals).float()
        self.wear_values = torch.from_numpy(wear_values).float()
        self.transform = transform
        self.channel = channel
        from src.data_preprocessing.stft_transform import signal_to_image_tensor
        self._stft_fn = signal_to_image_tensor

    def __len__(self) -> int:
        return len(self.wear_values)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x_np = self.signals[idx, self.channel].numpy()
        img = self._stft_fn(x_np)
        x = torch.from_numpy(img).float()
        if self.transform is not None:
            x = self.transform(x)
        y = self.wear_values[idx].unsqueeze(0)   # (1,) 用于MSELoss
        return x, y


def get_imagenet_normalize():
    """返回 ImageNet 标准化变换（用于 ResNet/VGG 预训练权重）"""
    from torchvision import transforms
    return transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )


def get_augmentation_transform(train: bool = True):
    """
    返回训练/验证数据增强 transform 流水线。
    训练集使用随机翻转+随机色彩抖动，验证集仅做归一化。
    """
    from torchvision import transforms
    normalize = get_imagenet_normalize()
    if train:
        return transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.3),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            normalize,
        ])
    else:
        return transforms.Compose([normalize])


def build_dataloaders(
    signals: np.ndarray,
    labels: np.ndarray,
    wear_values: Optional[np.ndarray] = None,
    task: str = "classification",
    val_ratio: float = 0.2,
    batch_size: int = 32,
    num_workers: int = 4,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader]:
    """
    将数据集按比例分为训练集/验证集，返回 DataLoader 对。

    Args:
        signals:      原始信号 (N, C, T)
        labels:       分类标签 (N,)
        wear_values:  磨损量 (N,)，task="regression" 时必须提供
        task:         "classification" 或 "regression"
        val_ratio:    验证集比例
        batch_size:   批大小
        num_workers:  数据加载线程数
        seed:         随机种子

    Returns:
        train_loader, val_loader
    """
    torch.manual_seed(seed)
    n = len(labels)
    n_val = int(n * val_ratio)
    n_train = n - n_val

    if task == "classification":
        full_dataset = ToolWearDataset(signals, labels, task="2d",
                                       transform=None)  # transform 下面分开设置
    else:
        assert wear_values is not None, "回归任务需要提供 wear_values"
        full_dataset = ToolWearRegressionDataset(signals, wear_values)

    train_ds, val_ds = random_split(
        full_dataset, [n_train, n_val],
        generator=torch.Generator().manual_seed(seed)
    )

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, drop_last=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )

    print(f"DataLoader 构建完成 | 训练: {n_train} | 验证: {n_val} | batch_size: {batch_size}")
    return train_loader, val_loader

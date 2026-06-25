"""
在线推理模块
加载训练好的模型，对实时采集的振动信号进行磨损状态识别与磨损量预测

支持两种推理模式：
    1. 单段推理：输入单段信号，输出磨损状态标签与置信度
    2. 批量推理：输入信号批次，批量输出结果（用于离线评估）

推理流程：
    原始信号 → STFT变换 → ImageNet归一化 → 模型前向传播 → Softmax/输出 → 预警判断
"""

import sys
import argparse
from pathlib import Path
from typing import Tuple, Optional, List
import numpy as np
import torch
import torch.nn.functional as F
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data_preprocessing.stft_transform import signal_to_image_tensor

# 磨损状态标签
LABEL_NAMES = {0: "正常磨损", 1: "轻度磨损", 2: "严重磨损"}
LABEL_COLORS = {0: "\033[92m", 1: "\033[93m", 2: "\033[91m"}  # ANSI颜色码
RESET_COLOR = "\033[0m"

# ImageNet 归一化参数
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def normalize_imagenet(img: np.ndarray) -> np.ndarray:
    """
    对图像张量进行 ImageNet 标准化。

    Args:
        img: (3, H, W) float32, 值域 [0, 1]

    Returns:
        归一化后的图像张量
    """
    mean = IMAGENET_MEAN[:, None, None]
    std = IMAGENET_STD[:, None, None]
    return (img - mean) / std


def load_model(
    model_path: str,
    model_type: str,
    num_classes: int = 3,
    device: str = "cpu",
) -> torch.nn.Module:
    """
    从 checkpoint 加载模型。

    Args:
        model_path:  .pth checkpoint 路径
        model_type:  模型类型 ("cnn"/"lstm"/"cnn_lstm"/"resnet18"/"vgg16")
        num_classes: 输出类别数
        device:      推理设备

    Returns:
        加载权重后处于 eval 模式的模型
    """
    if model_type == "resnet18":
        from src.models.resnet18_model import build_resnet18_classifier
        model = build_resnet18_classifier(num_classes=num_classes, pretrained=False)
    elif model_type == "vgg16":
        from src.models.vgg16_model import build_vgg16_classifier
        model = build_vgg16_classifier(num_classes=num_classes, pretrained=False)
    elif model_type == "cnn":
        from src.models.cnn_model import build_cnn_model
        model = build_cnn_model(num_classes=num_classes)
    elif model_type == "lstm":
        from src.models.lstm_model import build_lstm_model
        model = build_lstm_model(num_classes=num_classes)
    elif model_type == "cnn_lstm":
        from src.models.cnn_lstm_model import build_cnn_lstm_model
        model = build_cnn_lstm_model(num_classes=num_classes)
    else:
        raise ValueError(f"不支持的模型类型: {model_type}")

    ckpt = torch.load(model_path, map_location=device)
    state_dict = ckpt.get("model_state_dict", ckpt)
    model.load_state_dict(state_dict)
    model.eval()
    model.to(device)
    print(f"模型已加载: {model_path} → 设备: {device}")
    return model


@torch.no_grad()
def predict_single(
    model: torch.nn.Module,
    signal: np.ndarray,
    device: str = "cpu",
    use_stft: bool = True,
) -> Tuple[int, float, np.ndarray]:
    """
    对单段信号进行推理。

    Args:
        model:    已加载的模型
        signal:   一维振动信号 (T,) 或多通道信号 (C, T)
        device:   推理设备
        use_stft: 是否做 STFT 变换（True 用于 ResNet/VGG，False 用于 CNN/LSTM）

    Returns:
        pred_label: 预测标签 (0/1/2)
        confidence: 最高类别置信度
        probs:      各类别概率
    """
    t0 = time.perf_counter()

    if use_stft:
        # 取第0通道做 STFT（多通道时）
        x_1d = signal[0] if signal.ndim == 2 else signal
        img = signal_to_image_tensor(x_1d)       # (3, 224, 224)
        img = normalize_imagenet(img)             # ImageNet 归一化
        x_tensor = torch.from_numpy(img).unsqueeze(0).float().to(device)  # (1, 3, 224, 224)
    else:
        if signal.ndim == 1:
            signal = signal[np.newaxis, :]       # (1, T)
        x_tensor = torch.from_numpy(signal).unsqueeze(0).float().to(device)  # (1, C, T)

    logits = model(x_tensor)                     # (1, num_classes)
    probs = F.softmax(logits, dim=1).squeeze().cpu().numpy()  # (num_classes,)
    pred_label = int(probs.argmax())
    confidence = float(probs.max())

    elapsed_ms = (time.perf_counter() - t0) * 1000
    return pred_label, confidence, probs, elapsed_ms


@torch.no_grad()
def predict_batch(
    model: torch.nn.Module,
    signals: np.ndarray,
    device: str = "cpu",
    batch_size: int = 32,
    use_stft: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    批量推理。

    Args:
        signals: (N, T) 或 (N, C, T) 信号批次
        ...

    Returns:
        pred_labels: (N,) 预测标签数组
        confidences: (N,) 各样本最高置信度
    """
    n = len(signals)
    all_preds, all_confs = [], []

    for start in range(0, n, batch_size):
        batch = signals[start:start + batch_size]
        batch_imgs = []
        for s in batch:
            x_1d = s[0] if (use_stft and s.ndim == 2) else s
            if use_stft:
                img = normalize_imagenet(signal_to_image_tensor(x_1d))
                batch_imgs.append(img)
            else:
                batch_imgs.append(s)

        x_tensor = torch.from_numpy(np.stack(batch_imgs)).float().to(device)
        logits = model(x_tensor)
        probs = F.softmax(logits, dim=1).cpu().numpy()
        all_preds.extend(probs.argmax(axis=1).tolist())
        all_confs.extend(probs.max(axis=1).tolist())

    return np.array(all_preds), np.array(all_confs)


def run_demo():
    """演示推理流程（使用随机信号）"""
    print("=== 在线推理演示（随机信号） ===")

    # 创建简单演示模型
    from src.models.resnet18_model import build_resnet18_classifier
    model = build_resnet18_classifier(num_classes=3, pretrained=False)
    model.eval()
    device = "cpu"

    # 模拟一段采集的振动信号（1秒 @ 50kHz = 50000点）
    fs = 50000
    t = np.linspace(0, 0.02, int(fs * 0.02))
    signal_demo = (
        np.sin(2 * np.pi * 1000 * t)
        + 0.3 * np.sin(2 * np.pi * 3000 * t)
        + 0.1 * np.random.randn(len(t))
    ).astype(np.float32)

    pred, conf, probs, elapsed = predict_single(model, signal_demo, device=device)
    color = LABEL_COLORS.get(pred, "")
    print(f"输入信号长度: {len(signal_demo)} 点 ({len(signal_demo)/fs*1000:.1f} ms)")
    print(f"预测结果: {color}{LABEL_NAMES[pred]}{RESET_COLOR} (置信度: {conf*100:.1f}%)")
    print(f"各类别概率: 正常={probs[0]*100:.1f}%  轻度={probs[1]*100:.1f}%  严重={probs[2]*100:.1f}%")
    print(f"推理耗时: {elapsed:.2f} ms")


if __name__ == "__main__":
    run_demo()

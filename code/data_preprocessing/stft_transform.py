"""
信号 STFT 时频变换模块
将一维振动/力信号转换为二维时频图像，供 CNN / ResNet / VGG 等卷积网络输入使用

短时傅里叶变换（Short-Time Fourier Transform, STFT）：
    将非平稳信号切分为短时帧，对每帧做 FFT，得到时间-频率联合表示
    转换后图像同时包含时域和频域信息，适合用卷积网络提取特征
"""

import numpy as np
import scipy.signal as signal
from pathlib import Path
from typing import Tuple, Optional
import matplotlib
matplotlib.use("Agg")  # 非交互后端，避免GUI依赖
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from PIL import Image
import io


# ---------- STFT 默认超参数 ----------
STFT_PARAMS = {
    "fs": 50000,           # 采样频率 50 kHz（PHM2010力传感器采样率）
    "window": "hann",      # 汉宁窗，抑制频谱泄漏
    "nperseg": 256,        # 每帧点数（窗长）
    "noverlap": 192,       # 帧间重叠点数（重叠率75%）
    "nfft": 512,           # FFT点数（零填充至512）
}

# 输出图像尺寸（对应 ResNet/VGG 标准输入）
IMAGE_SIZE = (224, 224)


def compute_stft(
    x: np.ndarray,
    fs: int = STFT_PARAMS["fs"],
    window: str = STFT_PARAMS["window"],
    nperseg: int = STFT_PARAMS["nperseg"],
    noverlap: int = STFT_PARAMS["noverlap"],
    nfft: int = STFT_PARAMS["nfft"],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    对单通道一维信号进行 STFT 变换。

    Args:
        x:        一维信号数组，shape (T,)
        fs:       采样频率
        window:   窗函数类型
        nperseg:  帧长
        noverlap: 帧间重叠
        nfft:     FFT点数

    Returns:
        f:        频率轴，shape (F,)
        t:        时间轴，shape (T_frames,)
        Zxx:      复数STFT矩阵，shape (F, T_frames)
    """
    f, t, Zxx = signal.stft(
        x,
        fs=fs,
        window=window,
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=nfft,
    )
    return f, t, Zxx


def stft_to_spectrogram(
    x: np.ndarray,
    fs: int = STFT_PARAMS["fs"],
    log_scale: bool = True,
    eps: float = 1e-10,
    **kwargs,
) -> np.ndarray:
    """
    将一维信号转换为功率谱图（spectrogram），返回归一化后的二维数组。

    Args:
        x:         一维信号，shape (T,)
        fs:        采样频率
        log_scale: 是否使用对数（dB）刻度
        eps:       防止 log(0) 的小量

    Returns:
        spec:  归一化功率谱图，shape (F, T_frames)，值域 [0, 1]
    """
    _, _, Zxx = compute_stft(x, fs=fs, **kwargs)
    power = np.abs(Zxx) ** 2           # 功率谱密度
    if log_scale:
        power = 10 * np.log10(power + eps)   # dB刻度
    # 归一化至 [0, 1]
    p_min, p_max = power.min(), power.max()
    if p_max > p_min:
        power = (power - p_min) / (p_max - p_min)
    return power.astype(np.float32)


def spectrogram_to_image(
    spec: np.ndarray,
    size: Tuple[int, int] = IMAGE_SIZE,
    colormap: str = "viridis",
) -> np.ndarray:
    """
    将功率谱图渲染为彩色图像并调整为目标尺寸（用于 CNN 输入）。

    Args:
        spec:     归一化谱图，shape (F, T_frames)
        size:     输出图像尺寸 (H, W)
        colormap: matplotlib 色图名称

    Returns:
        img_arr:  RGB图像数组，shape (H, W, 3)，uint8
    """
    cmap = plt.get_cmap(colormap)
    rgba = cmap(spec)                         # (F, T, 4) RGBA
    rgb = (rgba[:, :, :3] * 255).astype(np.uint8)  # 转为 uint8

    img = Image.fromarray(rgb)
    img = img.resize(size, Image.BICUBIC)     # 双三次插值缩放
    return np.array(img)


def signal_to_image_tensor(
    x: np.ndarray,
    fs: int = STFT_PARAMS["fs"],
    size: Tuple[int, int] = IMAGE_SIZE,
    colormap: str = "viridis",
) -> np.ndarray:
    """
    端到端：原始信号 → STFT谱图 → 归一化图像张量（CHW格式）

    Args:
        x:        一维信号，shape (T,)
        fs:       采样频率
        size:     输出图像尺寸 (H, W)
        colormap: 色图名

    Returns:
        tensor: float32 图像张量，shape (3, H, W)，值域 [0, 1]
    """
    spec = stft_to_spectrogram(x, fs=fs)
    img = spectrogram_to_image(spec, size=size, colormap=colormap)
    # HWC → CHW，归一化到 [0, 1]
    tensor = img.transpose(2, 0, 1).astype(np.float32) / 255.0
    return tensor


def batch_transform(
    signals: np.ndarray,
    fs: int = STFT_PARAMS["fs"],
    channel: int = 0,
    size: Tuple[int, int] = IMAGE_SIZE,
    colormap: str = "viridis",
    verbose: bool = True,
) -> np.ndarray:
    """
    批量将多通道信号段转换为图像张量。
    取指定通道（默认第0通道），依次做 STFT 并转图像。

    Args:
        signals:  原始信号，shape (N, C, T)
        fs:       采样频率
        channel:  使用的通道索引
        size:     输出图像尺寸
        colormap: 色图

    Returns:
        images: float32 图像张量，shape (N, 3, H, W)
    """
    n = signals.shape[0]
    H, W = size
    images = np.zeros((n, 3, H, W), dtype=np.float32)

    for i in range(n):
        x = signals[i, channel]       # 取单通道信号 (T,)
        images[i] = signal_to_image_tensor(x, fs=fs, size=size, colormap=colormap)
        if verbose and (i + 1) % 50 == 0:
            print(f"  STFT进度: {i+1}/{n}")

    return images


def visualize_stft(
    x: np.ndarray,
    fs: int = STFT_PARAMS["fs"],
    title: str = "STFT 时频谱图",
    save_path: Optional[str] = None,
) -> None:
    """
    可视化单段信号的 STFT 时频谱图（含原始时域波形对比）。

    Args:
        x:         一维信号
        fs:        采样频率
        title:     图标题
        save_path: 保存路径（None则显示）
    """
    f, t, Zxx = compute_stft(x, fs=fs)
    power_db = 10 * np.log10(np.abs(Zxx) ** 2 + 1e-10)

    fig, axes = plt.subplots(2, 1, figsize=(10, 8))

    # 上方：时域波形
    time_axis = np.arange(len(x)) / fs * 1000  # 转换为毫秒
    axes[0].plot(time_axis, x, color="#2196F3", linewidth=0.8)
    axes[0].set_xlabel("时间 (ms)", fontsize=11)
    axes[0].set_ylabel("幅值", fontsize=11)
    axes[0].set_title("时域波形", fontsize=12)
    axes[0].grid(True, alpha=0.3)

    # 下方：STFT时频谱图
    im = axes[1].pcolormesh(
        t * 1000, f / 1000, power_db,
        shading="gouraud", cmap="viridis"
    )
    axes[1].set_xlabel("时间 (ms)", fontsize=11)
    axes[1].set_ylabel("频率 (kHz)", fontsize=11)
    axes[1].set_title("STFT 时频谱图（dB）", fontsize=12)
    fig.colorbar(im, ax=axes[1], label="功率谱密度 (dB)")

    fig.suptitle(title, fontsize=14, fontweight="bold")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"图像已保存至: {save_path}")
    else:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    # 演示：生成随机信号并执行 STFT 转换
    print("=== STFT 时频变换演示 ===")
    np.random.seed(42)
    fs_demo = 50000
    t_demo = np.linspace(0, 0.02, int(fs_demo * 0.02))  # 20ms信号

    # 模拟含谐波的刀具振动信号：基频1kHz + 2次谐波 + 噪声
    x_demo = (
        1.0 * np.sin(2 * np.pi * 1000 * t_demo)
        + 0.5 * np.sin(2 * np.pi * 2000 * t_demo)
        + 0.3 * np.sin(2 * np.pi * 5000 * t_demo)
        + 0.1 * np.random.randn(len(t_demo))
    )

    spec = stft_to_spectrogram(x_demo, fs=fs_demo)
    print(f"STFT 谱图维度: {spec.shape}  (频率帧数 × 时间帧数)")

    tensor = signal_to_image_tensor(x_demo, fs=fs_demo)
    print(f"图像张量维度: {tensor.shape}  (3 × 224 × 224)")

    # 保存示例可视化图
    out_dir = Path(__file__).resolve().parents[2] / "figures" / "convergence_curves"
    out_dir.mkdir(parents=True, exist_ok=True)
    visualize_stft(x_demo, fs=fs_demo, title="示例：铣削振动信号STFT时频谱图",
                   save_path=str(out_dir / "stft_demo.png"))
    print("演示完成。")

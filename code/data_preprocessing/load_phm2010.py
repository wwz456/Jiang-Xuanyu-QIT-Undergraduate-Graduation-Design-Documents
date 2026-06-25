"""
PHM2010 刀具磨损数据集加载与预处理模块
数据集来源：PHM Society 2010 Tool Wear Challenge
包含 C1/C4/C6 三把铣刀在加工过程中采集的多传感器信号及磨损量标签
"""

import os
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, List, Dict, Optional


# ---------- 磨损状态划分阈值（μm） ----------
WEAR_THRESHOLDS = {
    "normal": (0, 100),       # 正常磨损
    "slight": (100, 200),     # 轻度磨损
    "severe": (200, 400),     # 严重磨损（超限）
}

# 磨损状态标签映射
LABEL_MAP = {"normal": 0, "slight": 1, "severe": 2}
LABEL_NAMES = {0: "正常磨损", 1: "轻度磨损", 2: "严重磨损"}


def wear_to_label(vb: float) -> int:
    """
    将磨损量（μm）映射为三分类标签。

    Args:
        vb: 后刀面磨损量，单位 μm

    Returns:
        int: 0=正常, 1=轻度, 2=严重
    """
    if vb < WEAR_THRESHOLDS["normal"][1]:
        return LABEL_MAP["normal"]
    elif vb < WEAR_THRESHOLDS["slight"][1]:
        return LABEL_MAP["slight"]
    else:
        return LABEL_MAP["severe"]


def load_tool_data(
    data_dir: str,
    tool_id: str,
    channels: List[str] = None,
    normalize: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    加载单把刀具的多通道振动/力信号及磨损量标签。

    PHM2010 数据格式：
        - 每次走刀（cut）对应一个 .csv 文件
        - 每列为一个传感器通道，行为时间步采样点
        - 对应的磨损量记录在 tool_id_wear.csv 中

    Args:
        data_dir: 数据集根目录路径
        tool_id:  刀具编号，如 "c1", "c4", "c6"
        channels: 选用的传感器通道名列表；None 表示全选
        normalize: 是否对信号进行 z-score 标准化

    Returns:
        signals: shape (N, C, T) — N段信号, C通道, T采样点
        labels:  shape (N,)      — 分类标签 0/1/2
        wear_values: shape (N,)  — 磨损量回归目标（μm）
    """
    data_path = Path(data_dir) / tool_id
    wear_file = Path(data_dir) / f"{tool_id}_wear.csv"

    if not data_path.exists():
        raise FileNotFoundError(f"刀具数据目录不存在: {data_path}")
    if not wear_file.exists():
        raise FileNotFoundError(f"磨损量文件不存在: {wear_file}")

    # 读取磨损量标签
    wear_df = pd.read_csv(wear_file, header=0)
    # 列名为 cut_id, vb_b1, vb_b2, vb_b3
    wear_values = wear_df["vb_b3"].values.astype(np.float32)  # 使用第3齿磨损量
    labels = np.array([wear_to_label(v) for v in wear_values], dtype=np.int64)

    # 读取各走刀信号文件
    signal_files = sorted(data_path.glob("*.csv"))
    if len(signal_files) == 0:
        raise ValueError(f"目录 {data_path} 中无信号文件")

    signals_list = []
    for sf in signal_files:
        df = pd.read_csv(sf, header=0)
        if channels is not None:
            df = df[channels]
        arr = df.values.astype(np.float32)  # (T, C)
        signals_list.append(arr.T)           # 转为 (C, T)

    # 取最短长度对齐，截取固定窗口
    min_len = min(s.shape[1] for s in signals_list)
    signals = np.stack([s[:, :min_len] for s in signals_list], axis=0)  # (N, C, T)

    # 仅取前 min(N, len(wear)) 个样本
    n_samples = min(len(signals), len(wear_values))
    signals = signals[:n_samples]
    labels = labels[:n_samples]
    wear_values = wear_values[:n_samples]

    if normalize:
        # z-score 标准化（每通道单独计算）
        mean = signals.mean(axis=(0, 2), keepdims=True)
        std = signals.std(axis=(0, 2), keepdims=True) + 1e-8
        signals = (signals - mean) / std

    print(f"[{tool_id.upper()}] 加载完成: {n_samples} 个样本, "
          f"信号维度 {signals.shape}, "
          f"磨损量范围 [{wear_values.min():.1f}, {wear_values.max():.1f}] μm")
    return signals, labels, wear_values


def build_dataset(
    data_dir: str,
    tool_ids: List[str],
    channels: List[str] = None,
    normalize: bool = True,
    test_tool: Optional[str] = None,
) -> Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    构建训练集与测试集（跨刀具留一法验证）。

    Args:
        data_dir:  数据集根目录
        tool_ids:  所有刀具编号列表，如 ["c1", "c4", "c6"]
        channels:  使用的通道列表
        normalize: 是否标准化
        test_tool: 指定测试刀具；None 则全部刀具合并为训练集

    Returns:
        dict 包含 "train" 和可选 "test" 的元组 (signals, labels, wear_values)
    """
    all_signals, all_labels, all_wear = [], [], []

    for tid in tool_ids:
        try:
            sig, lab, wear = load_tool_data(data_dir, tid, channels, normalize)
            if tid == test_tool:
                test_data = (sig, lab, wear)
            else:
                all_signals.append(sig)
                all_labels.append(lab)
                all_wear.append(wear)
        except FileNotFoundError as e:
            print(f"[警告] 跳过 {tid}: {e}")

    train_signals = np.concatenate(all_signals, axis=0)
    train_labels = np.concatenate(all_labels, axis=0)
    train_wear = np.concatenate(all_wear, axis=0)

    result = {"train": (train_signals, train_labels, train_wear)}
    if test_tool is not None and "test_data" in dir():
        result["test"] = test_data

    # 打印数据集统计
    for split, (sig, lab, wear) in result.items():
        n0 = (lab == 0).sum()
        n1 = (lab == 1).sum()
        n2 = (lab == 2).sum()
        print(f"[{split.upper()}] 共 {len(lab)} 样本 | "
              f"正常:{n0} 轻度:{n1} 严重:{n2}")

    return result


if __name__ == "__main__":
    # 示例：使用 data/phm2010_sample 中的样例数据演示流程
    sample_dir = Path(__file__).resolve().parents[2] / "data" / "phm2010_sample"
    print("=== PHM2010 数据集加载演示 ===")
    print(f"数据目录: {sample_dir}")

    # 示例：仅加载 C1 数据（样例CSV）
    try:
        c1_df = pd.read_csv(sample_dir / "c1_sample.csv")
        print(f"C1 样例数据维度: {c1_df.shape}")
        print(c1_df.head())
    except FileNotFoundError:
        print("请将 PHM2010 数据集放入 data/phm2010_sample/ 目录后再运行")

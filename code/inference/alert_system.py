"""
预警系统模块
基于推理结果对刀具磨损状态进行分级预警与处置建议

预警等级划分（参考 ISO 8688 刀具磨损标准）：
    绿色（正常）：VB < 100μm — 继续加工，定期监测
    黄色（轻度警告）：100μm ≤ VB < 200μm — 减速加工，缩短监测间隔
    红色（严重预警）：VB ≥ 200μm — 立即停机更换刀具

预警触发逻辑：
    1. 实时推理判断当前磨损状态
    2. 维护滑动窗口历史记录（最近 N 次结果）
    3. 连续 K 次以上判定为同一高风险状态时触发预警
    4. 输出预警信息、处置建议与磨损趋势图
"""

import sys
import time
import json
import logging
from collections import deque
from pathlib import Path
from datetime import datetime
from typing import Optional, Callable
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# 预警等级常量
ALERT_NORMAL  = 0    # 正常
ALERT_WARNING = 1    # 黄色警告
ALERT_ALARM   = 2    # 红色预警

# 各等级配置
ALERT_CONFIG = {
    ALERT_NORMAL: {
        "name": "正常磨损",
        "color": "green",
        "action": "继续正常加工，按既定周期监测",
        "symbol": "✅",
    },
    ALERT_WARNING: {
        "name": "轻度磨损（黄色预警）",
        "color": "yellow",
        "action": "建议降低切削速度10~20%，缩短监测间隔至5分钟",
        "symbol": "⚠️",
    },
    ALERT_ALARM: {
        "name": "严重磨损（红色预警）",
        "color": "red",
        "action": "⛔ 立即停机！更换刀具后方可继续加工，否则可能损坏工件",
        "symbol": "🚨",
    },
}


class AlertHistory:
    """
    滑动窗口预警历史记录，维护最近 N 次推理结果。
    用于避免单次误判引发的误报（多数投票平滑）。
    """
    def __init__(self, window_size: int = 5):
        self.window_size = window_size
        self.history = deque(maxlen=window_size)
        self.timestamps = deque(maxlen=window_size)
        self.wear_values = deque(maxlen=window_size)  # 回归预测的磨损量

    def push(self, label: int, wear_value: Optional[float] = None):
        """添加一条新的推理结果"""
        self.history.append(label)
        self.timestamps.append(datetime.now())
        if wear_value is not None:
            self.wear_values.append(wear_value)

    def majority_vote(self) -> int:
        """多数投票：返回窗口内出现最多的标签"""
        if not self.history:
            return ALERT_NORMAL
        labels, counts = np.unique(list(self.history), return_counts=True)
        return int(labels[counts.argmax()])

    def is_persistent(self, target_label: int, min_count: int = 3) -> bool:
        """检查目标标签是否在窗口内连续出现 min_count 次"""
        if len(self.history) < min_count:
            return False
        recent = list(self.history)[-min_count:]
        return all(l == target_label for l in recent)

    def wear_trend(self) -> Optional[str]:
        """
        简单趋势判断：若最近磨损量持续上升则为"加速磨损"，否则为"平稳磨损"。
        """
        if len(self.wear_values) < 3:
            return None
        vals = list(self.wear_values)
        diffs = [vals[i+1] - vals[i] for i in range(len(vals)-1)]
        if all(d > 0 for d in diffs[-2:]):
            return "加速磨损趋势"
        elif all(d < 0 for d in diffs[-2:]):
            return "磨损趋于稳定"
        else:
            return "磨损波动正常"


class ToolWearAlertSystem:
    """
    刀具磨损实时预警系统。

    集成推理模型与预警逻辑，提供简洁的调用接口。
    可与 GUI 界面或外部 PLC 控制系统对接。

    Args:
        model:          已加载的 PyTorch 分类模型
        window_size:    滑动窗口大小
        alarm_persist:  连续触发红色预警所需的最少次数
        callback:       预警触发时的回调函数（可选），接收 (alert_level, config) 参数
        log_path:       预警日志保存路径（None 表示不保存）
        device:         推理设备
    """

    def __init__(
        self,
        model,
        window_size: int = 5,
        alarm_persist: int = 3,
        callback: Optional[Callable] = None,
        log_path: Optional[str] = None,
        device: str = "cpu",
    ):
        self.model = model
        self.device = device
        self.history = AlertHistory(window_size=window_size)
        self.alarm_persist = alarm_persist
        self.callback = callback
        self.total_processed = 0
        self.alarm_count = 0
        self.last_alert_level = ALERT_NORMAL

        # 日志配置
        self.logger = logging.getLogger("ToolWearAlert")
        self.logger.setLevel(logging.INFO)
        fmt = logging.Formatter("[%(asctime)s] %(levelname)s - %(message)s")
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(fmt)
        self.logger.addHandler(console_handler)

        if log_path:
            file_handler = logging.FileHandler(log_path, encoding="utf-8")
            file_handler.setFormatter(fmt)
            self.logger.addHandler(file_handler)

    def process(
        self,
        signal: np.ndarray,
        use_stft: bool = True,
    ) -> dict:
        """
        处理一段新采集的信号，输出预警结果。

        Args:
            signal:   输入信号 (T,) 或 (C, T)
            use_stft: 是否做 STFT 变换

        Returns:
            result dict 包含:
                label, confidence, probs, alert_level,
                alert_name, action, inference_ms, wear_trend
        """
        from src.inference.predict import predict_single

        # 推理
        label, conf, probs, elapsed_ms = predict_single(
            self.model, signal, device=self.device, use_stft=use_stft
        )
        self.history.push(label)
        self.total_processed += 1

        # 多数投票平滑
        smoothed_label = self.history.majority_vote()
        alert_level = smoothed_label
        alert_cfg = ALERT_CONFIG[alert_level]

        # 连续红色预警计数
        if self.history.is_persistent(ALERT_ALARM, min_count=self.alarm_persist):
            self.alarm_count += 1

        # 状态变化时记录日志
        if alert_level != self.last_alert_level:
            self.logger.info(
                f"状态变化: {ALERT_CONFIG[self.last_alert_level]['name']} → "
                f"{alert_cfg['name']}  |  置信度={conf*100:.1f}%"
            )
            if self.callback:
                self.callback(alert_level, alert_cfg)

        self.last_alert_level = alert_level

        result = {
            "label": label,
            "confidence": conf,
            "probs": probs.tolist(),
            "alert_level": alert_level,
            "alert_name": alert_cfg["name"],
            "action": alert_cfg["action"],
            "symbol": alert_cfg["symbol"],
            "inference_ms": elapsed_ms,
            "wear_trend": self.history.wear_trend(),
            "total_processed": self.total_processed,
            "alarm_count": self.alarm_count,
        }
        return result

    def get_summary(self) -> dict:
        """返回当前系统运行摘要"""
        return {
            "total_processed": self.total_processed,
            "alarm_count": self.alarm_count,
            "current_status": ALERT_CONFIG[self.last_alert_level]["name"],
            "recent_history": list(self.history.history),
        }

    def reset(self):
        """重置历史记录（更换刀具后调用）"""
        self.history = AlertHistory(window_size=self.history.window_size)
        self.last_alert_level = ALERT_NORMAL
        self.total_processed = 0
        self.alarm_count = 0
        self.logger.info("系统已重置（刀具更换）")


def demo_alert_system():
    """预警系统演示（使用随机模型）"""
    print("=== 刀具磨损预警系统演示 ===\n")

    from src.models.resnet18_model import build_resnet18_classifier
    model = build_resnet18_classifier(num_classes=3, pretrained=False)
    model.eval()

    def on_alert(level, cfg):
        print(f"\n  [回调触发] 预警状态: {cfg['symbol']} {cfg['name']}")
        print(f"  处置建议: {cfg['action']}\n")

    alert_sys = ToolWearAlertSystem(
        model=model,
        window_size=5,
        alarm_persist=3,
        callback=on_alert,
        device="cpu"
    )

    # 模拟 10 段连续采集的信号
    fs = 50000
    t = np.linspace(0, 0.02, int(fs * 0.02))

    print(f"开始处理信号流 (共10帧)...")
    for i in range(10):
        # 随着时间推移增加高频分量（模拟磨损加剧）
        amplitude = 1.0 + i * 0.15
        sig = (amplitude * np.sin(2 * np.pi * 1000 * t)
               + 0.3 * np.sin(2 * np.pi * (2000 + i * 200) * t)
               + 0.05 * np.random.randn(len(t))).astype(np.float32)

        result = alert_sys.process(sig)
        print(f"  帧 {i+1:2d}: {result['symbol']} {result['alert_name']} "
              f"(置信度={result['confidence']*100:.1f}%, 推理={result['inference_ms']:.1f}ms)")

    summary = alert_sys.get_summary()
    print(f"\n运行摘要: 共处理 {summary['total_processed']} 帧, "
          f"红色预警触发 {summary['alarm_count']} 次")


if __name__ == "__main__":
    demo_alert_system()

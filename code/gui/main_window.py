"""
刀具状态监测系统 GUI 主界面
基于 PyQt5 开发的桌面端可视化监测平台

功能模块：
    ├── 信号输入：加载 CSV/NPY 文件或模拟实时采集
    ├── STFT 可视化：实时显示时频谱图
    ├── 磨损状态显示：分类结果 + 置信度饼图
    ├── 磨损趋势图：历史磨损量折线图
    ├── 预警面板：颜色状态灯 + 处置建议
    └── 日志面板：操作与预警历史记录

界面布局：
    ┌──────────────────────────────────────────┐
    │              标题栏 + 工具栏              │
    ├────────────┬────────────┬────────────────┤
    │  信号波形  │  STFT谱图  │   磨损状态卡   │
    ├────────────┴────────────┼────────────────┤
    │      磨损趋势折线图      │   日志面板     │
    └──────────────────────────────────────────┘
"""

import sys
import os
import json
import time
from pathlib import Path
from typing import Optional
import numpy as np

# PyQt5 导入
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QGridLayout, QLabel, QPushButton, QFileDialog, QTextEdit,
    QComboBox, QGroupBox, QProgressBar, QStatusBar, QSplitter,
    QFrame, QSlider, QSpinBox, QCheckBox, QTabWidget, QAction,
    QToolBar, QMessageBox
)
from PyQt5.QtCore import (
    Qt, QThread, pyqtSignal, QTimer, QDateTime
)
from PyQt5.QtGui import QFont, QColor, QPalette, QIcon, QPixmap

# matplotlib 嵌入 PyQt5
import matplotlib
matplotlib.use("Qt5Agg")
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import matplotlib.pyplot as plt

# 设置中文字体（Windows）
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial"]
plt.rcParams["axes.unicode_minus"] = False

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


# ============================================================
# 推理线程（独立线程避免GUI卡顿）
# ============================================================
class InferenceWorker(QThread):
    """在后台线程执行模型推理，完成后通过信号通知主线程"""
    result_ready = pyqtSignal(dict)
    error_occurred = pyqtSignal(str)

    def __init__(self, signal_data: np.ndarray, alert_sys, parent=None):
        super().__init__(parent)
        self.signal_data = signal_data
        self.alert_sys = alert_sys

    def run(self):
        try:
            result = self.alert_sys.process(self.signal_data, use_stft=True)
            self.result_ready.emit(result)
        except Exception as e:
            self.error_occurred.emit(str(e))


# ============================================================
# 自定义信号波形图 Widget
# ============================================================
class SignalPlotWidget(QWidget):
    """实时显示原始振动信号波形的 matplotlib canvas"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.figure = Figure(figsize=(6, 2.5), facecolor="#1e2433")
        self.canvas = FigureCanvas(self.figure)
        self.ax = self.figure.add_subplot(111)
        self._style_axes()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.canvas)

    def _style_axes(self):
        self.ax.set_facecolor("#1e2433")
        self.ax.tick_params(colors="#aaaaaa", labelsize=8)
        for spine in self.ax.spines.values():
            spine.set_edgecolor("#444466")
        self.ax.set_xlabel("时间 (ms)", color="#aaaaaa", fontsize=9)
        self.ax.set_ylabel("幅值", color="#aaaaaa", fontsize=9)
        self.ax.set_title("振动信号波形", color="#ccddff", fontsize=10)
        self.figure.tight_layout(pad=1.2)

    def update_signal(self, signal: np.ndarray, fs: int = 50000):
        self.ax.cla()
        self._style_axes()
        t_ms = np.arange(len(signal)) / fs * 1000
        self.ax.plot(t_ms, signal, color="#42a5f5", linewidth=0.8, alpha=0.9)
        self.ax.grid(True, alpha=0.2, color="#334466")
        self.canvas.draw()


# ============================================================
# STFT 时频谱图 Widget
# ============================================================
class STFTPlotWidget(QWidget):
    """显示 STFT 时频谱图"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.figure = Figure(figsize=(6, 2.5), facecolor="#1e2433")
        self.canvas = FigureCanvas(self.figure)
        self.ax = self.figure.add_subplot(111)
        self._init_placeholder()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.canvas)

    def _init_placeholder(self):
        self.ax.set_facecolor("#1e2433")
        self.ax.set_title("STFT 时频谱图", color="#ccddff", fontsize=10)
        self.ax.text(0.5, 0.5, "请加载信号", transform=self.ax.transAxes,
                     ha="center", va="center", color="#666688", fontsize=12)
        self.figure.tight_layout(pad=1.2)

    def update_stft(self, signal: np.ndarray, fs: int = 50000):
        import scipy.signal as sp
        self.ax.cla()
        self.ax.set_facecolor("#1e2433")
        f, t, Zxx = sp.stft(signal, fs=fs, nperseg=256, noverlap=192, nfft=512)
        power_db = 10 * np.log10(np.abs(Zxx) ** 2 + 1e-10)
        im = self.ax.pcolormesh(t * 1000, f / 1000, power_db,
                                 shading="gouraud", cmap="viridis")
        self.ax.set_xlabel("时间 (ms)", color="#aaaaaa", fontsize=9)
        self.ax.set_ylabel("频率 (kHz)", color="#aaaaaa", fontsize=9)
        self.ax.set_title("STFT 时频谱图 (dB)", color="#ccddff", fontsize=10)
        self.ax.tick_params(colors="#aaaaaa", labelsize=8)
        for spine in self.ax.spines.values():
            spine.set_edgecolor("#444466")
        self.figure.tight_layout(pad=1.2)
        self.canvas.draw()


# ============================================================
# 磨损趋势图 Widget
# ============================================================
class WearTrendWidget(QWidget):
    """实时更新的磨损趋势折线图"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.figure = Figure(figsize=(8, 2.5), facecolor="#1e2433")
        self.canvas = FigureCanvas(self.figure)
        self.ax = self.figure.add_subplot(111)
        self.history_labels = []
        self.history_confs = []
        self._style()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.canvas)

    def _style(self):
        self.ax.set_facecolor("#1e2433")
        for spine in self.ax.spines.values():
            spine.set_edgecolor("#444466")
        self.ax.tick_params(colors="#aaaaaa", labelsize=8)
        self.ax.set_title("磨损状态趋势（最近50次监测）",
                           color="#ccddff", fontsize=10)

    def append_result(self, label: int, confidence: float):
        self.history_labels.append(label)
        self.history_confs.append(confidence)
        if len(self.history_labels) > 50:
            self.history_labels.pop(0)
            self.history_confs.pop(0)
        self._redraw()

    def _redraw(self):
        self.ax.cla()
        self._style()
        n = len(self.history_labels)
        if n == 0:
            self.canvas.draw()
            return
        xs = range(n)
        colors_map = {0: "#4caf50", 1: "#ff9800", 2: "#f44336"}
        for i, (lbl, conf) in enumerate(zip(self.history_labels, self.history_confs)):
            self.ax.bar(i, lbl + 1, color=colors_map[lbl], alpha=0.7, width=0.8)

        self.ax.axhline(y=1.5, color="#ff9800", linestyle="--",
                         linewidth=1, alpha=0.7, label="轻度磨损阈值")
        self.ax.axhline(y=2.5, color="#f44336", linestyle="--",
                         linewidth=1, alpha=0.7, label="严重磨损阈值")
        self.ax.set_yticks([1, 2, 3])
        self.ax.set_yticklabels(["正常", "轻度", "严重"], color="#aaaaaa", fontsize=8)
        self.ax.set_xlabel("监测次数", color="#aaaaaa", fontsize=9)
        self.ax.legend(fontsize=8, facecolor="#2a3050", labelcolor="#aaaaaa",
                        loc="upper left")
        self.ax.grid(True, axis="y", alpha=0.2, color="#334466")
        self.figure.tight_layout(pad=1.2)
        self.canvas.draw()


# ============================================================
# 主界面窗口
# ============================================================
class MainWindow(QMainWindow):
    """刀具状态监测系统主界面"""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("刀具状态监测系统  |  工业4.0实验室")
        self.setMinimumSize(1280, 800)
        self._load_model()
        self._build_ui()
        self._connect_signals()
        self.current_signal = None
        self.fs = 50000

    def _load_model(self):
        """尝试加载模型（未找到 checkpoint 则使用随机权重演示）"""
        from src.models.resnet18_model import build_resnet18_classifier
        from src.inference.alert_system import ToolWearAlertSystem

        self.model = build_resnet18_classifier(num_classes=3, pretrained=False)
        self.model.eval()
        self.alert_sys = ToolWearAlertSystem(
            model=self.model, window_size=5, alarm_persist=3,
            callback=self._on_alert_callback, device="cpu"
        )

    def _build_ui(self):
        """构建界面布局"""
        # ---- 工具栏 ----
        toolbar = QToolBar("主工具栏")
        self.addToolBar(toolbar)

        act_load = QAction("📂 加载信号", self)
        act_load.setStatusTip("从 CSV/NPY 文件加载振动信号")
        toolbar.addAction(act_load)
        act_load.triggered.connect(self.load_signal_file)

        act_demo = QAction("▶ 模拟采集", self)
        act_demo.setStatusTip("生成模拟振动信号")
        toolbar.addAction(act_demo)
        act_demo.triggered.connect(self.run_demo_signal)

        act_reset = QAction("🔄 重置系统", self)
        act_reset.setStatusTip("更换刀具后重置预警历史")
        toolbar.addAction(act_reset)
        act_reset.triggered.connect(self.reset_system)
        toolbar.addSeparator()

        # 模型选择
        toolbar.addWidget(QLabel("  模型:  "))
        self.model_combo = QComboBox()
        self.model_combo.addItems(["ResNet-18", "VGG-16", "CNN-LSTM", "CNN", "LSTM"])
        toolbar.addWidget(self.model_combo)

        # ---- 中央内容区 ----
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)
        main_layout.setSpacing(8)
        main_layout.setContentsMargins(10, 8, 10, 8)

        # 顶部标题
        title_label = QLabel("🔧  基于预训练模型的刀具状态监测系统")
        title_label.setFont(QFont("Microsoft YaHei", 14, QFont.Bold))
        title_label.setStyleSheet("color: #90caf9; padding: 4px 0;")
        main_layout.addWidget(title_label)

        # ---- 上半区：信号图 + STFT图 + 状态卡 ----
        top_splitter = QSplitter(Qt.Horizontal)
        main_layout.addWidget(top_splitter, stretch=3)

        # 信号波形
        sig_group = QGroupBox("原始振动信号")
        sig_group.setStyleSheet(self._group_style())
        sig_layout = QVBoxLayout(sig_group)
        self.signal_plot = SignalPlotWidget()
        sig_layout.addWidget(self.signal_plot)
        top_splitter.addWidget(sig_group)

        # STFT谱图
        stft_group = QGroupBox("STFT 时频谱图")
        stft_group.setStyleSheet(self._group_style())
        stft_layout = QVBoxLayout(stft_group)
        self.stft_plot = STFTPlotWidget()
        stft_layout.addWidget(self.stft_plot)
        top_splitter.addWidget(stft_group)

        # 磨损状态卡
        status_group = QGroupBox("磨损状态")
        status_group.setStyleSheet(self._group_style())
        status_layout = QVBoxLayout(status_group)
        status_layout.setSpacing(12)

        self.status_label = QLabel("等待检测...")
        self.status_label.setAlignment(Qt.AlignCenter)
        self.status_label.setFont(QFont("Microsoft YaHei", 16, QFont.Bold))
        self.status_label.setStyleSheet("color: #888888; padding: 10px;")
        status_layout.addWidget(self.status_label)

        self.conf_label = QLabel("置信度: --")
        self.conf_label.setAlignment(Qt.AlignCenter)
        self.conf_label.setFont(QFont("Arial", 12))
        self.conf_label.setStyleSheet("color: #aaaaaa;")
        status_layout.addWidget(self.conf_label)

        self.conf_bar = QProgressBar()
        self.conf_bar.setRange(0, 100)
        self.conf_bar.setValue(0)
        self.conf_bar.setStyleSheet(
            "QProgressBar {background:#2a3050; border-radius:4px; height:16px;}"
            "QProgressBar::chunk {background:#42a5f5; border-radius:4px;}"
        )
        status_layout.addWidget(self.conf_bar)

        self.action_label = QLabel("处置建议:\n-")
        self.action_label.setWordWrap(True)
        self.action_label.setFont(QFont("Microsoft YaHei", 10))
        self.action_label.setStyleSheet(
            "color: #ccddff; background: #2a3050; "
            "border-radius: 6px; padding: 8px;"
        )
        status_layout.addWidget(self.action_label)

        self.infer_time_label = QLabel("推理延时: -- ms")
        self.infer_time_label.setAlignment(Qt.AlignCenter)
        self.infer_time_label.setStyleSheet("color: #666688; font-size: 10px;")
        status_layout.addWidget(self.infer_time_label)

        status_layout.addStretch()
        top_splitter.addWidget(status_group)
        top_splitter.setSizes([400, 400, 200])

        # ---- 下半区：趋势图 + 日志 ----
        bottom_splitter = QSplitter(Qt.Horizontal)
        main_layout.addWidget(bottom_splitter, stretch=2)

        trend_group = QGroupBox("磨损状态趋势")
        trend_group.setStyleSheet(self._group_style())
        trend_layout = QVBoxLayout(trend_group)
        self.wear_trend = WearTrendWidget()
        trend_layout.addWidget(self.wear_trend)
        bottom_splitter.addWidget(trend_group)

        log_group = QGroupBox("运行日志")
        log_group.setStyleSheet(self._group_style())
        log_layout = QVBoxLayout(log_group)
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setFont(QFont("Consolas", 9))
        self.log_text.setStyleSheet(
            "background: #12141f; color: #8899bb; border: none;"
        )
        log_layout.addWidget(self.log_text)
        bottom_splitter.addWidget(log_group)
        bottom_splitter.setSizes([700, 300])

        # ---- 状态栏 ----
        self.statusBar().showMessage("系统就绪 — 请加载信号文件或点击"模拟采集"")

        # ---- 全局样式 ----
        self.setStyleSheet("""
            QMainWindow, QWidget {
                background-color: #151821;
                color: #ccddff;
            }
            QGroupBox {
                border: 1px solid #2a3050;
                border-radius: 6px;
                margin-top: 6px;
                padding-top: 4px;
            }
            QGroupBox::title {
                color: #7090cc;
                subcontrol-origin: margin;
                padding: 0 6px;
                font-weight: bold;
                font-size: 11px;
            }
            QToolBar {
                background: #1e2433;
                border-bottom: 1px solid #2a3050;
                spacing: 4px;
                padding: 2px 6px;
            }
            QComboBox {
                background: #2a3050; color: #ccddff;
                border: 1px solid #444466;
                border-radius: 3px; padding: 2px 8px;
            }
            QPushButton {
                background: #2a3050; color: #90caf9;
                border: 1px solid #3a4570;
                border-radius: 4px; padding: 4px 12px;
            }
            QPushButton:hover {background: #3a4570;}
            QStatusBar {
                background: #1e2433; color: #7090cc;
                font-size: 11px;
            }
        """)

    def _group_style(self):
        return ("QGroupBox { border: 1px solid #2a3050; border-radius: 6px; "
                "margin-top: 6px; padding-top: 4px; }"
                "QGroupBox::title { color: #7090cc; font-weight: bold; "
                "font-size: 11px; padding: 0 6px; }")

    def _connect_signals(self):
        pass  # 信号连接在 _build_ui 中通过 triggered 直接绑定

    def load_signal_file(self):
        """加载 CSV 或 NPY 信号文件"""
        path, _ = QFileDialog.getOpenFileName(
            self, "选择信号文件", "",
            "信号文件 (*.csv *.npy);;所有文件 (*.*)"
        )
        if not path:
            return
        try:
            if path.endswith(".npy"):
                data = np.load(path)
            else:
                import pandas as pd
                df = pd.read_csv(path, header=0)
                data = df.values.T.astype(np.float32)  # (C, T)

            if data.ndim == 1:
                data = data[np.newaxis, :]
            self.current_signal = data[0]   # 取第0通道
            self._update_plots(self.current_signal)
            self._run_inference(self.current_signal)
            self.log(f"✅ 加载信号: {Path(path).name} | 长度: {len(self.current_signal)} 点")
        except Exception as e:
            QMessageBox.critical(self, "加载失败", str(e))

    def run_demo_signal(self):
        """生成模拟铣削振动信号并运行推理"""
        t = np.linspace(0, 0.02, int(self.fs * 0.02))
        sig = (
            1.5 * np.sin(2 * np.pi * 1000 * t)
            + 0.8 * np.sin(2 * np.pi * 3000 * t)
            + 0.3 * np.sin(2 * np.pi * 7000 * t)
            + 0.15 * np.random.randn(len(t))
        ).astype(np.float32)
        self.current_signal = sig
        self._update_plots(sig)
        self._run_inference(sig)
        self.log("▶ 模拟振动信号已生成（20ms @ 50kHz）")

    def _update_plots(self, signal: np.ndarray):
        self.signal_plot.update_signal(signal, fs=self.fs)
        self.stft_plot.update_stft(signal, fs=self.fs)

    def _run_inference(self, signal: np.ndarray):
        """在后台线程运行推理"""
        self.statusBar().showMessage("推理中...")
        self.worker = InferenceWorker(signal, self.alert_sys)
        self.worker.result_ready.connect(self._on_inference_done)
        self.worker.error_occurred.connect(self._on_inference_error)
        self.worker.start()

    def _on_inference_done(self, result: dict):
        """推理完成，更新UI"""
        level = result["alert_level"]
        name = result["alert_name"]
        conf = result["confidence"]
        action = result["action"]
        symbol = result["symbol"]
        elapsed = result["inference_ms"]

        color_map = {0: "#4caf50", 1: "#ff9800", 2: "#f44336"}
        color = color_map.get(level, "#888888")

        self.status_label.setText(f"{symbol} {name}")
        self.status_label.setStyleSheet(
            f"color: {color}; font-size: 16px; font-weight: bold; padding: 10px;"
        )
        self.conf_label.setText(f"置信度: {conf*100:.1f}%")
        self.conf_bar.setValue(int(conf * 100))
        self.action_label.setText(f"处置建议:\n{action}")
        self.infer_time_label.setText(f"推理延时: {elapsed:.1f} ms")
        self.wear_trend.append_result(level, conf)

        probs = result.get("probs", [0, 0, 0])
        self.log(
            f"[推理] {name} (置信={conf*100:.1f}%) | "
            f"正常={probs[0]*100:.0f}% 轻度={probs[1]*100:.0f}% 严重={probs[2]*100:.0f}% | "
            f"延时={elapsed:.1f}ms"
        )
        self.statusBar().showMessage(
            f"推理完成  |  {name}  |  置信度 {conf*100:.1f}%  |  耗时 {elapsed:.1f}ms"
        )

    def _on_inference_error(self, msg: str):
        self.log(f"❌ 推理失败: {msg}")
        self.statusBar().showMessage(f"错误: {msg}")

    def _on_alert_callback(self, level, cfg):
        """预警状态变化回调"""
        self.log(f"🔔 预警变化: {cfg['name']} — {cfg['action']}")

    def reset_system(self):
        """重置预警系统（更换刀具后操作）"""
        reply = QMessageBox.question(
            self, "确认重置", "确认更换刀具并重置监测历史？",
            QMessageBox.Yes | QMessageBox.No
        )
        if reply == QMessageBox.Yes:
            self.alert_sys.reset()
            self.wear_trend.history_labels.clear()
            self.wear_trend.history_confs.clear()
            self.wear_trend._redraw()
            self.status_label.setText("等待检测...")
            self.status_label.setStyleSheet("color: #888888; padding: 10px; font-size: 16px;")
            self.conf_bar.setValue(0)
            self.log("🔄 系统已重置，刀具已更换")

    def log(self, msg: str):
        """向日志面板追加一条记录"""
        ts = QDateTime.currentDateTime().toString("hh:mm:ss")
        self.log_text.append(f"[{ts}] {msg}")


def main():
    """程序入口"""
    app = QApplication(sys.argv)
    app.setApplicationName("刀具状态监测系统")
    app.setApplicationVersion("1.0.0")

    # 全局字体
    font = QFont("Microsoft YaHei", 10)
    app.setFont(font)

    window = MainWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()

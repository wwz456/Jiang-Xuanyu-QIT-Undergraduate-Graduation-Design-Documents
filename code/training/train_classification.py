"""
分类任务训练脚本
支持 CNN / LSTM / CNN-LSTM / ResNet-18 / VGG-16 五种模型统一训练接口

使用示例：
    python train_classification.py --model resnet18 --epochs 100 --lr 1e-4
    python train_classification.py --model cnn --epochs 80 --batch_size 64

训练策略：
    - 优化器：AdamW（带权重衰减）
    - 学习率调度：CosineAnnealingLR（余弦退火）
    - 早停：验证集损失连续 15 轮未改善则停止
    - 混合精度：自动检测GPU并开启 AMP 加速
    - 最佳模型：自动保存验证集准确率最高的 checkpoint
"""

import sys
import os
import argparse
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from sklearn.metrics import accuracy_score, f1_score, classification_report
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# 将 src 目录加入 Python 路径
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def parse_args():
    parser = argparse.ArgumentParser(description="刀具磨损分类训练脚本")
    parser.add_argument("--model", type=str, default="resnet18",
                        choices=["cnn", "lstm", "cnn_lstm", "resnet18", "vgg16"],
                        help="选择模型")
    parser.add_argument("--data_dir", type=str, default="data/phm2010_sample",
                        help="PHM2010 数据目录")
    parser.add_argument("--tool_ids", nargs="+", default=["c1", "c4", "c6"],
                        help="参与训练的刀具编号")
    parser.add_argument("--test_tool", type=str, default=None,
                        help="留作测试的刀具编号（留一法）")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save_dir", type=str, default="checkpoints",
                        help="模型保存目录")
    parser.add_argument("--in_channels", type=int, default=6,
                        help="输入信号通道数（传感器数量）")
    return parser.parse_args()


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_model(model_name: str, in_channels: int = 6, num_classes: int = 3):
    if model_name == "cnn":
        from src.models.cnn_model import build_cnn_model
        return build_cnn_model(in_channels=in_channels, num_classes=num_classes)
    elif model_name == "lstm":
        from src.models.lstm_model import build_lstm_model
        return build_lstm_model(in_channels=in_channels, num_classes=num_classes)
    elif model_name == "cnn_lstm":
        from src.models.cnn_lstm_model import build_cnn_lstm_model
        return build_cnn_lstm_model(in_channels=in_channels, num_classes=num_classes)
    elif model_name == "resnet18":
        from src.models.resnet18_model import build_resnet18_classifier
        return build_resnet18_classifier(num_classes=num_classes, pretrained=True)
    elif model_name == "vgg16":
        from src.models.vgg16_model import build_vgg16_classifier
        return build_vgg16_classifier(num_classes=num_classes, pretrained=True)
    else:
        raise ValueError(f"未知模型: {model_name}")


class EarlyStopping:
    """早停机制：验证损失无改善超过 patience 轮则终止训练"""
    def __init__(self, patience: int = 15, min_delta: float = 1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float("inf")
        self.triggered = False

    def __call__(self, val_loss: float) -> bool:
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.triggered = True
        return self.triggered


def train_one_epoch(model, loader, criterion, optimizer, scaler, device):
    model.train()
    total_loss, all_preds, all_labels = 0.0, [], []

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        with autocast(enabled=scaler.is_enabled()):
            logits = model(x)
            loss = criterion(logits, y)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item() * len(y)
        preds = logits.argmax(dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(y.cpu().numpy())

    avg_loss = total_loss / len(loader.dataset)
    acc = accuracy_score(all_labels, all_preds)
    return avg_loss, acc


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, all_preds, all_labels = 0.0, [], []

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = criterion(logits, y)
        total_loss += loss.item() * len(y)
        preds = logits.argmax(dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(y.cpu().numpy())

    avg_loss = total_loss / len(loader.dataset)
    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="macro")
    return avg_loss, acc, f1, np.array(all_preds), np.array(all_labels)


def plot_training_curves(history: dict, save_path: str, model_name: str):
    """绘制训练/验证损失与准确率曲线"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    epochs_range = range(1, len(history["train_loss"]) + 1)
    ax1.plot(epochs_range, history["train_loss"], label="训练损失", color="#2196F3", linewidth=2)
    ax1.plot(epochs_range, history["val_loss"], label="验证损失", color="#FF5722", linewidth=2)
    ax1.set_xlabel("Epoch", fontsize=12)
    ax1.set_ylabel("Loss", fontsize=12)
    ax1.set_title(f"{model_name} 训练损失曲线", fontsize=13)
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs_range, [v*100 for v in history["train_acc"]], label="训练准确率",
             color="#4CAF50", linewidth=2)
    ax2.plot(epochs_range, [v*100 for v in history["val_acc"]], label="验证准确率",
             color="#FF9800", linewidth=2)
    ax2.set_xlabel("Epoch", fontsize=12)
    ax2.set_ylabel("准确率 (%)", fontsize=12)
    ax2.set_title(f"{model_name} 准确率曲线", fontsize=13)
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"训练曲线已保存: {save_path}")


def main():
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    # ---- 数据加载（使用样例数据演示，实际需提供完整PHM2010数据集） ----
    print("\n[1/4] 模拟数据集构建（实际使用时替换为 load_phm2010.build_dataset）")
    np.random.seed(args.seed)
    n_train, n_val = 280, 70
    # 模拟 STFT 图像数据（实际应调用 batch_transform 生成）
    train_x = np.random.randn(n_train, 3, 224, 224).astype(np.float32)
    train_y = np.random.randint(0, 3, n_train).astype(np.int64)
    val_x = np.random.randn(n_val, 3, 224, 224).astype(np.float32)
    val_y = np.random.randint(0, 3, n_val).astype(np.int64)

    train_ds = torch.utils.data.TensorDataset(
        torch.from_numpy(train_x), torch.from_numpy(train_y))
    val_ds = torch.utils.data.TensorDataset(
        torch.from_numpy(val_x), torch.from_numpy(val_y))
    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    # ---- 模型构建 ----
    print(f"\n[2/4] 构建 {args.model.upper()} 模型")
    model = get_model(args.model, in_channels=3, num_classes=3).to(device)

    # ---- 优化器与调度器 ----
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-6
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)  # 标签平滑，防止过拟合
    scaler = GradScaler(enabled=torch.cuda.is_available())
    early_stop = EarlyStopping(patience=15)

    # ---- 训练循环 ----
    print(f"\n[3/4] 开始训练（共 {args.epochs} 轮）")
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_acc = 0.0

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device)
        vl_loss, vl_acc, vl_f1, _, _ = evaluate(
            model, val_loader, criterion, device)
        scheduler.step()

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(vl_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(vl_acc)

        elapsed = time.time() - t0
        print(f"Epoch [{epoch:3d}/{args.epochs}] "
              f"train_loss={tr_loss:.4f} train_acc={tr_acc*100:.2f}% | "
              f"val_loss={vl_loss:.4f} val_acc={vl_acc*100:.2f}% F1={vl_f1:.4f} "
              f"({elapsed:.1f}s)")

        # 保存最优模型
        if vl_acc > best_val_acc:
            best_val_acc = vl_acc
            ckpt_path = save_dir / f"{args.model}_best.pth"
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_acc": vl_acc,
                "val_f1": vl_f1,
            }, ckpt_path)
            print(f"  ✓ 最优模型已保存: {ckpt_path} (val_acc={vl_acc*100:.2f}%)")

        if early_stop(vl_loss):
            print(f"\n早停触发：验证损失连续 {early_stop.patience} 轮无改善，停止训练")
            break

    # ---- 最终评估 ----
    print(f"\n[4/4] 训练完成，最优验证准确率: {best_val_acc*100:.2f}%")
    _, final_acc, final_f1, final_preds, final_labels = evaluate(
        model, val_loader, criterion, device)
    print("\n分类报告:")
    print(classification_report(final_labels, final_preds,
                                target_names=["正常磨损", "轻度磨损", "严重磨损"]))

    # 绘制并保存训练曲线
    curve_dir = Path("figures/convergence_curves")
    curve_dir.mkdir(parents=True, exist_ok=True)
    plot_training_curves(
        history,
        save_path=str(curve_dir / f"{args.model}_training_curve.png"),
        model_name=args.model.upper()
    )


if __name__ == "__main__":
    main()

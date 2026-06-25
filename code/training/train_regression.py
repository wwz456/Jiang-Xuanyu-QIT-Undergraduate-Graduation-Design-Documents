"""
回归任务训练脚本
用于刀具后刀面磨损量（VB，单位 μm）的精确预测

回归训练要点：
    - 损失函数：Huber Loss（比 MSE 对异常值更鲁棒）
    - 评价指标：RMSE、MAE、R²（决定系数）
    - 输出层加 ReLU 约束非负（磨损量物理上不可为负）
    - 第一阶段（前 50 轮）冻结骨干网络，仅训练回归头；
      第二阶段（后 50 轮）解冻全部参数进行精细调优

使用示例：
    python train_regression.py --model resnet18 --epochs 100
    python train_regression.py --model vgg16 --epochs 100 --lr 5e-5
"""

import sys
import argparse
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def parse_args():
    parser = argparse.ArgumentParser(description="刀具磨损回归训练脚本")
    parser.add_argument("--model", type=str, default="resnet18",
                        choices=["resnet18", "vgg16"], help="选择模型")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--save_dir", type=str, default="checkpoints")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warmup_epochs", type=int, default=5,
                        help="学习率预热轮数")
    return parser.parse_args()


def compute_regression_metrics(
    y_true: np.ndarray, y_pred: np.ndarray
) -> dict:
    """
    计算回归评价指标。

    Returns:
        dict: rmse, mae, r2, mape
    """
    rmse = np.sqrt(np.mean((y_pred - y_true) ** 2))
    mae = np.mean(np.abs(y_pred - y_true))
    ss_res = np.sum((y_pred - y_true) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    r2 = 1 - ss_res / (ss_tot + 1e-8)
    mape = np.mean(np.abs((y_pred - y_true) / (y_true + 1e-8))) * 100
    return {"rmse": rmse, "mae": mae, "r2": r2, "mape": mape}


@torch.no_grad()
def evaluate_regression(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_preds, all_labels = [], []

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        pred = model(x)
        loss = criterion(pred, y)
        total_loss += loss.item() * len(y)
        all_preds.extend(pred.squeeze().cpu().numpy())
        all_labels.extend(y.squeeze().cpu().numpy())

    avg_loss = total_loss / len(loader.dataset)
    preds = np.array(all_preds)
    labels = np.array(all_labels)
    metrics = compute_regression_metrics(labels, preds)
    return avg_loss, metrics, preds, labels


def plot_regression_results(
    y_true: np.ndarray, y_pred: np.ndarray,
    model_name: str, save_path: str
):
    """绘制预测值 vs 真实值散点图"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # 散点图
    ax1.scatter(y_true, y_pred, alpha=0.6, s=30, color="#2196F3", edgecolors="white", linewidth=0.5)
    lim = [min(y_true.min(), y_pred.min()) - 5, max(y_true.max(), y_pred.max()) + 5]
    ax1.plot(lim, lim, 'r--', linewidth=2, label="理想预测线 (y=x)")
    ax1.set_xlabel("真实磨损量 (μm)", fontsize=12)
    ax1.set_ylabel("预测磨损量 (μm)", fontsize=12)
    ax1.set_title(f"{model_name} 预测值 vs. 真实值", fontsize=13)
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)

    # 残差分布直方图
    residuals = y_pred - y_true
    ax2.hist(residuals, bins=30, color="#4CAF50", alpha=0.75, edgecolor="white")
    ax2.axvline(0, color="red", linestyle="--", linewidth=2, label="零误差线")
    ax2.set_xlabel("预测残差 (μm)", fontsize=12)
    ax2.set_ylabel("频次", fontsize=12)
    ax2.set_title(f"{model_name} 残差分布", fontsize=13)
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"回归结果图已保存: {save_path}")


def main():
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    # ---- 模拟数据（实际替换为 PHM2010 加载） ----
    print("\n[1/4] 构建回归数据集（当前为模拟数据）")
    n_train, n_val = 280, 70
    train_x = np.random.randn(n_train, 3, 224, 224).astype(np.float32)
    # 磨损量范围 0~300 μm，模拟真实分布
    train_y = np.random.uniform(0, 300, n_train).astype(np.float32)
    val_x = np.random.randn(n_val, 3, 224, 224).astype(np.float32)
    val_y = np.random.uniform(0, 300, n_val).astype(np.float32)

    train_ds = torch.utils.data.TensorDataset(
        torch.from_numpy(train_x), torch.from_numpy(train_y).unsqueeze(1))
    val_ds = torch.utils.data.TensorDataset(
        torch.from_numpy(val_x), torch.from_numpy(val_y).unsqueeze(1))
    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    # ---- 构建回归模型 ----
    print(f"\n[2/4] 构建 {args.model.upper()} 回归模型")
    if args.model == "resnet18":
        from src.models.resnet18_model import build_resnet18_regressor
        model = build_resnet18_regressor(pretrained=True).to(device)
    else:
        from src.models.vgg16_model import build_vgg16_regressor
        model = build_vgg16_regressor(pretrained=True).to(device)

    criterion = nn.HuberLoss(delta=10.0)  # δ=10μm，兼顾均方误差与绝对误差
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr * 10,
        steps_per_epoch=len(train_loader), epochs=args.epochs,
        pct_start=0.1
    )
    scaler = GradScaler(enabled=torch.cuda.is_available())

    # ---- 训练循环 ----
    print(f"\n[3/4] 开始训练（共 {args.epochs} 轮）")
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    best_rmse = float("inf")

    # 两阶段训练切换点
    unfreeze_epoch = args.epochs // 2

    for epoch in range(1, args.epochs + 1):
        # 第二阶段解冻骨干网络
        if epoch == unfreeze_epoch and hasattr(model, "unfreeze_all"):
            model.unfreeze_all()
            print(f"\n  [Epoch {epoch}] 解冻全部参数，进入精细调优阶段")
            for pg in optimizer.param_groups:
                pg["lr"] *= 0.1   # 解冻后降低学习率

        model.train()
        total_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            with autocast(enabled=scaler.is_enabled()):
                pred = model(x)
                loss = criterion(pred, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total_loss += loss.item() * len(y)

        tr_loss = total_loss / len(train_loader.dataset)
        vl_loss, metrics, _, _ = evaluate_regression(
            model, val_loader, criterion, device)

        print(f"Epoch [{epoch:3d}/{args.epochs}] "
              f"train_loss={tr_loss:.4f} | "
              f"val_RMSE={metrics['rmse']:.2f}μm "
              f"MAE={metrics['mae']:.2f}μm "
              f"R²={metrics['r2']:.4f}")

        if metrics["rmse"] < best_rmse:
            best_rmse = metrics["rmse"]
            ckpt_path = save_dir / f"{args.model}_reg_best.pth"
            torch.save({"epoch": epoch, "model_state_dict": model.state_dict(),
                        "rmse": metrics["rmse"], "r2": metrics["r2"]}, ckpt_path)
            print(f"  ✓ 最优回归模型已保存 (RMSE={best_rmse:.2f}μm)")

    # ---- 最终评估并可视化 ----
    print(f"\n[4/4] 训练完成，最优 RMSE: {best_rmse:.2f} μm")
    _, final_metrics, final_preds, final_labels = evaluate_regression(
        model, val_loader, criterion, device)
    print(f"最终指标: RMSE={final_metrics['rmse']:.2f}μm | "
          f"MAE={final_metrics['mae']:.2f}μm | "
          f"R²={final_metrics['r2']:.4f} | "
          f"MAPE={final_metrics['mape']:.2f}%")

    fig_dir = Path("figures/comparison_charts")
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot_regression_results(
        final_labels, final_preds, args.model.upper(),
        save_path=str(fig_dir / f"{args.model}_regression_result.png")
    )


if __name__ == "__main__":
    main()

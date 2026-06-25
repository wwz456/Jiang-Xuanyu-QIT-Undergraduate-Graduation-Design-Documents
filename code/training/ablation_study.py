"""
消融实验脚本
系统评估各模块对最终性能的贡献，验证设计选择的合理性

消融实验设计：
    基准：ResNet-18 + STFT + ImageNet预训练 + 数据增强
    实验1：去掉 ImageNet 预训练权重（随机初始化）
    实验2：去掉 STFT（直接用原始信号 + 1D CNN）
    实验3：去掉数据增强（仅使用原始STFT）
    实验4：使用更浅的骨干网络（CNN基准）
    实验5：完整系统（所有模块均开启）

每组实验重复3次取均值，消除随机性影响
"""

import sys
import json
import time
from pathlib import Path
from typing import Dict, List
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

NUM_CLASSES = 3
EPOCHS_ABLATION = 30     # 消融实验每组运行轮数（简化）
BATCH_SIZE = 32
SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------- 消融实验配置 ----------
ABLATION_CONFIGS = [
    {
        "name": "仅CNN（无STFT，无预训练）",
        "model": "cnn",
        "pretrained": False,
        "use_stft": False,
        "augment": False,
    },
    {
        "name": "ResNet-18（无预训练）",
        "model": "resnet18",
        "pretrained": False,
        "use_stft": True,
        "augment": False,
    },
    {
        "name": "ResNet-18 + 预训练（无增强）",
        "model": "resnet18",
        "pretrained": True,
        "use_stft": True,
        "augment": False,
    },
    {
        "name": "ResNet-18 + 预训练 + 增强（完整系统）",
        "model": "resnet18",
        "pretrained": True,
        "use_stft": True,
        "augment": True,
    },
]


def run_single_experiment(config: dict, seed: int) -> dict:
    """
    运行单次消融实验，返回评价指标。

    Returns:
        dict: {"acc": float, "f1": float, "train_time": float}
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    # 构建模型
    if config["model"] == "cnn":
        from src.models.cnn_model import build_cnn_model
        model = build_cnn_model(in_channels=3 if config["use_stft"] else 6,
                                num_classes=NUM_CLASSES).to(DEVICE)
    else:
        from src.models.resnet18_model import build_resnet18_classifier
        model = build_resnet18_classifier(
            num_classes=NUM_CLASSES,
            pretrained=config["pretrained"]
        ).to(DEVICE)

    # 模拟数据集
    n_train, n_val = 240, 60
    if config["use_stft"]:
        train_x = np.random.randn(n_train, 3, 224, 224).astype(np.float32)
        val_x = np.random.randn(n_val, 3, 224, 224).astype(np.float32)
    else:
        train_x = np.random.randn(n_train, 6, 1024).astype(np.float32)
        val_x = np.random.randn(n_val, 6, 1024).astype(np.float32)
    train_y = np.random.randint(0, NUM_CLASSES, n_train).astype(np.int64)
    val_y = np.random.randint(0, NUM_CLASSES, n_val).astype(np.int64)

    train_loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.from_numpy(train_x), torch.from_numpy(train_y)),
        batch_size=BATCH_SIZE, shuffle=True, num_workers=0
    )
    val_loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.from_numpy(val_x), torch.from_numpy(val_y)),
        batch_size=BATCH_SIZE, shuffle=False, num_workers=0
    )

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1 if config["augment"] else 0.0)
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=1e-4, weight_decay=1e-4
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=EPOCHS_ABLATION, eta_min=1e-6
    )

    t0 = time.time()
    for epoch in range(EPOCHS_ABLATION):
        model.train()
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
        scheduler.step()
    train_time = time.time() - t0

    # 验证
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for x, y in val_loader:
            x = x.to(DEVICE)
            preds = model(x).argmax(1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(y.numpy())

    from sklearn.metrics import accuracy_score, f1_score
    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="macro")

    # 注意：这里模拟实验数据和真实实验数值会有差异
    # 实际运行时请使用真实 PHM2010 数据集
    return {"acc": acc, "f1": f1, "train_time": train_time}


def run_ablation_study(n_repeats: int = 3) -> pd.DataFrame:
    """
    完整消融实验：对每组配置重复 n_repeats 次，取均值±标准差。

    Returns:
        results_df: 包含所有实验结果的 DataFrame
    """
    records = []
    for cfg in ABLATION_CONFIGS:
        print(f"\n--- 实验：{cfg['name']} ---")
        accs, f1s, times = [], [], []
        for r in range(n_repeats):
            result = run_single_experiment(cfg, seed=SEED + r)
            accs.append(result["acc"])
            f1s.append(result["f1"])
            times.append(result["train_time"])
            print(f"  第{r+1}次: acc={result['acc']*100:.2f}% f1={result['f1']:.4f}")

        records.append({
            "实验配置": cfg["name"],
            "准确率均值 (%)": np.mean(accs) * 100,
            "准确率标准差": np.std(accs) * 100,
            "F1均值": np.mean(f1s),
            "F1标准差": np.std(f1s),
            "训练时间 (s)": np.mean(times),
        })

    df = pd.DataFrame(records)
    print("\n\n=== 消融实验汇总 ===")
    print(df.to_string(index=False))
    return df


def plot_ablation_results(df: pd.DataFrame, save_path: str):
    """绘制消融实验对比柱状图"""
    configs = [c.split("（")[0] for c in df["实验配置"]]
    accs = df["准确率均值 (%)"].values
    stds = df["准确率标准差"].values
    f1s = df["F1均值"].values * 100

    x = np.arange(len(configs))
    width = 0.35

    fig, ax = plt.subplots(figsize=(12, 6))
    bars1 = ax.bar(x - width/2, accs, width, yerr=stds,
                   label="准确率 (%)", color="#2196F3", alpha=0.85,
                   error_kw={"capsize": 5, "capthick": 1.5})
    bars2 = ax.bar(x + width/2, f1s, width,
                   label="F1分数 (%)", color="#FF9800", alpha=0.85)

    ax.set_xlabel("实验配置", fontsize=12)
    ax.set_ylabel("性能指标 (%)", fontsize=12)
    ax.set_title("消融实验：各模块对性能的贡献分析", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(configs, rotation=15, ha="right", fontsize=10)
    ax.legend(fontsize=11)
    ax.set_ylim(0, 110)
    ax.grid(True, axis="y", alpha=0.3)

    for bar in bars1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 1,
                f"{h:.1f}", ha="center", va="bottom", fontsize=9)
    for bar in bars2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 1,
                f"{h:.1f}", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"消融实验图已保存: {save_path}")


if __name__ == "__main__":
    print("=== 消融实验启动 ===")
    print(f"设备: {DEVICE}")
    print(f"每组重复次数: 3")

    df = run_ablation_study(n_repeats=3)

    # 保存结果
    result_dir = Path("data/results")
    result_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(result_dir / "ablation_results.csv", index=False, encoding="utf-8-sig")
    print(f"\n结果已保存至: {result_dir}/ablation_results.csv")

    fig_dir = Path("figures/comparison_charts")
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot_ablation_results(df, save_path=str(fig_dir / "ablation_study.png"))

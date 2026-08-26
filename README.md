# 基于预训练模型的刀具状态监测系统 - 实验代码说明

## 项目概述
本代码复现了毕业设计《基于预训练模型的刀具状态监测系统设计》的完整实验流程，
使用PHM 2010 Challenge数据集（C1、C4、C6三把刀具），通过STFT时频图转换 + 
五种预训练模型 + 留一法三折交叉验证，实现刀具磨损状态三分类任务。

## 代码文件说明

### 1. tool_wear_pipeline.py（主流程模块）
包含完整的实验流程函数：
- `preprocess_all_data()`: 数据预处理，STFT时频图转换，保存PNG和NPY
- `run_deep_learning_experiments()`: 五种预训练模型三折交叉验证训练
- `save_summary_results()`: 保存所有模型汇总指标
- `generate_plots()`: 生成可视化图表（准确率对比、训练曲线、混淆矩阵）

**五种预训练模型**: EfficientNet-B0, ResNet-18, MobileNetV2, VGG-16, ViT-B/16

**关键参数**:
- STFT: nperseg=256, noverlap=192, nfft=512, Hann窗
- 图像尺寸: 224×224 RGB（三向切削力Fx/Fy/Fz）
- 分类阈值: <85μm(初期), 85-140μm(中期), >140μm(急剧)
- 训练: 预训练10epoch(lr=0.001) + 微调5epoch(lr=0.0001)
- 验证: 留一法三折 (C1,C4)→C6, (C1,C6)→C4, (C4,C6)→C1

### 2. run_training.py（训练入口）
加载已预处理数据，调用主流程模块执行模型训练和结果保存。

## 运行方式

### 完整流程（含数据预处理）
```bash
python tool_wear_pipeline.py
```

### 仅训练（预处理数据已存在）
```bash
python run_training.py
```

## 输出目录结构

```
数据/
├── stft_images/              # STFT时频图PNG（945张，每把刀315张）
│   ├── c1/                   # C1刀具时频图
│   ├── c4/                   # C4刀具时频图
│   └── c6/                   # C6刀具时频图
├── preprocessed_data/        # 预处理NPY和CSV
│   ├── all_stft_images.npy   # 所有时频图数组 (568MB)
│   ├── all_labels.npy        # 分类标签
│   ├── all_avg_wear.npy      # 平均磨损值
│   ├── c1_wear_with_labels.csv
│   ├── c4_wear_with_labels.csv
│   ├── c6_wear_with_labels.csv
│   └── preprocessing_summary.json
├── training_process/         # 训练过程数据
│   ├── {模型}_fold{折}_{测试刀}_training_history.csv  # 损失/准确率曲线
│   ├── {模型}_fold{折}_{测试刀}_confusion_matrix.csv  # 混淆矩阵
│   └── {模型}_fold{折}_{测试刀}_split_info.json       # 数据划分信息
├── prediction_results/       # 预测结果（真实值vs预测值）
│   └── {模型}_fold{折}_{测试刀}_predictions.csv
│       包含: cut_index, wear_value_um, true_label, pred_label,
│             true_class, pred_class, 各类别概率, correct
├── saved_models/             # 模型权重PTH文件
│   └── {模型}_fold{折}_{测试刀}.pth
├── plots/                    # 可视化图表
│   ├── 01_model_accuracy_comparison.png
│   ├── 02_fold_accuracy_comparison.png
│   ├── 03_{模型}_training_curves.png
│   └── 04_{模型}_confusion_matrices.png
├── code/                     # 源代码
│   ├── tool_wear_pipeline.py
│   └── run_training.py
├── all_models_summary.csv    # 所有模型汇总指标
├── all_results.json          # 完整结果JSON
└── run_log.json              # 运行日志
```

## 环境依赖
- Python 3.13
- PyTorch 2.6.0+cpu, torchvision 0.21.0+cpu
- scipy, numpy, pandas, scikit-learn, matplotlib, Pillow

## 数据来源
- PHM 2010 Prognostics and Health Management Conference Challenge Dataset
- 三把硬质合金刀具(C1/C4/C6)，每把315次切削循环
- 传感器: 三向切削力(Fx,Fy,Fz) + 三向振动(x,y,z)，采样率50kHz

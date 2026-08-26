"""
基于预训练模型的刀具状态监测系统 - 完整实验流程
复现论文方法：STFT时频图 + 五种预训练模型 + 留一法交叉验证
保存内容：时频图PNG、预处理NPY、训练过程、预测结果、评估指标、可视化图表
"""
import os
import sys
import time
import json
import numpy as np
import pandas as pd
from scipy.signal import stft
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report)
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# 配置参数
# ============================================================
DATA_DIRS = {
    'c1': r'D:\phd\c1',
    'c4': r'D:\phd\c4',
    'c6': r'D:\phd\c6',
}
WEAR_FILES = {
    'c1': r'D:\phd\c1_wear.csv',
    'c4': r'D:\phd\c4_wear.csv',
    'c6': r'D:\phd\c6_wear.csv',
}
OUTPUT_DIR = r'D:\毕业设计\26届\归档材料\最终完整版材料（我审核过的）\22级智能制造工程-姜宣宇-221171020102-王万振\13.毕业设计其他材料（源程序、代码、视频等)-姜宣宇\数据'

# 子目录
STFT_IMG_DIR = os.path.join(OUTPUT_DIR, 'stft_images')
PREPROCESS_DIR = os.path.join(OUTPUT_DIR, 'preprocessed_data')
TRAINING_DIR = os.path.join(OUTPUT_DIR, 'training_process')
PREDICTION_DIR = os.path.join(OUTPUT_DIR, 'prediction_results')
MODEL_DIR = os.path.join(OUTPUT_DIR, 'saved_models')
PLOT_DIR = os.path.join(OUTPUT_DIR, 'plots')

# STFT参数（论文系统测试部分给出）
STFT_NPERSEG = 256
STFT_NOVERLAP = 192
STFT_NFFT = 512
STFT_WINDOW = 'hann'
IMG_SIZE = 224  # 论文中使用224x224
SAMPLE_RATE = 50000  # PHM2010采样率50kHz

# 磨损分类阈值（论文：<85初期, 85-140中期, >140急剧）
THRESHOLD_1 = 85.0
THRESHOLD_2 = 140.0
CLASS_NAMES = ['初期磨损', '中期磨损', '急剧磨损']

# 模型列表
MODEL_NAMES = ['EfficientNet', 'ResNet18', 'MobileNetV2', 'VGG16', 'ViT']

# 训练参数
BATCH_SIZE = 32
EPOCHS_PRETRAIN = 10
EPOCHS_FINETUNE = 5
LR_PRETRAIN = 0.001
LR_FINETUNE = 0.0001
FINETUNE_RATIO = 0.2  # 测试集的20%用于微调

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)


def ensure_dirs():
    """创建所有输出子目录"""
    for d in [OUTPUT_DIR, STFT_IMG_DIR, PREPROCESS_DIR, TRAINING_DIR,
              PREDICTION_DIR, MODEL_DIR, PLOT_DIR]:
        os.makedirs(d, exist_ok=True)
    for tool in ['c1', 'c4', 'c6']:
        os.makedirs(os.path.join(STFT_IMG_DIR, tool), exist_ok=True)


def load_wear_data(tool_key):
    """加载磨损数据并生成三分类标签"""
    df = pd.read_csv(WEAR_FILES[tool_key])
    avg_wear = df.iloc[:, 1:4].mean(axis=1).values
    max_wear = df.iloc[:, 1:4].max(axis=1).values
    labels = np.zeros(len(avg_wear), dtype=int)
    labels[avg_wear >= THRESHOLD_1] = 1
    labels[avg_wear >= THRESHOLD_2] = 2
    return df, avg_wear, max_wear, labels


def signal_to_stft_image(signal_data, channels=[0, 1, 2]):
    """
    将一维信号通过STFT转换为二维时频图
    使用前3个通道（三向切削力Fx,Fy,Fz）合并为RGB
    返回: (IMG_SIZE, IMG_SIZE, 3) float32数组, 值范围[0,1]
    """
    images = []
    for ch in channels:
        sig_1d = signal_data[:, ch].astype(np.float64)
        f, t, Zxx = stft(
            sig_1d,
            fs=SAMPLE_RATE,
            nperseg=STFT_NPERSEG,
            noverlap=STFT_NOVERLAP,
            nfft=STFT_NFFT,
            window=STFT_WINDOW
        )
        magnitude = np.abs(Zxx)
        magnitude_db = 20 * np.log10(magnitude + 1e-10)
        mag_min = magnitude_db.min()
        mag_max = magnitude_db.max()
        if mag_max - mag_min > 1e-6:
            magnitude_norm = (magnitude_db - mag_min) / (mag_max - mag_min)
        else:
            magnitude_norm = np.zeros_like(magnitude_db)
        images.append(magnitude_norm)

    rgb_image = np.stack(images, axis=-1)  # (H, W, 3)

    # 调整到224x224
    pil_img = Image.fromarray((rgb_image * 255).astype(np.uint8))
    pil_img = pil_img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    rgb_resized = np.array(pil_img).astype(np.float32) / 255.0
    return rgb_resized


def save_stft_png(image_array, save_path, title=''):
    """保存时频图为PNG图片"""
    fig, ax = plt.subplots(1, 1, figsize=(6, 5))
    ax.imshow(image_array, aspect='auto', origin='lower', cmap='viridis')
    ax.set_xlabel('Time')
    ax.set_ylabel('Frequency')
    if title:
        ax.set_title(title)
    plt.colorbar(ax.images[0], ax=ax, label='Normalized Magnitude')
    plt.tight_layout()
    plt.savefig(save_path, dpi=100, bbox_inches='tight')
    plt.close()


def preprocess_all_data():
    """预处理所有刀具数据：STFT时频图转换 + 保存PNG和NPY"""
    print("=" * 70)
    print("步骤1：数据预处理 - STFT时频图转换")
    print("=" * 70)

    all_data = {}
    summary_info = {}

    for tool_key in ['c1', 'c4', 'c6']:
        print(f"\n--- 处理 {tool_key.upper()} 刀具 ---")
        t0 = time.time()
        data_dir = DATA_DIRS[tool_key]
        df_wear, avg_wear, max_wear, labels = load_wear_data(tool_key)

        npy_files = sorted([f for f in os.listdir(data_dir) if f.endswith('.npy')])
        print(f"  找到 {len(npy_files)} 个npy文件")

        images = []
        valid_indices = []
        file_names = []

        for i, fname in enumerate(npy_files):
            filepath = os.path.join(data_dir, fname)
            try:
                data = np.load(filepath)
                img = signal_to_stft_image(data, channels=[0, 1, 2])
                images.append(img)
                valid_indices.append(i)
                file_names.append(fname)

                # 保存PNG时频图（每个样本都保存）
                cut_num = i + 1
                label_name = CLASS_NAMES[labels[i]]
                png_name = f'{tool_key}_cut{cut_num:03d}_label{labels[i]}_{label_name}.png'
                png_path = os.path.join(STFT_IMG_DIR, tool_key, png_name)
                save_stft_png(img, png_path,
                              title=f'{tool_key.upper()} Cut{cut_num} VB={avg_wear[i]:.1f}um [{label_name}]')

                if (i + 1) % 50 == 0:
                    elapsed = time.time() - t0
                    print(f"  已处理 {i+1}/{len(npy_files)} ({elapsed:.1f}s)")
            except Exception as e:
                print(f"  警告：文件 {fname} 处理失败: {e}")

        images = np.array(images, dtype=np.float32)
        valid_labels = labels[valid_indices]
        valid_avg_wear = avg_wear[valid_indices]
        valid_max_wear = max_wear[valid_indices]

        all_data[tool_key] = {
            'images': images,
            'labels': valid_labels,
            'avg_wear': valid_avg_wear,
            'max_wear': valid_max_wear,
            'files': file_names,
            'cut_indices': np.array(valid_indices) + 1
        }

        label_dist = np.bincount(valid_labels, minlength=3)
        summary_info[tool_key] = {
            'num_samples': len(valid_labels),
            'image_shape': list(images.shape),
            'label_distribution': {CLASS_NAMES[i]: int(label_dist[i]) for i in range(3)},
            'avg_wear_range': [float(valid_avg_wear.min()), float(valid_avg_wear.max())],
            'processing_time_sec': round(time.time() - t0, 2)
        }
        print(f"  完成：{images.shape}, 标签分布={label_dist}, 耗时={time.time()-t0:.1f}s")

    # 保存预处理NPY数据
    np.save(os.path.join(PREPROCESS_DIR, 'all_stft_images.npy'),
            {k: v['images'] for k, v in all_data.items()}, allow_pickle=True)
    np.save(os.path.join(PREPROCESS_DIR, 'all_labels.npy'),
            {k: v['labels'] for k, v in all_data.items()}, allow_pickle=True)
    np.save(os.path.join(PREPROCESS_DIR, 'all_avg_wear.npy'),
            {k: v['avg_wear'] for k, v in all_data.items()}, allow_pickle=True)
    np.save(os.path.join(PREPROCESS_DIR, 'all_max_wear.npy'),
            {k: v['max_wear'] for k, v in all_data.items()}, allow_pickle=True)

    # 保存磨损值CSV（带标签）
    for tool_key in ['c1', 'c4', 'c6']:
        d = all_data[tool_key]
        df = pd.DataFrame({
            'cut_index': d['cut_indices'],
            'file_name': d['files'],
            'avg_wear_um': d['avg_wear'],
            'max_wear_um': d['max_wear'],
            'label': d['labels'],
            'class_name': [CLASS_NAMES[l] for l in d['labels']]
        })
        df.to_csv(os.path.join(PREPROCESS_DIR, f'{tool_key}_wear_with_labels.csv'),
                  index=False, encoding='utf-8-sig')

    # 保存预处理摘要
    with open(os.path.join(PREPROCESS_DIR, 'preprocessing_summary.json'), 'w', encoding='utf-8') as f:
        json.dump({
            'stft_params': {
                'nperseg': STFT_NPERSEG, 'noverlap': STFT_NOVERLAP,
                'nfft': STFT_NFFT, 'window': STFT_WINDOW,
                'image_size': IMG_SIZE, 'sample_rate': SAMPLE_RATE,
                'channels_used': 'Fx,Fy,Fz (前3通道)'
            },
            'classification_thresholds': {'初期_<85um': 0, '中期_85-140um': 1, '急剧_>140um': 2},
            'tools': summary_info
        }, f, ensure_ascii=False, indent=2)

    print(f"\n预处理完成！时频图PNG保存在: {STFT_IMG_DIR}")
    print(f"预处理NPY/CSV保存在: {PREPROCESS_DIR}")
    return all_data


def run_deep_learning_experiments(all_data):
    """五种预训练模型 + 三折留一法交叉验证"""
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    import torchvision.models as models
    import torchvision.transforms as transforms

    print("\n" + "=" * 70)
    print("步骤2：深度学习模型实验（五种预训练模型 + 三折验证）")
    print("=" * 70)

    device = torch.device('cpu')
    torch.manual_seed(RANDOM_SEED)
    print(f"使用设备: {device}")

    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                      std=[0.229, 0.224, 0.225])

    def prepare_tensors(images, labels):
        imgs = torch.FloatTensor(images.transpose(0, 3, 1, 2))
        for i in range(imgs.shape[0]):
            imgs[i] = normalize(imgs[i])
        lbls = torch.LongTensor(labels)
        return imgs, lbls

    def get_model(model_name, num_classes=3):
        if model_name == 'EfficientNet':
            model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
            num_ftrs = model.classifier[1].in_features
            model.classifier[1] = nn.Linear(num_ftrs, num_classes)
        elif model_name == 'ResNet18':
            model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
            num_ftrs = model.fc.in_features
            model.fc = nn.Linear(num_ftrs, num_classes)
        elif model_name == 'MobileNetV2':
            model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
            num_ftrs = model.classifier[1].in_features
            model.classifier[1] = nn.Linear(num_ftrs, num_classes)
        elif model_name == 'VGG16':
            model = models.vgg16(weights=models.VGG16_Weights.DEFAULT)
            num_ftrs = model.classifier[6].in_features
            model.classifier[6] = nn.Linear(num_ftrs, num_classes)
        elif model_name == 'ViT':
            model = models.vit_b_16(weights=models.ViT_B_16_Weights.DEFAULT)
            num_ftrs = model.heads.head.in_features
            model.heads.head = nn.Linear(num_ftrs, num_classes)
        else:
            raise ValueError(f"未知模型: {model_name}")
        return model

    def freeze_features(model, model_name):
        for param in model.parameters():
            param.requires_grad = False
        if model_name in ['EfficientNet', 'MobileNetV2', 'VGG16']:
            for param in model.classifier.parameters():
                param.requires_grad = True
        elif model_name == 'ResNet18':
            for param in model.fc.parameters():
                param.requires_grad = True
        elif model_name == 'ViT':
            for param in model.heads.parameters():
                param.requires_grad = True

    def unfreeze_top_layers(model, model_name):
        if model_name == 'ResNet18':
            for param in model.layer4.parameters():
                param.requires_grad = True
            for param in model.fc.parameters():
                param.requires_grad = True
        elif model_name == 'EfficientNet':
            for param in model.classifier.parameters():
                param.requires_grad = True
            for param in list(model.features.parameters())[-20:]:
                param.requires_grad = True
        elif model_name == 'MobileNetV2':
            for param in model.classifier.parameters():
                param.requires_grad = True
            for param in list(model.features.parameters())[-15:]:
                param.requires_grad = True
        elif model_name == 'VGG16':
            for param in model.classifier.parameters():
                param.requires_grad = True
            for param in list(model.features.parameters())[-10:]:
                param.requires_grad = True
        elif model_name == 'ViT':
            for param in model.heads.parameters():
                param.requires_grad = True
            for param in list(model.encoder.layers[-2:].parameters()):
                param.requires_grad = True

    def train_one_phase(model, train_loader, val_loader, epochs, lr, phase_name, model_name):
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)
        history = {'epoch': [], 'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': [], 'lr': []}

        for epoch in range(epochs):
            model.train()
            running_loss = 0.0
            correct = 0
            total = 0
            for inputs, labels in train_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                running_loss += loss.item() * inputs.size(0)
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

            train_loss = running_loss / total
            train_acc = correct / total

            model.eval()
            val_loss_sum = 0.0
            val_correct = 0
            val_total = 0
            with torch.no_grad():
                for inputs, labels in val_loader:
                    inputs, labels = inputs.to(device), labels.to(device)
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)
                    val_loss_sum += loss.item() * inputs.size(0)
                    _, predicted = torch.max(outputs, 1)
                    val_total += labels.size(0)
                    val_correct += (predicted == labels).sum().item()
            val_loss = val_loss_sum / val_total if val_total > 0 else 0
            val_acc = val_correct / val_total if val_total > 0 else 0

            history['epoch'].append(epoch + 1)
            history['train_loss'].append(round(train_loss, 6))
            history['train_acc'].append(round(train_acc, 6))
            history['val_loss'].append(round(val_loss, 6))
            history['val_acc'].append(round(val_acc, 6))
            history['lr'].append(lr)
            print(f"    [{phase_name}] Epoch {epoch+1}/{epochs}: "
                  f"loss={train_loss:.4f} acc={train_acc:.4f} | "
                  f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}")

        return history

    def evaluate_model(model, test_loader):
        model.eval()
        all_preds, all_labels, all_probs = [], [], []
        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                probs = torch.softmax(outputs, dim=1)
                _, predicted = torch.max(outputs, 1)
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
        return np.array(all_labels), np.array(all_preds), np.array(all_probs)

    folds = [
        {'train': ['c1', 'c4'], 'test': 'c6'},
        {'train': ['c1', 'c6'], 'test': 'c4'},
        {'train': ['c4', 'c6'], 'test': 'c1'},
    ]

    all_results = {}
    overall_start = time.time()

    for model_name in MODEL_NAMES:
        print(f"\n{'='*60}")
        print(f"模型: {model_name}")
        print(f"{'='*60}")
        model_start = time.time()

        model_results = []
        fold_predictions = {}

        for fold_idx, fold in enumerate(folds):
            test_tool = fold['test']
            train_tools = fold['train']
            print(f"\n  --- 第{fold_idx+1}折: 训练{train_tools} -> 测试{test_tool} ---")
            fold_start = time.time()

            train_images = np.concatenate([all_data[t]['images'] for t in train_tools])
            train_labels = np.concatenate([all_data[t]['labels'] for t in train_tools])

            X_tr, X_val, y_tr, y_val = train_test_split(
                train_images, train_labels, test_size=0.2,
                random_state=RANDOM_SEED, stratify=train_labels)

            test_images = all_data[test_tool]['images']
            test_labels = all_data[test_tool]['labels']
            test_wear = all_data[test_tool]['avg_wear']
            test_cuts = all_data[test_tool]['cut_indices']

            X_ft, X_test, y_ft, y_test, wear_ft, wear_test, cuts_ft, cuts_test = train_test_split(
                test_images, test_labels, test_wear, test_cuts,
                test_size=0.8, random_state=RANDOM_SEED, stratify=test_labels)

            tr_imgs, tr_lbls = prepare_tensors(X_tr, y_tr)
            val_imgs, val_lbls = prepare_tensors(X_val, y_val)
            ft_imgs, ft_lbls = prepare_tensors(X_ft, y_ft)
            test_imgs, test_lbls = prepare_tensors(X_test, y_test)

            train_loader = DataLoader(TensorDataset(tr_imgs, tr_lbls), batch_size=BATCH_SIZE, shuffle=True)
            val_loader = DataLoader(TensorDataset(val_imgs, val_lbls), batch_size=BATCH_SIZE)
            ft_loader = DataLoader(TensorDataset(ft_imgs, ft_lbls), batch_size=BATCH_SIZE, shuffle=True)
            test_loader = DataLoader(TensorDataset(test_imgs, test_lbls), batch_size=BATCH_SIZE)

            # 保存数据划分信息
            split_info = {
                'fold': fold_idx + 1,
                'train_tools': train_tools,
                'test_tool': test_tool,
                'train_size': len(X_tr), 'val_size': len(X_val),
                'finetune_size': len(X_ft), 'test_size': len(X_test),
                'train_label_dist': {CLASS_NAMES[i]: int(np.sum(y_tr==i)) for i in range(3)},
                'test_label_dist': {CLASS_NAMES[i]: int(np.sum(y_test==i)) for i in range(3)},
            }

            model = get_model(model_name).to(device)
            freeze_features(model, model_name)

            # 阶段1：预训练分类头
            print(f"  阶段1：预训练分类头 ({EPOCHS_PRETRAIN} epochs, lr={LR_PRETRAIN})")
            hist1 = train_one_phase(model, train_loader, val_loader, EPOCHS_PRETRAIN,
                                     LR_PRETRAIN, 'Pretrain', model_name)

            # 阶段2：微调
            print(f"  阶段2：微调顶层 ({EPOCHS_FINETUNE} epochs, lr={LR_FINETUNE})")
            unfreeze_top_layers(model, model_name)
            hist2 = train_one_phase(model, ft_loader, val_loader, EPOCHS_FINETUNE,
                                     LR_FINETUNE, 'Finetune', model_name)

            # 最终评估
            true_labels, pred_labels, pred_probs = evaluate_model(model, test_loader)
            acc = accuracy_score(true_labels, pred_labels)
            prec = precision_score(true_labels, pred_labels, average='macro', zero_division=0)
            rec = recall_score(true_labels, pred_labels, average='macro', zero_division=0)
            f1 = f1_score(true_labels, pred_labels, average='macro', zero_division=0)
            cm = confusion_matrix(true_labels, pred_labels)
            cls_report = classification_report(true_labels, pred_labels,
                                                target_names=CLASS_NAMES, output_dict=True, zero_division=0)

            fold_time = round(time.time() - fold_start, 2)
            print(f"  测试结果: Acc={acc*100:.2f}% Prec={prec*100:.2f}% "
                  f"Rec={rec*100:.2f}% F1={f1*100:.2f}% 耗时={fold_time}s")
            print(f"  混淆矩阵:\n{cm}")

            fold_result = {
                'fold': fold_idx + 1,
                'test_tool': test_tool,
                'accuracy': round(float(acc), 6),
                'precision': round(float(prec), 6),
                'recall': round(float(rec), 6),
                'f1': round(float(f1), 6),
                'confusion_matrix': cm.tolist(),
                'classification_report': cls_report,
                'history_pretrain': hist1,
                'history_finetune': hist2,
                'data_split': split_info,
                'training_time_sec': fold_time,
            }
            model_results.append(fold_result)

            fold_predictions[test_tool] = {
                'true_labels': true_labels,
                'pred_labels': pred_labels,
                'pred_probs': pred_probs,
                'wear_values': wear_test,
                'cut_indices': cuts_test,
            }

            # 保存该折的训练过程
            save_fold_training_data(model_name, fold_idx + 1, test_tool, fold_result)

            # 保存该折的预测结果
            save_fold_predictions(model_name, fold_idx + 1, test_tool, fold_predictions[test_tool])

            # 保存模型权重
            model_path = os.path.join(MODEL_DIR, f'{model_name}_fold{fold_idx+1}_{test_tool}.pth')
            torch.save(model.state_dict(), model_path)

        # 三折平均
        avg_acc = np.mean([r['accuracy'] for r in model_results])
        avg_prec = np.mean([r['precision'] for r in model_results])
        avg_rec = np.mean([r['recall'] for r in model_results])
        avg_f1 = np.mean([r['f1'] for r in model_results])
        total_time = round(time.time() - model_start, 2)

        print(f"\n  {model_name} 三折平均: Acc={avg_acc*100:.2f}% "
              f"Prec={avg_prec*100:.2f}% Rec={avg_rec*100:.2f}% F1={avg_f1*100:.2f}% "
              f"总耗时={total_time}s")

        all_results[model_name] = {
            'folds': model_results,
            'avg_accuracy': round(float(avg_acc), 6),
            'avg_precision': round(float(avg_prec), 6),
            'avg_recall': round(float(avg_rec), 6),
            'avg_f1': round(float(avg_f1), 6),
            'total_training_time_sec': total_time,
            'predictions': fold_predictions,
        }

    print(f"\n所有模型训练完成，总耗时: {round(time.time()-overall_start, 2)}s")
    return all_results


def save_fold_training_data(model_name, fold_num, test_tool, fold_result):
    """保存单折训练过程数据"""
    # 预训练阶段
    df_pre = pd.DataFrame(fold_result['history_pretrain'])
    df_pre['phase'] = 'pretrain'
    # 微调阶段
    df_ft = pd.DataFrame(fold_result['history_finetune'])
    df_ft['phase'] = 'finetune'
    df_all = pd.concat([df_pre, df_ft], ignore_index=True)

    fname = f'{model_name}_fold{fold_num}_{test_tool}_training_history.csv'
    df_all.to_csv(os.path.join(TRAINING_DIR, fname), index=False, encoding='utf-8-sig')

    # 保存混淆矩阵
    cm = np.array(fold_result['confusion_matrix'])
    df_cm = pd.DataFrame(cm, index=[f'真实_{n}' for n in CLASS_NAMES],
                          columns=[f'预测_{n}' for n in CLASS_NAMES])
    cm_fname = f'{model_name}_fold{fold_num}_{test_tool}_confusion_matrix.csv'
    df_cm.to_csv(os.path.join(TRAINING_DIR, cm_fname), encoding='utf-8-sig')

    # 保存数据划分信息JSON
    split_fname = f'{model_name}_fold{fold_num}_{test_tool}_split_info.json'
    with open(os.path.join(TRAINING_DIR, split_fname), 'w', encoding='utf-8') as f:
        json.dump(fold_result['data_split'], f, ensure_ascii=False, indent=2)


def save_fold_predictions(model_name, fold_num, test_tool, pred_data):
    """保存单折预测结果（真实值vs预测值）"""
    df = pd.DataFrame({
        'cut_index': pred_data['cut_indices'],
        'wear_value_um': np.round(pred_data['wear_values'], 4),
        'true_label': pred_data['true_labels'],
        'pred_label': pred_data['pred_labels'],
        'true_class': [CLASS_NAMES[l] for l in pred_data['true_labels']],
        'pred_class': [CLASS_NAMES[l] for l in pred_data['pred_labels']],
        'prob_初期磨损': np.round(pred_data['pred_probs'][:, 0], 6),
        'prob_中期磨损': np.round(pred_data['pred_probs'][:, 1], 6),
        'prob_急剧磨损': np.round(pred_data['pred_probs'][:, 2], 6),
        'correct': (pred_data['true_labels'] == pred_data['pred_labels']).astype(int),
    })
    fname = f'{model_name}_fold{fold_num}_{test_tool}_predictions.csv'
    df.to_csv(os.path.join(PREDICTION_DIR, fname), index=False, encoding='utf-8-sig')


def save_summary_results(all_results):
    """保存所有模型汇总结果"""
    # 汇总指标表
    summary_data = []
    for model_name, result in all_results.items():
        row = {
            '模型': model_name,
            '平均准确率(%)': round(result['avg_accuracy'] * 100, 2),
            '平均精确率(%)': round(result['avg_precision'] * 100, 2),
            '平均召回率(%)': round(result['avg_recall'] * 100, 2),
            '平均F1(%)': round(result['avg_f1'] * 100, 2),
            '总训练时间(s)': result['total_training_time_sec'],
        }
        for fold in result['folds']:
            row[f"第{fold['fold']}折_测试{fold['test_tool']}_准确率(%)"] = round(fold['accuracy'] * 100, 2)
            row[f"第{fold['fold']}折_测试{fold['test_tool']}_F1(%)"] = round(fold['f1'] * 100, 2)
        summary_data.append(row)

    df_summary = pd.DataFrame(summary_data)
    df_summary.to_csv(os.path.join(OUTPUT_DIR, 'all_models_summary.csv'), index=False, encoding='utf-8-sig')
    print("\n汇总表: all_models_summary.csv")
    print(df_summary.to_string(index=False))

    # 完整JSON结果
    json_results = {}
    for model_name, result in all_results.items():
        json_results[model_name] = {
            'avg_accuracy': result['avg_accuracy'],
            'avg_precision': result['avg_precision'],
            'avg_recall': result['avg_recall'],
            'avg_f1': result['avg_f1'],
            'total_training_time_sec': result['total_training_time_sec'],
            'folds': [{k: v for k, v in f.items() if k != 'classification_report'} for f in result['folds']]
        }
    with open(os.path.join(OUTPUT_DIR, 'all_results.json'), 'w', encoding='utf-8') as f:
        json.dump(json_results, f, ensure_ascii=False, indent=2)


def generate_plots(all_results):
    """生成所有可视化图表"""
    # 1. 模型准确率对比柱状图
    fig, ax = plt.subplots(figsize=(10, 6))
    models = list(all_results.keys())
    avg_accs = [all_results[m]['avg_accuracy'] * 100 for m in models]
    colors = ['#4a7fc0', '#5ba8e7', '#7bc8f6', '#a8d8ea', '#cce5ff']
    bars = ax.bar(models, avg_accs, color=colors, edgecolor='#2c5f8a', linewidth=0.8)
    ax.set_ylabel('平均准确率 (%)', fontsize=12)
    ax.set_title('五种预训练模型三折验证平均准确率对比', fontsize=14, fontweight='bold')
    ax.set_ylim(0, 100)
    ax.grid(axis='y', alpha=0.3)
    for bar, val in zip(bars, avg_accs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f'{val:.2f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, '01_model_accuracy_comparison.png'), dpi=150)
    plt.close()

    # 2. 各折准确率分组柱状图
    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(models))
    width = 0.25
    fold_tools = ['c6', 'c4', 'c1']
    colors_fold = ['#4a7fc0', '#e74c3c', '#2ecc71']
    for i, tool in enumerate(fold_tools):
        accs = []
        for m in models:
            for fold in all_results[m]['folds']:
                if fold['test_tool'] == tool:
                    accs.append(fold['accuracy'] * 100)
                    break
        ax.bar(x + i*width, accs, width, label=f'测试集={tool.upper()}', color=colors_fold[i], alpha=0.85)
    ax.set_ylabel('准确率 (%)', fontsize=12)
    ax.set_title('各模型在不同测试集上的准确率对比', fontsize=14, fontweight='bold')
    ax.set_xticks(x + width)
    ax.set_xticklabels(models)
    ax.legend()
    ax.set_ylim(0, 100)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, '02_fold_accuracy_comparison.png'), dpi=150)
    plt.close()

    # 3. 每个模型的训练曲线
    for model_name in models:
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        for fold_idx, fold in enumerate(all_results[model_name]['folds']):
            ax = axes[fold_idx]
            h1 = fold['history_pretrain']
            h2 = fold['history_finetune']
            epochs1 = h1['epoch']
            epochs2 = [max(epochs1) + e for e in h2['epoch']]
            ax.plot(epochs1, h1['train_loss'], 'b-', label='训练损失(预训练)')
            ax.plot(epochs1, h1['val_acc'], 'b--', label='验证准确率(预训练)')
            ax.plot(epochs2, h2['train_loss'], 'r-', label='训练损失(微调)')
            ax.plot(epochs2, h2['val_acc'], 'r--', label='验证准确率(微调)')
            ax.axvline(x=max(epochs1), color='gray', linestyle=':', alpha=0.5)
            ax.set_xlabel('Epoch')
            ax.set_ylabel('Loss / Accuracy')
            ax.set_title(f'{model_name} 第{fold_idx+1}折 (测试{fold["test_tool"].upper()})\n测试准确率={fold["accuracy"]*100:.2f}%')
            ax.legend(fontsize=7)
            ax.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(PLOT_DIR, f'03_{model_name}_training_curves.png'), dpi=150)
        plt.close()

    # 4. 混淆矩阵热力图
    for model_name in models:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
        for fold_idx, fold in enumerate(all_results[model_name]['folds']):
            cm = np.array(fold['confusion_matrix'])
            ax = axes[fold_idx]
            im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
            ax.set_title(f'{model_name} 测试{fold["test_tool"].upper()}\nAcc={fold["accuracy"]*100:.2f}%')
            tick_marks = np.arange(3)
            ax.set_xticks(tick_marks)
            ax.set_xticklabels(CLASS_NAMES, rotation=45, ha='right', fontsize=8)
            ax.set_yticks(tick_marks)
            ax.set_yticklabels(CLASS_NAMES, fontsize=8)
            thresh = cm.max() / 2.
            for i in range(3):
                for j in range(3):
                    ax.text(j, i, format(cm[i, j], 'd'),
                            ha="center", va="center",
                            color="white" if cm[i, j] > thresh else "black", fontsize=10)
            ax.set_ylabel('真实标签', fontsize=9)
            ax.set_xlabel('预测标签', fontsize=9)
        plt.tight_layout()
        plt.savefig(os.path.join(PLOT_DIR, f'04_{model_name}_confusion_matrices.png'), dpi=150)
        plt.close()

    print(f"可视化图表已保存到: {PLOT_DIR}")


def main():
    print("=" * 70)
    print("基于预训练模型的刀具状态监测系统 - 完整实验复现")
    print(f"输出目录: {OUTPUT_DIR}")
    print(f"模型: {MODEL_NAMES}")
    print(f"验证方式: 留一法三折交叉验证")
    print("=" * 70)

    ensure_dirs()
    t_total = time.time()

    # 步骤1：数据预处理
    all_data = preprocess_all_data()

    # 步骤2：深度学习实验
    all_results = run_deep_learning_experiments(all_data)

    # 步骤3：保存汇总
    save_summary_results(all_results)

    # 步骤4：可视化
    generate_plots(all_results)

    # 保存运行日志
    log = {
        'total_time_sec': round(time.time() - t_total, 2),
        'models_trained': MODEL_NAMES,
        'output_directory': OUTPUT_DIR,
        'stft_params': {'nperseg': STFT_NPERSEG, 'noverlap': STFT_NOVERLAP,
                         'nfft': STFT_NFFT, 'image_size': IMG_SIZE},
        'training_params': {'batch_size': BATCH_SIZE, 'pretrain_epochs': EPOCHS_PRETRAIN,
                            'finetune_epochs': EPOCHS_FINETUNE, 'pretrain_lr': LR_PRETRAIN,
                            'finetune_lr': LR_FINETUNE, 'finetune_ratio': FINETUNE_RATIO},
    }
    with open(os.path.join(OUTPUT_DIR, 'run_log.json'), 'w', encoding='utf-8') as f:
        json.dump(log, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 70)
    print(f"所有实验完成！总耗时: {round(time.time()-t_total, 2)}s")
    print(f"结果保存在: {OUTPUT_DIR}")
    print("  - stft_images/     : 时频图PNG图片（每把刀一个子目录）")
    print("  - preprocessed_data/: 预处理NPY和带标签的磨损CSV")
    print("  - training_process/ : 训练过程CSV、混淆矩阵、数据划分")
    print("  - prediction_results/: 各模型各折真实值vs预测值CSV")
    print("  - saved_models/     : 模型权重PTH文件")
    print("  - plots/            : 可视化图表")
    print("  - all_models_summary.csv: 所有模型汇总指标")
    print("=" * 70)


if __name__ == '__main__':
    main()

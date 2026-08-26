"""
训练入口：加载已预处理数据，运行五种预训练模型三折交叉验证
"""
import sys
import os
import numpy as np
import json

sys.path.insert(0, r'C:\Users\Administrator\Doubao\chats\2026-08-26\new-chat')
from tool_wear_pipeline import (
    ensure_dirs, run_deep_learning_experiments,
    save_summary_results, generate_plots,
    PREPROCESS_DIR, OUTPUT_DIR, CLASS_NAMES
)
import time

def main():
    ensure_dirs()
    print("=" * 70)
    print("加载已预处理数据，开始五种预训练模型三折交叉验证")
    print("=" * 70)

    # 加载预处理数据
    print("\n加载预处理数据...")
    images_dict = np.load(os.path.join(PREPROCESS_DIR, 'all_stft_images.npy'), allow_pickle=True).item()
    labels_dict = np.load(os.path.join(PREPROCESS_DIR, 'all_labels.npy'), allow_pickle=True).item()
    wear_dict = np.load(os.path.join(PREPROCESS_DIR, 'all_avg_wear.npy'), allow_pickle=True).item()

    all_data = {}
    for tool in ['c1', 'c4', 'c6']:
        all_data[tool] = {
            'images': images_dict[tool],
            'labels': labels_dict[tool],
            'avg_wear': wear_dict[tool],
            'cut_indices': np.arange(1, len(labels_dict[tool]) + 1),
        }
        print(f"  {tool.upper()}: {all_data[tool]['images'].shape}, "
              f"标签分布={np.bincount(all_data[tool]['labels'], minlength=3)}")

    # 运行深度学习实验
    t0 = time.time()
    all_results = run_deep_learning_experiments(all_data)

    # 保存汇总
    save_summary_results(all_results)

    # 可视化
    generate_plots(all_results)

    # 运行日志
    log = {
        'total_time_sec': round(time.time() - t0, 2),
        'models': list(all_results.keys()),
        'avg_accuracy': {m: all_results[m]['avg_accuracy'] for m in all_results},
    }
    with open(os.path.join(OUTPUT_DIR, 'training_run_log.json'), 'w', encoding='utf-8') as f:
        json.dump(log, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 70)
    print(f"训练完成！总耗时: {round(time.time()-t0, 2)}s")
    print(f"结果保存在: {OUTPUT_DIR}")
    print("=" * 70)

if __name__ == '__main__':
    main()

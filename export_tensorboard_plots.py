#!/usr/bin/env python3
"""
从TensorBoard事件文件导出训练图表
"""

import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import numpy as np
from tensorboard.backend.event_processing import event_accumulator


def load_tensorboard_data(logdir):
    """从TensorBoard事件文件加载数据"""
    ea = event_accumulator.EventAccumulator(str(logdir))
    ea.Reload()
    
    # 获取所有标量数据
    tags = ea.Tags()['scalars']
    data = {}
    
    for tag in tags:
        events = ea.Scalars(tag)
        steps = [e.step for e in events]
        values = [e.value for e in events]
        data[tag] = {'steps': steps, 'values': values}
    
    return data


def export_all_experiments(base_dir='runs/kaist_experiments', output_dir='tensorboard_plots'):
    """导出所有实验的图表"""
    base_path = Path(base_dir)
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True, parents=True)
    
    # 查找所有实验目录
    exp_dirs = [d for d in base_path.iterdir() if d.is_dir()]
    
    if not exp_dirs:
        print(f"❌ 在 {base_dir} 中没有找到实验目录")
        return
    
    print(f"找到 {len(exp_dirs)} 个实验:")
    for exp_dir in exp_dirs:
        print(f"  - {exp_dir.name}")
    
    # 设置图表样式
    plt.style.use('seaborn-v0_8-darkgrid')
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
    
    # 加载所有实验数据
    all_data = {}
    for exp_dir in exp_dirs:
        try:
            data = load_tensorboard_data(exp_dir)
            all_data[exp_dir.name] = data
            print(f"✅ 加载 {exp_dir.name}: {len(data)} 个指标")
        except Exception as e:
            print(f"⚠️  跳过 {exp_dir.name}: {e}")
    
    if not all_data:
        print("❌ 没有成功加载任何数据")
        return
    
    # 1. 导出训练损失对比图
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle('Training Loss Comparison', fontsize=16, fontweight='bold')
    
    loss_types = ['train/box_loss', 'train/obj_loss', 'train/cls_loss']
    loss_names = ['Box Loss', 'Object Loss', 'Class Loss']
    
    for idx, (loss_type, loss_name) in enumerate(zip(loss_types, loss_names)):
        ax = axes[idx]
        for color_idx, (exp_name, data) in enumerate(all_data.items()):
            if loss_type in data:
                ax.plot(data[loss_type]['steps'], data[loss_type]['values'],
                       label=exp_name, linewidth=2, color=colors[color_idx % len(colors)])
        
        ax.set_title(loss_name, fontsize=12, fontweight='bold')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path / 'training_loss_comparison.png', dpi=300, bbox_inches='tight')
    print(f"✅ 保存: training_loss_comparison.png")
    plt.close()
    
    # 2. 导出验证指标对比图
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Validation Metrics Comparison', fontsize=16, fontweight='bold')
    
    metrics = [
        ('metrics/mAP_0.5', 'mAP@0.5'),
        ('metrics/mAP_0.5:0.95', 'mAP@0.5:0.95'),
        ('metrics/precision', 'Precision'),
        ('metrics/recall', 'Recall')
    ]
    
    for idx, (metric_key, metric_name) in enumerate(metrics):
        ax = axes[idx // 2, idx % 2]
        for color_idx, (exp_name, data) in enumerate(all_data.items()):
            if metric_key in data:
                ax.plot(data[metric_key]['steps'], data[metric_key]['values'],
                       label=exp_name, linewidth=2, marker='o', markersize=4,
                       color=colors[color_idx % len(colors)])
        
        ax.set_title(metric_name, fontsize=12, fontweight='bold')
        ax.set_xlabel('Epoch')
        ax.set_ylabel(metric_name)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1)
    
    plt.tight_layout()
    plt.savefig(output_path / 'metrics_comparison.png', dpi=300, bbox_inches='tight')
    print(f"✅ 保存: metrics_comparison.png")
    plt.close()
    
    # 3. 导出每个实验的单独图表
    for exp_name, data in all_data.items():
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        fig.suptitle(f'{exp_name} - Training Progress', fontsize=16, fontweight='bold')
        
        # 训练损失
        if 'train/box_loss' in data:
            axes[0, 0].plot(data['train/box_loss']['steps'], data['train/box_loss']['values'], 'b-', linewidth=2)
            axes[0, 0].set_title('Box Loss')
            axes[0, 0].set_xlabel('Epoch')
            axes[0, 0].grid(True, alpha=0.3)
        
        if 'train/obj_loss' in data:
            axes[0, 1].plot(data['train/obj_loss']['steps'], data['train/obj_loss']['values'], 'g-', linewidth=2)
            axes[0, 1].set_title('Object Loss')
            axes[0, 1].set_xlabel('Epoch')
            axes[0, 1].grid(True, alpha=0.3)
        
        if 'train/cls_loss' in data:
            axes[0, 2].plot(data['train/cls_loss']['steps'], data['train/cls_loss']['values'], 'r-', linewidth=2)
            axes[0, 2].set_title('Class Loss')
            axes[0, 2].set_xlabel('Epoch')
            axes[0, 2].grid(True, alpha=0.3)
        
        # 验证指标
        if 'metrics/mAP_0.5' in data:
            axes[1, 0].plot(data['metrics/mAP_0.5']['steps'], data['metrics/mAP_0.5']['values'], 
                           'b-o', linewidth=2, markersize=4)
            axes[1, 0].set_title('mAP@0.5')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylim(0, 1)
            axes[1, 0].grid(True, alpha=0.3)
        
        if 'metrics/precision' in data:
            axes[1, 1].plot(data['metrics/precision']['steps'], data['metrics/precision']['values'], 
                           'g-o', linewidth=2, markersize=4)
            axes[1, 1].set_title('Precision')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylim(0, 1)
            axes[1, 1].grid(True, alpha=0.3)
        
        if 'metrics/recall' in data:
            axes[1, 2].plot(data['metrics/recall']['steps'], data['metrics/recall']['values'], 
                           'r-o', linewidth=2, markersize=4)
            axes[1, 2].set_title('Recall')
            axes[1, 2].set_xlabel('Epoch')
            axes[1, 2].set_ylim(0, 1)
            axes[1, 2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        safe_name = exp_name.replace(' ', '_').replace('/', '_')
        plt.savefig(output_path / f'{safe_name}_detail.png', dpi=300, bbox_inches='tight')
        print(f"✅ 保存: {safe_name}_detail.png")
        plt.close()
    
    # 4. 最终性能对比柱状图
    fig, ax = plt.subplots(figsize=(12, 6))
    
    exp_names = []
    map50_values = []
    map_values = []
    
    for exp_name, data in all_data.items():
        if 'metrics/mAP_0.5' in data and len(data['metrics/mAP_0.5']['values']) > 0:
            exp_names.append(exp_name)
            map50_values.append(data['metrics/mAP_0.5']['values'][-1])
            if 'metrics/mAP_0.5:0.95' in data:
                map_values.append(data['metrics/mAP_0.5:0.95']['values'][-1])
            else:
                map_values.append(0)
    
    if exp_names:
        x = np.arange(len(exp_names))
        width = 0.35
        
        ax.bar(x - width/2, map50_values, width, label='mAP@0.5', color='#1f77b4')
        ax.bar(x + width/2, map_values, width, label='mAP@0.5:0.95', color='#ff7f0e')
        
        ax.set_xlabel('Experiment')
        ax.set_ylabel('mAP')
        ax.set_title('Final mAP Comparison', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(exp_names, rotation=45, ha='right')
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
        ax.set_ylim(0, 1)
        
        # 添加数值标签
        for i, (v1, v2) in enumerate(zip(map50_values, map_values)):
            ax.text(i - width/2, v1 + 0.02, f'{v1:.3f}', ha='center', va='bottom', fontsize=9)
            ax.text(i + width/2, v2 + 0.02, f'{v2:.3f}', ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        plt.savefig(output_path / 'final_comparison.png', dpi=300, bbox_inches='tight')
        print(f"✅ 保存: final_comparison.png")
        plt.close()
    
    print(f"\n🎉 所有图表已导出到: {output_path.absolute()}")
    print(f"📊 共生成 {len(list(output_path.glob('*.png')))} 张图片")


if __name__ == "__main__":
    export_all_experiments()

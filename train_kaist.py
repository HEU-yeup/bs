#!/usr/bin/env python3
"""
KAIST数据集训练脚本 - 简化版
支持多模态和知识蒸馏的开关控制
"""

import argparse
import torch
import yaml
from pathlib import Path

from train_unified import UnifiedTrainer


def parse_args():
    parser = argparse.ArgumentParser(description='KAIST行人检测训练')
    
    # 基础参数
    parser.add_argument('--config', type=str, default='configs/kaist_config.yaml',
                       help='配置文件路径')
    parser.add_argument('--experiment', type=str, default='experiment_1_rgb_baseline',
                       help='实验名称')
    
    # 可选开关
    parser.add_argument('--multimodal', action='store_true',
                       help='启用多模态（RGB+热红外）')
    parser.add_argument('--distillation', action='store_true',
                       help='启用知识蒸馏')
    
    # 覆盖参数
    parser.add_argument('--epochs', type=int, help='训练轮数')
    parser.add_argument('--batch-size', type=int, help='批次大小')
    parser.add_argument('--device', type=str, help='设备ID')
    parser.add_argument('--resume', type=str, help='恢复训练的checkpoint路径')
    
    return parser.parse_args()


def load_config(config_path, experiment_name):
    """加载配置文件"""
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # 合并基础配置和实验配置
    base_config = config['base']
    exp_config = config.get(experiment_name, {})
    
    # 合并配置
    merged_config = {**base_config, **exp_config}
    
    return merged_config


def main():
    args = parse_args()
    
    # 加载配置
    config = load_config(args.config, args.experiment)
    
    # 命令行参数覆盖配置文件
    if args.multimodal:
        config['multimodal'] = True
    if args.distillation:
        config['distillation'] = True
    if args.epochs:
        config['epochs'] = args.epochs
    if args.batch_size:
        config['batch_size'] = args.batch_size
    if args.device:
        config['device'] = args.device
    if args.resume:
        config['resume'] = args.resume
        config['weights'] = args.resume  # 使用resume的权重
    
    # 打印配置
    print("="*80)
    print("统一实验配置:")
    print("="*80)
    print(f"实验名称: {config.get('name', args.experiment)}")
    print(f"多模态: {'✅ 启用' if config.get('multimodal', False) else '❌ 禁用'}")
    print(f"知识蒸馏: {'✅ 启用' if config.get('distillation', False) else '❌ 禁用'}")
    print(f"数据集: {config['data']}")
    print(f"Batch Size: {config['batch_size']}")
    print(f"Epochs: {config['epochs']}")
    print(f"设备: {config['device']}")
    print(f"随机种子: {config['seed']}")
    print(f"学习率: lr0={config['lr0']}, lrf={config['lrf']}")
    print("="*80)
    
    # 转换为argparse.Namespace
    opt = argparse.Namespace(**config)
    
    # 创建训练器
    trainer = UnifiedTrainer(opt)
    
    # 开始训练
    trainer.train()


if __name__ == '__main__':
    main()

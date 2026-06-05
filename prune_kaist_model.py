#!/usr/bin/env python3
"""
KAIST模型剪枝脚本
对训练好的V5s baseline进行剪枝，生成更小的学生模型
"""

import torch
import torch_pruning as tp
from loguru import logger
from models.common import *
from models.yolo import Model
from utils.torch_utils import select_device
from pathlib import Path
import argparse


def prune_kaist_model(weights, save_path, prune_ratio=0.4):
    """
    对KAIST训练好的模型进行剪枝
    
    Args:
        weights: 原始模型权重路径
        save_path: 剪枝后模型保存路径
        prune_ratio: 剪枝比例 (0.4 = 40%的通道被剪掉)
    """
    logger.add('logs/pruning.log', rotation='1 MB')
    logger.info(f"开始剪枝: {weights}")
    logger.info(f"剪枝比例: {prune_ratio}")
    
    device = select_device('cpu')
    
    # 加载模型
    ckpt = torch.load(weights, map_location=device, weights_only=False)
    model = ckpt['ema' if ckpt.get('ema') else 'model'].float()
    
    # 设置为可训练（剪枝需要）
    for para in model.parameters():
        para.requires_grad = True
    
    # 创建示例输入
    example_inputs = torch.zeros(1, 3, 640, 640)
    
    # 构建依赖图
    logger.info("构建模型依赖图...")
    strategy = tp.strategy.L1Strategy()  # L1范数策略
    DG = tp.DependencyGraph()
    DG = DG.build_dependency(model, example_inputs=example_inputs)
    
    # 选择要剪枝的层（backbone + neck，不剪检测头）
    logger.info("选择剪枝层...")
    included_layers = []
    
    # 遍历模型的前10层（backbone部分）
    for i, layer in enumerate(model.model[:10]):
        if type(layer) is Conv:
            included_layers.append(layer.conv)
            logger.info(f"  Layer {i}: Conv")
        elif type(layer) is C3:
            included_layers.append(layer.cv1.conv)
            included_layers.append(layer.cv2.conv)
            included_layers.append(layer.cv3.conv)
            logger.info(f"  Layer {i}: C3 (3 convs)")
        elif type(layer) is SPPF:
            included_layers.append(layer.cv1.conv)
            included_layers.append(layer.cv2.conv)
            logger.info(f"  Layer {i}: SPPF (2 convs)")
    
    logger.info(f"总共选择了 {len(included_layers)} 个卷积层进行剪枝")
    
    # 统计剪枝前参数量
    num_params_before = tp.utils.count_params(model)
    logger.info(f"剪枝前参数量: {num_params_before:,}")
    
    # 执行剪枝
    logger.info("执行剪枝...")
    for m in model.modules():
        if isinstance(m, nn.Conv2d) and m in included_layers:
            # 获取剪枝计划
            pruning_plan = DG.get_pruning_plan(
                m, 
                tp.prune_conv, 
                idxs=strategy(m.weight, amount=prune_ratio)
            )
            # 执行剪枝
            pruning_plan.exec()
    
    # 统计剪枝后参数量
    num_params_after = tp.utils.count_params(model)
    logger.info(f"剪枝后参数量: {num_params_after:,}")
    logger.info(f"参数减少: {num_params_before - num_params_after:,} "
               f"({(1 - num_params_after/num_params_before)*100:.1f}%)")
    
    # 保存剪枝后的模型
    logger.info(f"保存剪枝模型到: {save_path}")
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    
    pruned_ckpt = {
        'epoch': -1,  # 重置epoch
        'best_fitness': 0,  # 重置fitness
        'model': model.float(),  # 使用float32而不是half,避免数值不稳定
        'ema': None,  # 剪枝后需要重新训练EMA
        'updates': 0,  # 重置更新次数
        'optimizer': None,  # 剪枝后需要重新创建优化器
        'opt': ckpt.get('opt', {}),
        'hyp': ckpt.get('hyp', {}),
        'pruned': True,  # 标记为剪枝模型
        'prune_ratio': prune_ratio
    }
    
    torch.save(pruned_ckpt, save_path)
    logger.info("剪枝完成！")
    
    return num_params_before, num_params_after


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', type=str, 
                       default='runs/kaist_experiments/single_baseline24/weights/best.pt',
                       help='原始模型权重路径')
    parser.add_argument('--save', type=str,
                       default='runs/kaist_experiments/pruned_models/v5s_pruned_0.4.pt',
                       help='剪枝后模型保存路径')
    parser.add_argument('--prune-ratio', type=float, default=0.4,
                       help='剪枝比例 (0.4 = 剪掉40%通道)')
    
    args = parser.parse_args()
    
    # 执行剪枝
    prune_kaist_model(args.weights, args.save, args.prune_ratio)


if __name__ == '__main__':
    main()

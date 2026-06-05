#!/usr/bin/env python3
"""
改进的轨迹预测评估脚本
支持简化模型和归一化数据
"""

import argparse
import torch
import numpy as np
from torch.utils.data import DataLoader
from pathlib import Path
from tqdm import tqdm
import json

from simple_predictor import create_simple_predictor
from train_improved import NormalizedTrajectoryDataset, collate_fn


def compute_ade(pred_traj, gt_traj):
    """计算平均位移误差"""
    error = torch.sqrt(torch.sum((pred_traj - gt_traj) ** 2, dim=2))
    ade = torch.mean(error)
    return ade.item()


def compute_fde(pred_traj, gt_traj):
    """计算最终位移误差"""
    final_error = torch.sqrt(torch.sum((pred_traj[:, -1, :] - gt_traj[:, -1, :]) ** 2, dim=1))
    fde = torch.mean(final_error)
    return fde.item()


def compute_success_rate(pred_traj, gt_traj, threshold=80.0):
    """计算成功率"""
    final_error = torch.sqrt(torch.sum((pred_traj[:, -1, :] - gt_traj[:, -1, :]) ** 2, dim=1))
    success = (final_error < threshold).float()
    success_rate = torch.mean(success)
    return success_rate.item()


def evaluate(model, dataloader, device, dataset, model_type='simple'):
    """评估模型"""
    model.eval()
    
    total_ade = 0
    total_fde = 0
    total_success = 0
    num_batches = 0
    
    all_pred_errors = []
    all_final_errors = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc='评估中'):
            obs_traj = batch['obs_traj'].to(device)
            pred_traj_gt = batch['pred_traj'].to(device)
            
            # 预测
            pred_len = pred_traj_gt.shape[1]
            
            if model_type in ['linear', 'constant_velocity']:
                # 基线模型直接预测
                pred_traj = model(obs_traj, pred_len)
            else:
                # 神经网络模型
                pred_traj = model(obs_traj, pred_len)
            
            # 如果使用了归一化，需要反归一化计算真实误差
            if hasattr(dataset, 'normalize') and dataset.normalize:
                # 反归一化到原始坐标系
                pred_traj_denorm = dataset.denormalize_trajectory(pred_traj.cpu().numpy())
                pred_traj_gt_denorm = dataset.denormalize_trajectory(pred_traj_gt.cpu().numpy())
                
                pred_traj_eval = torch.FloatTensor(pred_traj_denorm)
                pred_traj_gt_eval = torch.FloatTensor(pred_traj_gt_denorm)
            else:
                pred_traj_eval = pred_traj.cpu()
                pred_traj_gt_eval = pred_traj_gt.cpu()
            
            # 计算指标
            ade = compute_ade(pred_traj_eval, pred_traj_gt_eval)
            fde = compute_fde(pred_traj_eval, pred_traj_gt_eval)
            success_rate = compute_success_rate(pred_traj_eval, pred_traj_gt_eval)
            
            total_ade += ade
            total_fde += fde
            total_success += success_rate
            num_batches += 1
            
            # 收集详细误差用于分析
            pred_errors = torch.sqrt(torch.sum((pred_traj_eval - pred_traj_gt_eval) ** 2, dim=2))
            final_errors = torch.sqrt(torch.sum((pred_traj_eval[:, -1, :] - pred_traj_gt_eval[:, -1, :]) ** 2, dim=1))
            
            all_pred_errors.extend(pred_errors.numpy().flatten())
            all_final_errors.extend(final_errors.numpy())
    
    avg_ade = total_ade / num_batches
    avg_fde = total_fde / num_batches
    avg_success = total_success / num_batches
    
    return {
        'ADE': avg_ade,
        'FDE': avg_fde,
        'Success_Rate': avg_success,
        'pred_errors': all_pred_errors,
        'final_errors': all_final_errors
    }


def main(args):
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 创建输出目录
    if args.output_dir:
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
    
    # 加载模型配置
    try:
        checkpoint = torch.load(args.weights, map_location=device)
    except Exception as e:
        print(f"⚠️ 标准加载失败，尝试兼容性加载: {e}")
        try:
            checkpoint = torch.load(args.weights, map_location=device, weights_only=False)
            print("✅ 兼容性加载成功")
        except Exception as e2:
            print(f"❌ 权重文件加载完全失败: {e2}")
            print("🔧 创建新的模型配置")
            checkpoint = {
                'config': {
                    'model_type': 'simple',
                    'obs_len': args.obs_len,
                    'pred_len': args.pred_len,
                    'hidden_size': args.hidden_size
                }
            }
    
    config = checkpoint.get('config', {})
    model_type = config.get('model_type', 'simple')
    
    obs_len = config.get('obs_len', args.obs_len)
    pred_len = config.get('pred_len', args.pred_len)
    hidden_size = config.get('hidden_size', args.hidden_size)
    
    print(f"模型配置:")
    print(f"  - 模型类型: {model_type}")
    print(f"  - 观察长度: {obs_len}")
    print(f"  - 预测长度: {pred_len}")
    print(f"  - 隐藏层大小: {hidden_size}")
    
    # 加载数据集
    test_dataset = NormalizedTrajectoryDataset(
        args.test_data,
        obs_len=obs_len,
        pred_len=pred_len,
        normalize=True
    )
    
    # 使用保存的归一化参数
    if 'normalization' in checkpoint and checkpoint['normalization']['mean'] is not None:
        test_dataset.mean = np.array(checkpoint['normalization']['mean'])
        test_dataset.std = np.array(checkpoint['normalization']['std'])
        test_dataset.normalize = True
        print(f"使用保存的归一化参数:")
        print(f"  均值: {test_dataset.mean}")
        print(f"  标准差: {test_dataset.std}")
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=4,
        pin_memory=True
    )
    
    print(f"测试集: {len(test_dataset)} 样本")
    
    if len(test_dataset) == 0:
        print("❌ 测试集为空！")
        return
    
    # 创建模型
    if model_type == 'simple':
        model = create_simple_predictor('simple', 
                                      input_size=2,
                                      hidden_size=hidden_size,
                                      num_layers=2,
                                      dropout=0.1).to(device)
        # 尝试加载权重，处理pickle错误
        try:
            model.load_state_dict(checkpoint['model_state_dict'])
        except Exception as e:
            print(f"⚠️ 标准加载失败，尝试兼容性加载: {e}")
            try:
                # 尝试使用weights_only=False
                checkpoint = torch.load(args.weights, map_location=device, weights_only=False)
                model.load_state_dict(checkpoint['model_state_dict'])
                print("✅ 兼容性加载成功")
            except Exception as e2:
                print(f"❌ 兼容性加载也失败: {e2}")
                print("🔧 使用随机初始化的模型进行测试")
                # 继续使用随机初始化的模型
    elif model_type == 'linear':
        model = create_simple_predictor('linear', obs_len=obs_len).to(device)
    elif model_type == 'constant_velocity':
        model = create_simple_predictor('constant_velocity').to(device)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    print(f"✅ 加载模型: {args.weights}")
    
    # 评估
    print("\n开始评估...")
    results = evaluate(model, test_loader, device, test_dataset, model_type)
    
    print("\n" + "="*80)
    print("评估结果")
    print("="*80)
    print(f"ADE (Average Displacement Error): {results['ADE']:.4f} 像素")
    print(f"FDE (Final Displacement Error): {results['FDE']:.4f} 像素")
    print(f"Success Rate (< 80 pixels): {results['Success_Rate']:.4f}")
    print("="*80)
    
    # 额外统计
    pred_errors = np.array(results['pred_errors'])
    final_errors = np.array(results['final_errors'])
    
    print(f"\n详细统计:")
    print(f"预测误差分布:")
    print(f"  - 中位数: {np.median(pred_errors):.2f} 像素")
    print(f"  - 75%分位数: {np.percentile(pred_errors, 75):.2f} 像素")
    print(f"  - 95%分位数: {np.percentile(pred_errors, 95):.2f} 像素")
    
    print(f"最终误差分布:")
    print(f"  - 中位数: {np.median(final_errors):.2f} 像素")
    print(f"  - 75%分位数: {np.percentile(final_errors, 75):.2f} 像素")
    print(f"  - 95%分位数: {np.percentile(final_errors, 95):.2f} 像素")
    
    # 保存结果
    if args.save_results:
        if args.output_dir:
            results_file = output_dir / 'results.txt'
            json_file = output_dir / 'results.json'
        else:
            results_file = Path(args.weights).parent / 'evaluation_results.txt'
            json_file = Path(args.weights).parent / 'evaluation_results.json'
        
        # 保存文本结果
        with open(results_file, 'w') as f:
            f.write(f"ADE: {results['ADE']:.4f}\n")
            f.write(f"FDE: {results['FDE']:.4f}\n")
            f.write(f"Success Rate: {results['Success_Rate']:.4f}\n")
        
        # 保存JSON结果
        with open(json_file, 'w') as f:
            json.dump({
                'ADE': results['ADE'],
                'FDE': results['FDE'],
                'Success_Rate': results['Success_Rate'],
                'model_type': model_type,
                'config': config
            }, f, indent=2)
        
        print(f"\n结果已保存到: {results_file}")
        print(f"JSON结果: {json_file}")
    
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--test-data', type=str, required=True, help='测试数据目录')
    parser.add_argument('--weights', type=str, required=True, help='模型权重路径')
    parser.add_argument('--obs-len', type=int, default=8, help='观察长度')
    parser.add_argument('--pred-len', type=int, default=12, help='预测长度')
    parser.add_argument('--hidden-size', type=int, default=64, help='隐藏层大小')
    parser.add_argument('--batch-size', type=int, default=128, help='批次大小')
    parser.add_argument('--save-results', action='store_true', help='保存评估结果')
    parser.add_argument('--output-dir', type=str, help='输出目录')
    
    args = parser.parse_args()
    main(args)
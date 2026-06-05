#!/usr/bin/env python3
"""
简化的轨迹预测流程测试
先验证基本功能，然后逐步扩展
"""

import torch
import numpy as np
from pathlib import Path
import sys
from tqdm import tqdm
import time

# 添加项目路径
sys.path.append(str(Path(__file__).parent))
sys.path.append(str(Path(__file__).parent / 'trajectory_prediction'))

from trajectory_prediction.simple_predictor import create_simple_predictor
from trajectory_prediction.train_improved import NormalizedTrajectoryDataset


def create_dummy_trajectory_data():
    """创建虚拟轨迹数据用于测试"""
    print("🔧 创建虚拟轨迹数据...")
    
    # 创建测试目录
    test_dir = Path('test_trajectory_data')
    test_dir.mkdir(exist_ok=True)
    
    # 生成虚拟轨迹数据
    num_trajectories = 100
    seq_length = 20  # 8帧观察 + 12帧预测
    
    trajectories = []
    for i in range(num_trajectories):
        # 生成一个合理的轨迹（在640x640图像范围内）
        start_x = np.random.uniform(100, 540)
        start_y = np.random.uniform(100, 540)
        
        # 随机速度
        vel_x = np.random.uniform(-5, 5)
        vel_y = np.random.uniform(-5, 5)
        
        trajectory = []
        for t in range(seq_length):
            x = start_x + vel_x * t + np.random.normal(0, 2)  # 添加噪声
            y = start_y + vel_y * t + np.random.normal(0, 2)
            
            # 确保在图像范围内
            x = np.clip(x, 0, 640)
            y = np.clip(y, 0, 640)
            
            trajectory.append([t, i, x, y])  # frame_id, ped_id, x, y
        
        trajectories.extend(trajectory)
    
    # 保存轨迹数据
    traj_file = test_dir / 'trajectories.txt'
    with open(traj_file, 'w') as f:
        for traj_point in trajectories:
            f.write(f"{traj_point[0]} {traj_point[1]} {traj_point[2]:.2f} {traj_point[3]:.2f}\n")
    
    print(f"✅ 创建了 {num_trajectories} 条轨迹，共 {len(trajectories)} 个轨迹点")
    print(f"📁 保存到: {traj_file}")
    
    return test_dir


def test_dataset_loading(data_dir):
    """测试数据集加载"""
    print("\n🔧 测试数据集加载...")
    
    try:
        # 测试原始数据集
        dataset = NormalizedTrajectoryDataset(
            data_dir, obs_len=8, pred_len=12, normalize=True
        )
        
        print(f"✅ 数据集加载成功")
        print(f"   样本数量: {len(dataset)}")
        
        if len(dataset) > 0:
            # 测试第一个样本
            sample = dataset[0]
            obs_traj = sample['obs_traj']
            pred_traj = sample['pred_traj']
            
            print(f"   观察轨迹形状: {obs_traj.shape}")
            print(f"   预测轨迹形状: {pred_traj.shape}")
            print(f"   数据范围: obs[{obs_traj.min():.3f}, {obs_traj.max():.3f}], pred[{pred_traj.min():.3f}, {pred_traj.max():.3f}]")
            
            return dataset
        else:
            print("❌ 数据集为空")
            return None
            
    except Exception as e:
        print(f"❌ 数据集加载失败: {e}")
        import traceback
        traceback.print_exc()
        return None


def test_model_training(dataset):
    """测试模型训练"""
    print("\n🔧 测试模型训练...")
    
    if not dataset or len(dataset) == 0:
        print("❌ 数据集无效，跳过训练测试")
        return None
    
    try:
        from torch.utils.data import DataLoader
        from trajectory_prediction.train_improved import collate_fn
        
        # 创建数据加载器
        dataloader = DataLoader(
            dataset, 
            batch_size=min(16, len(dataset)), 
            shuffle=True, 
            collate_fn=collate_fn
        )
        
        # 创建模型
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = create_simple_predictor('simple', 
                                      input_size=2,
                                      hidden_size=32,  # 小模型用于测试
                                      num_layers=1).to(device)
        
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        criterion = torch.nn.MSELoss()
        
        print(f"✅ 模型创建成功")
        print(f"   参数数量: {sum(p.numel() for p in model.parameters()):,}")
        print(f"   设备: {device}")
        
        # 测试训练几个epoch
        model.train()
        num_epochs = 5
        
        with tqdm(range(num_epochs), desc="🏋️ 测试训练") as pbar:
            for epoch in pbar:
                epoch_loss = 0
                num_batches = 0
                
                for batch in dataloader:
                    obs_traj = batch['obs_traj'].to(device)
                    pred_traj = batch['pred_traj'].to(device)
                    
                    # 前向传播
                    pred = model(obs_traj, pred_len=12)
                    loss = criterion(pred, pred_traj)
                    
                    # 反向传播
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    
                    epoch_loss += loss.item()
                    num_batches += 1
                
                avg_loss = epoch_loss / num_batches
                pbar.set_postfix({'loss': f'{avg_loss:.4f}'})
        
        print(f"✅ 训练测试成功，最终损失: {avg_loss:.4f}")
        
        # 测试评估
        model.eval()
        with torch.no_grad():
            test_batch = next(iter(dataloader))
            obs_traj = test_batch['obs_traj'].to(device)
            pred_traj_gt = test_batch['pred_traj'].to(device)
            
            pred_traj = model(obs_traj, pred_len=12)
            
            # 计算简单指标
            if hasattr(dataset, 'denormalize_trajectory'):
                # 反归一化计算真实误差
                pred_denorm = dataset.denormalize_trajectory(pred_traj.cpu().numpy())
                gt_denorm = dataset.denormalize_trajectory(pred_traj_gt.cpu().numpy())
                
                pred_tensor = torch.FloatTensor(pred_denorm)
                gt_tensor = torch.FloatTensor(gt_denorm)
            else:
                pred_tensor = pred_traj.cpu()
                gt_tensor = pred_traj_gt.cpu()
            
            # 计算ADE和FDE
            errors = torch.sqrt(torch.sum((pred_tensor - gt_tensor) ** 2, dim=2))
            ade = torch.mean(errors).item()
            
            final_errors = torch.sqrt(torch.sum((pred_tensor[:, -1, :] - gt_tensor[:, -1, :]) ** 2, dim=1))
            fde = torch.mean(final_errors).item()
            
            success_rate = (final_errors < 80.0).float().mean().item()
            
            print(f"📊 测试评估结果:")
            print(f"   ADE: {ade:.2f} pixels")
            print(f"   FDE: {fde:.2f} pixels")
            print(f"   Success Rate: {success_rate:.3f}")
        
        return {
            'model': model,
            'ADE': ade,
            'FDE': fde,
            'Success_Rate': success_rate
        }
        
    except Exception as e:
        print(f"❌ 模型训练测试失败: {e}")
        import traceback
        traceback.print_exc()
        return None


def test_baseline_models(dataset):
    """测试基线模型"""
    print("\n🔧 测试基线模型...")
    
    if not dataset or len(dataset) == 0:
        print("❌ 数据集无效，跳过基线测试")
        return {}
    
    try:
        from torch.utils.data import DataLoader
        from trajectory_prediction.train_improved import collate_fn
        
        # 创建数据加载器
        dataloader = DataLoader(
            dataset, 
            batch_size=min(32, len(dataset)), 
            shuffle=False, 
            collate_fn=collate_fn
        )
        
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # 测试线性预测和恒定速度预测
        baseline_models = {
            'linear': create_simple_predictor('linear', obs_len=8),
            'constant_velocity': create_simple_predictor('constant_velocity')
        }
        
        results = {}
        
        for model_name, model in baseline_models.items():
            print(f"   测试 {model_name} 模型...")
            
            model = model.to(device)
            model.eval()
            
            all_ade = []
            all_fde = []
            all_success = []
            
            with torch.no_grad():
                for batch in tqdm(dataloader, desc=f"评估{model_name}", leave=False):
                    obs_traj = batch['obs_traj'].to(device)
                    pred_traj_gt = batch['pred_traj'].to(device)
                    
                    pred_traj = model(obs_traj, pred_len=12)
                    
                    # 反归一化
                    if hasattr(dataset, 'denormalize_trajectory'):
                        pred_denorm = dataset.denormalize_trajectory(pred_traj.cpu().numpy())
                        gt_denorm = dataset.denormalize_trajectory(pred_traj_gt.cpu().numpy())
                        
                        pred_tensor = torch.FloatTensor(pred_denorm)
                        gt_tensor = torch.FloatTensor(gt_denorm)
                    else:
                        pred_tensor = pred_traj.cpu()
                        gt_tensor = pred_traj_gt.cpu()
                    
                    # 计算指标
                    errors = torch.sqrt(torch.sum((pred_tensor - gt_tensor) ** 2, dim=2))
                    ade = torch.mean(errors, dim=1)
                    all_ade.extend(ade.numpy())
                    
                    final_errors = torch.sqrt(torch.sum((pred_tensor[:, -1, :] - gt_tensor[:, -1, :]) ** 2, dim=1))
                    all_fde.extend(final_errors.numpy())
                    
                    success = (final_errors < 80.0).float()
                    all_success.extend(success.numpy())
            
            results[model_name] = {
                'ADE': np.mean(all_ade),
                'FDE': np.mean(all_fde),
                'Success_Rate': np.mean(all_success)
            }
            
            print(f"   {model_name}: ADE={results[model_name]['ADE']:.2f}, FDE={results[model_name]['FDE']:.2f}, Success={results[model_name]['Success_Rate']:.3f}")
        
        return results
        
    except Exception as e:
        print(f"❌ 基线模型测试失败: {e}")
        import traceback
        traceback.print_exc()
        return {}


def main():
    print("🚀 简化轨迹预测流程测试")
    print("=" * 60)
    print("目标: 验证轨迹预测的基本功能")
    print("=" * 60)
    
    success_count = 0
    total_tests = 4
    
    # 测试1: 创建虚拟数据
    try:
        data_dir = create_dummy_trajectory_data()
        success_count += 1
        print("✅ 测试1通过: 虚拟数据创建")
    except Exception as e:
        print(f"❌ 测试1失败: {e}")
        return False
    
    # 测试2: 数据集加载
    try:
        dataset = test_dataset_loading(data_dir)
        if dataset:
            success_count += 1
            print("✅ 测试2通过: 数据集加载")
        else:
            print("❌ 测试2失败: 数据集加载")
    except Exception as e:
        print(f"❌ 测试2失败: {e}")
        dataset = None
    
    # 测试3: 基线模型
    try:
        baseline_results = test_baseline_models(dataset)
        if baseline_results:
            success_count += 1
            print("✅ 测试3通过: 基线模型")
        else:
            print("❌ 测试3失败: 基线模型")
    except Exception as e:
        print(f"❌ 测试3失败: {e}")
        baseline_results = {}
    
    # 测试4: 神经网络模型训练
    try:
        nn_result = test_model_training(dataset)
        if nn_result:
            success_count += 1
            print("✅ 测试4通过: 神经网络训练")
        else:
            print("❌ 测试4失败: 神经网络训练")
    except Exception as e:
        print(f"❌ 测试4失败: {e}")
        nn_result = None
    
    # 总结
    print(f"\n{'='*60}")
    print(f"测试结果: {success_count}/{total_tests} 通过")
    
    if success_count >= 3:
        print("🎉 基本功能正常！可以进行实际数据测试")
        
        # 显示结果对比
        if baseline_results and nn_result:
            print(f"\n📊 模型性能对比:")
            print("-" * 40)
            for model_name, result in baseline_results.items():
                print(f"{model_name:<15}: ADE={result['ADE']:>6.2f}, FDE={result['FDE']:>6.2f}, Success={result['Success_Rate']:>6.3f}")
            
            if nn_result:
                print(f"{'neural_net':<15}: ADE={nn_result['ADE']:>6.2f}, FDE={nn_result['FDE']:>6.2f}, Success={nn_result['Success_Rate']:>6.3f}")
        
        print(f"\n💡 下一步:")
        print("1. 检查实际的检测模型权重文件")
        print("2. 修复pickle加载问题")
        print("3. 使用真实检测数据进行测试")
        
        return True
    else:
        print("❌ 基本功能存在问题，需要先修复")
        return False


if __name__ == '__main__':
    main()
#!/usr/bin/env python3
"""
测试改进的轨迹预测系统
"""

import sys
from pathlib import Path
import torch
import numpy as np

# 添加项目路径
sys.path.append(str(Path(__file__).parent))
sys.path.append(str(Path(__file__).parent / 'trajectory_prediction'))

from trajectory_prediction.simple_predictor import create_simple_predictor
from trajectory_prediction.train_improved import NormalizedTrajectoryDataset


def test_simple_models():
    """测试简化模型"""
    print("🔧 测试简化轨迹预测模型...")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 创建测试数据
    batch_size = 4
    obs_len = 8
    pred_len = 12
    
    # 模拟真实轨迹数据（在合理范围内）
    obs_traj = torch.randn(batch_size, obs_len, 2) * 50 + 320  # 围绕图像中心
    
    print(f"📥 测试数据形状: {obs_traj.shape}")
    print(f"📊 坐标范围: X[{obs_traj[:,:,0].min():.1f}, {obs_traj[:,:,0].max():.1f}], Y[{obs_traj[:,:,1].min():.1f}, {obs_traj[:,:,1].max():.1f}]")
    
    models_to_test = [
        ('simple', {'input_size': 2, 'hidden_size': 64, 'num_layers': 2}),
        ('linear', {'obs_len': obs_len}),
        ('constant_velocity', {})
    ]
    
    results = {}
    
    for model_name, model_kwargs in models_to_test:
        print(f"\n🧠 测试 {model_name} 模型...")
        
        try:
            model = create_simple_predictor(model_name, **model_kwargs).to(device)
            
            with torch.no_grad():
                pred_traj = model(obs_traj.to(device), pred_len)
            
            print(f"✅ {model_name} 模型预测成功")
            print(f"   输出形状: {pred_traj.shape}")
            print(f"   预测范围: X[{pred_traj[:,:,0].min():.1f}, {pred_traj[:,:,0].max():.1f}], Y[{pred_traj[:,:,1].min():.1f}, {pred_traj[:,:,1].max():.1f}]")
            
            # 计算简单的误差指标
            # 使用线性外推作为"真值"进行测试
            if model_name != 'linear':
                linear_model = create_simple_predictor('linear', obs_len=obs_len).to(device)
                with torch.no_grad():
                    linear_pred = linear_model(obs_traj.to(device), pred_len)
                
                error = torch.sqrt(torch.sum((pred_traj - linear_pred) ** 2, dim=2)).mean()
                print(f"   与线性预测差异: {error:.2f} 像素")
            
            results[model_name] = {
                'success': True,
                'output_shape': pred_traj.shape,
                'pred_range': (pred_traj.min().item(), pred_traj.max().item())
            }
            
        except Exception as e:
            print(f"❌ {model_name} 模型测试失败: {e}")
            results[model_name] = {'success': False, 'error': str(e)}
    
    return results


def test_normalized_dataset():
    """测试归一化数据集"""
    print("\n🔧 测试归一化数据集...")
    
    # 检查是否有轨迹数据
    test_dirs = [
        'trajectory_analysis_results/trajectories_single_baseline/val',
        'trajectory_analysis_results/trajectories_multimodal_baseline/val'
    ]
    
    for test_dir in test_dirs:
        test_path = Path(test_dir)
        if test_path.exists():
            print(f"📁 测试目录: {test_dir}")
            
            try:
                # 测试原始数据集
                original_dataset = NormalizedTrajectoryDataset(
                    test_path, obs_len=8, pred_len=12, normalize=False
                )
                
                # 测试归一化数据集
                normalized_dataset = NormalizedTrajectoryDataset(
                    test_path, obs_len=8, pred_len=12, normalize=True
                )
                
                print(f"✅ 数据集加载成功")
                print(f"   样本数量: {len(original_dataset)}")
                
                if len(original_dataset) > 0:
                    # 比较原始和归一化数据
                    orig_sample = original_dataset[0]
                    norm_sample = normalized_dataset[0]
                    
                    orig_obs = orig_sample['obs_traj']
                    norm_obs = norm_sample['obs_traj']
                    
                    print(f"   原始数据范围: X[{orig_obs[:,0].min():.1f}, {orig_obs[:,0].max():.1f}], Y[{orig_obs[:,1].min():.1f}, {orig_obs[:,1].max():.1f}]")
                    print(f"   归一化数据范围: X[{norm_obs[:,0].min():.3f}, {norm_obs[:,0].max():.3f}], Y[{norm_obs[:,1].min():.3f}, {norm_obs[:,1].max():.3f}]")
                    
                    # 测试反归一化
                    denorm_obs = normalized_dataset.denormalize_trajectory(norm_obs.numpy())
                    denorm_tensor = torch.FloatTensor(denorm_obs)
                    
                    diff = torch.abs(orig_obs - denorm_tensor).max()
                    print(f"   反归一化误差: {diff:.6f}")
                    
                    if diff < 1e-4:
                        print("✅ 归一化/反归一化正确")
                    else:
                        print("⚠️ 归一化/反归一化可能有问题")
                
                return True
                
            except Exception as e:
                print(f"❌ 数据集测试失败: {e}")
                import traceback
                traceback.print_exc()
        else:
            print(f"⚠️ 测试目录不存在: {test_dir}")
    
    return False


def test_training_pipeline():
    """测试训练流程"""
    print("\n🔧 测试训练流程...")
    
    # 查找可用的轨迹数据
    test_dir = None
    possible_dirs = [
        'trajectory_analysis_results/trajectories_single_baseline/val',
        'trajectory_analysis_results/trajectories_multimodal_baseline/val'
    ]
    
    for dir_path in possible_dirs:
        if Path(dir_path).exists():
            test_dir = dir_path
            break
    
    if not test_dir:
        print("⚠️ 没有找到轨迹数据，跳过训练测试")
        return False
    
    print(f"📁 使用测试数据: {test_dir}")
    
    try:
        # 创建数据集
        dataset = NormalizedTrajectoryDataset(
            test_dir, obs_len=8, pred_len=12, normalize=True
        )
        
        if len(dataset) == 0:
            print("❌ 数据集为空")
            return False
        
        print(f"✅ 数据集创建成功，样本数: {len(dataset)}")
        
        # 测试模型创建和前向传播
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = create_simple_predictor('simple', 
                                      input_size=2,
                                      hidden_size=32,  # 小一点的模型用于测试
                                      num_layers=1).to(device)
        
        # 测试单个样本
        sample = dataset[0]
        obs_traj = sample['obs_traj'].unsqueeze(0).to(device)  # 添加batch维度
        pred_traj_gt = sample['pred_traj'].unsqueeze(0).to(device)
        
        # 确保输入需要梯度
        obs_traj.requires_grad_(True)
        
        # 不使用no_grad，因为需要测试反向传播
        pred_traj = model(obs_traj, pred_len=12)
        
        print(f"✅ 模型前向传播成功")
        print(f"   输入形状: {obs_traj.shape}")
        print(f"   输出形状: {pred_traj.shape}")
        print(f"   真值形状: {pred_traj_gt.shape}")
        
        # 测试损失计算
        criterion = torch.nn.MSELoss()
        loss = criterion(pred_traj, pred_traj_gt)
        print(f"   损失值: {loss.item():.4f}")
        
        # 测试反向传播
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        print("✅ 反向传播成功")
        
        return True
        
    except Exception as e:
        print(f"❌ 训练流程测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    print("🚀 开始测试改进的轨迹预测系统...")
    print("=" * 60)
    
    success_count = 0
    total_tests = 3
    
    # 测试简化模型
    model_results = test_simple_models()
    if all(result.get('success', False) for result in model_results.values()):
        print("✅ 简化模型测试通过")
        success_count += 1
    else:
        print("❌ 简化模型测试失败")
    
    # 测试归一化数据集
    if test_normalized_dataset():
        print("✅ 归一化数据集测试通过")
        success_count += 1
    else:
        print("❌ 归一化数据集测试失败")
    
    # 测试训练流程
    if test_training_pipeline():
        print("✅ 训练流程测试通过")
        success_count += 1
    else:
        print("❌ 训练流程测试失败")
    
    print(f"\n{'='*60}")
    print(f"测试结果: {success_count}/{total_tests} 通过")
    
    if success_count == total_tests:
        print("🎉 所有测试通过！改进的轨迹预测系统可以使用")
        print("\n💡 建议使用改进的训练脚本重新训练:")
        print("python trajectory_prediction/train_improved.py --model-type simple")
    else:
        print("❌ 部分测试失败，需要进一步调试")
    
    return success_count == total_tests


if __name__ == '__main__':
    main()
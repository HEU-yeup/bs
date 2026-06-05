#!/usr/bin/env python3
"""
改进的轨迹预测训练脚本
使用简化模型和数据归一化
"""

import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
from pathlib import Path
import yaml
from tqdm import tqdm
import time
import numpy as np

from simple_predictor import create_simple_predictor
from dataset import TrajectoryDataset, collate_fn


class NormalizedTrajectoryDataset(TrajectoryDataset):
    """
    归一化的轨迹数据集
    """
    
    def __init__(self, data_dir, obs_len=8, pred_len=12, skip=1, normalize=True):
        super().__init__(data_dir, obs_len, pred_len, skip)
        
        self.normalize = normalize
        if normalize and len(self.trajectories) > 0:
            self._compute_normalization_stats()
    
    def _compute_normalization_stats(self):
        """计算归一化统计量"""
        all_positions = []
        for traj in self.trajectories:
            all_positions.append(traj)
        
        all_positions = np.concatenate(all_positions, axis=0)
        
        self.mean = np.mean(all_positions, axis=0)
        self.std = np.std(all_positions, axis=0)
        
        # 避免除零
        self.std = np.maximum(self.std, 1e-6)
        
        print(f"数据归一化统计:")
        print(f"  均值: X={self.mean[0]:.2f}, Y={self.mean[1]:.2f}")
        print(f"  标准差: X={self.std[0]:.2f}, Y={self.std[1]:.2f}")
    
    def normalize_trajectory(self, traj):
        """归一化轨迹"""
        if self.normalize:
            return (traj - self.mean) / self.std
        return traj
    
    def denormalize_trajectory(self, traj):
        """反归一化轨迹"""
        if self.normalize:
            return traj * self.std + self.mean
        return traj
    
    def __getitem__(self, idx):
        """
        返回归一化的轨迹数据
        """
        traj = self.trajectories[idx]
        
        if self.normalize:
            traj = self.normalize_trajectory(traj)
        
        obs_traj = traj[:self.obs_len]
        pred_traj = traj[self.obs_len:]
        
        return {
            'obs_traj': torch.FloatTensor(obs_traj),
            'pred_traj': torch.FloatTensor(pred_traj)
        }


def train_epoch(model, dataloader, optimizer, criterion, device, pred_len=12):
    """训练一个epoch"""
    model.train()
    total_loss = 0
    num_batches = 0
    
    pbar = tqdm(dataloader, desc='Training')
    for batch in pbar:
        obs_traj = batch['obs_traj'].to(device)
        pred_traj = batch['pred_traj'].to(device)
        
        # 前向传播
        pred = model(obs_traj, pred_len)
        
        # 计算损失
        loss = criterion(pred, pred_traj)
        
        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        
        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        total_loss += loss.item()
        num_batches += 1
        pbar.set_postfix({'loss': loss.item()})
    
    return total_loss / num_batches


def validate(model, dataloader, criterion, device, pred_len=12):
    """验证"""
    model.eval()
    total_loss = 0
    num_batches = 0
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc='Validating'):
            obs_traj = batch['obs_traj'].to(device)
            pred_traj = batch['pred_traj'].to(device)
            
            pred = model(obs_traj, pred_len)
            loss = criterion(pred, pred_traj)
            
            total_loss += loss.item()
            num_batches += 1
    
    return total_loss / num_batches


def evaluate_metrics(model, dataloader, device, dataset, pred_len=12):
    """计算详细评估指标"""
    model.eval()
    
    all_ade = []
    all_fde = []
    all_success = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc='Evaluating'):
            obs_traj = batch['obs_traj'].to(device)
            pred_traj = batch['pred_traj'].to(device)
            
            pred = model(obs_traj, pred_len)
            
            # 如果使用了归一化，需要反归一化计算真实误差
            if hasattr(dataset, 'normalize') and dataset.normalize:
                pred_denorm = dataset.denormalize_trajectory(pred.cpu().numpy())
                pred_traj_denorm = dataset.denormalize_trajectory(pred_traj.cpu().numpy())
                
                pred_tensor = torch.FloatTensor(pred_denorm)
                pred_traj_tensor = torch.FloatTensor(pred_traj_denorm)
            else:
                pred_tensor = pred.cpu()
                pred_traj_tensor = pred_traj.cpu()
            
            # 计算ADE
            errors = torch.sqrt(torch.sum((pred_tensor - pred_traj_tensor) ** 2, dim=2))
            ade = torch.mean(errors, dim=1)  # 每个样本的ADE
            all_ade.extend(ade.numpy())
            
            # 计算FDE
            final_errors = torch.sqrt(torch.sum((pred_tensor[:, -1, :] - pred_traj_tensor[:, -1, :]) ** 2, dim=1))
            all_fde.extend(final_errors.numpy())
            
            # 计算成功率（FDE < 80像素）
            success = (final_errors < 80.0).float()
            all_success.extend(success.numpy())
    
    return {
        'ADE': np.mean(all_ade),
        'FDE': np.mean(all_fde),
        'Success_Rate': np.mean(all_success)
    }


def main(args):
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 参数设置
    obs_len = args.obs_len
    pred_len = args.pred_len
    hidden_size = args.hidden_size
    batch_size = args.batch_size
    epochs = args.epochs
    lr = args.lr
    model_type = args.model_type
    
    print(f"训练配置:")
    print(f"  - 模型类型: {model_type}")
    print(f"  - Epochs: {epochs}")
    print(f"  - Batch Size: {batch_size}")
    print(f"  - Learning Rate: {lr}")
    print(f"  - Hidden Size: {hidden_size}")
    
    # 创建数据集（使用归一化）
    train_dataset = NormalizedTrajectoryDataset(
        args.train_data,
        obs_len=obs_len,
        pred_len=pred_len,
        normalize=True
    )
    
    val_dataset = NormalizedTrajectoryDataset(
        args.val_data,
        obs_len=obs_len,
        pred_len=pred_len,
        normalize=True
    )
    
    # 使用训练集的归一化参数
    if hasattr(train_dataset, 'mean'):
        val_dataset.mean = train_dataset.mean
        val_dataset.std = train_dataset.std
        val_dataset.normalize = True
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=4,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=4,
        pin_memory=True
    )
    
    print(f"训练集: {len(train_dataset)} 样本")
    print(f"验证集: {len(val_dataset)} 样本")
    
    if len(train_dataset) == 0:
        print("❌ 训练集为空！")
        return
    
    # 创建模型
    if model_type == 'simple':
        model = create_simple_predictor('simple', 
                                      input_size=2,
                                      hidden_size=hidden_size,
                                      num_layers=2,
                                      dropout=0.1).to(device)
    elif model_type == 'linear':
        model = create_simple_predictor('linear', obs_len=obs_len).to(device)
    elif model_type == 'constant_velocity':
        model = create_simple_predictor('constant_velocity').to(device)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    print(f"模型参数数量: {sum(p.numel() for p in model.parameters()):,}")
    
    # 优化器和损失函数
    if model_type in ['linear', 'constant_velocity']:
        # 简单模型不需要训练
        print("使用基线模型，跳过训练...")
        
        # 直接评估
        metrics = evaluate_metrics(model, val_loader, device, val_dataset, pred_len)
        print(f"\n基线模型评估结果:")
        print(f"ADE: {metrics['ADE']:.4f} 像素")
        print(f"FDE: {metrics['FDE']:.4f} 像素")
        print(f"Success Rate: {metrics['Success_Rate']:.4f}")
        
        # 保存模型（即使是基线模型）
        save_dir = Path(args.save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        
        torch.save({
            'model_type': model_type,
            'model_state_dict': model.state_dict() if hasattr(model, 'state_dict') else {},
            'metrics': metrics,
            'config': {
                'obs_len': obs_len,
                'pred_len': pred_len,
                'model_type': model_type
            }
        }, save_dir / 'best.pt')
        
        return metrics['ADE']
    
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.MSELoss()
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10)
    
    # 训练
    best_val_loss = float('inf')
    patience_counter = 0
    patience = 20
    
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\n开始训练 {epochs} epochs...")
    start_time = time.time()
    
    for epoch in range(epochs):
        print(f"\nEpoch {epoch+1}/{epochs}")
        
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device, pred_len)
        val_loss = validate(model, val_loader, criterion, device, pred_len)
        
        # 学习率调度
        old_lr = optimizer.param_groups[0]['lr']
        scheduler.step(val_loss)
        new_lr = optimizer.param_groups[0]['lr']
        if old_lr != new_lr:
            print(f"学习率调整: {old_lr:.6f} -> {new_lr:.6f}")
        
        print(f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
        
        # 保存最佳模型
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            
            # 计算详细指标
            metrics = evaluate_metrics(model, val_loader, device, val_dataset, pred_len)
            
            torch.save({
                'epoch': epoch,
                'model_type': model_type,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'metrics': metrics,
                'normalization': {
                    'mean': train_dataset.mean.tolist() if hasattr(train_dataset, 'mean') else None,
                    'std': train_dataset.std.tolist() if hasattr(train_dataset, 'std') else None
                },
                'config': {
                    'obs_len': obs_len,
                    'pred_len': pred_len,
                    'hidden_size': hidden_size,
                    'model_type': model_type
                }
            }, save_dir / 'best.pt')
            
            print(f"✅ 保存最佳模型 (val_loss: {val_loss:.4f})")
            print(f"   ADE: {metrics['ADE']:.2f}, FDE: {metrics['FDE']:.2f}, Success: {metrics['Success_Rate']:.3f}")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"早停: {patience} epochs 无改进")
                break
    
    end_time = time.time()
    duration = end_time - start_time
    
    print(f"\n训练完成! 最佳验证损失: {best_val_loss:.4f}")
    print(f"训练时间: {duration/60:.1f} 分钟")
    print(f"模型保存在: {save_dir / 'best.pt'}")
    
    return best_val_loss


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--train-data', type=str, required=True, help='训练数据目录')
    parser.add_argument('--val-data', type=str, required=True, help='验证数据目录')
    parser.add_argument('--obs-len', type=int, default=8, help='观察长度')
    parser.add_argument('--pred-len', type=int, default=12, help='预测长度')
    parser.add_argument('--hidden-size', type=int, default=64, help='隐藏层大小')
    parser.add_argument('--batch-size', type=int, default=32, help='批次大小')
    parser.add_argument('--epochs', type=int, default=100, help='训练轮数')
    parser.add_argument('--lr', type=float, default=0.001, help='学习率')
    parser.add_argument('--model-type', type=str, default='simple', 
                       choices=['simple', 'linear', 'constant_velocity'],
                       help='模型类型')
    parser.add_argument('--save-dir', type=str, default='runs/trajectory', help='保存目录')
    
    args = parser.parse_args()
    main(args)
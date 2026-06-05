#!/usr/bin/env python3
"""
简化的轨迹预测模型
解决当前Social-LSTM过于复杂的问题
"""

import torch
import torch.nn as nn
import numpy as np


class SimpleTrajectoryPredictor(nn.Module):
    """
    简化的轨迹预测模型
    使用更简单的架构，更容易收敛
    """
    
    def __init__(self, 
                 input_size=2,
                 hidden_size=64,
                 num_layers=2,
                 dropout=0.1):
        super(SimpleTrajectoryPredictor, self).__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # 输入归一化
        self.input_norm = nn.LayerNorm(input_size)
        
        # 编码器：处理观察序列
        self.encoder = nn.LSTM(
            input_size, 
            hidden_size, 
            num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True
        )
        
        # 解码器：生成预测序列
        self.decoder = nn.LSTM(
            input_size,
            hidden_size,
            num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True
        )
        
        # 输出层
        self.output_layer = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, input_size)
        )
        
        # 位置编码（帮助模型理解时间序列）
        self.pos_encoding = PositionalEncoding(hidden_size)
        
    def forward(self, obs_traj, pred_len=12):
        """
        前向传播
        
        Args:
            obs_traj: 观察轨迹 [batch, obs_len, 2]
            pred_len: 预测长度
        
        Returns:
            pred_traj: 预测轨迹 [batch, pred_len, 2]
        """
        batch_size, obs_len, _ = obs_traj.shape
        
        # 输入归一化
        obs_traj_norm = self.input_norm(obs_traj)
        
        # 编码观察序列
        encoder_out, (h_n, c_n) = self.encoder(obs_traj_norm)
        
        # 解码生成预测
        predictions = []
        decoder_input = obs_traj[:, -1:, :]  # 使用最后一个观察点作为起始
        decoder_hidden = (h_n, c_n)
        
        for t in range(pred_len):
            # 解码一步
            decoder_out, decoder_hidden = self.decoder(decoder_input, decoder_hidden)
            
            # 生成预测
            pred_step = self.output_layer(decoder_out)
            predictions.append(pred_step)
            
            # 使用预测作为下一步输入
            decoder_input = pred_step
        
        # 拼接所有预测
        pred_traj = torch.cat(predictions, dim=1)  # [batch, pred_len, 2]
        
        return pred_traj


class PositionalEncoding(nn.Module):
    """位置编码"""
    
    def __init__(self, d_model, max_len=100):
        super(PositionalEncoding, self).__init__()
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                           (-np.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        return x + self.pe[:x.size(0), :].transpose(0, 1)


class LinearPredictor(nn.Module):
    """
    最简单的线性预测器
    作为基线模型
    """
    
    def __init__(self, obs_len=8):
        super(LinearPredictor, self).__init__()
        self.obs_len = obs_len
    
    def forward(self, obs_traj, pred_len=12):
        """
        线性外推预测
        
        Args:
            obs_traj: 观察轨迹 [batch, obs_len, 2]
            pred_len: 预测长度
        
        Returns:
            pred_traj: 预测轨迹 [batch, pred_len, 2]
        """
        batch_size = obs_traj.shape[0]
        
        # 计算最后几帧的平均速度
        if self.obs_len >= 2:
            # 使用最后3帧计算速度（如果有的话）
            recent_frames = min(3, self.obs_len)
            recent_traj = obs_traj[:, -recent_frames:, :]
            
            # 计算平均速度
            velocities = torch.diff(recent_traj, dim=1)  # [batch, recent_frames-1, 2]
            avg_velocity = torch.mean(velocities, dim=1)  # [batch, 2]
        else:
            avg_velocity = torch.zeros(batch_size, 2, device=obs_traj.device)
        
        # 线性外推
        last_pos = obs_traj[:, -1, :]  # [batch, 2]
        predictions = []
        
        for t in range(1, pred_len + 1):
            pred_pos = last_pos + avg_velocity * t
            predictions.append(pred_pos.unsqueeze(1))
        
        pred_traj = torch.cat(predictions, dim=1)  # [batch, pred_len, 2]
        
        return pred_traj


class ConstantVelocityPredictor(nn.Module):
    """
    恒定速度预测器
    使用最后两帧的速度进行预测
    """
    
    def forward(self, obs_traj, pred_len=12):
        """
        恒定速度预测
        """
        batch_size = obs_traj.shape[0]
        
        # 计算最后一步的速度
        if obs_traj.shape[1] >= 2:
            velocity = obs_traj[:, -1, :] - obs_traj[:, -2, :]  # [batch, 2]
        else:
            velocity = torch.zeros(batch_size, 2, device=obs_traj.device)
        
        # 恒定速度预测
        last_pos = obs_traj[:, -1, :]  # [batch, 2]
        predictions = []
        
        for t in range(1, pred_len + 1):
            pred_pos = last_pos + velocity * t
            predictions.append(pred_pos.unsqueeze(1))
        
        pred_traj = torch.cat(predictions, dim=1)  # [batch, pred_len, 2]
        
        return pred_traj


def create_simple_predictor(model_type='simple', **kwargs):
    """
    创建简化的轨迹预测模型
    
    Args:
        model_type: 模型类型 ('simple', 'linear', 'constant_velocity')
        **kwargs: 模型参数
    
    Returns:
        model: 轨迹预测模型
    """
    if model_type == 'simple':
        return SimpleTrajectoryPredictor(**kwargs)
    elif model_type == 'linear':
        return LinearPredictor(**kwargs)
    elif model_type == 'constant_velocity':
        return ConstantVelocityPredictor()
    else:
        raise ValueError(f"Unknown model type: {model_type}")


if __name__ == '__main__':
    # 测试简化模型
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 创建测试数据
    batch_size = 4
    obs_len = 8
    pred_len = 12
    
    obs_traj = torch.randn(batch_size, obs_len, 2).to(device)
    
    print("测试简化轨迹预测模型...")
    
    # 测试简化模型
    model_simple = create_simple_predictor('simple', hidden_size=64).to(device)
    pred_simple = model_simple(obs_traj, pred_len)
    print(f"简化模型输出形状: {pred_simple.shape}")
    
    # 测试线性模型
    model_linear = create_simple_predictor('linear', obs_len=obs_len).to(device)
    pred_linear = model_linear(obs_traj, pred_len)
    print(f"线性模型输出形状: {pred_linear.shape}")
    
    # 测试恒定速度模型
    model_cv = create_simple_predictor('constant_velocity').to(device)
    pred_cv = model_cv(obs_traj, pred_len)
    print(f"恒定速度模型输出形状: {pred_cv.shape}")
    
    print("✅ 所有模型测试通过！")
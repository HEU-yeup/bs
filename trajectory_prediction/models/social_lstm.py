#!/usr/bin/env python3
"""
Social-LSTM模型实现
用于行人轨迹预测
"""

import torch
import torch.nn as nn


class SocialLSTM(nn.Module):
    """
    Social-LSTM模型
    考虑行人之间的社交交互进行轨迹预测
    """
    
    def __init__(self, 
                 input_size=2,
                 embedding_size=64,
                 hidden_size=128,
                 output_size=2,
                 num_layers=1,
                 dropout=0.0,
                 pool_size=32):
        super(SocialLSTM, self).__init__()
        
        self.input_size = input_size
        self.embedding_size = embedding_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.num_layers = num_layers
        self.pool_size = pool_size
        
        # 输入嵌入层
        self.input_embedding = nn.Linear(input_size, embedding_size)
        
        # LSTM层
        self.lstm = nn.LSTM(
            embedding_size + pool_size,
            hidden_size,
            num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True
        )
        
        # 输出层
        self.output_layer = nn.Linear(hidden_size, output_size)
        
        # Social pooling层
        self.social_pooling = SocialPooling(hidden_size, pool_size)
        
    def forward(self, obs_traj, seq_start_end, pred_len=12, hidden_state=None):
        """
        前向传播
        
        Args:
            obs_traj: 观察轨迹 [batch, obs_len, 2]
            seq_start_end: 每个序列的起始和结束索引 [num_seq, 2]
            pred_len: 预测长度
            hidden_state: 隐藏状态 (可选)
        
        Returns:
            pred_traj: 预测轨迹 [batch, pred_len, 2]
        """
        batch_size, obs_len, _ = obs_traj.shape
        
        # 嵌入输入
        embedded = self.input_embedding(obs_traj)  # [batch, obs_len, embedding_size]
        
        # 初始化隐藏状态
        if hidden_state is None:
            hidden_state = self.init_hidden(batch_size, obs_traj.device)
        
        # 编码阶段：处理观察序列
        for t in range(obs_len):
            # 当前时间步的嵌入
            curr_embedded = embedded[:, t:t+1, :]  # [batch, 1, embedding_size]
            
            # Social pooling
            pool_h = self.social_pooling(
                hidden_state[0][-1],  # 使用最后一层的隐藏状态
                seq_start_end,
                obs_traj[:, t, :]
            )
            
            # 拼接嵌入和pooling特征
            lstm_input = torch.cat([curr_embedded, pool_h.unsqueeze(1)], dim=2)
            
            # LSTM前向
            output, hidden_state = self.lstm(lstm_input, hidden_state)
        
        # 解码阶段：生成预测序列
        predictions = []
        last_pos = obs_traj[:, -1, :]  # 最后观察位置
        
        for t in range(pred_len):
            # 使用上一个位置作为输入
            curr_embedded = self.input_embedding(last_pos.unsqueeze(1))  # [batch, 1, embedding_size]
            
            # Social pooling (使用当前预测位置)
            pool_h = self.social_pooling(
                hidden_state[0][-1],
                seq_start_end,
                last_pos
            )
            
            # 拼接嵌入和pooling特征
            lstm_input = torch.cat([curr_embedded, pool_h.unsqueeze(1)], dim=2)
            
            # LSTM前向
            output, hidden_state = self.lstm(lstm_input, hidden_state)
            
            # 预测下一个位置
            pred_pos = self.output_layer(output)  # [batch, 1, 2]
            predictions.append(pred_pos)
            
            # 更新位置
            last_pos = pred_pos.squeeze(1)
        
        # 拼接所有预测
        pred_traj = torch.cat(predictions, dim=1)  # [batch, pred_len, 2]
        
        return pred_traj
    
    def init_hidden(self, batch_size, device):
        """初始化隐藏状态"""
        h = torch.zeros(self.num_layers, batch_size, self.hidden_size).to(device)
        c = torch.zeros(self.num_layers, batch_size, self.hidden_size).to(device)
        return (h, c)


class SocialPooling(nn.Module):
    """
    Social Pooling层
    聚合邻近行人的隐藏状态
    """
    
    def __init__(self, hidden_size, pool_size, grid_size=8):
        super(SocialPooling, self).__init__()
        
        self.hidden_size = hidden_size
        self.pool_size = pool_size
        self.grid_size = grid_size
        
        # Pooling层
        self.pool_net = nn.Sequential(
            nn.Linear(hidden_size * grid_size * grid_size, pool_size),
            nn.ReLU()
        )
    
    def forward(self, hidden_states, seq_start_end, positions):
        """
        前向传播
        
        Args:
            hidden_states: 所有行人的隐藏状态 [batch, hidden_size]
            seq_start_end: 序列索引 [num_seq, 2]
            positions: 当前位置 [batch, 2]
        
        Returns:
            pooled: Pooled特征 [batch, pool_size]
        """
        batch_size = hidden_states.shape[0]
        pooled_list = []
        
        for start, end in seq_start_end:
            # 当前场景的所有行人
            curr_hidden = hidden_states[start:end]  # [num_peds, hidden_size]
            curr_pos = positions[start:end]  # [num_peds, 2]
            num_peds = end - start
            
            # 为每个行人创建pooling
            for i in range(num_peds):
                # 创建网格
                grid = torch.zeros(
                    self.grid_size, self.grid_size, self.hidden_size
                ).to(hidden_states.device)
                
                # 当前行人位置
                curr_ped_pos = curr_pos[i]
                
                # 将其他行人映射到网格
                for j in range(num_peds):
                    if i == j:
                        continue
                    
                    # 相对位置
                    rel_pos = curr_pos[j] - curr_ped_pos
                    
                    # 映射到网格坐标
                    grid_x = int((rel_pos[0] + 1) / 2 * self.grid_size)
                    grid_y = int((rel_pos[1] + 1) / 2 * self.grid_size)
                    
                    # 边界检查
                    if 0 <= grid_x < self.grid_size and 0 <= grid_y < self.grid_size:
                        grid[grid_y, grid_x] = curr_hidden[j]
                
                # 展平网格
                grid_flat = grid.view(-1)  # [grid_size * grid_size * hidden_size]
                
                # 通过pooling网络
                pooled = self.pool_net(grid_flat)
                pooled_list.append(pooled)
        
        # 堆叠所有pooled特征
        pooled_output = torch.stack(pooled_list, dim=0)  # [batch, pool_size]
        
        return pooled_output

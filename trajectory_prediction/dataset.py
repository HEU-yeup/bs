#!/usr/bin/env python3
"""
轨迹数据集加载器
"""

import torch
from torch.utils.data import Dataset
import numpy as np
from pathlib import Path


class TrajectoryDataset(Dataset):
    """
    轨迹预测数据集
    """
    
    def __init__(self, data_dir, obs_len=8, pred_len=12, skip=1):
        """
        Args:
            data_dir: 数据目录
            obs_len: 观察长度（帧数）
            pred_len: 预测长度（帧数）
            skip: 跳帧数
        """
        self.data_dir = Path(data_dir)
        self.obs_len = obs_len
        self.pred_len = pred_len
        self.skip = skip
        self.seq_len = obs_len + pred_len
        
        # 加载所有轨迹文件
        self.trajectories = []
        self.seq_start_end = []
        
        self._load_data()
    
    def _load_data(self):
        """加载轨迹数据"""
        # 查找所有txt文件
        traj_files = sorted(self.data_dir.glob('*.txt'))
        
        for traj_file in traj_files:
            # 读取轨迹数据
            # 格式: frame_id, ped_id, x, y
            data = np.loadtxt(traj_file)
            
            if len(data) == 0:
                continue
            
            # 按行人ID分组
            ped_ids = np.unique(data[:, 1])
            
            for ped_id in ped_ids:
                # 提取该行人的轨迹
                ped_data = data[data[:, 1] == ped_id]
                
                # 按帧排序
                ped_data = ped_data[ped_data[:, 0].argsort()]
                
                # 提取位置信息
                positions = ped_data[:, 2:4]  # x, y
                
                # 分割成多个序列
                num_seqs = (len(positions) - self.seq_len) // self.skip + 1
                
                for i in range(num_seqs):
                    start_idx = i * self.skip
                    end_idx = start_idx + self.seq_len
                    
                    if end_idx <= len(positions):
                        seq = positions[start_idx:end_idx]
                        self.trajectories.append(seq)
    
    def __len__(self):
        return len(self.trajectories)
    
    def __getitem__(self, idx):
        """
        返回:
            obs_traj: 观察轨迹 [obs_len, 2]
            pred_traj: 预测轨迹 [pred_len, 2]
        """
        traj = self.trajectories[idx]
        
        obs_traj = traj[:self.obs_len]
        pred_traj = traj[self.obs_len:]
        
        return {
            'obs_traj': torch.FloatTensor(obs_traj),
            'pred_traj': torch.FloatTensor(pred_traj)
        }


def collate_fn(batch):
    """
    自定义collate函数
    """
    obs_traj_list = []
    pred_traj_list = []
    
    for item in batch:
        obs_traj_list.append(item['obs_traj'])
        pred_traj_list.append(item['pred_traj'])
    
    obs_traj = torch.stack(obs_traj_list, dim=0)
    pred_traj = torch.stack(pred_traj_list, dim=0)
    
    return {
        'obs_traj': obs_traj,
        'pred_traj': pred_traj
    }

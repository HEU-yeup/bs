"""
多模态数据集加载器
支持RGB + 热红外等多模态数据的加载
"""

import os
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import cv2
import logging

from utils.datasets import LoadImagesAndLabels, create_dataloader

LOGGER = logging.getLogger(__name__)


# 将collate函数移到模块级别,避免Windows pickle错误
def multimodal_collate_fn(batch):
    """多模态数据的collate函数"""
    rgb_imgs, thermal_imgs, labels, paths, shapes = zip(*batch)
    
    # 堆叠RGB图像
    rgb_imgs = torch.stack(rgb_imgs, 0)
    
    # 堆叠热红外图像
    thermal_imgs = torch.stack(thermal_imgs, 0)
    
    # 处理标签
    for i, l in enumerate(labels):
        l[:, 0] = i  # 添加batch索引
    labels = torch.cat(labels, 0)
    
    return rgb_imgs, thermal_imgs, labels, paths, shapes


class MultiModalDataset(Dataset):
    """多模态数据集 - 同时加载RGB和热红外图像"""
    
    def __init__(self, rgb_dataset, thermal_dir):
        """
        Args:
            rgb_dataset: RGB数据集(LoadImagesAndLabels实例)
            thermal_dir: 热红外图像目录
        """
        self.rgb_dataset = rgb_dataset
        self.thermal_dir = Path(thermal_dir)
        
        # 验证热红外图像是否存在
        self._verify_thermal_images()
        
    def _verify_thermal_images(self):
        """验证热红外图像是否存在"""
        missing_count = 0
        for img_path in self.rgb_dataset.img_files[:10]:  # 只检查前10张
            img_name = Path(img_path).name
            thermal_path = self.thermal_dir / img_name
            if not thermal_path.exists():
                missing_count += 1
        
        if missing_count > 0:
            LOGGER.warning(f"Warning: {missing_count}/10 thermal images not found in {self.thermal_dir}")
    
    def __len__(self):
        return len(self.rgb_dataset)
    
    def __getitem__(self, index):
        """
        返回:
            rgb_img: RGB图像 [3, H, W] (未归一化,范围0-255)
            thermal_img: 热红外图像 [1, H, W] (已归一化,范围0-1)
            labels: 标签
            path: 图像路径
            shapes: 图像形状信息
        
        注意: RGB图像保持0-255范围,在训练循环中会除以255归一化
        """
        # 获取RGB数据(LoadImagesAndLabels返回的是0-255范围的uint8)
        rgb_img, labels, path, shapes = self.rgb_dataset[index]
        
        # 加载对应的热红外图像
        img_name = Path(path).name
        thermal_path = self.thermal_dir / img_name
        
        if thermal_path.exists():
            # 读取热红外图像
            thermal_img = cv2.imread(str(thermal_path), cv2.IMREAD_GRAYSCALE)
            
            # 调整大小以匹配RGB图像
            if thermal_img.shape[:2] != rgb_img.shape[1:]:
                thermal_img = cv2.resize(thermal_img, (rgb_img.shape[2], rgb_img.shape[1]))
            
            # 归一化到[0, 1]
            thermal_img = thermal_img.astype(np.float32) / 255.0
            
            # 转换为tensor [1, H, W]
            thermal_img = torch.from_numpy(thermal_img).unsqueeze(0)
        else:
            # 如果热红外图像不存在,创建全零图像
            thermal_img = torch.zeros(1, rgb_img.shape[1], rgb_img.shape[2])
            LOGGER.warning(f"Thermal image not found: {thermal_path}, using zeros")
        
        return rgb_img, thermal_img, labels, path, shapes


def create_multimodal_dataloader(path, thermal_dir, imgsz, batch_size, stride, single_cls=False, 
                                 hyp=None, augment=False, cache=False, pad=0.0, rect=False, 
                                 rank=-1, workers=8, image_weights=False, quad=False, prefix=''):
    """
    创建多模态数据加载器
    
    Args:
        path: RGB图像路径
        thermal_dir: 热红外图像目录
        其他参数同create_dataloader
    
    Returns:
        dataloader: 多模态数据加载器
        dataset: 多模态数据集
    """
    # 首先创建RGB数据集
    with torch_distributed_zero_first(rank):
        rgb_dataset = LoadImagesAndLabels(
            path, imgsz, batch_size,
            augment=augment,
            hyp=hyp,
            rect=rect,
            cache_images=cache,
            single_cls=single_cls,
            stride=int(stride),
            pad=pad,
            image_weights=image_weights,
            prefix=prefix
        )
    
    # 创建多模态数据集
    multimodal_dataset = MultiModalDataset(rgb_dataset, thermal_dir)
    
    batch_size = min(batch_size, len(multimodal_dataset))
    # Windows下强制使用0 workers避免pickle问题
    nw = 0  # 强制为0,避免Windows多进程问题
    
    LOGGER.info(f"Using {nw} dataloader workers (forced to 0 on Windows)")
    
    # 创建数据加载器
    dataloader = DataLoader(
        multimodal_dataset,
        batch_size=batch_size,
        num_workers=nw,
        shuffle=not rect,
        pin_memory=True,
        collate_fn=multimodal_collate_fn,  # 使用模块级函数
        worker_init_fn=None  # Windows下不使用worker_init_fn
    )
    
    return dataloader, multimodal_dataset


# 辅助函数
class torch_distributed_zero_first:
    """用于分布式训练的上下文管理器"""
    def __init__(self, rank):
        self.rank = rank
    
    def __enter__(self):
        if self.rank not in [-1, 0]:
            torch.distributed.barrier()
    
    def __exit__(self, *args):
        if self.rank == 0:
            torch.distributed.barrier()


def seed_worker(worker_id):
    """设置worker的随机种子"""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)

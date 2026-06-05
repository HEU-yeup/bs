#!/usr/bin/env python3
"""
KAIST数据集转换脚本
将KAIST多模态数据集转换为YOLOv5格式
"""

import os
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm
import shutil


class KAISTConverter:
    """KAIST数据集转换器"""
    
    def __init__(self, kaist_root, output_root):
        self.kaist_root = Path(kaist_root)
        self.output_root = Path(output_root)
        
        # 创建输出目录
        self.create_directories()
        
    def create_directories(self):
        """创建输出目录结构"""
        dirs = [
            'images/rgb/train', 'images/rgb/val',
            'images/thermal/train', 'images/thermal/val',
            'labels/train', 'labels/val'
        ]
        
        for d in dirs:
            (self.output_root / d).mkdir(parents=True, exist_ok=True)
    
    def convert_annotation(self, bbox, img_width, img_height):
        """
        将KAIST标注转换为YOLO格式
        bbox: [x, y, w, h] (像素坐标)
        返回: [class_id, center_x, center_y, w, h] (归一化)
        """
        x, y, w, h = bbox
        
        # 转换为中心点坐标
        center_x = (x + w / 2) / img_width
        center_y = (y + h / 2) / img_height
        norm_w = w / img_width
        norm_h = h / img_height
        
        # 限制在[0, 1]范围内
        center_x = max(0, min(1, center_x))
        center_y = max(0, min(1, center_y))
        norm_w = max(0, min(1, norm_w))
        norm_h = max(0, min(1, norm_h))
        
        return [0, center_x, center_y, norm_w, norm_h]  # class_id=0 (pedestrian)
    
    def process_split(self, split='train'):
        """处理训练集或验证集"""
        print(f"\n处理 {split} 数据集...")
        
        # 这里需要根据实际KAIST数据集结构调整
        rgb_dir = self.kaist_root / 'images' / 'rgb' / split
        thermal_dir = self.kaist_root / 'images' / 'thermal' / split
        label_dir = self.kaist_root / 'annotations' / split
        
        if not rgb_dir.exists():
            print(f"警告: {rgb_dir} 不存在")
            return
        
        # 获取所有图像文件
        rgb_images = sorted(rgb_dir.glob('*.jpg')) + sorted(rgb_dir.glob('*.png'))
        
        for rgb_path in tqdm(rgb_images, desc=f"Converting {split}"):
            # 读取RGB图像
            rgb_img = cv2.imread(str(rgb_path))
            if rgb_img is None:
                continue
            
            img_height, img_width = rgb_img.shape[:2]
            
            # 对应的热红外图像
            thermal_path = thermal_dir / rgb_path.name
            
            # 对应的标注文件
            label_path = label_dir / rgb_path.with_suffix('.txt').name
            
            # 复制RGB图像
            output_rgb = self.output_root / 'images' / 'rgb' / split / rgb_path.name
            shutil.copy(rgb_path, output_rgb)
            
            # 复制或处理热红外图像
            if thermal_path.exists():
                output_thermal = self.output_root / 'images' / 'thermal' / split / rgb_path.name
                shutil.copy(thermal_path, output_thermal)
            
            # 处理标注
            output_label = self.output_root / 'labels' / split / rgb_path.with_suffix('.txt').name
            
            if label_path.exists():
                # 读取并转换标注
                with open(label_path, 'r') as f:
                    lines = f.readlines()
                
                yolo_labels = []
                for line in lines:
                    parts = line.strip().split()
                    if len(parts) >= 4:
                        # 假设格式为: x y w h
                        bbox = [float(p) for p in parts[:4]]
                        yolo_label = self.convert_annotation(bbox, img_width, img_height)
                        yolo_labels.append(yolo_label)
                
                # 保存YOLO格式标注
                with open(output_label, 'w') as f:
                    for label in yolo_labels:
                        f.write(' '.join(map(str, label)) + '\n')
            else:
                # 创建空标注文件
                output_label.touch()
    
    def create_data_yaml(self):
        """创建数据配置文件"""
        yaml_content = f"""# KAIST数据集配置
train: {self.output_root}/images/rgb/train
val: {self.output_root}/images/rgb/val

# 多模态数据路径
thermal_train: {self.output_root}/images/thermal/train
thermal_val: {self.output_root}/images/thermal/val

# 类别配置
nc: 1
names: ['pedestrian']
"""
        
        yaml_path = self.output_root / 'kaist.yaml'
        with open(yaml_path, 'w') as f:
            f.write(yaml_content)
        
        print(f"\n数据配置文件已保存: {yaml_path}")
    
    def convert(self):
        """执行完整转换"""
        print("="*80)
        print("KAIST数据集转换")
        print("="*80)
        
        # 处理训练集和验证集
        self.process_split('train')
        self.process_split('val')
        
        # 创建配置文件
        self.create_data_yaml()
        
        print("\n✅ 转换完成!")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='KAIST数据集转换')
    parser.add_argument('--kaist-root', type=str, required=True,
                       help='KAIST数据集根目录')
    parser.add_argument('--output-root', type=str, default='dataset/kaist',
                       help='输出目录')
    
    args = parser.parse_args()
    
    converter = KAISTConverter(args.kaist_root, args.output_root)
    converter.convert()


if __name__ == '__main__':
    main()

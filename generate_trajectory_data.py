#!/usr/bin/env python3
"""
从YOLOv5检测结果生成轨迹预测数据
输入: 检测结果txt文件（YOLO格式）
输出: 轨迹序列数据（frame_id, ped_id, x, y格式）
"""

import numpy as np
from pathlib import Path
from tqdm import tqdm
import cv2
from collections import defaultdict


class SimpleTracker:
    """
    简单的IOU跟踪器，用于关联检测框生成轨迹
    """
    def __init__(self, iou_threshold=0.3, max_age=30):
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.tracks = {}
        self.next_id = 0
        self.frame_count = 0
    
    def iou(self, box1, box2):
        """计算两个框的IOU"""
        x1_min, y1_min, x1_max, y1_max = box1
        x2_min, y2_min, x2_max, y2_max = box2
        
        inter_x_min = max(x1_min, x2_min)
        inter_y_min = max(y1_min, y2_min)
        inter_x_max = min(x1_max, x2_max)
        inter_y_max = min(y1_max, y2_max)
        
        if inter_x_max < inter_x_min or inter_y_max < inter_y_min:
            return 0.0
        
        inter_area = (inter_x_max - inter_x_min) * (inter_y_max - inter_y_min)
        box1_area = (x1_max - x1_min) * (y1_max - y1_min)
        box2_area = (x2_max - x2_min) * (y2_max - y2_min)
        
        union_area = box1_area + box2_area - inter_area
        
        return inter_area / union_area if union_area > 0 else 0.0
    
    def update(self, detections):
        """
        更新跟踪器
        detections: list of [x_center, y_center, w, h]
        返回: list of (track_id, x_center, y_center)
        """
        self.frame_count += 1
        
        # 转换为xyxy格式
        det_boxes = []
        for det in detections:
            x_c, y_c, w, h = det
            x_min = x_c - w / 2
            y_min = y_c - h / 2
            x_max = x_c + w / 2
            y_max = y_c + h / 2
            det_boxes.append([x_min, y_min, x_max, y_max, x_c, y_c])
        
        # 匹配现有轨迹
        matched_tracks = set()
        matched_dets = set()
        results = []
        
        # 计算IOU矩阵
        for track_id, track_info in list(self.tracks.items()):
            track_box = track_info['box']
            best_iou = 0
            best_det_idx = -1
            
            for det_idx, det_box in enumerate(det_boxes):
                if det_idx in matched_dets:
                    continue
                
                iou = self.iou(track_box[:4], det_box[:4])
                if iou > best_iou:
                    best_iou = iou
                    best_det_idx = det_idx
            
            # 匹配成功
            if best_iou > self.iou_threshold:
                matched_tracks.add(track_id)
                matched_dets.add(best_det_idx)
                
                # 更新轨迹
                det = det_boxes[best_det_idx]
                self.tracks[track_id]['box'] = det[:4]
                self.tracks[track_id]['center'] = (det[4], det[5])
                self.tracks[track_id]['age'] = 0
                self.tracks[track_id]['frames'].append(self.frame_count)
                
                results.append((track_id, det[4], det[5]))
        
        # 创建新轨迹
        for det_idx, det_box in enumerate(det_boxes):
            if det_idx not in matched_dets:
                track_id = self.next_id
                self.next_id += 1
                
                self.tracks[track_id] = {
                    'box': det_box[:4],
                    'center': (det_box[4], det_box[5]),
                    'age': 0,
                    'frames': [self.frame_count]
                }
                
                results.append((track_id, det_box[4], det_box[5]))
        
        # 删除老旧轨迹
        for track_id in list(self.tracks.keys()):
            if track_id not in matched_tracks:
                self.tracks[track_id]['age'] += 1
                if self.tracks[track_id]['age'] > self.max_age:
                    del self.tracks[track_id]
        
        return results


def yolo_to_trajectory(labels_dir, images_dir, output_dir, image_list_file):
    """
    将YOLO检测标注转换为轨迹数据
    
    Args:
        labels_dir: YOLO标注目录
        images_dir: 图像目录（用于获取图像尺寸）
        output_dir: 输出目录
        image_list_file: 图像列表文件（train.txt或val.txt）
    """
    labels_path = Path(labels_dir)
    images_path = Path(images_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # 读取图像列表
    with open(image_list_file, 'r') as f:
        image_ids = [line.strip() for line in f.readlines()]
    
    print(f"处理 {len(image_ids)} 张图像...")
    
    # 初始化跟踪器
    tracker = SimpleTracker(iou_threshold=0.3, max_age=30)
    
    # 存储所有轨迹
    all_trajectories = defaultdict(list)
    
    # 按帧处理
    for frame_id, img_id in enumerate(tqdm(image_ids, desc="生成轨迹")):
        # 读取标注文件
        label_file = labels_path / f"{img_id}.txt"
        
        if not label_file.exists():
            # 没有检测结果，更新跟踪器
            tracker.update([])
            continue
        
        # 读取图像尺寸
        img_file = images_path / f"{img_id}.jpg"
        if not img_file.exists():
            continue
        
        img = cv2.imread(str(img_file))
        if img is None:
            continue
        
        img_h, img_w = img.shape[:2]
        
        # 读取检测框
        detections = []
        with open(label_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                
                # YOLO格式: class x_center y_center width height (归一化)
                cls, x_c, y_c, w, h = map(float, parts[:5])
                
                # 转换为像素坐标
                x_c_px = x_c * img_w
                y_c_px = y_c * img_h
                w_px = w * img_w
                h_px = h * img_h
                
                detections.append([x_c_px, y_c_px, w_px, h_px])
        
        # 更新跟踪器
        tracks = tracker.update(detections)
        
        # 记录轨迹
        for track_id, x, y in tracks:
            all_trajectories[track_id].append([frame_id, x, y])
    
    # 过滤短轨迹并保存
    min_length = 20  # 最少20帧
    valid_trajectories = []
    
    for track_id, traj in all_trajectories.items():
        if len(traj) >= min_length:
            valid_trajectories.append((track_id, traj))
    
    print(f"\n找到 {len(valid_trajectories)} 条有效轨迹（长度>={min_length}帧）")
    
    # 保存为单个文件
    output_file = output_path / 'trajectories.txt'
    with open(output_file, 'w') as f:
        for track_id, traj in valid_trajectories:
            for frame_id, x, y in traj:
                # 格式: frame_id, ped_id, x, y
                f.write(f"{frame_id} {track_id} {x:.2f} {y:.2f}\n")
    
    print(f"✅ 轨迹数据已保存到: {output_file}")
    print(f"   总轨迹数: {len(valid_trajectories)}")
    print(f"   总轨迹点数: {sum(len(traj) for _, traj in valid_trajectories)}")
    
    return output_file


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='从检测结果生成轨迹数据')
    parser.add_argument('--labels-dir', type=str, default='dataset/labels',
                       help='YOLO标注目录')
    parser.add_argument('--images-dir', type=str, default='dataset/images',
                       help='图像目录')
    parser.add_argument('--train-list', type=str, default='dataset/ImageSets/train.txt',
                       help='训练集图像列表')
    parser.add_argument('--val-list', type=str, default='dataset/ImageSets/val.txt',
                       help='验证集图像列表')
    parser.add_argument('--output-dir', type=str, default='dataset/trajectories',
                       help='输出目录')
    
    args = parser.parse_args()
    
    print("="*80)
    print("生成轨迹预测数据")
    print("="*80)
    
    # 创建输出目录
    output_path = Path(args.output_dir)
    train_output = output_path / 'train'
    val_output = output_path / 'val'
    
    # 生成训练集轨迹
    print("\n处理训练集...")
    yolo_to_trajectory(
        args.labels_dir,
        args.images_dir,
        train_output,
        args.train_list
    )
    
    # 生成验证集轨迹
    print("\n处理验证集...")
    yolo_to_trajectory(
        args.labels_dir,
        args.images_dir,
        val_output,
        args.val_list
    )
    
    print("\n" + "="*80)
    print("✅ 轨迹数据生成完成!")
    print("="*80)
    print(f"训练集: {train_output}")
    print(f"验证集: {val_output}")
    print("\n下一步: 训练轨迹预测模型")
    print(f"python trajectory_prediction/train.py --train-data {train_output} --val-data {val_output}")
    print("="*80)


if __name__ == '__main__':
    main()

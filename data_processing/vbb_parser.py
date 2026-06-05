#!/usr/bin/env python3
"""
VBB文件解析器
用于解析KAIST数据集的VBB标注文件
"""

import os
import numpy as np
from scipy.io import loadmat
from collections import defaultdict


class VBBParser:
    """VBB文件解析器"""
    
    def __init__(self, vbb_file):
        """
        初始化VBB解析器
        
        Args:
            vbb_file: VBB文件路径
        """
        self.vbb_file = vbb_file
        self.data = None
        self.annotations = defaultdict(list)
        
    def parse(self):
        """解析VBB文件"""
        try:
            # 加载.mat文件
            mat_data = loadmat(self.vbb_file)
            
            # 获取标注数据
            # VBB文件结构: A[0,0]['objLists'][0]
            if 'A' in mat_data:
                self.data = mat_data['A'][0, 0]
            else:
                print(f"警告: {self.vbb_file} 中没有找到'A'字段")
                return self.annotations
            
            # 解析每一帧的标注
            obj_lists = self.data['objLists'][0]
            
            for frame_id, frame_objs in enumerate(obj_lists):
                if frame_objs.size == 0:
                    continue
                
                # 解析该帧的所有对象
                for obj in frame_objs[0]:
                    if obj.size == 0:
                        continue
                    
                    # 提取对象信息
                    annotation = self._parse_object(obj[0, 0], frame_id)
                    if annotation:
                        self.annotations[frame_id].append(annotation)
            
            return self.annotations
            
        except Exception as e:
            print(f"解析VBB文件失败: {self.vbb_file}")
            print(f"错误: {e}")
            return self.annotations
    
    def _parse_object(self, obj, frame_id):
        """
        解析单个对象
        
        Args:
            obj: 对象数据
            frame_id: 帧ID
            
        Returns:
            annotation: 标注字典
        """
        try:
            # 提取位置信息
            pos = obj['pos'][0]  # [x, y, w, h]
            
            # 提取类别信息
            lbl = str(obj['lbl'][0]) if 'lbl' in obj.dtype.names else 'person'
            
            # 提取遮挡信息
            occl = int(obj['occl'][0, 0]) if 'occl' in obj.dtype.names else 0
            
            # 提取ID
            obj_id = int(obj['id'][0, 0]) if 'id' in obj.dtype.names else -1
            
            # 构建标注字典
            annotation = {
                'frame_id': frame_id,
                'id': obj_id,
                'label': lbl,
                'x': float(pos[0]),
                'y': float(pos[1]),
                'w': float(pos[2]),
                'h': float(pos[3]),
                'occl': occl
            }
            
            return annotation
            
        except Exception as e:
            print(f"解析对象失败: {e}")
            return None
    
    def get_frame_annotations(self, frame_id):
        """
        获取指定帧的标注
        
        Args:
            frame_id: 帧ID
            
        Returns:
            annotations: 标注列表
        """
        return self.annotations.get(frame_id, [])
    
    def get_all_annotations(self):
        """获取所有标注"""
        return self.annotations


def parse_vbb_file(vbb_file):
    """
    解析VBB文件的便捷函数
    
    Args:
        vbb_file: VBB文件路径
        
    Returns:
        annotations: 标注字典 {frame_id: [annotation1, annotation2, ...]}
    """
    parser = VBBParser(vbb_file)
    return parser.parse()


if __name__ == '__main__':
    import sys
    
    if len(sys.argv) < 2:
        print("用法: python vbb_parser.py <vbb_file>")
        sys.exit(1)
    
    vbb_file = sys.argv[1]
    
    print(f"解析VBB文件: {vbb_file}")
    annotations = parse_vbb_file(vbb_file)
    
    print(f"\n总帧数: {len(annotations)}")
    print(f"总对象数: {sum(len(objs) for objs in annotations.values())}")
    
    # 显示前几帧的标注
    for frame_id in sorted(annotations.keys())[:5]:
        print(f"\n帧 {frame_id}:")
        for ann in annotations[frame_id]:
            print(f"  - {ann['label']}: ({ann['x']:.1f}, {ann['y']:.1f}, {ann['w']:.1f}, {ann['h']:.1f})")

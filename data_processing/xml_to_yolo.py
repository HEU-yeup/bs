#!/usr/bin/env python3
"""
XML转YOLO格式脚本
将VOC XML格式转换为YOLO txt格式
"""

import os
import xml.etree.ElementTree as ET
from pathlib import Path
from tqdm import tqdm


def convert_box(size, box):
    """
    将VOC格式的边界框转换为YOLO格式
    
    Args:
        size: (width, height) 图像尺寸
        box: (xmin, ymin, xmax, ymax) VOC格式边界框
        
    Returns:
        (x_center, y_center, width, height) YOLO格式边界框（归一化）
    """
    dw = 1.0 / size[0]
    dh = 1.0 / size[1]
    
    x_center = (box[0] + box[2]) / 2.0
    y_center = (box[1] + box[3]) / 2.0
    width = box[2] - box[0]
    height = box[3] - box[1]
    
    # 归一化
    x_center = x_center * dw
    y_center = y_center * dh
    width = width * dw
    height = height * dh
    
    # 限制在[0, 1]范围内
    x_center = max(0, min(1, x_center))
    y_center = max(0, min(1, y_center))
    width = max(0, min(1, width))
    height = max(0, min(1, height))
    
    return (x_center, y_center, width, height)


def convert_xml_to_yolo(xml_file, output_file, classes=['pedestrian']):
    """
    转换单个XML文件到YOLO格式
    
    Args:
        xml_file: XML文件路径
        output_file: 输出txt文件路径
        classes: 类别列表
    """
    try:
        tree = ET.parse(xml_file)
        root = tree.getroot()
        
        # 获取图像尺寸
        size = root.find('size')
        if size is None:
            print(f"警告: {xml_file} 中没有找到size标签")
            return False
        
        width = int(size.find('width').text)
        height = int(size.find('height').text)
        
        # 打开输出文件
        with open(output_file, 'w') as f:
            # 处理每个对象
            for obj in root.iter('object'):
                # 获取类别
                cls_name = obj.find('name').text
                
                # 检查是否在类别列表中
                if cls_name not in classes:
                    continue
                
                cls_id = classes.index(cls_name)
                
                # 获取边界框
                xmlbox = obj.find('bndbox')
                box = (
                    float(xmlbox.find('xmin').text),
                    float(xmlbox.find('ymin').text),
                    float(xmlbox.find('xmax').text),
                    float(xmlbox.find('ymax').text)
                )
                
                # 转换为YOLO格式
                yolo_box = convert_box((width, height), box)
                
                # 写入文件
                f.write(f"{cls_id} {yolo_box[0]:.6f} {yolo_box[1]:.6f} {yolo_box[2]:.6f} {yolo_box[3]:.6f}\n")
        
        return True
        
    except Exception as e:
        print(f"转换失败: {xml_file}")
        print(f"错误: {e}")
        return False


def batch_convert_xml_to_yolo(xml_dir, output_dir, classes=['pedestrian']):
    """
    批量转换XML文件到YOLO格式
    
    Args:
        xml_dir: XML文件目录
        output_dir: 输出txt文件目录
        classes: 类别列表
    """
    xml_dir = Path(xml_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 查找所有XML文件
    xml_files = list(xml_dir.rglob('*.xml'))
    
    if not xml_files:
        print(f"错误: 在 {xml_dir} 中没有找到XML文件")
        return
    
    print(f"找到 {len(xml_files)} 个XML文件")
    
    # 转换每个XML文件
    converted_count = 0
    for xml_file in tqdm(xml_files, desc="转换XML到YOLO"):
        # 构建输出路径
        rel_path = xml_file.relative_to(xml_dir)
        output_file = output_dir / rel_path.with_suffix('.txt')
        
        # 创建输出目录
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        # 转换
        if convert_xml_to_yolo(xml_file, output_file, classes):
            converted_count += 1
    
    print(f"\n✅ 转换完成!")
    print(f"   成功转换: {converted_count} 个文件")
    print(f"   输出目录: {output_dir}")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='XML转YOLO格式工具')
    parser.add_argument('--xml-dir', type=str, required=True, help='XML文件目录')
    parser.add_argument('--output-dir', type=str, required=True, help='输出txt目录')
    parser.add_argument('--classes', type=str, nargs='+', default=['pedestrian'],
                       help='类别列表')
    
    args = parser.parse_args()
    
    batch_convert_xml_to_yolo(args.xml_dir, args.output_dir, args.classes)


if __name__ == '__main__':
    main()

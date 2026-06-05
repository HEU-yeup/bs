#!/usr/bin/env python3
"""
VBB转XML脚本
将KAIST数据集的VBB标注转换为VOC XML格式
"""

import os
import cv2
from pathlib import Path
from tqdm import tqdm
import xml.etree.ElementTree as ET
from xml.dom import minidom

from vbb_parser import parse_vbb_file


def create_xml_annotation(image_path, annotations, output_path):
    """
    创建VOC格式的XML标注文件
    
    Args:
        image_path: 图像路径
        annotations: 标注列表
        output_path: 输出XML路径
    """
    # 读取图像获取尺寸
    img = cv2.imread(str(image_path))
    if img is None:
        print(f"警告: 无法读取图像 {image_path}")
        return False
    
    height, width, depth = img.shape
    
    # 创建XML根节点
    root = ET.Element('annotation')
    
    # 添加文件夹信息
    folder = ET.SubElement(root, 'folder')
    folder.text = 'KAIST'
    
    # 添加文件名
    filename = ET.SubElement(root, 'filename')
    filename.text = os.path.basename(image_path)
    
    # 添加路径
    path = ET.SubElement(root, 'path')
    path.text = str(image_path)
    
    # 添加数据源
    source = ET.SubElement(root, 'source')
    database = ET.SubElement(source, 'database')
    database.text = 'KAIST Multispectral Pedestrian Dataset'
    
    # 添加图像尺寸
    size = ET.SubElement(root, 'size')
    width_elem = ET.SubElement(size, 'width')
    width_elem.text = str(width)
    height_elem = ET.SubElement(size, 'height')
    height_elem.text = str(height)
    depth_elem = ET.SubElement(size, 'depth')
    depth_elem.text = str(depth)
    
    # 添加分割标志
    segmented = ET.SubElement(root, 'segmented')
    segmented.text = '0'
    
    # 添加每个对象
    for ann in annotations:
        obj = ET.SubElement(root, 'object')
        
        # 类别名称
        name = ET.SubElement(obj, 'name')
        name.text = 'pedestrian'  # KAIST主要是行人检测
        
        # 姿态
        pose = ET.SubElement(obj, 'pose')
        pose.text = 'Unspecified'
        
        # 截断
        truncated = ET.SubElement(obj, 'truncated')
        truncated.text = '0'
        
        # 遮挡
        difficult = ET.SubElement(obj, 'difficult')
        difficult.text = str(ann.get('occl', 0))
        
        # 边界框
        bndbox = ET.SubElement(obj, 'bndbox')
        
        # 计算边界框坐标
        x = max(0, int(ann['x']))
        y = max(0, int(ann['y']))
        w = int(ann['w'])
        h = int(ann['h'])
        
        xmin = ET.SubElement(bndbox, 'xmin')
        xmin.text = str(x)
        ymin = ET.SubElement(bndbox, 'ymin')
        ymin.text = str(y)
        xmax = ET.SubElement(bndbox, 'xmax')
        xmax.text = str(min(width, x + w))
        ymax = ET.SubElement(bndbox, 'ymax')
        ymax.text = str(min(height, y + h))
    
    # 格式化XML
    xml_str = minidom.parseString(ET.tostring(root)).toprettyxml(indent="  ")
    
    # 保存XML文件
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(xml_str)
    
    return True


def convert_vbb_to_xml(vbb_file, image_dir, output_dir, image_ext='.jpg'):
    """
    转换VBB文件到XML格式
    
    Args:
        vbb_file: VBB文件路径
        image_dir: 图像目录
        output_dir: 输出XML目录
        image_ext: 图像扩展名
    """
    # 创建输出目录
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 解析VBB文件
    print(f"解析VBB文件: {vbb_file}")
    annotations = parse_vbb_file(vbb_file)
    
    if not annotations:
        print("警告: 没有找到标注数据")
        return
    
    print(f"找到 {len(annotations)} 帧标注")
    
    # 转换每一帧
    image_dir = Path(image_dir)
    converted_count = 0
    
    for frame_id, frame_annotations in tqdm(annotations.items(), desc="转换标注"):
        # 构建图像文件名 (KAIST格式: I00000.jpg, I00001.jpg, ...)
        image_name = f"I{frame_id:05d}{image_ext}"
        image_path = image_dir / image_name
        
        # 检查图像是否存在
        if not image_path.exists():
            # 尝试其他可能的命名格式
            image_name = f"{frame_id:05d}{image_ext}"
            image_path = image_dir / image_name
            
            if not image_path.exists():
                continue
        
        # 输出XML路径
        xml_name = image_path.stem + '.xml'
        xml_path = output_dir / xml_name
        
        # 创建XML标注
        if create_xml_annotation(image_path, frame_annotations, xml_path):
            converted_count += 1
    
    print(f"\n✅ 转换完成!")
    print(f"   成功转换: {converted_count} 个文件")
    print(f"   输出目录: {output_dir}")


def batch_convert_vbb_to_xml(vbb_dir, image_dir, output_dir, image_ext='.jpg'):
    """
    批量转换VBB文件到XML格式
    
    Args:
        vbb_dir: VBB文件目录
        image_dir: 图像根目录
        output_dir: 输出XML根目录
        image_ext: 图像扩展名
    """
    vbb_dir = Path(vbb_dir)
    image_dir = Path(image_dir)
    output_dir = Path(output_dir)
    
    # 查找所有VBB文件
    vbb_files = list(vbb_dir.rglob('*.vbb'))
    
    if not vbb_files:
        print(f"错误: 在 {vbb_dir} 中没有找到VBB文件")
        return
    
    print(f"找到 {len(vbb_files)} 个VBB文件")
    
    # 转换每个VBB文件
    for vbb_file in vbb_files:
        # 获取相对路径
        rel_path = vbb_file.relative_to(vbb_dir)
        
        # 构建对应的图像目录和输出目录
        img_subdir = image_dir / rel_path.parent
        out_subdir = output_dir / rel_path.parent
        
        print(f"\n处理: {rel_path}")
        convert_vbb_to_xml(vbb_file, img_subdir, out_subdir, image_ext)


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='VBB转XML工具')
    parser.add_argument('--vbb-file', type=str, help='单个VBB文件路径')
    parser.add_argument('--vbb-dir', type=str, help='VBB文件目录（批量转换）')
    parser.add_argument('--image-dir', type=str, required=True, help='图像目录')
    parser.add_argument('--output-dir', type=str, required=True, help='输出XML目录')
    parser.add_argument('--image-ext', type=str, default='.jpg', help='图像扩展名')
    
    args = parser.parse_args()
    
    if args.vbb_file:
        # 单文件转换
        convert_vbb_to_xml(args.vbb_file, args.image_dir, args.output_dir, args.image_ext)
    elif args.vbb_dir:
        # 批量转换
        batch_convert_vbb_to_xml(args.vbb_dir, args.image_dir, args.output_dir, args.image_ext)
    else:
        print("错误: 请指定 --vbb-file 或 --vbb-dir")
        parser.print_help()


if __name__ == '__main__':
    main()

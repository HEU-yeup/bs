#!/usr/bin/env python3
"""
KAIST VBB完整转换脚本
VBB -> XML -> YOLO 一键转换
"""

import os
from pathlib import Path
import argparse
from tqdm import tqdm

from vbb_to_xml import convert_vbb_to_xml, batch_convert_vbb_to_xml
from xml_to_yolo import batch_convert_xml_to_yolo


class KAISTVBBConverter:
    """KAIST VBB数据转换器"""
    
    def __init__(self, kaist_root, output_root):
        self.kaist_root = Path(kaist_root)
        self.output_root = Path(output_root)
        
    def convert_full_pipeline(self, modality='visible'):
        """
        完整转换流程: VBB -> XML -> YOLO
        
        Args:
            modality: 'visible' 或 'lwir' (热红外)
        """
        print("="*80)
        print(f"KAIST {modality.upper()} 数据转换")
        print("="*80)
        
        # 步骤1: VBB -> XML
        print("\n步骤1: VBB转XML")
        print("-"*80)
        
        vbb_dir = self.kaist_root / 'annotations'
        image_dir = self.kaist_root / 'images' / modality
        xml_dir = self.output_root / 'annotations_xml' / modality
        
        batch_convert_vbb_to_xml(vbb_dir, image_dir, xml_dir)
        
        # 步骤2: XML -> YOLO
        print("\n步骤2: XML转YOLO")
        print("-"*80)
        
        yolo_dir = self.output_root / 'labels' / modality
        batch_convert_xml_to_yolo(xml_dir, yolo_dir, classes=['pedestrian'])
        
        print("\n" + "="*80)
        print("✅ 转换完成!")
        print("="*80)
        print(f"XML标注: {xml_dir}")
        print(f"YOLO标注: {yolo_dir}")


def main():
    parser = argparse.ArgumentParser(description='KAIST VBB数据转换工具')
    parser.add_argument('--kaist-root', type=str, required=True,
                       help='KAIST数据集根目录')
    parser.add_argument('--output-root', type=str, required=True,
                       help='输出根目录')
    parser.add_argument('--modality', type=str, default='visible',
                       choices=['visible', 'lwir', 'both'],
                       help='转换的模态: visible(可见光), lwir(热红外), both(两者)')
    
    args = parser.parse_args()
    
    converter = KAISTVBBConverter(args.kaist_root, args.output_root)
    
    if args.modality == 'both':
        converter.convert_full_pipeline('visible')
        converter.convert_full_pipeline('lwir')
    else:
        converter.convert_full_pipeline(args.modality)


if __name__ == '__main__':
    main()

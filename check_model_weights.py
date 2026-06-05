#!/usr/bin/env python3
"""
检查模型权重文件的工具
诊断pickle加载错误
"""

import torch
from pathlib import Path
import sys


def check_weight_file(weight_path):
    """检查单个权重文件"""
    print(f"\n🔍 检查权重文件: {weight_path}")
    
    if not Path(weight_path).exists():
        print(f"❌ 文件不存在")
        return False
    
    try:
        # 尝试加载权重
        checkpoint = torch.load(weight_path, map_location='cpu')
        print(f"✅ 权重文件加载成功")
        
        # 检查内容
        if isinstance(checkpoint, dict):
            print(f"📊 权重文件内容:")
            for key in checkpoint.keys():
                if isinstance(checkpoint[key], torch.Tensor):
                    print(f"   {key}: {checkpoint[key].shape}")
                elif isinstance(checkpoint[key], dict):
                    print(f"   {key}: dict with {len(checkpoint[key])} keys")
                else:
                    print(f"   {key}: {type(checkpoint[key])}")
        else:
            print(f"📊 权重文件类型: {type(checkpoint)}")
        
        return True
        
    except Exception as e:
        print(f"❌ 权重文件加载失败: {e}")
        
        # 尝试使用weights_only=False
        try:
            print("🔧 尝试使用weights_only=False加载...")
            checkpoint = torch.load(weight_path, map_location='cpu', weights_only=False)
            print(f"✅ 使用weights_only=False加载成功")
            return True
        except Exception as e2:
            print(f"❌ weights_only=False也失败: {e2}")
        
        return False


def main():
    print("🔬 模型权重文件检查工具")
    print("=" * 60)
    
    # 检查所有可能的权重文件
    weight_files = [
        'runs/kaist_unified_experiments/single_baseline/weights/best.pt',
        'runs/kaist_unified_experiments/single_kd/weights/best.pt',
        'runs/kaist_unified_experiments/multimodal_baseline/weights/best.pt',
        'runs/kaist_unified_experiments/multimodal_kd4/weights/best.pt'
    ]
    
    valid_files = []
    invalid_files = []
    
    for weight_file in weight_files:
        if check_weight_file(weight_file):
            valid_files.append(weight_file)
        else:
            invalid_files.append(weight_file)
    
    print(f"\n{'='*60}")
    print(f"检查结果:")
    print(f"✅ 有效文件: {len(valid_files)}")
    for f in valid_files:
        print(f"   - {f}")
    
    print(f"❌ 无效文件: {len(invalid_files)}")
    for f in invalid_files:
        print(f"   - {f}")
    
    if invalid_files:
        print(f"\n💡 修复建议:")
        print("1. 重新训练失败的模型")
        print("2. 检查训练过程是否正常完成")
        print("3. 确认PyTorch版本兼容性")
    
    return len(valid_files) > 0


if __name__ == '__main__':
    main()
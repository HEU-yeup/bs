#!/usr/bin/env python3
"""
测试多模态融合修复效果
"""

import torch
import sys
from pathlib import Path

# 添加项目路径
sys.path.append(str(Path(__file__).parent))

from models.multimodal_yolo import create_multimodal_model


def test_multimodal_fusion():
    """测试多模态融合是否正常工作"""
    print("🔧 测试多模态融合修复效果...")
    
    # 创建测试模型
    model = create_multimodal_model(
        cfg='models/yolov5s.yaml',
        ch_rgb=3,
        ch_modal=1,
        nc=1,
        fusion_type='attention'
    )
    
    # 创建测试输入
    rgb_input = torch.randn(1, 3, 640, 640)
    thermal_input = torch.randn(1, 1, 640, 640)
    
    print(f"📥 输入形状: RGB {rgb_input.shape}, 热红外 {thermal_input.shape}")
    
    # 测试训练模式
    model.train()
    with torch.no_grad():
        train_output = model([rgb_input, thermal_input])
    
    print(f"🏋️ 训练模式输出类型: {type(train_output)}")
    if isinstance(train_output, (list, tuple)):
        print(f"   输出[0]形状: {train_output[0].shape}")
    else:
        print(f"   输出形状: {train_output.shape}")
    
    # 测试推理模式
    model.eval()
    with torch.no_grad():
        eval_output = model([rgb_input, thermal_input])
    
    print(f"🔍 推理模式输出类型: {type(eval_output)}")
    if isinstance(eval_output, (list, tuple)):
        print(f"   输出[0]形状: {eval_output[0].shape}")
        pred_tensor = eval_output[0]
    else:
        print(f"   输出形状: {eval_output.shape}")
        pred_tensor = eval_output
    
    # 测试只使用RGB的情况
    rgb_only_output = model([rgb_input, torch.zeros_like(thermal_input)])
    if isinstance(rgb_only_output, (list, tuple)):
        rgb_only_tensor = rgb_only_output[0]
    else:
        rgb_only_tensor = rgb_only_output
    
    # 比较多模态和单模态输出
    if pred_tensor.shape == rgb_only_tensor.shape:
        diff = torch.abs(pred_tensor - rgb_only_tensor).mean().item()
        print(f"📊 多模态vs纯RGB差异: {diff:.6f}")
        
        if diff > 1e-6:
            print("✅ 多模态融合正常工作！热红外信息被有效利用")
            return True
        else:
            print("❌ 多模态融合失效！输出与纯RGB相同")
            return False
    else:
        print("⚠️ 输出形状不匹配，无法比较")
        return False


def test_with_strong_thermal():
    """测试强热红外信号的情况"""
    print("\n🔥 测试强热红外信号...")
    
    model = create_multimodal_model(
        cfg='models/yolov5s.yaml',
        ch_rgb=3,
        ch_modal=1,
        nc=1,
        fusion_type='attention'
    )
    
    model.eval()
    
    # 创建强热红外信号
    rgb_input = torch.randn(1, 3, 640, 640)
    strong_thermal = torch.ones(1, 1, 640, 640) * 0.8  # 强信号
    weak_thermal = torch.ones(1, 1, 640, 640) * 0.1   # 弱信号
    
    with torch.no_grad():
        strong_output = model([rgb_input, strong_thermal])
        weak_output = model([rgb_input, weak_thermal])
    
    if isinstance(strong_output, (list, tuple)):
        strong_tensor = strong_output[0]
        weak_tensor = weak_output[0]
    else:
        strong_tensor = strong_output
        weak_tensor = weak_output
    
    diff = torch.abs(strong_tensor - weak_tensor).mean().item()
    print(f"📊 强vs弱热红外信号差异: {diff:.6f}")
    
    if diff > 1e-6:
        print("✅ 热红外信号强度影响输出！融合机制正常")
        return True
    else:
        print("❌ 热红外信号强度不影响输出")
        return False


if __name__ == '__main__':
    print("🚀 开始测试多模态融合修复...")
    
    success1 = test_multimodal_fusion()
    success2 = test_with_strong_thermal()
    
    if success1 and success2:
        print("\n🎉 多模态融合修复成功！")
        print("💡 建议重新运行轨迹预测实验以获得正确结果")
    else:
        print("\n❌ 多模态融合仍有问题，需要进一步调试")
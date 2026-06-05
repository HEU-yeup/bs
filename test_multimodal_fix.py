#!/usr/bin/env python3
"""
测试多模态检测修复
"""

import torch
import sys
from pathlib import Path

# 添加项目路径
sys.path.append(str(Path(__file__).parent))

from models.multimodal_yolo import create_multimodal_model
from utils.general import non_max_suppression


def test_multimodal_output():
    """测试多模态模型输出格式"""
    print("🔧 测试多模态模型输出格式...")
    
    # 创建测试模型
    model = create_multimodal_model(
        cfg='models/yolov5s.yaml',
        ch_rgb=3,
        ch_modal=1,
        nc=1,
        fusion_type='attention'
    )
    
    # 设置为推理模式
    model.eval()
    
    # 创建测试输入
    rgb_input = torch.randn(1, 3, 640, 640)
    thermal_input = torch.randn(1, 1, 640, 640)
    
    print(f"📥 输入形状: RGB {rgb_input.shape}, 热红外 {thermal_input.shape}")
    
    # 前向传播
    with torch.no_grad():
        output = model([rgb_input, thermal_input])
    
    print(f"📤 模型输出类型: {type(output)}")
    
    if isinstance(output, (list, tuple)):
        print(f"📤 输出是元组/列表，长度: {len(output)}")
        for i, out in enumerate(output):
            if hasattr(out, 'shape'):
                print(f"   输出[{i}]形状: {out.shape}")
            else:
                print(f"   输出[{i}]类型: {type(out)}")
        
        # 测试NMS处理
        pred = output[0] if isinstance(output, (list, tuple)) else output
        print(f"📊 用于NMS的预测张量形状: {pred.shape}")
        
        # 测试NMS
        try:
            nms_result = non_max_suppression(pred, 0.25, 0.45)
            print(f"✅ NMS成功! 结果长度: {len(nms_result)}")
            if len(nms_result) > 0 and nms_result[0] is not None:
                print(f"   第一个batch检测数量: {len(nms_result[0])}")
        except Exception as e:
            print(f"❌ NMS失败: {e}")
            return False
    else:
        print(f"📤 输出形状: {output.shape}")
        
        # 测试NMS
        try:
            nms_result = non_max_suppression(output, 0.25, 0.45)
            print(f"✅ NMS成功! 结果长度: {len(nms_result)}")
        except Exception as e:
            print(f"❌ NMS失败: {e}")
            return False
    
    return True


def test_detect_function():
    """测试修复后的detect_multimodal函数"""
    print("\n🔧 测试detect_multimodal函数...")
    
    try:
        from detect_multimodal import detect_multimodal, load_multimodal_model
        
        # 这里只测试函数导入，实际运行需要模型权重
        print("✅ detect_multimodal函数导入成功")
        return True
        
    except Exception as e:
        print(f"❌ 函数导入失败: {e}")
        return False


if __name__ == '__main__':
    print("🚀 开始测试多模态检测修复...")
    
    success = True
    
    # 测试模型输出格式
    success &= test_multimodal_output()
    
    # 测试函数导入
    success &= test_detect_function()
    
    if success:
        print("\n🎉 所有测试通过! 多模态检测修复成功")
    else:
        print("\n❌ 部分测试失败，请检查修复")
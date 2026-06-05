#!/usr/bin/env python3
"""
模型加载工具函数
处理不同格式的模型权重文件
"""

import torch
from pathlib import Path


def load_yolo_model_safe(weights_path, device='cpu', model_cfg='models/yolov5s.yaml'):
    """
    安全加载YOLO模型，处理不同的权重格式
    
    Args:
        weights_path: 权重文件路径
        device: 设备
        model_cfg: 模型配置文件
    
    Returns:
        加载好的模型
    """
    from models.yolo import Model
    
    # 加载checkpoint
    ckpt = torch.load(weights_path, map_location=device)
    
    # 获取权重
    if 'ema' in ckpt and ckpt['ema'] is not None:
        model_weights = ckpt['ema']
    elif 'model' in ckpt:
        model_weights = ckpt['model']
    else:
        model_weights = ckpt
    
    # 如果是模型对象，直接返回
    if hasattr(model_weights, 'float') and hasattr(model_weights, 'eval'):
        model = model_weights.to(device).float().eval()
        return model
    
    # 如果是OrderedDict，创建新模型并加载权重
    if isinstance(model_weights, dict):
        # 尝试从checkpoint获取配置
        cfg = model_cfg  # 默认使用传入的配置
        
        if 'model' in ckpt and hasattr(ckpt['model'], 'yaml'):
            cfg = ckpt['model'].yaml
        elif 'yaml' in ckpt:
            cfg = ckpt['yaml']
        
        # 创建模型
        try:
            model = Model(cfg, ch=3, nc=1)  # KAIST数据集1个类别
        except Exception as e:
            print(f"使用默认配置创建模型: {e}")
            model = Model(model_cfg, ch=3, nc=1)
        
        # 加载权重
        if hasattr(model_weights, 'state_dict'):
            model.load_state_dict(model_weights.state_dict(), strict=False)
        else:
            model.load_state_dict(model_weights, strict=False)
        
        # 确保模型在正确设备上
        model = model.to(device).float().eval()
        return model
    
    raise ValueError(f"无法识别的权重格式: {type(model_weights)}")


def load_multimodal_model_safe(weights_path, device='cpu', model_cfg='models/yolov5s.yaml'):
    """
    安全加载多模态模型
    
    Args:
        weights_path: 权重文件路径
        device: 设备
        model_cfg: 模型配置文件
    
    Returns:
        加载好的多模态模型
    """
    from models.multimodal_yolo import create_multimodal_model
    
    # 创建多模态模型
    model = create_multimodal_model(
        cfg=model_cfg,
        ch_rgb=3,
        ch_modal=1,
        nc=1,  # KAIST数据集只有行人一个类别
        fusion_type='attention',
        fusion_layers=[2, 4]
    )
    
    # 加载checkpoint
    ckpt = torch.load(weights_path, map_location=device)
    
    # 获取权重
    if 'model' in ckpt:
        model_weights = ckpt['model']
    elif 'ema' in ckpt and ckpt['ema'] is not None:
        model_weights = ckpt['ema']
    else:
        model_weights = ckpt
    
    # 加载权重
    if isinstance(model_weights, dict) and not hasattr(model_weights, 'state_dict'):
        # 直接是state_dict格式
        model.load_state_dict(model_weights, strict=False)
    else:
        # 是模型对象格式
        if hasattr(model_weights, 'state_dict'):
            model.load_state_dict(model_weights.state_dict(), strict=False)
        else:
            model.load_state_dict(model_weights, strict=False)
    
    # 确保模型在正确设备上
    model = model.to(device).float().eval()
    return model


def check_model_format(weights_path):
    """
    检查模型权重文件的格式
    
    Args:
        weights_path: 权重文件路径
    
    Returns:
        格式信息字符串
    """
    try:
        ckpt = torch.load(weights_path, map_location='cpu')
        
        info = []
        info.append(f"文件: {Path(weights_path).name}")
        info.append(f"键: {list(ckpt.keys())}")
        
        if 'model' in ckpt:
            model_type = type(ckpt['model']).__name__
            info.append(f"model类型: {model_type}")
            
            if hasattr(ckpt['model'], 'state_dict'):
                info.append("model格式: 模型对象")
            else:
                info.append("model格式: OrderedDict")
        
        if 'ema' in ckpt:
            ema_type = type(ckpt['ema']).__name__ if ckpt['ema'] is not None else "None"
            info.append(f"ema类型: {ema_type}")
        
        return "\n".join(info)
        
    except Exception as e:
        return f"检查失败: {e}"


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='检查模型权重格式')
    parser.add_argument('--weights', type=str, required=True, help='权重文件路径')
    
    args = parser.parse_args()
    
    print("模型权重格式检查:")
    print("=" * 50)
    print(check_model_format(args.weights))
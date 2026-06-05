#!/usr/bin/env python3
"""
多模态检测脚本
支持RGB+热红外的多模态检测
"""

import argparse
import torch
import cv2
import numpy as np
from pathlib import Path
import yaml
from tqdm import tqdm

from models.multimodal_yolo import create_multimodal_model
from utils.general import non_max_suppression, scale_coords, xyxy2xywh
from utils.torch_utils import select_device


def load_multimodal_model(weights, device, cfg='models/yolov5s.yaml'):
    """加载多模态模型"""
    # 加载checkpoint
    ckpt = torch.load(weights, map_location=device)
    
    # 创建模型
    model = create_multimodal_model(
        cfg=cfg,
        ch_rgb=3,
        ch_modal=1,
        nc=1,  # KAIST数据集只有行人一个类别
        fusion_type='attention',
        fusion_layers=[2, 4]
    )
    
    # 加载权重 - 处理不同的权重格式
    if 'model' in ckpt:
        model_weights = ckpt['model']
    elif 'ema' in ckpt and ckpt['ema'] is not None:
        model_weights = ckpt['ema']
    else:
        model_weights = ckpt
    
    # 检查是否是OrderedDict格式
    if isinstance(model_weights, dict) and not hasattr(model_weights, 'state_dict'):
        # 直接是state_dict格式
        model.load_state_dict(model_weights, strict=False)
    else:
        # 是模型对象格式
        if hasattr(model_weights, 'state_dict'):
            model.load_state_dict(model_weights.state_dict(), strict=False)
        else:
            model.load_state_dict(model_weights, strict=False)
    
    # 确保模型在正确设备上并设置为float32
    model = model.to(device).float().eval()
    
    return model


def preprocess_image(img_path, thermal_path, img_size=640):
    """预处理RGB和热红外图像"""
    # 读取RGB图像
    rgb_img = cv2.imread(str(img_path))
    if rgb_img is None:
        return None, None, None, None
    
    # 读取热红外图像
    thermal_img = cv2.imread(str(thermal_path), cv2.IMREAD_GRAYSCALE)
    if thermal_img is None:
        return None, None, None, None
    
    # 获取原始尺寸
    h0, w0 = rgb_img.shape[:2]
    
    # 计算缩放比例
    r = img_size / max(h0, w0)
    if r != 1:
        new_w, new_h = int(w0 * r), int(h0 * r)
        rgb_img = cv2.resize(rgb_img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        thermal_img = cv2.resize(thermal_img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    else:
        new_w, new_h = w0, h0
    
    # 填充到正方形
    dw, dh = img_size - new_w, img_size - new_h
    dw /= 2
    dh /= 2
    
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    
    rgb_img = cv2.copyMakeBorder(rgb_img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    thermal_img = cv2.copyMakeBorder(thermal_img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=114)
    
    # 转换为tensor
    rgb_img = rgb_img.transpose((2, 0, 1))[::-1]  # HWC to CHW, BGR to RGB
    rgb_img = np.ascontiguousarray(rgb_img)
    rgb_img = torch.from_numpy(rgb_img).float() / 255.0
    
    thermal_img = np.ascontiguousarray(thermal_img)
    thermal_img = torch.from_numpy(thermal_img).float() / 255.0
    thermal_img = thermal_img.unsqueeze(0)  # 添加通道维度
    
    return rgb_img, thermal_img, (h0, w0), (new_h, new_w)


def detect_multimodal(model, rgb_img, thermal_img, device, conf_thres=0.25, iou_thres=0.45):
    """多模态检测"""
    # 添加batch维度
    rgb_img = rgb_img.unsqueeze(0).to(device)
    thermal_img = thermal_img.unsqueeze(0).to(device)
    
    # 推理
    with torch.no_grad():
        pred = model([rgb_img, thermal_img])
        
        # 处理模型输出格式 - 推理时返回(predictions, raw_outputs)元组
        if isinstance(pred, (list, tuple)):
            pred = pred[0]  # 取预测结果，忽略原始输出
        
        # NMS
        pred = non_max_suppression(pred, conf_thres, iou_thres, classes=None, agnostic=False)
    
    return pred[0]  # 返回第一个batch的结果


def save_detection_results(detections, img_shape, save_path, conf_thres=0.25):
    """保存检测结果为YOLO格式"""
    if detections is None or len(detections) == 0:
        # 创建空文件
        with open(save_path, 'w') as f:
            pass
        return
    
    h, w = img_shape
    
    with open(save_path, 'w') as f:
        for *xyxy, conf, cls in detections:
            if conf >= conf_thres:
                # 转换为YOLO格式 (归一化的 x_center, y_center, width, height)
                xywh = xyxy2xywh(torch.tensor(xyxy).view(1, 4)).view(-1).tolist()
                xywh[0] /= w  # x_center
                xywh[1] /= h  # y_center
                xywh[2] /= w  # width
                xywh[3] /= h  # height
                
                # 写入文件: class x_center y_center width height confidence
                f.write(f"{int(cls)} {xywh[0]:.6f} {xywh[1]:.6f} {xywh[2]:.6f} {xywh[3]:.6f} {conf:.6f}\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', type=str, required=True, help='模型权重路径')
    parser.add_argument('--source', type=str, required=True, help='RGB图像目录')
    parser.add_argument('--thermal-source', type=str, required=True, help='热红外图像目录')
    parser.add_argument('--img-size', type=int, default=640, help='推理尺寸')
    parser.add_argument('--conf-thres', type=float, default=0.25, help='置信度阈值')
    parser.add_argument('--iou-thres', type=float, default=0.45, help='NMS IoU阈值')
    parser.add_argument('--device', default='', help='设备')
    parser.add_argument('--project', type=str, default='runs/detect', help='保存目录')
    parser.add_argument('--name', type=str, default='exp', help='实验名称')
    parser.add_argument('--exist-ok', action='store_true', help='覆盖现有结果')
    parser.add_argument('--save-txt', action='store_true', help='保存txt结果')
    parser.add_argument('--save-conf', action='store_true', help='保存置信度')
    
    args = parser.parse_args()
    
    # 设置设备
    device = select_device(args.device)
    
    # 创建保存目录
    save_dir = Path(args.project) / args.name
    if save_dir.exists() and not args.exist_ok:
        save_dir = Path(str(save_dir) + '_' + str(len(list(Path(args.project).glob(args.name + '*')))))
    
    save_dir.mkdir(parents=True, exist_ok=True)
    
    if args.save_txt:
        (save_dir / 'labels').mkdir(exist_ok=True)
    
    print(f"检测结果将保存到: {save_dir}")
    
    # 加载模型
    print(f"加载多模态模型: {args.weights}")
    model = load_multimodal_model(args.weights, device)
    
    # 获取图像列表
    rgb_dir = Path(args.source)
    thermal_dir = Path(args.thermal_source)
    
    rgb_images = sorted(rgb_dir.glob('*.jpg'))
    if not rgb_images:
        rgb_images = sorted(rgb_dir.glob('*.png'))
    
    print(f"找到 {len(rgb_images)} 张RGB图像")
    
    # 处理每张图像
    for rgb_path in tqdm(rgb_images, desc='检测中'):
        # 构建热红外图像路径
        thermal_path = thermal_dir / rgb_path.name
        
        if not thermal_path.exists():
            print(f"警告: 未找到对应的热红外图像: {thermal_path}")
            continue
        
        # 预处理
        rgb_img, thermal_img, orig_shape, resized_shape = preprocess_image(
            rgb_path, thermal_path, args.img_size
        )
        
        if rgb_img is None or thermal_img is None:
            continue
        
        # 检测
        detections = detect_multimodal(
            model, rgb_img, thermal_img, device, 
            args.conf_thres, args.iou_thres
        )
        
        # 缩放坐标回原始尺寸
        if detections is not None and len(detections):
            detections[:, :4] = scale_coords(
                (args.img_size, args.img_size), detections[:, :4], orig_shape
            ).round()
        
        # 保存结果
        if args.save_txt:
            txt_path = save_dir / 'labels' / f"{rgb_path.stem}.txt"
            save_detection_results(detections, orig_shape, txt_path, args.conf_thres)
    
    print(f"\n✅ 检测完成! 结果保存在: {save_dir}")


if __name__ == '__main__':
    main()
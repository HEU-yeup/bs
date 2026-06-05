#!/usr/bin/env python3
"""
诊断单模态检测失败的原因
"""

import torch
from pathlib import Path
import subprocess
import sys


def check_single_modal_weights():
    """检查单模态权重文件"""
    print("🔍 检查单模态权重文件...")
    
    weights = [
        'runs/kaist_unified_experiments/single_baseline/weights/best.pt',
        'runs/kaist_unified_experiments/single_kd/weights/best.pt'
    ]
    
    for weight_path in weights:
        print(f"\n📁 检查: {weight_path}")
        
        if not Path(weight_path).exists():
            print(f"❌ 文件不存在")
            continue
        
        try:
            # 尝试加载权重
            checkpoint = torch.load(weight_path, map_location='cpu')
            print(f"✅ 权重文件可以加载")
            
            # 检查内容
            if isinstance(checkpoint, dict):
                print(f"📊 权重文件内容:")
                for key in checkpoint.keys():
                    if key == 'model':
                        if hasattr(checkpoint[key], 'state_dict'):
                            print(f"   {key}: 模型对象 (有state_dict)")
                        else:
                            print(f"   {key}: {type(checkpoint[key])}")
                    elif isinstance(checkpoint[key], dict):
                        print(f"   {key}: dict with {len(checkpoint[key])} keys")
                    else:
                        print(f"   {key}: {type(checkpoint[key])}")
            
            # 尝试简单的检测测试
            print(f"🧪 测试检测功能...")
            test_detection(weight_path)
            
        except Exception as e:
            print(f"❌ 权重文件问题: {e}")


def test_detection(weight_path):
    """测试检测功能"""
    try:
        # 创建测试命令
        cmd = [
            'python', 'detect.py',
            '--weights', weight_path,
            '--source', 'dataset/images',
            '--img-size', '640',
            '--conf-thres', '0.01',  # 降低置信度阈值
            '--iou-thres', '0.45',
            '--save-txt',
            '--project', 'test_detection',
            '--name', 'test',
            '--exist-ok',
            '--max-det', '10'  # 限制检测数量，快速测试
        ]
        
        print(f"   执行命令: python detect.py --weights {Path(weight_path).name} ...")
        
        # 运行检测（限制时间）
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        
        if result.returncode == 0:
            print(f"   ✅ 检测脚本运行成功")
            
            # 检查输出
            test_labels = Path('test_detection/test/labels')
            if test_labels.exists():
                label_files = list(test_labels.glob('*.txt'))
                total_detections = 0
                
                for label_file in label_files[:10]:  # 只检查前10个文件
                    try:
                        with open(label_file, 'r') as f:
                            lines = f.readlines()
                        total_detections += len(lines)
                    except:
                        continue
                
                print(f"   📊 测试检测结果: {total_detections} 个检测")
                
                if total_detections == 0:
                    print(f"   ⚠️ 没有检测到任何目标，可能的原因:")
                    print(f"      - 置信度阈值过高")
                    print(f"      - 模型权重不匹配")
                    print(f"      - 输入数据问题")
                else:
                    print(f"   ✅ 检测功能正常")
            else:
                print(f"   ❌ 没有生成标签文件")
        else:
            print(f"   ❌ 检测脚本运行失败")
            print(f"   错误输出: {result.stderr}")
            
    except subprocess.TimeoutExpired:
        print(f"   ⏰ 检测测试超时")
    except Exception as e:
        print(f"   ❌ 检测测试失败: {e}")


def test_multimodal_detection():
    """测试多模态检测作为对比"""
    print(f"\n🔍 测试多模态检测（作为对比）...")
    
    weight_path = 'runs/kaist_unified_experiments/multimodal_baseline/weights/best.pt'
    
    if not Path(weight_path).exists():
        print(f"❌ 多模态权重文件不存在")
        return
    
    try:
        cmd = [
            'python', 'detect_multimodal.py',
            '--weights', weight_path,
            '--source', 'dataset/images',
            '--thermal-source', 'dataset/images_thermal',
            '--img-size', '640',
            '--conf-thres', '0.01',
            '--iou-thres', '0.45',
            '--save-txt',
            '--project', 'test_multimodal_detection',
            '--name', 'test',
            '--exist-ok'
        ]
        
        print(f"   执行多模态检测测试...")
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        
        if result.returncode == 0:
            print(f"   ✅ 多模态检测运行成功")
            
            # 检查输出
            test_labels = Path('test_multimodal_detection/test/labels')
            if test_labels.exists():
                label_files = list(test_labels.glob('*.txt'))
                total_detections = 0
                
                for label_file in label_files[:10]:
                    try:
                        with open(label_file, 'r') as f:
                            lines = f.readlines()
                        total_detections += len(lines)
                    except:
                        continue
                
                print(f"   📊 多模态检测结果: {total_detections} 个检测")
            else:
                print(f"   ❌ 多模态检测没有生成标签文件")
        else:
            print(f"   ❌ 多模态检测失败")
            print(f"   错误输出: {result.stderr}")
            
    except subprocess.TimeoutExpired:
        print(f"   ⏰ 多模态检测测试超时")
    except Exception as e:
        print(f"   ❌ 多模态检测测试失败: {e}")


def suggest_fixes():
    """建议修复方案"""
    print(f"\n💡 修复建议:")
    print("-" * 50)
    
    print(f"1. 检查单模态检测模型:")
    print(f"   - 重新训练单模态检测模型")
    print(f"   - 检查模型配置文件")
    print(f"   - 验证数据集路径")
    
    print(f"\n2. 调整检测参数:")
    print(f"   - 降低置信度阈值 (--conf-thres 0.01)")
    print(f"   - 检查类别数量设置")
    print(f"   - 验证anchor配置")
    
    print(f"\n3. 重新运行实验:")
    print(f"   - 修复单模态检测后重新运行轨迹预测")
    print(f"   - 使用相同的检测质量进行公平对比")
    
    print(f"\n4. 临时解决方案:")
    print(f"   - 使用多模态模型的RGB分支作为单模态基线")
    print(f"   - 或者只对比多模态方法之间的差异")


def main():
    print("🔬 单模态检测失败诊断")
    print("=" * 60)
    print("目标: 找出为什么单模态检测没有任何输出")
    print("=" * 60)
    
    # 检查权重文件
    check_single_modal_weights()
    
    # 测试多模态检测作为对比
    test_multimodal_detection()
    
    # 建议修复方案
    suggest_fixes()
    
    print(f"\n🎯 结论:")
    print("=" * 60)
    print("单模态检测模型存在严重问题，导致:")
    print("1. 无法生成有效的检测结果")
    print("2. 轨迹预测基于极少量数据或备用算法")
    print("3. 对比实验不公平")
    print("\n需要修复单模态检测模型后重新进行实验！")
    print("=" * 60)


if __name__ == '__main__':
    main()
#!/usr/bin/env python3
"""
测试模型加载脚本
验证所有检测模型是否能正常加载
"""

import torch
from pathlib import Path
import sys

# 添加项目根目录到Python路径
sys.path.append(str(Path(__file__).parent))

from utils.model_loader import check_model_format, load_yolo_model_safe, load_multimodal_model_safe


def test_model_loading():
    """测试所有模型的加载"""
    print("🧪 测试模型加载")
    print("=" * 60)
    
    # 模型配置
    experiments = {
        'single_baseline': {
            'name': '单模态基线',
            'weights': 'runs/kaist_unified_experiments/single_baseline/weights/best.pt',
            'multimodal': False
        },
        'single_kd': {
            'name': '单模态+知识蒸馏', 
            'weights': 'runs/kaist_unified_experiments/single_kd/weights/best.pt',
            'multimodal': False
        },
        'multimodal_baseline': {
            'name': '多模态基线',
            'weights': 'runs/kaist_unified_experiments/multimodal_baseline/weights/best.pt',
            'multimodal': True
        },
        'multimodal_kd4': {
            'name': '渐进式多模态蒸馏',
            'weights': 'runs/kaist_unified_experiments/multimodal_kd4/weights/best.pt',
            'multimodal': True
        }
    }
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    print()
    
    success_count = 0
    total_count = len(experiments)
    
    for exp_name, exp_info in experiments.items():
        print(f"测试 {exp_info['name']} ({exp_name})")
        print("-" * 40)
        
        weights_path = Path(exp_info['weights'])
        
        # 1. 检查文件是否存在
        if not weights_path.exists():
            print(f"❌ 权重文件不存在: {weights_path}")
            continue
        
        # 2. 检查文件格式
        try:
            format_info = check_model_format(weights_path)
            print(f"📄 格式信息:")
            for line in format_info.split('\n'):
                print(f"   {line}")
        except Exception as e:
            print(f"⚠️ 格式检查失败: {e}")
        
        # 3. 尝试加载模型
        try:
            if exp_info['multimodal']:
                print("🔄 加载多模态模型...")
                model = load_multimodal_model_safe(weights_path, device)
            else:
                print("🔄 加载单模态模型...")
                model = load_yolo_model_safe(weights_path, device)
            
            print(f"✅ 模型加载成功")
            print(f"   模型类型: {type(model).__name__}")
            print(f"   参数数量: {sum(p.numel() for p in model.parameters()):,}")
            
            # 跳过推理测试，只测试加载
            print("   ⏭️ 跳过推理测试（避免复杂性）")
            
            success_count += 1
            
        except Exception as e:
            print(f"❌ 模型加载失败: {e}")
            import traceback
            traceback.print_exc()
        
        print()
    
    # 总结
    print("=" * 60)
    print(f"测试结果: {success_count}/{total_count} 个模型加载成功")
    
    if success_count == total_count:
        print("🎉 所有模型加载测试通过！可以运行轨迹预测分析")
        return True
    else:
        print("⚠️ 部分模型加载失败，请检查权重文件")
        return False


def test_detection_scripts():
    """测试检测脚本是否存在"""
    print("\n🔧 检测脚本测试")
    print("=" * 60)
    
    scripts = [
        'detect.py',
        'detect_multimodal.py',
        'generate_trajectory_data.py',
        'trajectory_prediction/train.py',
        'trajectory_prediction/evaluate.py'
    ]
    
    missing_scripts = []
    for script in scripts:
        if Path(script).exists():
            print(f"✅ {script}")
        else:
            print(f"❌ {script}")
            missing_scripts.append(script)
    
    if missing_scripts:
        print(f"\n⚠️ 缺少 {len(missing_scripts)} 个脚本")
        return False
    else:
        print("\n🎉 所有必要脚本都存在")
        return True


def main():
    print("🚀 轨迹预测分析 - 模型加载测试")
    print("=" * 60)
    
    # 测试模型加载
    model_test_passed = test_model_loading()
    
    # 测试脚本存在性
    script_test_passed = test_detection_scripts()
    
    print("\n" + "=" * 60)
    if model_test_passed and script_test_passed:
        print("✅ 所有测试通过！可以运行完整的轨迹预测分析")
        print("\n下一步:")
        print("python run_complete_trajectory_analysis.py")
    else:
        print("❌ 测试失败，请修复问题后重试")
        
        if not model_test_passed:
            print("\n模型问题解决方案:")
            print("1. 检查模型权重文件路径是否正确")
            print("2. 确保模型训练已完成")
            print("3. 检查模型保存格式")
        
        if not script_test_passed:
            print("\n脚本问题解决方案:")
            print("1. 确保所有必要文件已上传")
            print("2. 检查文件路径和名称")


if __name__ == '__main__':
    main()
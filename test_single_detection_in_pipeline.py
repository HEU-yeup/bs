#!/usr/bin/env python3
"""
测试单模态检测在轨迹分析流程中的表现
"""

import subprocess
from pathlib import Path
import sys


def test_single_detection_with_progress():
    """测试detect_with_progress.py"""
    print("🧪 测试 detect_with_progress.py...")
    
    weight_path = 'runs/kaist_unified_experiments/single_baseline/weights/best.pt'
    
    if not Path(weight_path).exists():
        print(f"❌ 权重文件不存在: {weight_path}")
        return False
    
    cmd = [
        'python', 'detect_with_progress.py',
        '--weights', weight_path,
        '--source', 'dataset/images',
        '--img-size', '640',
        '--conf-thres', '0.25',
        '--iou-thres', '0.45',
        '--save-txt',
        '--project', 'test_pipeline_detection',
        '--name', 'single_test',
        '--exist-ok'
    ]
    
    try:
        print("🚀 运行detect_with_progress.py...")
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        
        print(f"返回码: {result.returncode}")
        if result.stdout:
            print("标准输出:")
            print(result.stdout)
        if result.stderr:
            print("错误输出:")
            print(result.stderr)
        
        # 检查结果
        labels_dir = Path('test_pipeline_detection/single_test/labels')
        if labels_dir.exists():
            label_files = list(labels_dir.glob('*.txt'))
            print(f"✅ 生成了 {len(label_files)} 个标签文件")
            
            # 统计检测数量
            total_detections = 0
            for label_file in label_files[:10]:  # 检查前10个文件
                try:
                    with open(label_file, 'r') as f:
                        lines = f.readlines()
                    total_detections += len(lines)
                except:
                    continue
            
            print(f"📊 前10个文件中的检测数量: {total_detections}")
            return True
        else:
            print("❌ 没有生成标签文件")
            return False
            
    except subprocess.TimeoutExpired:
        print("⏰ 检测超时")
        return False
    except Exception as e:
        print(f"❌ 检测失败: {e}")
        return False


def test_standard_detect():
    """测试标准detect.py作为对比"""
    print("\n🧪 测试标准 detect.py 作为对比...")
    
    weight_path = 'runs/kaist_unified_experiments/single_baseline/weights/best.pt'
    
    cmd = [
        'python', 'detect.py',
        '--weights', weight_path,
        '--source', 'dataset/images',
        '--img-size', '640',
        '--conf-thres', '0.25',
        '--iou-thres', '0.45',
        '--save-txt',
        '--project', 'test_standard_detection',
        '--name', 'single_test',
        '--exist-ok'
    ]
    
    try:
        print("🚀 运行标准detect.py...")
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        
        print(f"返回码: {result.returncode}")
        
        # 检查结果
        labels_dir = Path('test_standard_detection/single_test/labels')
        if labels_dir.exists():
            label_files = list(labels_dir.glob('*.txt'))
            print(f"✅ 标准检测生成了 {len(label_files)} 个标签文件")
            
            # 统计检测数量
            total_detections = 0
            for label_file in label_files[:10]:
                try:
                    with open(label_file, 'r') as f:
                        lines = f.readlines()
                    total_detections += len(lines)
                except:
                    continue
            
            print(f"📊 前10个文件中的检测数量: {total_detections}")
            return True
        else:
            print("❌ 标准检测没有生成标签文件")
            return False
            
    except subprocess.TimeoutExpired:
        print("⏰ 标准检测超时")
        return False
    except Exception as e:
        print(f"❌ 标准检测失败: {e}")
        return False


def compare_detection_results():
    """比较两种检测方式的结果"""
    print("\n📊 比较检测结果...")
    
    pipeline_labels = Path('test_pipeline_detection/single_test/labels')
    standard_labels = Path('test_standard_detection/single_test/labels')
    
    if pipeline_labels.exists() and standard_labels.exists():
        pipeline_files = list(pipeline_labels.glob('*.txt'))
        standard_files = list(standard_labels.glob('*.txt'))
        
        print(f"Pipeline检测文件数: {len(pipeline_files)}")
        print(f"标准检测文件数: {len(standard_files)}")
        
        # 比较几个文件的内容
        common_files = set(f.name for f in pipeline_files) & set(f.name for f in standard_files)
        print(f"共同文件数: {len(common_files)}")
        
        if common_files:
            sample_file = list(common_files)[0]
            
            with open(pipeline_labels / sample_file, 'r') as f:
                pipeline_content = f.readlines()
            
            with open(standard_labels / sample_file, 'r') as f:
                standard_content = f.readlines()
            
            print(f"\n样本文件 {sample_file}:")
            print(f"Pipeline检测数: {len(pipeline_content)}")
            print(f"标准检测数: {len(standard_content)}")
            
            if len(pipeline_content) != len(standard_content):
                print("⚠️ 检测结果不一致！")
            else:
                print("✅ 检测结果一致")


def main():
    print("🔬 测试单模态检测在轨迹分析流程中的表现")
    print("=" * 60)
    
    # 测试detect_with_progress.py
    pipeline_success = test_single_detection_with_progress()
    
    # 测试标准detect.py
    standard_success = test_standard_detect()
    
    # 比较结果
    if pipeline_success and standard_success:
        compare_detection_results()
    
    print("\n🎯 结论:")
    print("=" * 60)
    if pipeline_success:
        print("✅ detect_with_progress.py 工作正常")
    else:
        print("❌ detect_with_progress.py 存在问题")
    
    if standard_success:
        print("✅ 标准detect.py 工作正常")
    else:
        print("❌ 标准detect.py 存在问题")
    
    if not pipeline_success and standard_success:
        print("\n💡 建议: 修改轨迹分析流程使用标准detect.py而不是detect_with_progress.py")


if __name__ == '__main__':
    main()
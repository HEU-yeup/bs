#!/usr/bin/env python3
"""
统一实验运行脚本 - 包含渐进式蒸馏
按顺序运行5个对比实验，确保公平对比
"""

import subprocess
import time
import sys
from pathlib import Path

def run_experiment(exp_name, description):
    """运行单个实验"""
    print("="*80)
    print(f"开始实验: {exp_name}")
    print(f"描述: {description}")
    print("="*80)
    
    cmd = f"python train_kaist.py --experiment {exp_name}"
    
    try:
        result = subprocess.run(cmd, shell=True, check=True)
        print(f"✅ 实验 {exp_name} 完成")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ 实验 {exp_name} 失败: {e}")
        return False

def main():
    """运行所有统一实验 - 自动连续执行"""
    
    print("🎯 开始统一实验 - 自动连续执行模式")
    print("📊 将按顺序运行5个实验，包含新的渐进式蒸馏")
    print("⏱️  预计总耗时: 约10-15小时")
    print("="*80)
    
    experiments = [
        ("exp1_single_baseline", "单模态RGB基线"),
        ("exp3_multimodal_baseline", "多模态RGB+热红外基线"),
        ("exp2_single_kd", "剪枝v5s + 完整v5s教师蒸馏"),
        ("exp4_multimodal_kd_improved", "多模态v5s + 多模态v5s教师蒸馏"),
        ("exp5_progressive_kd", "渐进式多模态蒸馏 (多模态基线→单模态教师微调)")
    ]
    
    results = {}
    
    for exp_name, description in experiments:
        print(f"\n🚀 自动开始实验: {exp_name}")
        print(f"📝 描述: {description}")
        
        start_time = time.time()
        success = run_experiment(exp_name, description)
        end_time = time.time()
        
        results[exp_name] = {
            'success': success,
            'duration': end_time - start_time,
            'description': description
        }
        
        if not success:
            print(f"❌ 实验 {exp_name} 失败，自动跳过继续下一个实验")
            continue
        
        print(f"✅ 实验 {exp_name} 完成，耗时 {end_time - start_time:.1f}秒")
    
    # 打印总结
    print("\n" + "="*80)
    print("实验总结")
    print("="*80)
    
    for exp_name, result in results.items():
        status = "✅ 成功" if result['success'] else "❌ 失败"
        duration = f"{result['duration']:.1f}秒"
        print(f"{exp_name}: {status} ({duration}) - {result['description']}")
    
    print("\n所有实验完成！")
    print("结果保存在: runs/kaist_unified_experiments/")
    
    print("\n📈 预期性能对比:")
    print("exp1 < exp3 (多模态优于单模态)")
    print("exp2 > exp1 (蒸馏提升单模态)")
    print("exp5 > exp3 (渐进式蒸馏提升多模态)")
    print("exp4 ≈ exp5 (两种多模态蒸馏策略对比)")

if __name__ == '__main__':
    main()
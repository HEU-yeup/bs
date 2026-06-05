#!/usr/bin/env python3
"""
运行所有4个对比实验
1. 单模态不蒸馏
2. 单模态蒸馏
3. 多模态不蒸馏
4. 多模态蒸馏
"""

import subprocess
import time
from datetime import datetime
from pathlib import Path


def run_experiment(name, command, description):
    """运行单个实验"""
    print("\n" + "="*80)
    print(f"实验: {name}")
    print(f"描述: {description}")
    print(f"命令: {command}")
    print("="*80)
    
    start_time = time.time()
    
    try:
        subprocess.run(command, shell=True, check=True)
        elapsed = time.time() - start_time
        print(f"\n✅ {name} 完成! 用时: {elapsed/3600:.2f}小时")
        return True, elapsed
    except subprocess.CalledProcessError as e:
        elapsed = time.time() - start_time
        print(f"\n❌ {name} 失败! 错误: {e}")
        return False, elapsed


def main():
    print("="*80)
    print("KAIST多模态行人检测 - 对比实验")
    print("="*80)
    print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("\n将运行4个实验:")
    print("1. 单模态RGB基线（不蒸馏）")
    print("2. 单模态RGB + 知识蒸馏")
    print("3. 多模态基线（不蒸馏）")
    print("4. 多模态 + 知识蒸馏")
    print("\n预计总时间: 约19小时")
    print("="*80)
    
    input("\n按Enter开始实验...")
    
    experiments = [
        {
            'name': '实验1: 单模态RGB基线',
            'command': 'python train_kaist.py --experiment experiment_1_rgb_baseline --epochs 100 --batch-size 8',
            'description': '单模态RGB，不使用蒸馏'
        },
        {
            'name': '实验2: 单模态RGB + 知识蒸馏',
            'command': 'python train_kaist.py --experiment experiment_2_rgb_kd --epochs 100 --batch-size 8',
            'description': '单模态RGB，使用知识蒸馏'
        },
        {
            'name': '实验3: 多模态基线',
            'command': 'python train_kaist.py --experiment experiment_3_multimodal_baseline --epochs 100 --batch-size 8',
            'description': '多模态(RGB+热红外)，不使用蒸馏'
        },
        {
            'name': '实验4: 多模态 + 知识蒸馏',
            'command': 'python train_kaist.py --experiment experiment_4_multimodal_kd --epochs 100 --batch-size 8',
            'description': '多模态(RGB+热红外)，使用知识蒸馏'
        }
    ]
    
    results = []
    total_start = time.time()
    
    for exp in experiments:
        success, elapsed = run_experiment(exp['name'], exp['command'], exp['description'])
        results.append({
            'name': exp['name'],
            'success': success,
            'time': elapsed
        })
    
    total_elapsed = time.time() - total_start
    
    # 打印总结
    print("\n" + "="*80)
    print("实验总结")
    print("="*80)
    print(f"总用时: {total_elapsed/3600:.2f}小时")
    print(f"完成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("\n实验结果:")
    
    for i, result in enumerate(results, 1):
        status = "✅ 成功" if result['success'] else "❌ 失败"
        print(f"{i}. {result['name']}: {status} ({result['time']/3600:.2f}小时)")
    
    print("\n结果保存在: runs/kaist_experiments/")
    print("="*80)


if __name__ == '__main__':
    main()

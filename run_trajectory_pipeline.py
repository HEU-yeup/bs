#!/usr/bin/env python3
"""
轨迹预测完整流程脚本
1. 从检测标注生成轨迹数据
2. 训练轨迹预测模型
3. 评估模型性能
"""

import subprocess
import sys
from pathlib import Path


def run_command(cmd, description):
    """运行命令"""
    print("\n" + "="*80)
    print(f"步骤: {description}")
    print("="*80)
    print(f"命令: {cmd}")
    print()
    
    result = subprocess.run(cmd, shell=True)
    
    if result.returncode != 0:
        print(f"\n❌ 失败: {description}")
        sys.exit(1)
    
    print(f"\n✅ 完成: {description}")


def main():
    print("="*80)
    print("轨迹预测完整流程")
    print("="*80)
    print("此脚本将执行以下步骤:")
    print("1. 从检测标注生成轨迹数据")
    print("2. 训练轨迹预测模型")
    print("3. 评估模型性能")
    print("="*80)
    
    # 检查必要文件
    required_files = [
        'dataset/labels',
        'dataset/images',
        'dataset/ImageSets/train.txt',
        'dataset/ImageSets/val.txt'
    ]
    
    for file_path in required_files:
        if not Path(file_path).exists():
            print(f"❌ 缺少必要文件/目录: {file_path}")
            sys.exit(1)
    
    print("\n✅ 必要文件检查通过")
    
    input("\n按Enter开始执行...")
    
    # 步骤1: 生成轨迹数据
    run_command(
        "python generate_trajectory_data.py",
        "生成轨迹数据"
    )
    
    # 步骤2: 训练轨迹预测模型
    run_command(
        "python trajectory_prediction/train.py "
        "--train-data dataset/trajectories/train "
        "--val-data dataset/trajectories/val "
        "--config configs/kaist_config.yaml "
        "--epochs 50 "
        "--batch-size 32",
        "训练轨迹预测模型"
    )
    
    # 步骤3: 评估模型
    run_command(
        "python trajectory_prediction/evaluate.py "
        "--test-data dataset/trajectories/val "
        "--weights runs/trajectory/best.pt "
        "--save-results",
        "评估模型性能"
    )
    
    print("\n" + "="*80)
    print("🎉 轨迹预测流程全部完成!")
    print("="*80)
    print("结果保存在:")
    print("  - 轨迹数据: dataset/trajectories/")
    print("  - 模型权重: runs/trajectory/best.pt")
    print("  - 评估结果: runs/trajectory/evaluation_results.txt")
    print("="*80)


if __name__ == '__main__':
    main()

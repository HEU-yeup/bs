#!/usr/bin/env python3
"""
项目清理脚本
删除不必要的文件，保留核心功能
"""

import os
import shutil
from pathlib import Path


def clean_project():
    """清理项目"""
    
    print("="*80)
    print("项目清理")
    print("="*80)
    
    # 要删除的文件列表
    files_to_remove = [
        'ceshi.py',  # 测试文件
        'check_installation.py',  # 安装检查
        'convert_to_multimodal.py',  # 旧的转换脚本
        'create_mock_thermal.py',  # 模拟数据
        'export.py',  # 导出功能（如不需要）
        'export_tensorboard_plots.py',  # 可选保留
        'fix_paths.py',  # 路径修复
        'gen_wts.py',  # wts生成
        'hubconf.py',  # hub配置
        'makeTXT.py',  # 已集成到数据处理
        'voc_label.py',  # VOC标注（KAIST不需要）
        'train.py',  # 使用train_unified.py替代
        'train_dil.py',  # 已集成到train_unified.py
        'val.py',  # 验证功能已集成
    ]
    
    # 要删除的文件夹列表（如果为空或不需要）
    folders_to_check = [
        'tools',  # 如果只保留核心功能
        'trackers',  # 如果不需要跟踪功能
    ]
    
    # 要保留的核心文件
    core_files = [
        'train_unified.py',  # 统一训练脚本
        'train_kaist.py',  # KAIST训练脚本
        'run_experiments.py',  # 实验管理
        'test_multimodal_kd.py',  # 测试脚本
        'detect.py',  # 检测脚本
        'requirements.txt',  # 依赖
        'requirements_trajectory.txt',  # 轨迹预测依赖
        'README_KAIST.md',  # KAIST文档
        'readme.md',  # 原始文档
    ]
    
    removed_count = 0
    
    # 删除不必要的文件
    print("\n删除不必要的文件:")
    for file in files_to_remove:
        file_path = Path(file)
        if file_path.exists():
            try:
                file_path.unlink()
                print(f"  ✅ 删除: {file}")
                removed_count += 1
            except Exception as e:
                print(f"  ❌ 删除失败: {file} - {e}")
        else:
            print(f"  ⚠️  不存在: {file}")
    
    # 清理__pycache__
    print("\n清理缓存文件:")
    for pycache in Path('.').rglob('__pycache__'):
        try:
            shutil.rmtree(pycache)
            print(f"  ✅ 删除: {pycache}")
            removed_count += 1
        except Exception as e:
            print(f"  ❌ 删除失败: {pycache} - {e}")
    
    # 清理.pyc文件
    for pyc in Path('.').rglob('*.pyc'):
        try:
            pyc.unlink()
            print(f"  ✅ 删除: {pyc}")
            removed_count += 1
        except Exception as e:
            print(f"  ❌ 删除失败: {pyc} - {e}")
    
    print(f"\n总计删除 {removed_count} 个文件/文件夹")
    
    # 显示保留的核心文件
    print("\n保留的核心文件:")
    for file in core_files:
        if Path(file).exists():
            print(f"  ✅ {file}")
        else:
            print(f"  ⚠️  {file} (不存在)")
    
    print("\n" + "="*80)
    print("清理完成!")
    print("="*80)
    
    # 显示项目结构建议
    print("\n推荐的项目结构:")
    print("""
    .
    ├── configs/                    # 配置文件
    │   ├── kaist_config.yaml      # KAIST配置
    │   └── experiment_config.yaml # 实验配置
    ├── data/                       # 数据配置
    │   └── kaist.yaml             # KAIST数据配置
    ├── data_processing/            # 数据处理
    │   └── kaist_converter.py     # KAIST转换
    ├── models/                     # 模型定义
    │   ├── yolo.py                # YOLO模型
    │   └── multimodal_yolo.py     # 多模态YOLO
    ├── trajectory_prediction/      # 轨迹预测
    │   ├── models/                # 预测模型
    │   ├── dataset.py             # 数据集
    │   └── train.py               # 训练
    ├── utils/                      # 工具函数
    ├── train_unified.py            # 统一训练
    ├── train_kaist.py              # KAIST训练
    ├── run_experiments.py          # 实验管理
    ├── detect.py                   # 检测
    └── README_KAIST.md             # 文档
    """)


if __name__ == '__main__':
    import sys
    
    print("\n⚠️  警告: 此脚本将删除一些文件!")
    print("建议先备份项目或使用git提交当前状态。")
    
    response = input("\n是否继续? (yes/no): ")
    
    if response.lower() in ['yes', 'y']:
        clean_project()
    else:
        print("已取消清理。")
        sys.exit(0)

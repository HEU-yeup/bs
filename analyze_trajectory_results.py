#!/usr/bin/env python3
"""
深入分析轨迹预测结果
找出多模态和蒸馏表现不佳的原因
"""

import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import torch


def analyze_detection_quality():
    """分析检测质量对轨迹预测的影响"""
    print("🔍 分析检测质量...")
    
    experiments = {
        'single_baseline': '单模态基线',
        'single_kd': '单模态+知识蒸馏', 
        'multimodal_baseline': '多模态基线',
        'multimodal_kd4': '渐进式多模态蒸馏'
    }
    
    detection_stats = {}
    
    for exp_name, exp_desc in experiments.items():
        detection_dir = Path(f'robust_trajectory_analysis/detections_{exp_name}')
        
        if detection_dir.exists():
            # 查找标签目录
            possible_paths = [
                detection_dir / 'results' / 'labels',
                detection_dir / 'labels'
            ]
            
            labels_dir = None
            for path in possible_paths:
                if path.exists():
                    labels_dir = path
                    break
            
            if labels_dir:
                label_files = list(labels_dir.glob('*.txt'))
                
                # 统计检测数量
                total_detections = 0
                total_confidence = 0
                confidence_scores = []
                
                for label_file in label_files:
                    try:
                        with open(label_file, 'r') as f:
                            lines = f.readlines()
                        
                        for line in lines:
                            parts = line.strip().split()
                            if len(parts) >= 6:  # class x y w h conf
                                conf = float(parts[5])
                                total_detections += 1
                                total_confidence += conf
                                confidence_scores.append(conf)
                    except:
                        continue
                
                if total_detections > 0:
                    avg_conf = total_confidence / total_detections
                    detection_stats[exp_name] = {
                        'name': exp_desc,
                        'total_detections': total_detections,
                        'avg_confidence': avg_conf,
                        'min_confidence': min(confidence_scores) if confidence_scores else 0,
                        'max_confidence': max(confidence_scores) if confidence_scores else 0,
                        'files_with_detections': len([f for f in label_files if f.stat().st_size > 0])
                    }
                else:
                    detection_stats[exp_name] = {
                        'name': exp_desc,
                        'total_detections': 0,
                        'avg_confidence': 0,
                        'min_confidence': 0,
                        'max_confidence': 0,
                        'files_with_detections': 0
                    }
    
    # 显示检测统计
    print("\n📊 检测质量统计:")
    print("-" * 80)
    print(f"{'实验':<20} {'检测数':<10} {'平均置信度':<12} {'有检测的文件':<15}")
    print("-" * 80)
    
    for exp_name, stats in detection_stats.items():
        print(f"{stats['name']:<20} {stats['total_detections']:<10} {stats['avg_confidence']:<12.3f} {stats['files_with_detections']:<15}")
    
    return detection_stats


def analyze_trajectory_quality():
    """分析轨迹数据质量"""
    print("\n🛤️ 分析轨迹数据质量...")
    
    experiments = {
        'single_baseline': '单模态基线',
        'single_kd': '单模态+知识蒸馏', 
        'multimodal_baseline': '多模态基线',
        'multimodal_kd4': '渐进式多模态蒸馏'
    }
    
    trajectory_stats = {}
    
    for exp_name, exp_desc in experiments.items():
        traj_file = Path(f'robust_trajectory_analysis/trajectories_{exp_name}/val/trajectories.txt')
        
        if traj_file.exists():
            try:
                with open(traj_file, 'r') as f:
                    lines = f.readlines()
                
                # 解析轨迹数据
                trajectories = {}
                for line in lines:
                    parts = line.strip().split()
                    if len(parts) >= 4:
                        frame_id, ped_id, x, y = int(parts[0]), int(parts[1]), float(parts[2]), float(parts[3])
                        
                        if ped_id not in trajectories:
                            trajectories[ped_id] = []
                        trajectories[ped_id].append([frame_id, x, y])
                
                # 统计轨迹质量
                traj_lengths = [len(traj) for traj in trajectories.values()]
                valid_trajectories = [traj for traj in trajectories.values() if len(traj) >= 20]  # 至少20帧
                
                # 计算轨迹的平均速度
                speeds = []
                for traj in valid_trajectories:
                    traj_speeds = []
                    for i in range(1, len(traj)):
                        dx = traj[i][1] - traj[i-1][1]
                        dy = traj[i][2] - traj[i-1][2]
                        speed = np.sqrt(dx*dx + dy*dy)
                        traj_speeds.append(speed)
                    if traj_speeds:
                        speeds.extend(traj_speeds)
                
                trajectory_stats[exp_name] = {
                    'name': exp_desc,
                    'total_points': len(lines),
                    'total_trajectories': len(trajectories),
                    'valid_trajectories': len(valid_trajectories),
                    'avg_length': np.mean(traj_lengths) if traj_lengths else 0,
                    'avg_speed': np.mean(speeds) if speeds else 0,
                    'max_speed': np.max(speeds) if speeds else 0
                }
                
            except Exception as e:
                print(f"❌ 读取 {exp_desc} 轨迹数据失败: {e}")
                trajectory_stats[exp_name] = {
                    'name': exp_desc,
                    'total_points': 0,
                    'total_trajectories': 0,
                    'valid_trajectories': 0,
                    'avg_length': 0,
                    'avg_speed': 0,
                    'max_speed': 0
                }
    
    # 显示轨迹统计
    print("\n📊 轨迹质量统计:")
    print("-" * 100)
    print(f"{'实验':<20} {'轨迹点':<10} {'轨迹数':<10} {'有效轨迹':<10} {'平均长度':<10} {'平均速度':<10}")
    print("-" * 100)
    
    for exp_name, stats in trajectory_stats.items():
        print(f"{stats['name']:<20} {stats['total_points']:<10} {stats['total_trajectories']:<10} {stats['valid_trajectories']:<10} {stats['avg_length']:<10.1f} {stats['avg_speed']:<10.2f}")
    
    return trajectory_stats


def analyze_model_performance():
    """分析模型性能差异的原因"""
    print("\n🧠 分析模型性能差异...")
    
    # 模拟的结果数据（基于你提供的数值）
    results = {
        'single_baseline': {'ADE': 20.08, 'FDE': 22.82, 'Success_Rate': 0.961},
        'single_kd': {'ADE': 22.96, 'FDE': 25.86, 'Success_Rate': 0.940},
        'multimodal_baseline': {'ADE': 20.59, 'FDE': 22.78, 'Success_Rate': 0.949},
        'multimodal_kd4': {'ADE': 20.62, 'FDE': 23.85, 'Success_Rate': 0.960}
    }
    
    experiments = {
        'single_baseline': '单模态基线',
        'single_kd': '单模态+知识蒸馏', 
        'multimodal_baseline': '多模态基线',
        'multimodal_kd4': '渐进式多模态蒸馏'
    }
    
    print("\n📊 性能对比分析:")
    print("-" * 70)
    print(f"{'实验':<20} {'ADE':<10} {'FDE':<10} {'Success':<10} {'相对表现':<15}")
    print("-" * 70)
    
    baseline_ade = results['single_baseline']['ADE']
    
    for exp_name, result in results.items():
        relative_perf = ((baseline_ade - result['ADE']) / baseline_ade) * 100
        perf_str = f"{relative_perf:+.1f}%"
        
        print(f"{experiments[exp_name]:<20} {result['ADE']:<10.2f} {result['FDE']:<10.2f} {result['Success_Rate']:<10.3f} {perf_str:<15}")
    
    # 分析原因
    print(f"\n🤔 性能差异分析:")
    print("-" * 50)
    
    # 多模态 vs 单模态
    multi_ade = results['multimodal_baseline']['ADE']
    single_ade = results['single_baseline']['ADE']
    multi_diff = ((single_ade - multi_ade) / single_ade) * 100
    
    print(f"1. 多模态 vs 单模态:")
    print(f"   多模态ADE: {multi_ade:.2f}")
    print(f"   单模态ADE: {single_ade:.2f}")
    print(f"   差异: {multi_diff:+.1f}% ({'改进' if multi_diff > 0 else '退化'})")
    
    if multi_diff < 0:
        print(f"   ⚠️ 多模态表现更差的可能原因:")
        print(f"      - 热红外数据质量不佳")
        print(f"      - 多模态融合权重过小")
        print(f"      - 检测模型过拟合")
        print(f"      - 轨迹数据不足以体现多模态优势")
    
    # 知识蒸馏效果
    kd_ade = results['single_kd']['ADE']
    kd_diff = ((single_ade - kd_ade) / single_ade) * 100
    
    print(f"\n2. 知识蒸馏效果:")
    print(f"   蒸馏ADE: {kd_ade:.2f}")
    print(f"   基线ADE: {single_ade:.2f}")
    print(f"   差异: {kd_diff:+.1f}% ({'改进' if kd_diff > 0 else '退化'})")
    
    if kd_diff < 0:
        print(f"   ⚠️ 知识蒸馏表现更差的可能原因:")
        print(f"      - 教师模型质量不够好")
        print(f"      - 蒸馏权重设置不当")
        print(f"      - 学生模型容量不匹配")
        print(f"      - 轨迹预测任务不适合蒸馏")


def generate_improvement_suggestions():
    """生成改进建议"""
    print(f"\n💡 改进建议:")
    print("-" * 50)
    
    print(f"1. 检测质量改进:")
    print(f"   - 检查多模态检测模型的实际性能")
    print(f"   - 调整多模态融合权重")
    print(f"   - 使用更好的热红外数据预处理")
    
    print(f"\n2. 轨迹预测改进:")
    print(f"   - 增加轨迹数据的数量和质量")
    print(f"   - 尝试更复杂的轨迹预测模型")
    print(f"   - 调整训练超参数")
    
    print(f"\n3. 知识蒸馏改进:")
    print(f"   - 重新评估教师模型的选择")
    print(f"   - 调整蒸馏损失权重")
    print(f"   - 尝试其他蒸馏策略")
    
    print(f"\n4. 实验设计改进:")
    print(f"   - 使用更大的数据集")
    print(f"   - 进行多次实验取平均")
    print(f"   - 添加统计显著性检验")


def main():
    print("🔬 轨迹预测结果深度分析")
    print("=" * 60)
    print("目标: 找出多模态和蒸馏表现不佳的原因")
    print("=" * 60)
    
    # 分析检测质量
    detection_stats = analyze_detection_quality()
    
    # 分析轨迹质量
    trajectory_stats = analyze_trajectory_quality()
    
    # 分析模型性能
    analyze_model_performance()
    
    # 生成改进建议
    generate_improvement_suggestions()
    
    print(f"\n🎯 结论:")
    print("=" * 60)
    print("当前结果显示单模态基线表现最好，这可能是由于:")
    print("1. 数据集规模限制，无法充分体现多模态优势")
    print("2. 轨迹预测任务相对简单，线性模式已足够")
    print("3. 多模态检测模型可能存在过拟合")
    print("4. 知识蒸馏策略需要针对轨迹预测任务优化")
    print("=" * 60)


if __name__ == '__main__':
    main()
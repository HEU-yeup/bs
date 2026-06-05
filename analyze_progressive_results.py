#!/usr/bin/env python3
"""
分析渐进式蒸馏实验结果
对比5个实验的性能，重点分析多模态蒸馏的改进效果
"""

import os
import json
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np

def load_experiment_results():
    """加载所有实验结果"""
    results_dir = Path('runs/kaist_unified_experiments')
    experiments = {
        'exp1_single_baseline': '单模态基线',
        'exp2_single_kd': '单模态+蒸馏', 
        'exp3_multimodal_baseline': '多模态基线',
        'exp4_multimodal_kd_improved': '多模态+多模态教师',
        'exp5_progressive_kd': '渐进式多模态蒸馏'
    }
    
    results = {}
    
    for exp_name, exp_desc in experiments.items():
        exp_dir = results_dir / exp_name
        
        if not exp_dir.exists():
            print(f"⚠️ 实验目录不存在: {exp_dir}")
            continue
            
        # 查找results.txt或其他结果文件
        result_files = list(exp_dir.glob('**/results.txt'))
        if not result_files:
            result_files = list(exp_dir.glob('**/results.json'))
        
        if result_files:
            try:
                # 尝试解析结果文件
                with open(result_files[0], 'r') as f:
                    if result_files[0].suffix == '.json':
                        data = json.load(f)
                    else:
                        # 解析txt格式的结果
                        lines = f.readlines()
                        # 这里需要根据实际的结果格式来解析
                        data = parse_results_txt(lines)
                
                results[exp_name] = {
                    'name': exp_desc,
                    'data': data
                }
            except Exception as e:
                print(f"⚠️ 无法解析 {exp_name} 的结果: {e}")
        else:
            print(f"⚠️ 未找到 {exp_name} 的结果文件")
    
    return results

def parse_results_txt(lines):
    """解析txt格式的结果文件"""
    # 这是一个示例解析函数，需要根据实际格式调整
    results = {}
    for line in lines:
        if 'mAP@0.5' in line:
            # 提取mAP@0.5值
            parts = line.split()
            for i, part in enumerate(parts):
                if 'mAP@0.5' in part and i+1 < len(parts):
                    try:
                        results['map50'] = float(parts[i+1])
                    except:
                        pass
        elif 'mAP@0.5:0.95' in line:
            # 提取mAP@0.5:0.95值
            parts = line.split()
            for i, part in enumerate(parts):
                if 'mAP@0.5:0.95' in part and i+1 < len(parts):
                    try:
                        results['map'] = float(parts[i+1])
                    except:
                        pass
    return results

def analyze_progressive_improvement():
    """分析渐进式蒸馏的改进效果"""
    results = load_experiment_results()
    
    if not results:
        print("❌ 未找到实验结果，请确保实验已完成")
        return
    
    print("📊 实验结果分析")
    print("=" * 80)
    
    # 创建结果表格
    data = []
    for exp_name, exp_info in results.items():
        exp_data = exp_info['data']
        data.append({
            'Experiment': exp_info['name'],
            'mAP@0.5': exp_data.get('map50', 0.0),
            'mAP@0.5:0.95': exp_data.get('map', 0.0)
        })
    
    df = pd.DataFrame(data)
    print(df.to_string(index=False))
    
    # 分析改进效果
    print("\n📈 性能改进分析")
    print("=" * 80)
    
    if 'exp3_multimodal_baseline' in results and 'exp5_progressive_kd' in results:
        baseline_map50 = results['exp3_multimodal_baseline']['data'].get('map50', 0)
        progressive_map50 = results['exp5_progressive_kd']['data'].get('map50', 0)
        
        if baseline_map50 > 0 and progressive_map50 > 0:
            improvement = ((progressive_map50 - baseline_map50) / baseline_map50) * 100
            print(f"渐进式蒸馏 vs 多模态基线:")
            print(f"  mAP@0.5: {baseline_map50:.3f} → {progressive_map50:.3f}")
            print(f"  改进幅度: {improvement:+.2f}%")
            
            if improvement > 0:
                print("✅ 渐进式蒸馏成功提升了多模态性能！")
            else:
                print("❌ 渐进式蒸馏未能提升性能，需要调整策略")
    
    # 对比所有蒸馏方法
    print("\n🔬 蒸馏方法对比")
    print("=" * 80)
    
    distillation_exps = {
        'exp2_single_kd': '单模态蒸馏',
        'exp4_multimodal_kd_improved': '多模态教师蒸馏', 
        'exp5_progressive_kd': '渐进式蒸馏'
    }
    
    for exp_name, exp_desc in distillation_exps.items():
        if exp_name in results:
            map50 = results[exp_name]['data'].get('map50', 0)
            print(f"{exp_desc}: mAP@0.5 = {map50:.3f}")

def generate_comparison_plot():
    """生成对比图表"""
    results = load_experiment_results()
    
    if len(results) < 3:
        print("⚠️ 结果数量不足，跳过图表生成")
        return
    
    # 提取数据
    names = []
    map50_values = []
    map_values = []
    
    for exp_name, exp_info in results.items():
        names.append(exp_info['name'])
        map50_values.append(exp_info['data'].get('map50', 0))
        map_values.append(exp_info['data'].get('map', 0))
    
    # 创建对比图
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # mAP@0.5对比
    bars1 = ax1.bar(names, map50_values, color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd'])
    ax1.set_title('mAP@0.5 Comparison')
    ax1.set_ylabel('mAP@0.5')
    ax1.tick_params(axis='x', rotation=45)
    
    # 添加数值标签
    for bar, value in zip(bars1, map50_values):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                f'{value:.3f}', ha='center', va='bottom')
    
    # mAP@0.5:0.95对比
    bars2 = ax2.bar(names, map_values, color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd'])
    ax2.set_title('mAP@0.5:0.95 Comparison')
    ax2.set_ylabel('mAP@0.5:0.95')
    ax2.tick_params(axis='x', rotation=45)
    
    # 添加数值标签
    for bar, value in zip(bars2, map_values):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                f'{value:.3f}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig('experiment_comparison.png', dpi=300, bbox_inches='tight')
    print("📊 对比图表已保存: experiment_comparison.png")

def main():
    """主函数"""
    print("🔬 渐进式蒸馏实验结果分析")
    print("=" * 80)
    
    # 分析结果
    analyze_progressive_improvement()
    
    # 生成图表
    try:
        generate_comparison_plot()
    except Exception as e:
        print(f"⚠️ 图表生成失败: {e}")
    
    print("\n💡 论文写作建议:")
    print("=" * 80)
    print("1. 强调渐进式蒸馏的创新性：从多模态基线开始微调")
    print("2. 对比传统蒸馏方法的局限性：单模态教师无法指导多模态学生")
    print("3. 分析不同蒸馏策略的适用场景和性能差异")
    print("4. 讨论多模态融合与知识蒸馏的协同效应")

if __name__ == '__main__':
    main()
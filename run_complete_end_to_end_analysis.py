#!/usr/bin/env python3
"""
完整的端到端轨迹预测分析
从检测开始，到轨迹生成，再到轨迹预测，全程带进度条
"""

import subprocess
import time
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import json
from tqdm import tqdm
import sys


class CompleteEndToEndAnalysis:
    def __init__(self):
        self.project_root = Path.cwd()
        self.experiments = {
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
        
        self.output_dir = Path('complete_trajectory_analysis')
        self.output_dir.mkdir(exist_ok=True)
        
        # 轨迹预测配置
        self.trajectory_config = {
            'model_type': 'simple',
            'epochs': 50,
            'batch_size': 64,
            'hidden_size': 64,
            'lr': 0.001,
            'obs_len': 8,
            'pred_len': 12
        }
    
    def print_step_header(self, title, step, total_steps):
        """打印步骤标题"""
        print(f"\n{'='*80}")
        print(f"步骤 {step}/{total_steps}: {title}")
        print(f"{'='*80}")
    
    def check_model_weights(self):
        """检查训练好的模型权重是否存在"""
        self.print_step_header("检查模型权重", 1, 5)
        
        available_experiments = {}
        
        with tqdm(self.experiments.items(), desc="🔍 检查模型", unit="模型") as pbar:
            for exp_name, exp_info in pbar:
                pbar.set_postfix_str(f"检查 {exp_info['name']}")
                
                weights_path = Path(exp_info['weights'])
                if weights_path.exists():
                    available_experiments[exp_name] = exp_info
                    tqdm.write(f"✅ {exp_info['name']}: {weights_path}")
                else:
                    tqdm.write(f"❌ {exp_info['name']}: 权重文件不存在 - {weights_path}")
                
                time.sleep(0.1)
        
        if not available_experiments:
            print("\n❌ 没有可用的模型权重！请先运行训练实验")
            return None
        
        print(f"\n✅ 模型检查完成: 找到 {len(available_experiments)} 个可用模型")
        return available_experiments
    
    def run_detection(self, exp_name, exp_info, current_exp, total_exps):
        """运行检测"""
        print(f"\n🔍 [{current_exp}/{total_exps}] 运行检测: {exp_info['name']}")
        
        # 创建检测结果目录
        detection_dir = self.output_dir / f'detections_{exp_name}'
        detection_dir.mkdir(exist_ok=True)
        
        # 构建检测命令
        if exp_info['multimodal']:
            cmd = [
                'python', 'detect_multimodal.py',
                '--weights', exp_info['weights'],
                '--source', 'dataset/images',
                '--thermal-source', 'dataset/images_thermal',
                '--img-size', '640',
                '--conf-thres', '0.25',
                '--iou-thres', '0.45',
                '--save-txt',
                '--save-conf',
                '--project', str(detection_dir),
                '--name', 'results',
                '--exist-ok'
            ]
            script_name = 'detect_multimodal.py'
        else:
            cmd = [
                'python', 'detect_with_progress.py',
                '--weights', exp_info['weights'],
                '--source', 'dataset/images',
                '--img-size', '640',
                '--conf-thres', '0.25',
                '--iou-thres', '0.45',
                '--save-txt',
                '--save-conf',
                '--project', str(detection_dir),
                '--name', 'results',
                '--exist-ok'
            ]
            script_name = 'detect_with_progress.py'
        
        try:
            print(f"📋 执行命令: python {script_name}")
            print(f"⏱️ 预计检测时间: ~10-15分钟")
            
            # 创建检测进度条
            with tqdm(total=100, desc="🔍 检测进度", unit="%",
                     bar_format="{l_bar}{bar}| {n:.1f}% [{elapsed}<{remaining}]") as detect_pbar:
                
                start_time = time.time()
                
                # 启动检测进程
                process = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    universal_newlines=True,
                    bufsize=1
                )
                
                current_progress = 0
                progress_keywords = {
                    '加载模型': 10,
                    '开始检测': 20,
                    'image': 30,  # 检测过程中的图像处理
                    'Done': 90,
                    'Results saved': 100
                }
                
                # 实时监控检测输出
                while True:
                    output = process.stdout.readline()
                    if output == '' and process.poll() is not None:
                        break
                    
                    if output:
                        line = output.strip()
                        
                        # 更新进度
                        for keyword, progress in progress_keywords.items():
                            if keyword in line and progress > current_progress:
                                current_progress = progress
                                detect_pbar.n = progress
                                detect_pbar.set_postfix_str(keyword)
                                detect_pbar.refresh()
                                break
                        
                        # 显示重要信息
                        if any(keyword in line.lower() for keyword in ['speed', 'results', 'saved', 'done']):
                            tqdm.write(f"   📊 {line}")
                
                # 确保进度条完成
                detect_pbar.n = 100
                detect_pbar.set_postfix_str("检测完成")
                detect_pbar.refresh()
            
            end_time = time.time()
            duration = end_time - start_time
            print(f"✅ {exp_info['name']} 检测完成 (耗时: {duration/60:.1f}分钟)")
            
            # 查找标签目录
            possible_label_paths = [
                detection_dir / 'results' / 'labels',
                detection_dir / 'labels',
                detection_dir / 'exp' / 'labels'
            ]
            
            labels_dir = None
            for path in possible_label_paths:
                if path.exists():
                    labels_dir = path
                    break
            
            if labels_dir and labels_dir.exists():
                label_files = list(labels_dir.glob('*.txt'))
                print(f"📊 生成了 {len(label_files)} 个标签文件")
                return labels_dir
            else:
                print(f"⚠️ 未找到标签目录")
                return None
                
        except Exception as e:
            print(f"❌ {exp_info['name']} 检测失败: {e}")
            return None
    
    def generate_trajectories(self, exp_name, exp_info, detection_labels_dir, current_exp, total_exps):
        """生成轨迹数据"""
        print(f"\n🛤️ [{current_exp}/{total_exps}] 生成轨迹数据: {exp_info['name']}")
        
        if not detection_labels_dir or not detection_labels_dir.exists():
            print(f"❌ 检测标签目录不存在")
            return None
        
        # 创建轨迹数据目录
        trajectory_dir = self.output_dir / f'trajectories_{exp_name}'
        
        # 运行轨迹生成
        cmd = [
            'python', 'generate_trajectory_data.py',
            '--labels-dir', str(detection_labels_dir),
            '--images-dir', 'dataset/images',
            '--val-list', 'dataset/ImageSets/val.txt',
            '--output-dir', str(trajectory_dir)
        ]
        
        try:
            print(f"📋 执行命令: python generate_trajectory_data.py")
            print(f"⏱️ 预计生成时间: ~2-3分钟")
            
            # 创建轨迹生成进度条
            with tqdm(total=100, desc="🛤️ 轨迹生成", unit="%",
                     bar_format="{l_bar}{bar}| {n:.1f}% [{elapsed}<{remaining}]") as traj_pbar:
                
                start_time = time.time()
                
                # 启动轨迹生成进程
                process = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    universal_newlines=True,
                    bufsize=1
                )
                
                current_progress = 0
                progress_keywords = {
                    '处理': 20,
                    '生成轨迹': 40,
                    '找到': 70,
                    '保存': 90,
                    '完成': 100
                }
                
                # 实时监控轨迹生成输出
                while True:
                    output = process.stdout.readline()
                    if output == '' and process.poll() is not None:
                        break
                    
                    if output:
                        line = output.strip()
                        
                        # 更新进度
                        for keyword, progress in progress_keywords.items():
                            if keyword in line and progress > current_progress:
                                current_progress = progress
                                traj_pbar.n = progress
                                traj_pbar.set_postfix_str(keyword)
                                traj_pbar.refresh()
                                break
                        
                        # 显示重要信息
                        if any(keyword in line for keyword in ['轨迹', '保存', '完成']):
                            tqdm.write(f"   📊 {line}")
                
                # 确保进度条完成
                traj_pbar.n = 100
                traj_pbar.set_postfix_str("轨迹生成完成")
                traj_pbar.refresh()
            
            end_time = time.time()
            duration = end_time - start_time
            print(f"✅ {exp_info['name']} 轨迹生成完成 (耗时: {duration/60:.1f}分钟)")
            
            # 检查生成的轨迹文件
            val_dir = trajectory_dir / 'val'
            if val_dir.exists():
                traj_file = val_dir / 'trajectories.txt'
                if traj_file.exists():
                    with open(traj_file, 'r') as f:
                        lines = f.readlines()
                    print(f"📊 生成了 {len(lines)} 个轨迹点")
                    return val_dir
            
            print(f"❌ 轨迹文件生成失败")
            return None
            
        except Exception as e:
            print(f"❌ {exp_info['name']} 轨迹生成失败: {e}")
            return None
    
    def train_trajectory_model(self, exp_name, exp_info, trajectory_dir, current_exp, total_exps):
        """训练轨迹预测模型"""
        print(f"\n🧠 [{current_exp}/{total_exps}] 训练轨迹预测模型: {exp_info['name']}")
        
        model_dir = self.output_dir / f'trajectory_models_{exp_name}'
        
        # 训练命令
        cmd = [
            'python', 'trajectory_prediction/train_improved.py',
            '--train-data', str(trajectory_dir),
            '--val-data', str(trajectory_dir),
            '--model-type', self.trajectory_config['model_type'],
            '--epochs', str(self.trajectory_config['epochs']),
            '--batch-size', str(self.trajectory_config['batch_size']),
            '--hidden-size', str(self.trajectory_config['hidden_size']),
            '--lr', str(self.trajectory_config['lr']),
            '--obs-len', str(self.trajectory_config['obs_len']),
            '--pred-len', str(self.trajectory_config['pred_len']),
            '--save-dir', str(model_dir)
        ]
        
        try:
            print(f"📋 训练配置: {self.trajectory_config}")
            print(f"⏱️ 预计训练时间: ~{self.trajectory_config['epochs'] * 0.5:.1f}分钟")
            
            # 创建训练进度条
            with tqdm(total=100, desc="🏋️ 训练进度", unit="%",
                     bar_format="{l_bar}{bar}| {n:.1f}% [{elapsed}<{remaining}]") as train_pbar:
                
                start_time = time.time()
                
                # 启动训练进程
                process = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    universal_newlines=True,
                    bufsize=1
                )
                
                current_epoch = 0
                total_epochs = self.trajectory_config['epochs']
                
                # 实时监控训练输出
                while True:
                    output = process.stdout.readline()
                    if output == '' and process.poll() is not None:
                        break
                    
                    if output:
                        line = output.strip()
                        
                        # 解析epoch信息
                        if 'Epoch' in line and '/' in line:
                            try:
                                epoch_part = line.split('Epoch')[1].split('/')[0].strip()
                                current_epoch = int(epoch_part)
                                progress = (current_epoch / total_epochs) * 100
                                train_pbar.n = progress
                                train_pbar.set_postfix_str(f"Epoch {current_epoch}/{total_epochs}")
                                train_pbar.refresh()
                            except:
                                pass
                        
                        # 显示重要信息
                        if any(keyword in line.lower() for keyword in ['loss', 'best', 'early', 'complete']):
                            tqdm.write(f"   📊 {line}")
                
                # 确保进度条完成
                train_pbar.n = 100
                train_pbar.set_postfix_str("训练完成")
                train_pbar.refresh()
            
            end_time = time.time()
            duration = end_time - start_time
            print(f"✅ {exp_info['name']} 训练完成 (耗时: {duration/60:.1f}分钟)")
            
            # 检查模型文件
            model_path = model_dir / 'best.pt'
            if model_path.exists():
                return model_path
            else:
                print(f"❌ 模型文件不存在")
                return None
                
        except Exception as e:
            print(f"❌ {exp_info['name']} 训练失败: {e}")
            return None
    
    def evaluate_trajectory_model(self, exp_name, exp_info, model_path, trajectory_dir, current_exp, total_exps):
        """评估轨迹预测模型"""
        print(f"\n📊 [{current_exp}/{total_exps}] 评估轨迹预测模型: {exp_info['name']}")
        
        eval_output_dir = self.output_dir / f'evaluation_{exp_name}'
        
        # 评估命令
        cmd = [
            'python', 'trajectory_prediction/evaluate_improved.py',
            '--test-data', str(trajectory_dir),
            '--weights', str(model_path),
            '--batch-size', str(self.trajectory_config['batch_size']),
            '--save-results',
            '--output-dir', str(eval_output_dir)
        ]
        
        try:
            print(f"⏱️ 预计评估时间: ~2-3分钟")
            
            # 创建评估进度条
            with tqdm(total=100, desc="📈 评估进度", unit="%",
                     bar_format="{l_bar}{bar}| {n:.1f}% [{elapsed}<{remaining}]") as eval_pbar:
                
                start_time = time.time()
                
                # 启动评估进程
                process = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    universal_newlines=True,
                    bufsize=1
                )
                
                progress_keywords = {
                    '使用设备': 10,
                    '测试集': 20,
                    '加载模型': 30,
                    '开始评估': 40,
                    '评估中': 70,
                    '评估结果': 90,
                    '保存': 100
                }
                
                current_progress = 0
                
                # 实时监控评估输出
                while True:
                    output = process.stdout.readline()
                    if output == '' and process.poll() is not None:
                        break
                    
                    if output:
                        line = output.strip()
                        
                        # 更新进度
                        for keyword, progress in progress_keywords.items():
                            if keyword in line and progress > current_progress:
                                current_progress = progress
                                eval_pbar.n = progress
                                eval_pbar.set_postfix_str(keyword)
                                eval_pbar.refresh()
                                break
                        
                        # 显示重要信息
                        if any(keyword in line for keyword in ['ADE', 'FDE', 'Success', 'Error', '结果']):
                            tqdm.write(f"   📊 {line}")
                
                # 确保进度条完成
                eval_pbar.n = 100
                eval_pbar.set_postfix_str("评估完成")
                eval_pbar.refresh()
            
            end_time = time.time()
            duration = end_time - start_time
            print(f"✅ {exp_info['name']} 评估完成 (耗时: {duration/60:.1f}分钟)")
            
            # 读取评估结果
            json_file = eval_output_dir / 'results.json'
            if json_file.exists():
                with open(json_file, 'r') as f:
                    results = json.load(f)
                print(f"📊 评估结果: ADE={results['ADE']:.2f}, FDE={results['FDE']:.2f}, Success={results['Success_Rate']:.3f}")
                return results
            else:
                print(f"⚠️ 结果文件不存在")
                return None
                
        except Exception as e:
            print(f"❌ {exp_info['name']} 评估失败: {e}")
            return None
    
    def generate_final_report(self, results):
        """生成最终报告"""
        self.print_step_header("生成最终分析报告", 5, 5)
        
        if not results:
            print("❌ 没有有效结果")
            return
        
        # 报告生成进度条
        with tqdm(total=4, desc="📝 生成报告", unit="步骤") as report_pbar:
            
            # 步骤1: 创建结果DataFrame
            report_pbar.set_postfix_str("创建数据表格")
            df_data = []
            for exp_name, result in results.items():
                if result:
                    exp_info = self.experiments[exp_name]
                    df_data.append({
                        'Experiment': exp_info['name'],
                        'Method': exp_name,
                        'ADE': result['ADE'],
                        'FDE': result['FDE'],
                        'Success_Rate': result['Success_Rate'],
                        'Multimodal': exp_info['multimodal']
                    })
            
            if not df_data:
                print("❌ 没有有效的实验结果")
                return
            
            df = pd.DataFrame(df_data)
            df.to_csv(self.output_dir / 'final_results.csv', index=False)
            report_pbar.update(1)
            
            # 步骤2: 生成对比图表
            report_pbar.set_postfix_str("生成对比图表")
            self.plot_final_comparison(df)
            report_pbar.update(1)
            
            # 步骤3: 生成文本报告
            report_pbar.set_postfix_str("生成文本报告")
            self.generate_text_report(df)
            report_pbar.update(1)
            
            # 步骤4: 完成
            report_pbar.set_postfix_str("报告生成完成")
            report_pbar.update(1)
        
        print(f"✅ 最终分析报告已保存到: {self.output_dir}")
    
    def plot_final_comparison(self, df):
        """绘制最终对比图表"""
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial']
        plt.rcParams['axes.unicode_minus'] = False
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
        
        # ADE对比
        bars1 = axes[0].bar(range(len(df)), df['ADE'], color=colors[:len(df)])
        axes[0].set_title('Average Displacement Error (ADE)', fontsize=14)
        axes[0].set_ylabel('ADE (pixels)', fontsize=12)
        axes[0].set_xticks(range(len(df)))
        axes[0].set_xticklabels(df['Experiment'], rotation=45, ha='right')
        
        for i, (bar, value) in enumerate(zip(bars1, df['ADE'])):
            axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(df['ADE'])*0.01,
                        f'{value:.1f}', ha='center', va='bottom', fontsize=10)
        
        # FDE对比
        bars2 = axes[1].bar(range(len(df)), df['FDE'], color=colors[:len(df)])
        axes[1].set_title('Final Displacement Error (FDE)', fontsize=14)
        axes[1].set_ylabel('FDE (pixels)', fontsize=12)
        axes[1].set_xticks(range(len(df)))
        axes[1].set_xticklabels(df['Experiment'], rotation=45, ha='right')
        
        for i, (bar, value) in enumerate(zip(bars2, df['FDE'])):
            axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(df['FDE'])*0.01,
                        f'{value:.1f}', ha='center', va='bottom', fontsize=10)
        
        # 成功率对比
        bars3 = axes[2].bar(range(len(df)), df['Success_Rate'], color=colors[:len(df)])
        axes[2].set_title('Success Rate (< 80 pixels)', fontsize=14)
        axes[2].set_ylabel('Success Rate', fontsize=12)
        axes[2].set_xticks(range(len(df)))
        axes[2].set_xticklabels(df['Experiment'], rotation=45, ha='right')
        axes[2].set_ylim(0, 1)
        
        for i, (bar, value) in enumerate(zip(bars3, df['Success_Rate'])):
            axes[2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                        f'{value:.3f}', ha='center', va='bottom', fontsize=10)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'final_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def generate_text_report(self, df):
        """生成文本报告"""
        report_path = self.output_dir / 'final_analysis_report.txt'
        
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("完整端到端多模态行人轨迹预测分析报告\n")
            f.write("=" * 60 + "\n\n")
            
            f.write("分析流程:\n")
            f.write("-" * 40 + "\n")
            f.write("1. 使用训练好的检测模型进行行人检测\n")
            f.write("2. 从检测结果生成轨迹数据\n")
            f.write("3. 训练轨迹预测模型\n")
            f.write("4. 评估轨迹预测性能\n")
            f.write("5. 对比分析不同方法的效果\n\n")
            
            f.write("轨迹预测配置:\n")
            f.write("-" * 40 + "\n")
            f.write(f"模型类型: {self.trajectory_config['model_type']}\n")
            f.write(f"训练轮数: {self.trajectory_config['epochs']} epochs\n")
            f.write(f"批次大小: {self.trajectory_config['batch_size']}\n")
            f.write(f"观察长度: {self.trajectory_config['obs_len']} 帧\n")
            f.write(f"预测长度: {self.trajectory_config['pred_len']} 帧\n\n")
            
            f.write("实验结果汇总:\n")
            f.write("-" * 40 + "\n")
            for _, row in df.iterrows():
                f.write(f"{row['Experiment']}:\n")
                f.write(f"  ADE: {row['ADE']:.2f} pixels\n")
                f.write(f"  FDE: {row['FDE']:.2f} pixels\n")
                f.write(f"  Success Rate: {row['Success_Rate']:.3f}\n")
                f.write(f"  多模态: {'是' if row['Multimodal'] else '否'}\n\n")
            
            # 分析结论
            f.write("分析结论:\n")
            f.write("-" * 40 + "\n")
            
            best_ade = df.loc[df['ADE'].idxmin()]
            best_fde = df.loc[df['FDE'].idxmin()]
            best_success = df.loc[df['Success_Rate'].idxmax()]
            
            f.write(f"最佳ADE: {best_ade['Experiment']} ({best_ade['ADE']:.2f} pixels)\n")
            f.write(f"最佳FDE: {best_fde['Experiment']} ({best_fde['FDE']:.2f} pixels)\n")
            f.write(f"最佳成功率: {best_success['Experiment']} ({best_success['Success_Rate']:.3f})\n\n")
            
            # 多模态vs单模态分析
            multimodal_df = df[df['Multimodal'] == True]
            single_df = df[df['Multimodal'] == False]
            
            if not multimodal_df.empty and not single_df.empty:
                f.write("多模态vs单模态分析:\n")
                f.write("-" * 40 + "\n")
                avg_multi_ade = multimodal_df['ADE'].mean()
                avg_single_ade = single_df['ADE'].mean()
                improvement = ((avg_single_ade - avg_multi_ade) / avg_single_ade) * 100
                f.write(f"多模态平均ADE: {avg_multi_ade:.2f} pixels\n")
                f.write(f"单模态平均ADE: {avg_single_ade:.2f} pixels\n")
                f.write(f"多模态改进: {improvement:+.1f}%\n")
    
    def run_complete_analysis(self):
        """运行完整的端到端分析"""
        print("🚀 完整端到端轨迹预测分析系统")
        print("=" * 80)
        print("🔧 分析流程:")
        print("   1. 检查模型权重")
        print("   2. 运行行人检测")
        print("   3. 生成轨迹数据")
        print("   4. 训练轨迹预测模型")
        print("   5. 生成最终分析报告")
        print("   ✨ 全程进度条显示")
        print("=" * 80)
        
        # 总体进度条
        total_steps = 5
        overall_pbar = tqdm(total=total_steps, desc="🎯 总体进度",
                           position=0, leave=True, unit="步骤",
                           bar_format="{l_bar}{bar}| {n}/{total} [{elapsed}<{remaining}]")
        
        try:
            # 步骤1: 检查模型权重
            available_experiments = self.check_model_weights()
            overall_pbar.update(1)
            
            if not available_experiments:
                overall_pbar.close()
                return False
            
            results = {}
            total_start_time = time.time()
            
            # 步骤2-4: 对每个实验运行完整流程
            overall_pbar.set_postfix_str("运行检测和轨迹预测")
            exp_count = 0
            total_exps = len(available_experiments)
            
            for exp_name, exp_info in available_experiments.items():
                exp_count += 1
                
                print(f"\n{'='*60}")
                print(f"处理实验 {exp_count}/{total_exps}: {exp_info['name']}")
                print(f"{'='*60}")
                
                # 运行检测
                detection_labels_dir = self.run_detection(exp_name, exp_info, exp_count, total_exps)
                if not detection_labels_dir:
                    tqdm.write(f"⚠️ 跳过 {exp_info['name']} - 检测失败")
                    continue
                
                # 生成轨迹
                trajectory_dir = self.generate_trajectories(exp_name, exp_info, detection_labels_dir, exp_count, total_exps)
                if not trajectory_dir:
                    tqdm.write(f"⚠️ 跳过 {exp_info['name']} - 轨迹生成失败")
                    continue
                
                # 训练轨迹预测模型
                model_path = self.train_trajectory_model(exp_name, exp_info, trajectory_dir, exp_count, total_exps)
                if not model_path:
                    tqdm.write(f"⚠️ 跳过 {exp_info['name']} - 训练失败")
                    continue
                
                # 评估模型
                evaluation_result = self.evaluate_trajectory_model(exp_name, exp_info, model_path, trajectory_dir, exp_count, total_exps)
                if evaluation_result:
                    results[exp_name] = evaluation_result
                    tqdm.write(f"✅ {exp_info['name']} 完成")
                else:
                    tqdm.write(f"⚠️ {exp_info['name']} 评估失败")
            
            overall_pbar.update(3)  # 步骤2-4完成
            
            # 步骤5: 生成最终报告
            overall_pbar.set_postfix_str("生成最终报告")
            if results:
                self.generate_final_report(results)
                overall_pbar.update(1)
                
                total_end_time = time.time()
                total_duration = total_end_time - total_start_time
                
                print(f"\n🎉 完整端到端分析完成！")
                print(f"⏱️ 总耗时: {total_duration/60:.1f}分钟")
                print(f"📁 结果保存在: {self.output_dir}")
                print(f"🎯 成功完成 {len(results)}/{len(available_experiments)} 个实验")
                
                # 显示最终结果摘要
                print(f"\n📊 最终结果摘要:")
                print("-" * 60)
                for exp_name, result in results.items():
                    exp_info = available_experiments[exp_name]
                    print(f"  {exp_info['name']:<20}: ADE={result['ADE']:>6.2f}, FDE={result['FDE']:>6.2f}, Success={result['Success_Rate']:>6.3f}")
                
                print(f"\n📋 查看详细结果:")
                print(f"  📊 数值结果: {self.output_dir}/final_results.csv")
                print(f"  📈 对比图表: {self.output_dir}/final_comparison.png")
                print(f"  📄 分析报告: {self.output_dir}/final_analysis_report.txt")
                
                return True
            else:
                overall_pbar.update(1)
                print(f"\n❌ 没有成功完成任何实验")
                return False
                
        except KeyboardInterrupt:
            print(f"\n⚠️ 用户中断操作")
            return False
        except Exception as e:
            print(f"\n❌ 分析过程中出现异常: {e}")
            return False
        finally:
            overall_pbar.close()


def main():
    print("🔬 完整端到端多模态行人轨迹预测分析系统")
    print("=" * 80)
    print("✨ 特性:")
    print("   • 从检测到轨迹预测的完整流程")
    print("   • 全程进度条显示")
    print("   • 实时状态监控")
    print("   • 自动报告生成")
    print("   • 支持多模态和单模态对比")
    print("=" * 80)
    
    pipeline = CompleteEndToEndAnalysis()
    success = pipeline.run_complete_analysis()
    
    return success


if __name__ == '__main__':
    main()
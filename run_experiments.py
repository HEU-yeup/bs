#!/usr/bin/env python3
"""
实验管理脚本 - 自动运行4种模式的对比实验

使用方法:
    # 运行所有实验
    python run_experiments.py --config configs/experiment_config.yaml --run-all
    
    # 运行特定实验
    python run_experiments.py --config configs/experiment_config.yaml --experiments 1 2
    
    # 对比实验结果
    python run_experiments.py --config configs/experiment_config.yaml --compare-only
"""

import argparse
import subprocess
import yaml
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


class ExperimentManager:
    """实验管理器"""
    
    def __init__(self, config_path):
        self.config_path = Path(config_path)
        self.config = self._load_config()
        self.base_config = self.config['base']
        self.experiments = self._parse_experiments()
        
    def _load_config(self):
        """加载配置文件"""
        with open(self.config_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)
    
    def _parse_experiments(self):
        """解析实验配置"""
        experiments = {}
        for key, value in self.config.items():
            if key.startswith('experiment_'):
                exp_id = int(key.split('_')[1])
                experiments[exp_id] = value
        return experiments
    
    def build_command(self, exp_id):
        """构建训练命令"""
        if exp_id not in self.experiments:
            raise ValueError(f"Experiment {exp_id} not found!")
        
        exp_config = self.experiments[exp_id]
        
        # 基础命令
        cmd = ['python', 'train_unified.py']
        
        # 添加基础参数
        for key, value in self.base_config.items():
            if key == 'project':
                # 项目路径特殊处理
                cmd.extend([f'--{key}', str(value)])
            else:
                cmd.extend([f'--{key}', str(value)])
        
        # 添加实验特定参数
        for key, value in exp_config.items():
            if key in ['name', 'description']:
                if key == 'name':
                    cmd.extend(['--name', value])
                continue
            
            if isinstance(value, bool):
                if value:
                    cmd.append(f'--{key.replace("_", "-")}')
            elif isinstance(value, list):
                cmd.append(f'--{key.replace("_", "-")}')
                cmd.extend([str(v) for v in value])
            else:
                cmd.extend([f'--{key.replace("_", "-")}', str(value)])
        
        return cmd
    
    def run_experiment(self, exp_id):
        """运行单个实验"""
        print(f"\n{'='*80}")
        print(f"Running Experiment {exp_id}: {self.experiments[exp_id]['name']}")
        print(f"Description: {self.experiments[exp_id]['description']}")
        print(f"{'='*80}\n")
        
        cmd = self.build_command(exp_id)
        print(f"Command: {' '.join(cmd)}\n")
        
        try:
            subprocess.run(cmd, check=True)
            print(f"\n✅ Experiment {exp_id} completed successfully!")
        except subprocess.CalledProcessError as e:
            print(f"\n❌ Experiment {exp_id} failed with error: {e}")
            return False
        
        return True
    
    def run_all_experiments(self):
        """运行所有实验"""
        results = {}
        for exp_id in sorted(self.experiments.keys()):
            success = self.run_experiment(exp_id)
            results[exp_id] = success
        
        # 打印总结
        print(f"\n{'='*80}")
        print("Experiment Summary:")
        print(f"{'='*80}")
        for exp_id, success in results.items():
            status = "✅ Success" if success else "❌ Failed"
            print(f"Experiment {exp_id} ({self.experiments[exp_id]['name']}): {status}")
        print(f"{'='*80}\n")
        
        return results
    
    def compare_results(self):
        """对比实验结果"""
        print(f"\n{'='*80}")
        print("Comparing Experiment Results")
        print(f"{'='*80}\n")
        
        results_data = []
        
        for exp_id in sorted(self.experiments.keys()):
            exp_name = self.experiments[exp_id]['name']
            results_path = Path(self.base_config['project']) / exp_name / 'results.csv'
            
            if not results_path.exists():
                print(f"⚠️  Results not found for Experiment {exp_id}: {results_path}")
                continue
            
            # 读取结果
            df = pd.read_csv(results_path)
            df.columns = df.columns.str.strip()
            
            # 获取最终指标
            final_metrics = {
                'Experiment': f"Exp{exp_id}: {exp_name}",
                'mAP@0.5': df['metrics/mAP_0.5'].iloc[-1],
                'mAP@0.5:0.95': df['metrics/mAP_0.5:0.95'].iloc[-1],
                'Precision': df['metrics/precision'].iloc[-1],
                'Recall': df['metrics/recall'].iloc[-1],
                'Box Loss': df['val/box_loss'].iloc[-1],
                'Obj Loss': df['val/obj_loss'].iloc[-1]
            }
            
            results_data.append(final_metrics)
        
        if not results_data:
            print("❌ No results found to compare!")
            return
        
        # 创建对比表格
        comparison_df = pd.DataFrame(results_data)
        
        # 保存对比结果
        output_dir = Path(self.base_config['project']) / 'comparison'
        output_dir.mkdir(parents=True, exist_ok=True)
        
        comparison_df.to_csv(output_dir / 'comparison_results.csv', index=False)
        
        # 打印对比表格
        print("\n📊 Performance Comparison:")
        print(comparison_df.to_string(index=False))
        print(f"\n✅ Comparison results saved to: {output_dir / 'comparison_results.csv'}")
        
        # 生成对比图表
        self._plot_comparison(comparison_df, output_dir)
        
        return comparison_df
    
    def _plot_comparison(self, df, output_dir):
        """生成对比图表"""
        # 设置样式
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")
        
        # 1. 主要指标对比柱状图
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Experiment Comparison - Main Metrics', fontsize=16, fontweight='bold')
        
        metrics = ['mAP@0.5', 'mAP@0.5:0.95', 'Precision', 'Recall']
        
        for idx, metric in enumerate(metrics):
            ax = axes[idx // 2, idx % 2]
            bars = ax.bar(range(len(df)), df[metric], color=sns.color_palette("husl", len(df)))
            ax.set_title(metric, fontsize=14, fontweight='bold')
            ax.set_ylabel('Score')
            ax.set_xticks(range(len(df)))
            ax.set_xticklabels([exp.split(': ')[1] for exp in df['Experiment']], rotation=45, ha='right')
            ax.set_ylim(0, 1)
            ax.grid(True, alpha=0.3)
            
            # 添加数值标签
            for i, bar in enumerate(bars):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                       f'{height:.3f}', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(output_dir / 'comparison_metrics.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. Loss对比
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle('Experiment Comparison - Loss', fontsize=16, fontweight='bold')
        
        loss_metrics = ['Box Loss', 'Obj Loss']
        
        for idx, metric in enumerate(loss_metrics):
            ax = axes[idx]
            bars = ax.bar(range(len(df)), df[metric], color=sns.color_palette("husl", len(df)))
            ax.set_title(metric, fontsize=14, fontweight='bold')
            ax.set_ylabel('Loss')
            ax.set_xticks(range(len(df)))
            ax.set_xticklabels([exp.split(': ')[1] for exp in df['Experiment']], rotation=45, ha='right')
            ax.grid(True, alpha=0.3)
            
            # 添加数值标签
            for i, bar in enumerate(bars):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.001,
                       f'{height:.4f}', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(output_dir / 'comparison_loss.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 3. 雷达图对比
        fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
        
        categories = ['mAP@0.5', 'mAP@0.5:0.95', 'Precision', 'Recall']
        N = len(categories)
        
        angles = [n / float(N) * 2 * 3.14159 for n in range(N)]
        angles += angles[:1]
        
        ax.set_theta_offset(3.14159 / 2)
        ax.set_theta_direction(-1)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories)
        
        for idx, row in df.iterrows():
            values = [row[cat] for cat in categories]
            values += values[:1]
            ax.plot(angles, values, 'o-', linewidth=2, label=row['Experiment'].split(': ')[1])
            ax.fill(angles, values, alpha=0.15)
        
        ax.set_ylim(0, 1)
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
        ax.set_title('Performance Radar Chart', fontsize=16, fontweight='bold', pad=20)
        ax.grid(True)
        
        plt.tight_layout()
        plt.savefig(output_dir / 'comparison_radar.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✅ Comparison plots saved to: {output_dir}")
        print(f"   - comparison_metrics.png")
        print(f"   - comparison_loss.png")
        print(f"   - comparison_radar.png")


def parse_args():
    parser = argparse.ArgumentParser(description='Experiment Manager for YOLOv5 Multimodal + KD')
    parser.add_argument('--config', type=str, default='configs/experiment_config.yaml',
                       help='path to experiment configuration file')
    parser.add_argument('--run-all', action='store_true',
                       help='run all experiments')
    parser.add_argument('--experiments', type=int, nargs='+',
                       help='specific experiment IDs to run (e.g., 1 2 3)')
    parser.add_argument('--compare-only', action='store_true',
                       help='only compare existing results without running experiments')
    parser.add_argument('--dry-run', action='store_true',
                       help='print commands without executing')
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    # 创建实验管理器
    manager = ExperimentManager(args.config)
    
    if args.compare_only:
        # 只对比结果
        manager.compare_results()
    
    elif args.dry_run:
        # 打印命令但不执行
        print("Dry run mode - Commands to be executed:\n")
        if args.run_all:
            for exp_id in sorted(manager.experiments.keys()):
                cmd = manager.build_command(exp_id)
                print(f"Experiment {exp_id}: {' '.join(cmd)}\n")
        elif args.experiments:
            for exp_id in args.experiments:
                cmd = manager.build_command(exp_id)
                print(f"Experiment {exp_id}: {' '.join(cmd)}\n")
    
    else:
        # 运行实验
        if args.run_all:
            manager.run_all_experiments()
            manager.compare_results()
        
        elif args.experiments:
            for exp_id in args.experiments:
                manager.run_experiment(exp_id)
            manager.compare_results()
        
        else:
            print("Please specify --run-all or --experiments <ids> or --compare-only")
            print("\nAvailable experiments:")
            for exp_id, exp_config in manager.experiments.items():
                print(f"  {exp_id}: {exp_config['name']} - {exp_config['description']}")


if __name__ == '__main__':
    main()
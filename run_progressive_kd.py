#!/usr/bin/env python3
"""
运行渐进式知识蒸馏实验

渐进式蒸馏策略：
1. 先训练多模态基线模型（已完成）
2. 从多模态基线开始，使用单模态教师进行微调
3. 使用较小的蒸馏权重和学习率，避免破坏多模态特征

使用方法:
    python run_progressive_kd.py
"""

import os
import sys
import yaml
import subprocess
from pathlib import Path

def load_config():
    """加载配置文件"""
    config_path = Path('configs/kaist_config.yaml')
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config

def check_prerequisites():
    """检查前置条件"""
    config = load_config()
    
    # 检查多模态基线是否已训练完成
    multimodal_baseline_weights = Path('runs/kaist_unified_experiments/multimodal_baseline/weights/best.pt')
    if not multimodal_baseline_weights.exists():
        print("❌ 多模态基线模型未找到！")
        print(f"   需要先训练: {multimodal_baseline_weights}")
        print("   请先运行: python train_kaist.py --exp exp3_multimodal_baseline")
        return False
    
    # 检查单模态教师是否存在
    single_baseline_weights = Path('runs/kaist_unified_experiments/single_baseline/weights/best.pt')
    if not single_baseline_weights.exists():
        print("❌ 单模态教师模型未找到！")
        print(f"   需要先训练: {single_baseline_weights}")
        print("   请先运行: python train_kaist.py --exp exp1_single_baseline")
        return False
    
    print("✅ 前置条件检查通过")
    print(f"   多模态基线: {multimodal_baseline_weights}")
    print(f"   单模态教师: {single_baseline_weights}")
    return True

def run_progressive_kd():
    """运行渐进式知识蒸馏"""
    if not check_prerequisites():
        return False
    
    config = load_config()
    exp_config = config['exp5_progressive_kd']
    base_config = config['base']
    
    print("\n🚀 开始渐进式知识蒸馏训练...")
    print("=" * 60)
    print("实验配置:")
    print(f"  学生模型: 多模态YOLO (从基线开始)")
    print(f"  教师模型: 单模态YOLO (已训练)")
    print(f"  蒸馏权重: {exp_config['distill_weight']}")
    print(f"  训练轮数: {exp_config['epochs']}")
    print(f"  学习率: {exp_config['lr0']}")
    print(f"  批次大小: {exp_config['batch_size']}")
    print("=" * 60)
    
    # 构建训练命令
    cmd = [
        sys.executable, 'train_unified.py',
        '--data', base_config['data'],
        '--cfg', base_config['cfg'],
        '--weights', exp_config['weights'],  # 从多模态基线开始
        '--epochs', str(exp_config['epochs']),
        '--batch-size', str(exp_config['batch_size']),
        '--imgsz', str(base_config['imgsz']),
        '--device', base_config['device'],
        '--workers', str(base_config['workers']),
        '--hyp', base_config['hyp'],
        '--project', base_config['project'],
        '--name', exp_config['name'],
        '--cache', base_config['cache'],
        '--val-interval', str(base_config['val_interval']),
        '--seed', str(base_config['seed']),
        
        # 多模态参数
        '--multimodal', 'True',
        '--modal-data', exp_config['modal_data'],
        '--modal-channels', str(exp_config['modal_channels']),
        '--fusion-type', exp_config['fusion_type'],
        '--fusion-layers'] + [str(x) for x in exp_config['fusion_layers']] + [
        
        # 知识蒸馏参数
        '--distillation', 'True',
        '--teacher-weights', exp_config['teacher_weights'],
        '--teacher-cfg', exp_config['teacher_cfg'],
        '--teacher-multimodal', 'False',  # 单模态教师
        '--distill-weight', str(exp_config['distill_weight']),
        
        # 渐进式训练特殊参数
        '--lr0', str(exp_config['lr0']),  # 较小学习率
        '--lrf', str(base_config['lrf']),
        '--warmup-epochs', str(base_config['warmup_epochs']),
        '--patience', str(base_config['patience']),
        '--exist-ok'  # 允许覆盖现有目录
    ]
    
    print(f"\n执行命令:")
    print(' '.join(cmd))
    print("\n开始训练...")
    
    try:
        # 运行训练
        result = subprocess.run(cmd, check=True, capture_output=False)
        print("\n✅ 渐进式知识蒸馏训练完成！")
        
        # 显示结果路径
        save_dir = Path(base_config['project']) / exp_config['name']
        print(f"📁 结果保存在: {save_dir}")
        print(f"📊 TensorBoard日志: tensorboard --logdir={save_dir}")
        
        return True
        
    except subprocess.CalledProcessError as e:
        print(f"\n❌ 训练失败: {e}")
        return False
    except KeyboardInterrupt:
        print("\n⏹️ 训练被用户中断")
        return False

def main():
    """主函数"""
    print("🔬 渐进式知识蒸馏实验")
    print("=" * 60)
    print("策略: 多模态基线 → 单模态教师微调")
    print("目标: 提升多模态+KD性能，超越多模态基线")
    print("=" * 60)
    
    success = run_progressive_kd()
    
    if success:
        print("\n🎉 实验完成！")
        print("\n📈 下一步:")
        print("1. 检查TensorBoard查看训练曲线")
        print("2. 对比exp3_multimodal_baseline和exp5_progressive_kd的性能")
        print("3. 如果效果好，可以尝试调整蒸馏权重进一步优化")
    else:
        print("\n💡 故障排除:")
        print("1. 检查GPU内存是否足够")
        print("2. 确认所有依赖模型已训练完成")
        print("3. 检查数据路径是否正确")

if __name__ == '__main__':
    main()
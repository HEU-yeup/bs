#!/usr/bin/env python3
"""评估实验结果"""

import sys
from pathlib import Path
import yaml

# 添加项目路径
FILE = Path(__file__).resolve()
ROOT = FILE.parents[0]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from val import run as val_run

def evaluate_experiment(exp_name, weights_path, data_yaml='data/kaist.yaml'):
    """评估单个实验"""
    print(f"\n{'='*80}")
    print(f"评估实验: {exp_name}")
    print(f"权重文件: {weights_path}")
    print(f"{'='*80}\n")
    
    # 运行验证
    results = val_run(
        data=data_yaml,
        weights=weights_path,
        batch_size=16,
        imgsz=640,
        conf_thres=0.001,
        iou_thres=0.6,
        device='0',
        single_cls=False,
        save_txt=False,
        save_conf=False,
        save_json=False,
        project=f'runs/val/{exp_name}',
        name='eval',
        exist_ok=True,
        half=False,
        verbose=True
    )
    
    # 解析结果
    if results:
        mp, mr, map50, map = results[0], results[1], results[2], results[3]
        
        print(f"\n{'='*80}")
        print(f"📊 {exp_name} 验证结果:")
        print(f"{'='*80}")
        print(f"  Precision:      {mp:.4f} ({mp*100:.2f}%)")
        print(f"  Recall:         {mr:.4f} ({mr*100:.2f}%)")
        print(f"  mAP@0.5:        {map50:.4f} ({map50*100:.2f}%)")
        print(f"  mAP@0.5:0.95:   {map:.4f} ({map*100:.2f}%)")
        print(f"{'='*80}\n")
        
        return {
            'precision': mp,
            'recall': mr,
            'map50': map50,
            'map': map
        }
    
    return None

if __name__ == '__main__':
    # 评估baseline实验
    baseline_results = evaluate_experiment(
        'single_baseline24',
        'runs/kaist_experiments/single_baseline24/weights/best.pt'
    )
    
    # 评估KD实验
    kd_results = evaluate_experiment(
        'single_kd15',
        'runs/kaist_experiments/single_kd15/weights/best.pt'
    )
    
    # 对比结果
    if baseline_results and kd_results:
        print(f"\n{'='*80}")
        print(f"📈 对比分析:")
        print(f"{'='*80}")
        print(f"{'指标':<20} {'Baseline':<15} {'KD':<15} {'提升':<15}")
        print(f"{'-'*80}")
        
        for metric in ['precision', 'recall', 'map50', 'map']:
            baseline_val = baseline_results[metric]
            kd_val = kd_results[metric]
            improvement = kd_val - baseline_val
            improvement_pct = (improvement / baseline_val * 100) if baseline_val > 0 else 0
            
            metric_name = {
                'precision': 'Precision',
                'recall': 'Recall',
                'map50': 'mAP@0.5',
                'map': 'mAP@0.5:0.95'
            }[metric]
            
            print(f"{metric_name:<20} {baseline_val:.4f}        {kd_val:.4f}        "
                  f"{improvement:+.4f} ({improvement_pct:+.2f}%)")
        
        print(f"{'='*80}\n")
        
        # 判断是否达到预期
        print(f"🎯 预期分析:")
        print(f"{'-'*80}")
        
        # Baseline预期: mAP@0.5 = 75-85%
        if 0.75 <= baseline_results['map50'] <= 0.85:
            print(f"✅ Baseline mAP@0.5 ({baseline_results['map50']*100:.2f}%) 在预期范围内 (75-85%)")
        elif baseline_results['map50'] > 0.85:
            print(f"🎉 Baseline mAP@0.5 ({baseline_results['map50']*100:.2f}%) 超出预期! (>85%)")
        else:
            print(f"⚠️  Baseline mAP@0.5 ({baseline_results['map50']*100:.2f}%) 低于预期 (<75%)")
        
        # KD提升预期: 2-5个百分点
        map50_improvement = (kd_results['map50'] - baseline_results['map50']) * 100
        if 2 <= map50_improvement <= 5:
            print(f"✅ KD提升 ({map50_improvement:.2f}个百分点) 符合预期 (2-5个百分点)")
        elif map50_improvement > 5:
            print(f"🎉 KD提升 ({map50_improvement:.2f}个百分点) 超出预期! (>5个百分点)")
        else:
            print(f"⚠️  KD提升 ({map50_improvement:.2f}个百分点) 低于预期 (<2个百分点)")
        
        print(f"{'='*80}\n")

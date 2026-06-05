#!/usr/bin/env python3
"""
测试实验3（多模态基线）的简单脚本
只处理少量图像来快速验证流程是否正常
"""

import os
import sys
import subprocess
from pathlib import Path
import shutil

def run_command(cmd, description):
    """运行命令并处理错误"""
    print(f"\n🚀 {description}")
    print(f"执行命令: {cmd}")
    print("-" * 50)
    
    try:
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=300)
        
        if result.returncode == 0:
            print(f"✅ {description} - 成功")
            if result.stdout:
                print("输出:")
                print(result.stdout[-500:])  # 只显示最后500字符
            return True
        else:
            print(f"❌ {description} - 失败")
            print("错误输出:")
            print(result.stderr)
            return False
            
    except subprocess.TimeoutExpired:
        print(f"⏰ {description} - 超时（5分钟）")
        return False
    except Exception as e:
        print(f"💥 {description} - 异常: {e}")
        return False

def main():
    print("🧪 实验3（多模态基线）快速测试")
    print("=" * 60)
    
    # 检查模型文件
    model_path = "runs/kaist_unified_experiments/multimodal_baseline/weights/best.pt"
    if not Path(model_path).exists():
        print(f"❌ 模型文件不存在: {model_path}")
        return False
    
    print(f"✅ 模型文件存在: {model_path}")
    
    # 创建测试目录
    test_dir = Path("test_exp3_results")
    if test_dir.exists():
        shutil.rmtree(test_dir)
    test_dir.mkdir()
    
    print(f"📁 创建测试目录: {test_dir}")
    
    # 步骤1: 测试多模态检测（只处理前10张图像）
    detect_cmd = f"""python detect_multimodal.py \
        --weights {model_path} \
        --source dataset/images \
        --thermal-source dataset/images_thermal \
        --project {test_dir} \
        --name detections \
        --save-txt \
        --img-size 640 \
        --conf-thres 0.25"""
    
    if not run_command(detect_cmd, "多模态检测测试"):
        return False
    
    # 检查检测结果
    detection_dir = test_dir / "detections" / "labels"
    if not detection_dir.exists():
        print("❌ 检测结果目录不存在")
        return False
    
    txt_files = list(detection_dir.glob("*.txt"))
    print(f"✅ 生成了 {len(txt_files)} 个检测结果文件")
    
    # 步骤2: 测试轨迹数据生成（只处理少量数据）
    trajectory_cmd = f"""python generate_trajectory_data.py \
        --labels-dir {detection_dir} \
        --images-dir dataset/images \
        --output-dir {test_dir}/trajectory_data \
        --train-list dataset/ImageSets/test.txt \
        --val-list dataset/ImageSets/test.txt"""
    
    if not run_command(trajectory_cmd, "轨迹数据生成测试"):
        return False
    
    # 检查轨迹数据
    traj_train = test_dir / "trajectory_data" / "train" / "trajectories.txt"
    traj_val = test_dir / "trajectory_data" / "val" / "trajectories.txt"
    
    if traj_train.exists() and traj_val.exists():
        print(f"✅ 轨迹数据生成成功")
        print(f"   训练数据: {traj_train}")
        print(f"   验证数据: {traj_val}")
    else:
        print("❌ 轨迹数据生成失败")
        print(f"   训练数据存在: {traj_train.exists()}")
        print(f"   验证数据存在: {traj_val.exists()}")
        return False
    
    # 步骤3: 测试轨迹预测训练（只训练5个epoch）
    train_cmd = f"""python trajectory_prediction/train.py \
        --data-dir {test_dir}/trajectory_data \
        --model-dir {test_dir}/trajectory_model \
        --epochs 5 \
        --batch-size 32 \
        --lr 0.001 \
        --device cuda"""
    
    if not run_command(train_cmd, "轨迹预测训练测试"):
        return False
    
    # 检查训练结果
    model_file = test_dir / "trajectory_model" / "best_model.pth"
    if model_file.exists():
        print(f"✅ 轨迹预测模型训练成功: {model_file}")
    else:
        print("❌ 轨迹预测模型训练失败")
        return False
    
    print("\n" + "=" * 60)
    print("🎉 实验3（多模态基线）测试完全成功！")
    print("✅ 多模态检测正常")
    print("✅ 轨迹数据生成正常") 
    print("✅ 轨迹预测训练正常")
    print("\n💡 现在可以安全运行完整的轨迹分析流程")
    print("   命令: python run_complete_trajectory_analysis.py --start-from 3")
    print("=" * 60)
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
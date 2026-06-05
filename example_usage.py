#!/usr/bin/env python3
"""
使用示例脚本
演示如何使用多模态和知识蒸馏功能
"""

import subprocess
import sys


def print_section(title):
    """打印分节标题"""
    print("\n" + "="*80)
    print(f"  {title}")
    print("="*80 + "\n")


def run_command(cmd, description):
    """运行命令并显示描述"""
    print(f"📝 {description}")
    print(f"💻 命令: {cmd}\n")
    
    response = input("是否执行此命令? (yes/no/skip): ")
    
    if response.lower() in ['yes', 'y']:
        try:
            subprocess.run(cmd, shell=True, check=True)
            print("\n✅ 执行成功!\n")
            return True
        except subprocess.CalledProcessError as e:
            print(f"\n❌ 执行失败: {e}\n")
            return False
    elif response.lower() in ['skip', 's']:
        print("⏭️  跳过\n")
        return None
    else:
        print("❌ 取消\n")
        return False


def main():
    print_section("KAIST多模态行人轨迹预测系统 - 使用示例")
    
    print("""
本脚本将引导你完成以下步骤:
1. 数据准备
2. 训练模型（4种模式）
3. 查看结果
4. 轨迹预测（可选）

你可以选择执行、跳过或取消每个步骤。
    """)
    
    # 步骤1: 数据准备
    print_section("步骤1: 数据准备")
    
    print("请确保你已经准备好KAIST数据集。")
    print("数据集应该包含RGB和热红外图像。\n")
    
    kaist_root = input("请输入KAIST数据集路径 (或按Enter跳过): ")
    
    if kaist_root:
        cmd = f"python data_processing/kaist_converter.py --kaist-root {kaist_root} --output-root dataset/kaist"
        run_command(cmd, "转换KAIST数据集为YOLO格式")
    else:
        print("⏭️  跳过数据转换，假设数据已准备好\n")
    
    # 步骤2: 训练模型
    print_section("步骤2: 训练模型")
    
    print("""
选择训练模式:
1. 单模态RGB基线（最快，约3.5小时）
2. 单模态RGB + 知识蒸馏（约4小时）
3. 多模态（RGB+热红外）基线（约5小时）
4. 多模态 + 知识蒸馏（完整版，约6.5小时）
5. 运行所有对比实验（约19小时）
6. 自定义配置
    """)
    
    choice = input("请选择 (1-6): ")
    
    commands = {
        '1': ("python train_kaist.py --experiment experiment_1_rgb_baseline --epochs 100 --batch-size 8",
              "训练单模态RGB基线"),
        '2': ("python train_kaist.py --experiment experiment_2_rgb_kd --epochs 100 --batch-size 8",
              "训练单模态RGB + 知识蒸馏"),
        '3': ("python train_kaist.py --experiment experiment_3_multimodal_baseline --epochs 100 --batch-size 8",
              "训练多模态基线"),
        '4': ("python train_kaist.py --experiment experiment_4_multimodal_kd --epochs 100 --batch-size 8",
              "训练多模态 + 知识蒸馏"),
        '5': ("python run_experiments.py --config configs/kaist_config.yaml --run-all",
              "运行所有对比实验"),
    }
    
    if choice in commands:
        cmd, desc = commands[choice]
        run_command(cmd, desc)
    elif choice == '6':
        print("\n自定义配置:")
        multimodal = input("启用多模态? (yes/no): ").lower() in ['yes', 'y']
        distillation = input("启用知识蒸馏? (yes/no): ").lower() in ['yes', 'y']
        epochs = input("训练轮数 (默认100): ") or "100"
        batch_size = input("Batch size (默认8): ") or "8"
        
        cmd = f"python train_kaist.py --epochs {epochs} --batch-size {batch_size}"
        if multimodal:
            cmd += " --multimodal"
        if distillation:
            cmd += " --distillation"
        
        run_command(cmd, "训练自定义配置")
    else:
        print("❌ 无效选择\n")
    
    # 步骤3: 查看结果
    print_section("步骤3: 查看结果")
    
    print("""
训练完成后，你可以:
1. 查看训练曲线（TensorBoard）
2. 对比实验结果
3. 测试模型
    """)
    
    view_choice = input("选择操作 (1-3, 或按Enter跳过): ")
    
    if view_choice == '1':
        cmd = "tensorboard --logdir runs/kaist_experiments"
        print(f"\n💻 命令: {cmd}")
        print("请在浏览器中打开 http://localhost:6006 查看训练曲线")
        print("按Ctrl+C停止TensorBoard\n")
        
        if input("是否启动? (yes/no): ").lower() in ['yes', 'y']:
            try:
                subprocess.run(cmd, shell=True)
            except KeyboardInterrupt:
                print("\n✅ TensorBoard已停止\n")
    
    elif view_choice == '2':
        cmd = "python run_experiments.py --config configs/kaist_config.yaml --compare-only"
        run_command(cmd, "对比实验结果")
    
    elif view_choice == '3':
        weights = input("请输入模型权重路径: ")
        source = input("请输入测试图像/视频路径: ")
        
        if weights and source:
            cmd = f"python detect.py --weights {weights} --source {source}"
            run_command(cmd, "测试模型")
    
    # 步骤4: 轨迹预测（可选）
    print_section("步骤4: 轨迹预测（可选）")
    
    print("""
如果你需要进行轨迹预测，需要:
1. 从检测结果提取轨迹数据
2. 训练轨迹预测模型
3. 进行轨迹预测
    """)
    
    if input("是否进行轨迹预测? (yes/no): ").lower() in ['yes', 'y']:
        train_traj = input("轨迹训练数据路径: ")
        val_traj = input("轨迹验证数据路径: ")
        
        if train_traj and val_traj:
            cmd = f"python trajectory_prediction/train.py --train-data {train_traj} --val-data {val_traj} --config configs/kaist_config.yaml"
            run_command(cmd, "训练轨迹预测模型")
    
    # 完成
    print_section("完成")
    
    print("""
✅ 示例流程完成!

下一步建议:
1. 查看完整文档: README_KAIST.md
2. 查看快速开始: QUICK_START.md
3. 查看配置说明: configs/kaist_config.yaml
4. 查看实验指南: MULTIMODAL_KD_GUIDE.md

如有问题，请查看文档或提交Issue。
    """)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n❌ 用户中断\n")
        sys.exit(0)

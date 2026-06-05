#!/usr/bin/env python3
"""
轨迹预测分析启动脚本
简化的入口点，包含预检查和用户友好的界面
"""

import sys
import time
from pathlib import Path

def print_banner():
    """打印启动横幅"""
    print("🚀" + "="*58 + "🚀")
    print("🎯 基于知识蒸馏的多模态行人轨迹预测分析 🎯")
    print("🚀" + "="*58 + "🚀")
    print()

def check_environment():
    """检查运行环境"""
    print("🔍 环境检查...")
    
    # 检查Python版本
    if sys.version_info < (3, 7):
        print("❌ Python版本过低，需要Python 3.7+")
        return False
    
    # 检查必要的包
    required_packages = ['torch', 'numpy', 'pandas', 'matplotlib', 'tqdm', 'yaml']
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        print(f"❌ 缺少必要的包: {', '.join(missing_packages)}")
        print("请运行: pip install torch numpy pandas matplotlib tqdm pyyaml")
        return False
    
    print("✅ 环境检查通过")
    return True

def show_analysis_info():
    """显示分析信息"""
    print("📋 分析流程:")
    print("  1️⃣ 使用四个检测模型进行检测")
    print("     - 单模态基线")
    print("     - 单模态+知识蒸馏") 
    print("     - 多模态基线")
    print("     - 渐进式多模态蒸馏")
    print()
    print("  2️⃣ 从检测结果生成轨迹数据")
    print("  3️⃣ 训练四个轨迹预测模型 (80 epochs)")
    print("  4️⃣ 评估并对比分析性能")
    print("  5️⃣ 生成详细报告和可视化图表")
    print()
    print("⏱️ 预计时间: 3-4小时 (RTX 4090)")
    print("💾 显存需求: ~12-16GB")
    print()

def confirm_start():
    """确认开始"""
    while True:
        response = input("🤔 是否开始分析? (y/n): ").lower().strip()
        if response in ['y', 'yes', '是']:
            return True
        elif response in ['n', 'no', '否']:
            return False
        else:
            print("请输入 y 或 n")

def run_pre_test():
    """运行预测试"""
    print("\n🧪 运行预测试...")
    try:
        from test_model_loading import test_model_loading, test_detection_scripts
        
        model_ok = test_model_loading()
        script_ok = test_detection_scripts()
        
        if model_ok and script_ok:
            print("✅ 预测试通过，可以开始分析")
            return True
        else:
            print("❌ 预测试失败，请修复问题后重试")
            return False
    except Exception as e:
        print(f"⚠️ 预测试出现异常: {e}")
        print("将尝试直接运行分析...")
        return True

def main():
    print_banner()
    
    # 环境检查
    if not check_environment():
        return
    
    # 显示分析信息
    show_analysis_info()
    
    # 确认开始
    if not confirm_start():
        print("👋 分析已取消")
        return
    
    # 运行预测试
    print("\n" + "="*60)
    if not run_pre_test():
        if not confirm_start():
            print("👋 分析已取消")
            return
    
    # 开始主要分析
    print("\n" + "="*60)
    print("🚀 开始主要分析流程...")
    print("="*60)
    
    try:
        from run_complete_trajectory_analysis import TrajectoryAnalysisPipeline
        
        pipeline = TrajectoryAnalysisPipeline()
        success = pipeline.run_complete_analysis()
        
        if success:
            print("\n🎉 分析完成！")
            print("\n📊 查看结果:")
            print("  📁 trajectory_analysis_results/")
            print("    ├── trajectory_analysis_results.csv  (数值结果)")
            print("    ├── trajectory_comparison.png        (对比图表)")
            print("    └── analysis_report.txt              (详细报告)")
            print("\n💡 可以用这些结果写论文了！")
        else:
            print("\n😞 分析未完全成功，请查看错误信息")
            
    except KeyboardInterrupt:
        print("\n\n⏹️ 用户中断了分析")
    except Exception as e:
        print(f"\n❌ 分析过程中出现异常: {e}")
        import traceback
        traceback.print_exc()

if __name__ == '__main__':
    main()
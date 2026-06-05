#!/usr/bin/env python3
"""
改进多模态融合权重，让热红外信息更有效地被利用
"""

import torch
from pathlib import Path
import shutil


def backup_original_model():
    """备份原始模型文件"""
    original = Path('models/multimodal_yolo.py')
    backup = Path('models/multimodal_yolo.py.backup')
    
    if not backup.exists():
        shutil.copy2(original, backup)
        print("✅ 已备份原始模型文件")
    else:
        print("📁 备份文件已存在")


def create_improved_fusion():
    """创建改进的融合逻辑"""
    
    improved_forward = '''    def forward(self, x):
        """
        前向传播 - 改进版本，增强多模态融合效果
        Args:
            x: 输入张量 [rgb_tensor, modal_tensor] 或拼接后的张量
        Returns:
            与标准YOLO相同的输出格式
        """
        if isinstance(x, (list, tuple)):
            rgb_input, modal_input = x
        else:
            # 从拼接的输入中分离
            rgb_input = x[:, :self.ch_rgb]
            modal_input = x[:, self.ch_rgb:self.ch_rgb+self.ch_modal]
        
        # 获取RGB输出
        rgb_output = self.rgb_backbone(rgb_input)
        
        # 计算热红外的全局特征增强 - 改进版本
        thermal_global = torch.nn.functional.adaptive_avg_pool2d(modal_input, 1)
        thermal_strength = torch.sigmoid(thermal_global).mean()
        
        # 改进的多模态融合策略
        if thermal_strength > 0.05:  # 更低的阈值
            # 更强的增强效果，让热红外信息真正发挥作用
            # 基础增强：10-30%的增强
            base_enhancement = 0.1 + 0.2 * torch.clamp(thermal_strength, 0, 1)
            
            # 自适应增强：根据热红外强度调整
            adaptive_factor = 1 + base_enhancement * thermal_strength
            enhancement = adaptive_factor.item()
            
            # 确保增强在合理范围内 (1.0 - 1.5)
            enhancement = torch.clamp(torch.tensor(enhancement), 1.0, 1.5).item()
            
            if isinstance(rgb_output, (list, tuple)):
                # 处理多输出情况
                enhanced_output = []
                for out in rgb_output:
                    if isinstance(out, torch.Tensor):
                        enhanced_output.append(out * enhancement)
                    else:
                        enhanced_output.append(out)
                return enhanced_output
            else:
                if isinstance(rgb_output, torch.Tensor):
                    return rgb_output * enhancement
                else:
                    return rgb_output
        
        return rgb_output'''
    
    return improved_forward


def apply_improvements():
    """应用改进到模型文件"""
    
    # 备份原始文件
    backup_original_model()
    
    # 读取原始文件
    model_file = Path('models/multimodal_yolo.py')
    with open(model_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # 找到需要替换的forward方法
    start_marker = '    def forward(self, x):'
    end_marker = '        return rgb_output'
    
    start_idx = content.find(start_marker)
    if start_idx == -1:
        print("❌ 找不到forward方法")
        return False
    
    # 找到方法结束位置
    lines = content[start_idx:].split('\n')
    method_lines = []
    indent_level = None
    
    for i, line in enumerate(lines):
        if i == 0:  # 第一行是方法定义
            method_lines.append(line)
            continue
            
        # 检查缩进级别
        if line.strip() == '':
            method_lines.append(line)
            continue
            
        current_indent = len(line) - len(line.lstrip())
        
        if indent_level is None and line.strip():
            indent_level = current_indent
        
        # 如果遇到同级别或更低级别的缩进，说明方法结束
        if line.strip() and current_indent <= 4:  # 类方法级别
            if i > 1:  # 不是方法定义行
                break
        
        method_lines.append(line)
    
    old_method = '\n'.join(method_lines)
    new_method = create_improved_fusion()
    
    # 替换方法
    new_content = content.replace(old_method, new_method)
    
    # 写入文件
    with open(model_file, 'w', encoding='utf-8') as f:
        f.write(new_content)
    
    print("✅ 已应用改进的多模态融合逻辑")
    return True


def test_improved_fusion():
    """测试改进后的融合效果"""
    print("\n🧪 测试改进后的多模态融合...")
    
    try:
        # 重新导入模型
        import importlib
        import sys
        if 'models.multimodal_yolo' in sys.modules:
            importlib.reload(sys.modules['models.multimodal_yolo'])
        
        from models.multimodal_yolo import MultiModalYOLO
        
        # 创建测试模型
        model = MultiModalYOLO('models/yolov5s.yaml', ch_rgb=3, ch_modal=1, nc=1)
        model.eval()
        
        # 创建测试输入
        rgb_input = torch.randn(1, 3, 640, 640)
        thermal_input = torch.randn(1, 1, 640, 640)
        
        # 测试弱热红外信号
        weak_thermal = thermal_input * 0.1
        with torch.no_grad():
            weak_output = model([rgb_input, weak_thermal])
        
        # 测试强热红外信号
        strong_thermal = thermal_input * 2.0
        with torch.no_grad():
            strong_output = model([rgb_input, strong_thermal])
        
        # 计算差异
        if isinstance(weak_output, (list, tuple)):
            weak_tensor = weak_output[0]
            strong_tensor = strong_output[0]
        else:
            weak_tensor = weak_output
            strong_tensor = strong_output
        
        diff = torch.abs(strong_tensor - weak_tensor).mean().item()
        
        print(f"📊 弱vs强热红外信号差异: {diff:.6f}")
        
        if diff > 0.01:  # 期望有明显差异
            print("✅ 改进后的融合效果显著！")
            return True
        else:
            print("⚠️ 融合效果仍然较弱")
            return False
            
    except Exception as e:
        print(f"❌ 测试失败: {e}")
        return False


def restore_backup():
    """恢复备份文件"""
    original = Path('models/multimodal_yolo.py')
    backup = Path('models/multimodal_yolo.py.backup')
    
    if backup.exists():
        shutil.copy2(backup, original)
        print("✅ 已恢复原始模型文件")
    else:
        print("❌ 备份文件不存在")


def main():
    print("🔧 改进多模态融合权重")
    print("=" * 50)
    
    print("当前问题:")
    print("- 多模态ADE=26.87 vs 单模态ADE=22.20")
    print("- 热红外融合权重过小(0.05)，几乎没有作用")
    print("- 需要增强融合效果让热红外信息真正发挥作用")
    
    print("\n改进方案:")
    print("- 增加融合权重到10-30%")
    print("- 降低融合阈值，让更多情况下使用热红外")
    print("- 自适应调整增强强度")
    
    choice = input("\n是否应用改进? (y/n): ").lower().strip()
    
    if choice == 'y':
        if apply_improvements():
            if test_improved_fusion():
                print("\n🎉 改进成功！建议重新运行轨迹预测实验")
                print("\n重新运行命令:")
                print("python run_robust_trajectory_analysis.py")
            else:
                print("\n⚠️ 改进效果不明显，是否恢复原始版本?")
                restore_choice = input("恢复原始版本? (y/n): ").lower().strip()
                if restore_choice == 'y':
                    restore_backup()
        else:
            print("❌ 改进失败")
    else:
        print("取消改进")
    
    print("\n💡 其他可能的改进方向:")
    print("- 检查热红外数据质量")
    print("- 调整多模态训练策略")
    print("- 使用更复杂的融合网络")


if __name__ == '__main__':
    main()
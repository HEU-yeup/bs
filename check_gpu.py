#!/usr/bin/env python3
"""
检查GPU和PyTorch配置
"""

import sys

print("="*80)
print("GPU和PyTorch环境检查")
print("="*80)

# 1. 检查PyTorch
try:
    import torch
    print(f"\n✅ PyTorch已安装")
    print(f"   版本: {torch.__version__}")
    print(f"   安装路径: {torch.__file__}")
except Exception as e:
    print(f"\n❌ PyTorch导入失败: {e}")
    sys.exit(1)

# 2. 检查CUDA
print(f"\n📦 CUDA配置:")
print(f"   PyTorch编译的CUDA版本: {torch.version.cuda}")
print(f"   CUDA是否可用: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"   CUDA设备数量: {torch.cuda.device_count()}")
    print(f"   当前CUDA设备: {torch.cuda.current_device()}")
    print(f"   GPU名称: {torch.cuda.get_device_name(0)}")
    print(f"   GPU显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    
    # 测试GPU
    try:
        x = torch.randn(3, 3).cuda()
        print(f"\n✅ GPU测试成功！")
        print(f"   测试张量: {x.device}")
    except Exception as e:
        print(f"\n❌ GPU测试失败: {e}")
else:
    print(f"\n⚠️  CUDA不可用，原因可能是:")
    print(f"   1. PyTorch是CPU版本")
    print(f"   2. CUDA驱动版本不兼容")
    print(f"   3. GPU不被当前PyTorch版本支持")

# 3. 检查cuDNN
print(f"\n📦 cuDNN配置:")
print(f"   cuDNN是否可用: {torch.backends.cudnn.enabled}")
if torch.backends.cudnn.enabled:
    print(f"   cuDNN版本: {torch.backends.cudnn.version()}")

# 4. 推荐方案
print("\n" + "="*80)
print("💡 解决方案")
print("="*80)

if not torch.cuda.is_available():
    print("\n你的PyTorch无法使用GPU，需要重新安装支持CUDA的版本。")
    print("\n推荐安装命令（RTX 5060需要CUDA 12.1+）：")
    print("\n方法1（pip，推荐）：")
    print("  pip uninstall torch torchvision torchaudio -y")
    print("  pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121")
    print("\n方法2（conda）：")
    print("  conda install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia")
    print("\n安装后重新运行此脚本验证。")
else:
    print("\n✅ GPU配置正常！可以使用GPU训练。")
    print("\n修改配置文件启用GPU：")
    print("  configs/kaist_config.yaml 中将 device: 'cpu' 改为 device: '0'")

print("="*80)

"""
测试多模态训练是否能启动
"""

import torch
from pathlib import Path
import sys

# 添加项目路径
FILE = Path(__file__).resolve()
ROOT = FILE.parents[0]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from utils.multimodal_datasets import create_multimodal_dataloader
from models.multimodal_yolo import create_multimodal_model
from utils.general import colorstr

def test_multimodal_training():
    """测试多模态训练流程"""
    
    print(colorstr('Testing multimodal training setup...'))
    
    # 1. 测试数据加载
    print("\n1. Testing dataloader...")
    try:
        dataloader, dataset = create_multimodal_dataloader(
            path='dataset/images',
            thermal_dir='dataset/images_thermal',
            imgsz=640,
            batch_size=2,
            stride=32,
            augment=False,
            cache=False,
            rect=False,
            rank=-1,
            workers=0,  # 强制为0
            prefix='test: '
        )
        print(f"✅ Dataloader created: {len(dataset)} samples")
    except Exception as e:
        print(f"❌ Dataloader failed: {e}")
        return False
    
    # 2. 测试模型创建
    print("\n2. Testing model creation...")
    try:
        model = create_multimodal_model(
            cfg='models/yolov5s.yaml',
            ch_rgb=3,
            ch_modal=1,
            nc=1,
            fusion_type='attention',
            fusion_layers=[2, 4, 6]
        )
        device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        model = model.to(device)
        print(f"✅ Model created on {device}")
        print(f"   Model has stride: {hasattr(model, 'stride')}")
    except Exception as e:
        print(f"❌ Model creation failed: {e}")
        return False
    
    # 3. 测试加载一个batch
    print("\n3. Testing batch loading...")
    try:
        for i, (rgb_imgs, thermal_imgs, labels, paths, shapes) in enumerate(dataloader):
            print(f"✅ Batch loaded:")
            print(f"   RGB: {rgb_imgs.shape}")
            print(f"   Thermal: {thermal_imgs.shape}")
            print(f"   Labels: {labels.shape}")
            break
    except Exception as e:
        print(f"❌ Batch loading failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # 4. 测试前向传播
    print("\n4. Testing forward pass...")
    try:
        model.eval()
        with torch.no_grad():
            rgb_imgs = rgb_imgs.to(device).float() / 255.0
            thermal_imgs = thermal_imgs.to(device).float()
            
            # 多模态输入
            output = model([rgb_imgs, thermal_imgs])
            print(f"✅ Forward pass successful")
            if isinstance(output, (tuple, list)):
                print(f"   Output: {len(output)} elements")
                for j, o in enumerate(output):
                    if isinstance(o, torch.Tensor):
                        print(f"   Output[{j}]: {o.shape}")
            else:
                print(f"   Output shape: {output.shape}")
    except Exception as e:
        print(f"❌ Forward pass failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    print("\n" + colorstr('green', 'bold', '✅ All tests PASSED!'))
    print("\nYou can now start training with:")
    print("python train_kaist.py --experiment experiment_3_multimodal_baseline")
    return True


if __name__ == '__main__':
    success = test_multimodal_training()
    exit(0 if success else 1)

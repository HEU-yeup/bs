"""
测试多模态数据加载
"""

import torch
from pathlib import Path
from utils.multimodal_datasets import create_multimodal_dataloader
from utils.general import colorstr

def test_multimodal_dataloader():
    """测试多模态数据加载器"""
    
    print(colorstr('Testing multimodal dataloader...'))
    
    # 配置
    data_path = 'dataset/images'
    thermal_dir = 'dataset/images_thermal'
    imgsz = 640
    batch_size = 2
    stride = 32
    
    # 检查路径
    if not Path(data_path).exists():
        print(f"❌ RGB data path not found: {data_path}")
        return False
    
    if not Path(thermal_dir).exists():
        print(f"❌ Thermal data path not found: {thermal_dir}")
        return False
    
    print(f"✅ RGB data path: {data_path}")
    print(f"✅ Thermal data path: {thermal_dir}")
    
    try:
        # 创建数据加载器
        print("\nCreating multimodal dataloader...")
        dataloader, dataset = create_multimodal_dataloader(
            path=data_path,
            thermal_dir=thermal_dir,
            imgsz=imgsz,
            batch_size=batch_size,
            stride=stride,
            augment=False,
            cache=False,
            rect=False,
            rank=-1,
            workers=0,  # 使用0避免多进程问题
            prefix='test: '
        )
        
        print(f"✅ Dataloader created successfully")
        print(f"   Dataset size: {len(dataset)}")
        print(f"   Batch size: {batch_size}")
        
        # 测试加载一个batch
        print("\nLoading first batch...")
        for i, (rgb_imgs, thermal_imgs, labels, paths, shapes) in enumerate(dataloader):
            print(f"✅ Batch {i} loaded successfully")
            print(f"   RGB images shape: {rgb_imgs.shape}")
            print(f"   Thermal images shape: {thermal_imgs.shape}")
            print(f"   Labels shape: {labels.shape}")
            print(f"   Paths: {len(paths)}")
            
            # 检查数据范围
            print(f"   RGB range: [{rgb_imgs.min():.3f}, {rgb_imgs.max():.3f}]")
            print(f"   Thermal range: [{thermal_imgs.min():.3f}, {thermal_imgs.max():.3f}]")
            
            if i >= 2:  # 只测试前3个batch
                break
        
        print("\n" + colorstr('green', 'bold', '✅ Multimodal dataloader test PASSED!'))
        return True
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == '__main__':
    success = test_multimodal_dataloader()
    exit(0 if success else 1)

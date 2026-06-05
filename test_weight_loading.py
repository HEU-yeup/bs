"""
测试多模态模型权重加载
"""

import torch
from pathlib import Path
from models.multimodal_yolo import create_multimodal_model

def test_weight_loading():
    print("Testing multimodal model weight loading...")
    
    # 1. 创建多模态模型
    print("\n1. Creating multimodal model...")
    model = create_multimodal_model(
        cfg='models/yolov5s.yaml',
        ch_rgb=3,
        ch_modal=1,
        nc=1,
        fusion_type='attention',
        fusion_layers=[2, 4, 6]
    )
    print(f"✅ Model created")
    print(f"   RGB backbone layers: {len(list(model.rgb_backbone.parameters()))}")
    print(f"   Modal backbone layers: {len(list(model.modal_backbone.parameters()))}")
    
    # 2. 加载预训练权重
    print("\n2. Loading pretrained weights...")
    weights_path = 'yolov5s.pt'
    
    if not Path(weights_path).exists():
        print(f"❌ Weights file not found: {weights_path}")
        return False
    
    ckpt = torch.load(weights_path, map_location='cpu', weights_only=False)
    print(f"✅ Checkpoint loaded")
    print(f"   Checkpoint type: {type(ckpt)}")
    print(f"   Checkpoint keys: {ckpt.keys() if isinstance(ckpt, dict) else 'N/A'}")
    
    # 3. 提取state_dict
    if isinstance(ckpt, dict) and 'model' in ckpt:
        state_dict = ckpt['model'].state_dict()
        print(f"✅ Using ckpt['model'].state_dict()")
    elif isinstance(ckpt, dict):
        state_dict = ckpt
        print(f"✅ Using ckpt directly as state_dict")
    else:
        state_dict = ckpt.state_dict() if hasattr(ckpt, 'state_dict') else {}
        print(f"✅ Using ckpt.state_dict()")
    
    print(f"   State dict layers: {len(state_dict)}")
    print(f"   First 5 keys: {list(state_dict.keys())[:5]}")
    
    # 4. 匹配RGB backbone
    print("\n3. Matching RGB backbone layers...")
    rgb_backbone_dict = model.rgb_backbone.state_dict()
    print(f"   RGB backbone layers: {len(rgb_backbone_dict)}")
    print(f"   First 5 keys: {list(rgb_backbone_dict.keys())[:5]}")
    
    pretrained_dict = {}
    for k, v in state_dict.items():
        if k in rgb_backbone_dict:
            if v.shape == rgb_backbone_dict[k].shape:
                pretrained_dict[k] = v
    
    print(f"\n4. Matching results:")
    print(f"   Matched layers: {len(pretrained_dict)}/{len(state_dict)}")
    
    if len(pretrained_dict) > 0:
        print(f"   ✅ SUCCESS: {len(pretrained_dict)} layers matched")
        print(f"   Sample matched keys: {list(pretrained_dict.keys())[:5]}")
        
        # 5. 加载权重
        model.rgb_backbone.load_state_dict(pretrained_dict, strict=False)
        print(f"   ✅ Weights loaded into RGB backbone")
        
        # 6. 测试前向传播
        print("\n5. Testing forward pass...")
        rgb_input = torch.randn(1, 3, 640, 640)
        thermal_input = torch.randn(1, 1, 640, 640)
        
        model.eval()
        with torch.no_grad():
            output = model([rgb_input, thermal_input])
        
        print(f"   ✅ Forward pass successful")
        if isinstance(output, (tuple, list)):
            print(f"   Output: {len(output)} elements")
            for i, o in enumerate(output):
                if isinstance(o, torch.Tensor):
                    print(f"   Output[{i}]: {o.shape}")
        else:
            print(f"   Output shape: {output.shape}")
        
        return True
    else:
        print(f"   ❌ FAILED: No layers matched!")
        print(f"   This means the model will be randomly initialized")
        return False


if __name__ == '__main__':
    success = test_weight_loading()
    if success:
        print("\n✅ Weight loading test PASSED")
        print("The model should work correctly in training")
    else:
        print("\n❌ Weight loading test FAILED")
        print("The model will not have pretrained weights")
    
    exit(0 if success else 1)

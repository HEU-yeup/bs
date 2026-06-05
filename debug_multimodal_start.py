"""
调试多模态训练启动过程
"""

import sys
import argparse
import yaml
from pathlib import Path

# 添加项目路径
FILE = Path(__file__).resolve()
ROOT = FILE.parents[0]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

def main():
    print("="*80)
    print("调试多模态训练启动")
    print("="*80)
    
    # 1. 加载配置
    print("\n1. 加载配置文件...")
    config_file = 'configs/kaist_config.yaml'
    with open(config_file, encoding='utf-8') as f:
        all_config = yaml.safe_load(f)
    
    base_config = all_config['base']
    exp_config = all_config['experiment_3_multimodal_baseline']
    
    # 合并配置
    config = {**base_config, **exp_config}
    
    print(f"✅ 配置加载成功")
    print(f"   multimodal: {config.get('multimodal')}")
    print(f"   weights: {config.get('weights')}")
    print(f"   cfg: {config.get('cfg')}")
    
    # 2. 创建opt对象
    print("\n2. 创建训练参数...")
    opt = argparse.Namespace(**config)
    print(f"✅ 参数创建成功")
    print(f"   opt.multimodal: {opt.multimodal}")
    print(f"   opt.weights: {opt.weights}")
    
    # 3. 模拟UnifiedTrainer初始化
    print("\n3. 模拟模型创建...")
    
    from models.multimodal_yolo import create_multimodal_model
    from models.yolo import Model
    import torch
    
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    nc = 1  # KAIST单类别
    
    if opt.multimodal:
        print("   创建多模态模型...")
        model = create_multimodal_model(
            cfg=opt.cfg,
            ch_rgb=3,
            ch_modal=opt.modal_channels,
            nc=nc,
            fusion_type=opt.fusion_type,
            fusion_layers=opt.fusion_layers
        )
        print(f"   ✅ 多模态模型创建成功")
        
        # 4. 加载权重
        print("\n4. 加载预训练权重...")
        if opt.weights and Path(opt.weights).exists():
            print(f"   从 {opt.weights} 加载权重...")
            ckpt = torch.load(opt.weights, map_location=device, weights_only=False)
            
            # 处理checkpoint格式
            if isinstance(ckpt, dict) and 'model' in ckpt:
                state_dict = ckpt['model'].state_dict()
                print(f"   ✅ 使用 ckpt['model'].state_dict()")
            elif isinstance(ckpt, dict):
                state_dict = ckpt
                print(f"   ✅ 使用 ckpt 作为 state_dict")
            else:
                state_dict = ckpt.state_dict() if hasattr(ckpt, 'state_dict') else {}
                print(f"   ✅ 使用 ckpt.state_dict()")
            
            print(f"   State dict 层数: {len(state_dict)}")
            
            # 匹配RGB backbone
            rgb_backbone_dict = model.rgb_backbone.state_dict()
            print(f"   RGB backbone 层数: {len(rgb_backbone_dict)}")
            
            pretrained_dict = {}
            for k, v in state_dict.items():
                if k in rgb_backbone_dict:
                    if v.shape == rgb_backbone_dict[k].shape:
                        pretrained_dict[k] = v
            
            print(f"\n   匹配结果:")
            print(f"   ✅ 匹配层数: {len(pretrained_dict)}/{len(state_dict)}")
            
            if len(pretrained_dict) > 0:
                rgb_backbone_dict.update(pretrained_dict)
                model.rgb_backbone.load_state_dict(rgb_backbone_dict, strict=False)
                print(f"   ✅ 权重已加载到 RGB backbone")
                
                # 5. 测试前向传播
                print("\n5. 测试前向传播...")
                model = model.to(device)
                model.eval()
                
                rgb_input = torch.randn(1, 3, 640, 640).to(device)
                thermal_input = torch.randn(1, 1, 640, 640).to(device)
                
                with torch.no_grad():
                    output = model([rgb_input, thermal_input])
                
                print(f"   ✅ 前向传播成功")
                if isinstance(output, (tuple, list)):
                    print(f"   输出: {len(output)} 个元素")
                    if len(output) > 0 and isinstance(output[0], torch.Tensor):
                        print(f"   Output[0] shape: {output[0].shape}")
                        print(f"   Output[0] 有效值: {(output[0] != 0).any()}")
                
                print("\n" + "="*80)
                print("✅ 所有检查通过!")
                print("模型应该能正常训练和预测")
                print("="*80)
                return True
            else:
                print(f"   ❌ 没有匹配的层!")
                return False
        else:
            print(f"   ❌ 权重文件不存在: {opt.weights}")
            return False
    else:
        print("   ❌ 不是多模态模式")
        return False


if __name__ == '__main__':
    success = main()
    exit(0 if success else 1)

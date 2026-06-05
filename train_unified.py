#!/usr/bin/env python3
"""
统一训练脚本 - 支持单模态/多模态 + 是否知识蒸馏的4种组合

训练模式:
1. 单模态 + 无蒸馏 (baseline)
2. 单模态 + 知识蒸馏
3. 多模态 + 无蒸馏
4. 多模态 + 知识蒸馏

使用方法:
    # 单模态无蒸馏 (baseline)
    python train_unified.py --data data/mydata.yaml --multimodal False --distillation False
    
    # 单模态知识蒸馏
    python train_unified.py --data data/mydata.yaml --multimodal False --distillation True --teacher-weights yolov5l.pt
    
    # 多模态无蒸馏
    python train_unified.py --data data/mydata.yaml --multimodal True --distillation False --modal-data data/thermal
    
    # 多模态知识蒸馏
    python train_unified.py --data data/mydata.yaml --multimodal True --distillation True --teacher-weights yolov5l.pt --modal-data data/thermal
"""

import argparse
import logging
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.cuda import amp
from tqdm import tqdm

FILE = Path(__file__).resolve()
ROOT = FILE.parents[0]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from models.yolo import Model
from models.multimodal_yolo import create_multimodal_model
from utils.datasets import create_dataloader
from utils.general import init_seeds, check_dataset, colorstr, increment_path, check_img_size
from utils.loss import ComputeLoss, compute_distillation_output_loss
from utils.torch_utils import select_device, ModelEMA
from utils.metrics import fitness
from utils.loggers import Loggers
from utils.callbacks import Callbacks

LOGGER = logging.getLogger(__name__)


class UnifiedTrainer:
    """统一训练器 - 支持4种训练模式"""
    
    def __init__(self, opt):
        self.opt = opt
        self.device = select_device(opt.device, batch_size=opt.batch_size)
        
        # 训练模式标识
        self.multimodal = opt.multimodal
        self.distillation = opt.distillation
        
        # 设置保存目录
        self.save_dir = self._setup_save_dir()
        
        # 初始化日志
        self.logger = self._setup_logger()
        
        # 加载超参数
        self.hyp = self._load_hyperparameters()
        
        # 加载数据配置
        self.data_dict = self._load_data_config()
        
        # 创建模型
        self.model = self._create_model()
        
        # 将超参数附加到模型（损失函数需要）
        self.model.hyp = self.hyp
        self.model.nc = self.data_dict['nc']
        self.model.names = self.data_dict['names']
        
        # 创建教师模型（如果使用蒸馏）
        self.teacher_model = self._create_teacher_model() if self.distillation else None
        
        # 创建数据加载器
        self.train_loader, self.val_loader = self._create_dataloaders()
        
        # 创建损失函数
        self.compute_loss = ComputeLoss(self.model)
        
        # 创建优化器
        self.optimizer = self._create_optimizer()
        
        # 创建学习率调度器
        self.scheduler = self._create_scheduler()
        
        # EMA
        self.ema = ModelEMA(self.model) if opt.ema else None
        
        # 日志记录器
        self.loggers = Loggers(self.save_dir, opt.weights, opt, self.hyp, LOGGER)
        self.callbacks = Callbacks()
        
    def _setup_save_dir(self):
        """设置保存目录"""
        # 根据训练模式命名
        mode_name = ""
        if self.multimodal:
            mode_name += "multimodal"
        else:
            mode_name += "single"
            
        if self.distillation:
            mode_name += "_kd"
        else:
            mode_name += "_baseline"
        
        save_dir = Path(self.opt.project) / mode_name
        if self.opt.exist_ok and save_dir.exists():
            # 如果允许覆盖且目录存在，直接使用现有目录
            pass
        else:
            # 否则使用increment_path逻辑
            save_dir = increment_path(save_dir, exist_ok=self.opt.exist_ok)
        save_dir.mkdir(parents=True, exist_ok=True)
        
        # 创建weights目录
        (save_dir / 'weights').mkdir(parents=True, exist_ok=True)
        
        return save_dir
    
    def _setup_logger(self):
        """设置日志"""
        logging.basicConfig(
            format='%(message)s',
            level=logging.INFO
        )
        return LOGGER
    
    def _load_hyperparameters(self):
        """加载超参数"""
        with open(self.opt.hyp, errors='ignore') as f:
            hyp = yaml.safe_load(f)
        
        # 保存超参数
        with open(self.save_dir / 'hyp.yaml', 'w') as f:
            yaml.safe_dump(hyp, f, sort_keys=False)
        
        # 保存训练选项
        with open(self.save_dir / 'opt.yaml', 'w') as f:
            yaml.safe_dump(vars(self.opt), f, sort_keys=False)
        
        LOGGER.info(colorstr('hyperparameters: ') + ', '.join(f'{k}={v}' for k, v in hyp.items()))
        
        return hyp
    
    def _load_data_config(self):
        """加载数据配置"""
        with open(self.opt.data, errors='ignore') as f:
            data_dict = yaml.safe_load(f)
        
        # 检查数据集
        data_dict = check_dataset(data_dict)
        
        return data_dict
    
    def _create_model(self):
        """创建学生模型"""
        nc = int(self.data_dict['nc'])  # 类别数
        
        if self.multimodal:
            # 创建多模态模型
            LOGGER.info(colorstr('Creating multimodal model...'))
            model = create_multimodal_model(
                cfg=self.opt.cfg,
                ch_rgb=3,
                ch_modal=self.opt.modal_channels,
                nc=nc,
                fusion_type=self.opt.fusion_type,
                fusion_layers=self.opt.fusion_layers
            )
            
            # 多模态模型的权重加载策略
            if self.opt.weights and Path(self.opt.weights).exists():
                LOGGER.info(f'Loading weights from {self.opt.weights}')
                ckpt = torch.load(self.opt.weights, map_location=self.device, weights_only=False)
                
                # 检查是否是多模态checkpoint
                is_multimodal_checkpoint = False
                if isinstance(ckpt, dict) and 'model' in ckpt:
                    # 检查是否包含多模态结构
                    model_state = ckpt['model']
                    if hasattr(model_state, 'state_dict'):
                        state_dict = model_state.state_dict()
                    else:
                        state_dict = ckpt['model'] if isinstance(ckpt['model'], dict) else {}
                    
                    # 检查是否有多模态相关的键
                    multimodal_keys = [k for k in state_dict.keys() if 'modal_backbone' in k or 'fusion' in k]
                    is_multimodal_checkpoint = len(multimodal_keys) > 0
                
                if is_multimodal_checkpoint:
                    # 从多模态checkpoint加载完整模型 (渐进式训练)
                    LOGGER.info('🔄 Loading from multimodal checkpoint (progressive training)')
                    try:
                        if hasattr(ckpt['model'], 'state_dict'):
                            model.load_state_dict(ckpt['model'].state_dict(), strict=False)
                        else:
                            model.load_state_dict(ckpt['model'], strict=False)
                        LOGGER.info('✅ Successfully loaded multimodal checkpoint')
                    except Exception as e:
                        LOGGER.warning(f'⚠️ Partial loading due to: {e}')
                        # 尝试部分加载
                        model_dict = model.state_dict()
                        pretrained_dict = {k: v for k, v in state_dict.items() 
                                         if k in model_dict and v.shape == model_dict[k].shape}
                        model_dict.update(pretrained_dict)
                        model.load_state_dict(model_dict)
                        LOGGER.info(f'✅ Partially loaded {len(pretrained_dict)} layers')
                else:
                    # 从COCO预训练权重加载RGB分支
                    LOGGER.info('🔄 Loading COCO pretrained weights for RGB backbone')
                    state_dict = ckpt if isinstance(ckpt, dict) and 'model' not in ckpt else ckpt.get('model', {})
                    if hasattr(state_dict, 'state_dict'):
                        state_dict = state_dict.state_dict()
                    
                    # 只加载RGB backbone的权重
                    rgb_backbone_dict = model.rgb_backbone.state_dict()
                    pretrained_dict = {}
                    skipped = 0
                    
                    for k, v in state_dict.items():
                        if k in rgb_backbone_dict and v.shape == rgb_backbone_dict[k].shape:
                            pretrained_dict[k] = v
                        else:
                            skipped += 1
                    
                    if len(pretrained_dict) > 0:
                        rgb_backbone_dict.update(pretrained_dict)
                        model.rgb_backbone.load_state_dict(rgb_backbone_dict, strict=False)
                        LOGGER.info(f'✅ Loaded {len(pretrained_dict)}/{len(state_dict)} layers for RGB backbone')
                    else:
                        LOGGER.warning('⚠️ No matching layers found, using random initialization')
        else:
            # 创建单模态模型
            LOGGER.info(colorstr('Creating single-modal model...'))
            model = Model(self.opt.cfg, ch=3, nc=nc)
            
            # 加载预训练权重
            if self.opt.weights and Path(self.opt.weights).exists():
                ckpt = torch.load(self.opt.weights, map_location=self.device, weights_only=False)
                if 'model' in ckpt:
                    # 智能加载：排除检测头（最后一层）
                    state_dict = ckpt['model'].state_dict()
                    model_dict = model.state_dict()
                    
                    # 过滤掉不匹配的层（主要是检测头）
                    pretrained_dict = {}
                    for k, v in state_dict.items():
                        if k in model_dict:
                            if v.shape == model_dict[k].shape:
                                pretrained_dict[k] = v
                            else:
                                LOGGER.info(f'Skipping layer {k} (shape mismatch: {v.shape} vs {model_dict[k].shape})')
                        else:
                            LOGGER.info(f'Skipping layer {k} (not in model)')
                    
                    # 更新模型权重
                    model_dict.update(pretrained_dict)
                    model.load_state_dict(model_dict)
                    LOGGER.info(f'Loaded {len(pretrained_dict)}/{len(state_dict)} layers from {self.opt.weights}')
        
        model = model.to(self.device)
        
        return model
    
    def _create_teacher_model(self):
        """创建教师模型（用于知识蒸馏）"""
        if not self.opt.teacher_weights:
            raise ValueError("Teacher weights must be provided for distillation!")
        
        LOGGER.info(colorstr('Creating teacher model for distillation...'))
        
        # 检查是否是多模态教师
        teacher_multimodal = getattr(self.opt, 'teacher_multimodal', False)
        
        if teacher_multimodal:
            # 创建多模态教师模型
            LOGGER.info('Creating multimodal teacher model...')
            teacher_model = create_multimodal_model(
                cfg=self.opt.teacher_cfg if self.opt.teacher_cfg else self.opt.cfg,
                ch_rgb=3,
                ch_modal=getattr(self.opt, 'teacher_modal_channels', 1),
                nc=self.data_dict['nc'],
                fusion_type=getattr(self.opt, 'teacher_fusion_type', 'attention'),
                fusion_layers=getattr(self.opt, 'teacher_fusion_layers', [2, 4])
            )
            
            # 加载多模态教师权重
            ckpt = torch.load(self.opt.teacher_weights, map_location=self.device, weights_only=False)
            if 'model' in ckpt:
                if hasattr(ckpt['model'], 'state_dict'):
                    teacher_model.load_state_dict(ckpt['model'].state_dict(), strict=False)
                else:
                    teacher_model.load_state_dict(ckpt['model'], strict=False)
            else:
                teacher_model.load_state_dict(ckpt, strict=False)
            
            LOGGER.info(f'Loaded multimodal teacher from {self.opt.teacher_weights}')
        else:
            # 创建单模态教师模型
            LOGGER.info('Creating single-modal teacher model...')
            
            # 加载教师权重检查点
            ckpt = torch.load(self.opt.teacher_weights, map_location=self.device, weights_only=False)
            
            # 检查checkpoint格式并创建教师模型
            if 'model' in ckpt:
                if hasattr(ckpt['model'], 'float'):
                    # 如果是完整的模型对象
                    teacher_model = ckpt['model'].float()
                    teacher_nc = teacher_model.model[-1].nc if hasattr(teacher_model.model[-1], 'nc') else 80
                else:
                    # 如果是state_dict，需要创建模型结构
                    LOGGER.info("Loading state_dict, creating teacher model structure...")
                    teacher_cfg = self.opt.teacher_cfg if self.opt.teacher_cfg else 'models/yolov5s.yaml'
                    teacher_nc = self.data_dict['nc']  # 使用相同的类别数
                    teacher_model = Model(teacher_cfg, ch=3, nc=teacher_nc)
                    
                    # 加载state_dict
                    if isinstance(ckpt['model'], dict):
                        teacher_model.load_state_dict(ckpt['model'], strict=False)
                    else:
                        # 如果ckpt['model']是模型对象但没有float方法
                        teacher_model.load_state_dict(ckpt['model'].state_dict(), strict=False)
            else:
                # 如果检查点只包含state_dict,需要创建模型
                LOGGER.info("Checkpoint contains only state_dict, creating teacher model...")
                teacher_nc = self.data_dict['nc']
                teacher_cfg = self.opt.teacher_cfg if self.opt.teacher_cfg else 'models/yolov5s.yaml'
                teacher_model = Model(teacher_cfg, ch=3, nc=teacher_nc)
                teacher_model.load_state_dict(ckpt, strict=False)
            
            LOGGER.info(f'Teacher model: {teacher_nc} classes, Student model: {self.data_dict["nc"]} classes')
            LOGGER.info(f'Loaded single-modal teacher from {self.opt.teacher_weights}')
        
        teacher_model = teacher_model.to(self.device)
        
        # 强制重置Detect层的grid缓存（仅对单模态教师）
        if not teacher_multimodal:
            try:
                detect_layer = teacher_model.model[-1]
                if hasattr(detect_layer, 'grid'):
                    # 使用__dict__直接修改,绕过buffer检查
                    detect_layer.__dict__['grid'] = [torch.empty(0).to(self.device) for _ in range(detect_layer.nl)]
                    detect_layer.__dict__['anchor_grid'] = [torch.empty(0).to(self.device) for _ in range(detect_layer.nl)]
                
                # 确保Detect层有必要的属性(兼容不同版本)
                if not hasattr(detect_layer, 'inplace'):
                    detect_layer.inplace = True
                if not hasattr(detect_layer, 'onnx_dynamic'):
                    detect_layer.onnx_dynamic = False
            except Exception as e:
                LOGGER.warning(f"Could not reset teacher model grid cache: {e}")
        
        teacher_model.eval()  # 设为评估模式
        
        # 冻结教师模型参数
        for param in teacher_model.parameters():
            param.requires_grad = False
        
        return teacher_model
    
    def _create_dataloaders(self):
        """创建数据加载器"""
        gs = max(int(self.model.stride.max()), 32)  # grid size
        imgsz = check_img_size(self.opt.imgsz, gs, floor=gs * 2)
        
        if self.multimodal:
            # 多模态数据加载
            from utils.multimodal_datasets import create_multimodal_dataloader
            
            thermal_dir = self.opt.modal_data if self.opt.modal_data else self.data_dict.get('thermal_dir', '')
            if not thermal_dir:
                raise ValueError("Thermal data directory not specified for multimodal training!")
            
            LOGGER.info(f"Loading multimodal data: RGB + Thermal from {thermal_dir}")
            
            # 训练集
            train_loader, dataset = create_multimodal_dataloader(
                self.data_dict['train'],
                thermal_dir,
                imgsz,
                self.opt.batch_size // self.opt.world_size,
                gs,
                hyp=self.hyp,
                augment=True,
                cache=self.opt.cache,
                rect=self.opt.rect,
                rank=-1,
                workers=self.opt.workers,
                image_weights=self.opt.image_weights,
                quad=self.opt.quad,
                prefix=colorstr('train: ')
            )
            
            # 验证集
            val_loader, _ = create_multimodal_dataloader(
                self.data_dict['val'],
                thermal_dir,
                imgsz,
                self.opt.batch_size // self.opt.world_size * 2,
                gs,
                hyp=self.hyp,
                cache=self.opt.cache and not self.opt.noval,
                rect=True,
                rank=-1,
                workers=self.opt.workers * 2,
                pad=0.5,
                prefix=colorstr('val: ')
            )
        else:
            # 单模态数据加载
            train_loader, dataset = create_dataloader(
                self.data_dict['train'],
                imgsz,
                self.opt.batch_size // self.opt.world_size,
                gs,
                hyp=self.hyp,
                augment=True,
                cache=self.opt.cache,
                rect=self.opt.rect,
                rank=-1,
                workers=self.opt.workers,
                image_weights=self.opt.image_weights,
                quad=self.opt.quad,
                prefix=colorstr('train: ')
            )
            
            # 验证集
            val_loader = create_dataloader(
                self.data_dict['val'],
                imgsz,
                self.opt.batch_size // self.opt.world_size * 2,
                gs,
                hyp=self.hyp,
                cache=self.opt.cache and not self.opt.noval,
                rect=True,
                rank=-1,
                workers=self.opt.workers * 2,
                pad=0.5,
                prefix=colorstr('val: ')
            )[0]
        
        return train_loader, val_loader
    
    def _create_optimizer(self):
        """创建优化器"""
        nbs = 64  # nominal batch size
        accumulate = max(round(nbs / self.opt.batch_size), 1)
        self.hyp['weight_decay'] *= self.opt.batch_size * accumulate / nbs
        
        g0, g1, g2 = [], [], []  # optimizer parameter groups
        for v in self.model.modules():
            if hasattr(v, 'bias') and isinstance(v.bias, nn.Parameter):
                g2.append(v.bias)
            if isinstance(v, nn.BatchNorm2d):
                g0.append(v.weight)
            elif hasattr(v, 'weight') and isinstance(v.weight, nn.Parameter):
                g1.append(v.weight)
        
        optimizer = torch.optim.SGD(g0, lr=self.hyp['lr0'], momentum=self.hyp['momentum'], nesterov=True)
        optimizer.add_param_group({'params': g1, 'weight_decay': self.hyp['weight_decay']})
        optimizer.add_param_group({'params': g2})
        
        LOGGER.info(f"{colorstr('optimizer:')} SGD with parameter groups "
                   f"{len(g0)} weight, {len(g1)} weight (no decay), {len(g2)} bias")
        
        return optimizer
    
    def _create_scheduler(self):
        """创建学习率调度器"""
        lf = lambda x: (1 - x / self.opt.epochs) * (1.0 - self.hyp['lrf']) + self.hyp['lrf']
        scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda=lf)
        return scheduler
    
    def train_epoch(self, epoch):
        """训练一个epoch"""
        self.model.train()
        
        # 根据是否使用蒸馏决定损失维度
        n_loss = 4 if self.distillation else 3  # box, obj, cls, (distill)
        mloss = torch.zeros(n_loss, device=self.device)  # mean losses
        
        LOGGER.info(f'\nEpoch {epoch}/{self.opt.epochs - 1}')
        if self.multimodal:
            LOGGER.info('Loading first batch (multimodal data, may take a moment)...')
        
        pbar = enumerate(self.train_loader)
        pbar = tqdm(pbar, total=len(self.train_loader), bar_format='{l_bar}{bar:10}{r_bar}{bar:-10b}')
        
        self.optimizer.zero_grad()
        
        for i, batch_data in pbar:
            # 处理多模态或单模态输入
            if self.multimodal:
                # 多模态: (rgb_imgs, thermal_imgs, targets, paths, shapes)
                rgb_imgs, thermal_imgs, targets, paths, _ = batch_data
                rgb_imgs = rgb_imgs.to(self.device, non_blocking=True).float() / 255.0
                thermal_imgs = thermal_imgs.to(self.device, non_blocking=True).float()  # 已归一化
                imgs = [rgb_imgs, thermal_imgs]  # 多模态输入
            else:
                # 单模态: (imgs, targets, paths, shapes)
                imgs, targets, paths, _ = batch_data
                imgs = imgs.to(self.device, non_blocking=True).float() / 255.0
            
            # 前向传播
            with amp.autocast(enabled=False):  # 禁用混合精度，避免剪枝模型数值不稳定
                pred = self.model(imgs)
                
                # 计算损失
                loss, loss_items = self.compute_loss(pred, targets.to(self.device))
                
                # 如果使用知识蒸馏，添加蒸馏损失
                if self.distillation and self.teacher_model is not None:
                    with torch.no_grad():
                        # 检查教师模型类型
                        teacher_multimodal = getattr(self.opt, 'teacher_multimodal', False)
                        
                        if teacher_multimodal:
                            # 多模态教师：使用相同的多模态输入
                            teacher_pred = self.teacher_model(imgs)
                        else:
                            # 单模态教师：只使用RGB输入
                            teacher_input = rgb_imgs if self.multimodal else imgs
                            teacher_pred = self.teacher_model(teacher_input)
                    
                    # 提取训练输出用于蒸馏
                    # YOLOv5输出格式: (inference_output, train_output) 或 train_output
                    # train_output是包含3个检测层的列表
                    student_train_out = pred[1] if isinstance(pred, (tuple, list)) and len(pred) == 2 else pred
                    teacher_train_out = teacher_pred[1] if isinstance(teacher_pred, (tuple, list)) and len(teacher_pred) == 2 else teacher_pred
                    
                    distill_loss = compute_distillation_output_loss(
                        student_train_out, teacher_train_out, self.model, 
                        d_weight=self.opt.distill_weight
                    )
                    
                    # 检查蒸馏损失是否有效
                    if torch.isnan(distill_loss) or torch.isinf(distill_loss):
                        LOGGER.warning(f"Step {i}: Distillation loss is NaN/Inf, skipping distillation for this batch")
                        distill_loss = torch.zeros(1, device=self.device)
                    
                    loss = loss + distill_loss
                    # loss_items是1D tensor,需要将distill_loss也变成1D
                    loss_items = torch.cat([loss_items, distill_loss.reshape(1)])
            
            # 检查总损失
            if torch.isnan(loss) or torch.isinf(loss):
                LOGGER.error(f"Step {i}: Total loss is NaN/Inf! Skipping this batch.")
                self.optimizer.zero_grad()
                continue
            
            # 反向传播
            loss.backward()
            
            # 梯度裁剪，防止梯度爆炸
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=10.0)
            
            self.optimizer.step()
            self.optimizer.zero_grad()
            
            # 更新EMA
            if self.ema:
                self.ema.update(self.model)
            
            # 更新平均损失
            mloss = (mloss * i + loss_items) / (i + 1)
            
            # 更新进度条
            mem = f'{torch.cuda.memory_reserved() / 1E9 if torch.cuda.is_available() else 0:.3g}G'
            pbar.set_description(
                f'{epoch}/{self.opt.epochs - 1} {mem} ' +
                f'box:{mloss[0]:.4f} obj:{mloss[1]:.4f} cls:{mloss[2]:.4f}'
            )
        
        # 记录训练损失到TensorBoard
        if hasattr(self.loggers, 'tb') and self.loggers.tb:
            self.loggers.tb.add_scalar('train/box_loss', mloss[0], epoch)
            self.loggers.tb.add_scalar('train/obj_loss', mloss[1], epoch)
            self.loggers.tb.add_scalar('train/cls_loss', mloss[2], epoch)
        
        # 更新学习率
        self.scheduler.step()
        
        return mloss
    
    def validate(self):
        """验证模型"""
        if self.multimodal:
            # 多模态验证: 使用完整的RGB+热红外数据
            return self._validate_multimodal()
        else:
            # 单模态验证: 使用标准val.py
            from val import run as val_run
            results, maps, _ = val_run(
                data=self.data_dict,
                weights=None,
                batch_size=self.opt.batch_size * 2,
                imgsz=self.opt.imgsz,
                conf_thres=0.001,
                iou_thres=0.6,
                device=self.device,
                single_cls=self.opt.single_cls,
                dataloader=self.val_loader,
                save_dir=self.save_dir,
                plots=False,
                model=self.ema.ema if self.ema else self.model,
                compute_loss=self.compute_loss
            )
            return results
    
    def _validate_multimodal(self):
        """多模态验证 - 简化版,避免stats处理问题"""
        from utils.metrics import ap_per_class
        from utils.general import non_max_suppression, xywh2xyxy, box_iou
        
        model = self.ema.ema if self.ema else self.model
        model.eval()
        
        seen = 0
        iouv = torch.linspace(0.5, 0.95, 10).to(self.device)
        niou = iouv.numel()
        
        # 收集所有预测和目标
        all_correct = []
        all_conf = []
        all_pred_cls = []
        all_target_cls = []
        
        LOGGER.info(colorstr('Validating multimodal model...'))
        pbar = tqdm(self.val_loader, desc=colorstr('Validation'), total=len(self.val_loader))
        
        with torch.no_grad():
            for batch_i, (rgb_imgs, thermal_imgs, targets, paths, shapes) in enumerate(pbar):
                rgb_imgs = rgb_imgs.to(self.device, non_blocking=True).float() / 255.0
                thermal_imgs = thermal_imgs.to(self.device, non_blocking=True).float()
                targets = targets.to(self.device)
                nb, _, height, width = rgb_imgs.shape
                
                # 前向传播
                out, train_out = model([rgb_imgs, thermal_imgs])
                
                # 转换目标坐标
                targets[:, 2:] *= torch.Tensor([width, height, width, height]).to(self.device)
                
                # NMS
                out = non_max_suppression(out, conf_thres=0.001, iou_thres=0.6)
                
                # 处理每张图像
                for si, pred in enumerate(out):
                    labels = targets[targets[:, 0] == si, 1:]
                    nl = len(labels)
                    tcls = labels[:, 0].tolist() if nl else []
                    seen += 1
                    
                    if len(pred) == 0:
                        if nl:
                            all_target_cls.extend(tcls)
                        continue
                    
                    # 评估
                    if nl:
                        tbox = xywh2xyxy(labels[:, 1:5])
                        
                        # 计算IoU
                        iou = box_iou(tbox, pred[:, :4])
                        
                        # 对每个预测,找最佳匹配
                        correct = torch.zeros(len(pred), niou, dtype=torch.bool, device=self.device)
                        
                        for i, p in enumerate(pred):
                            # 找到类别匹配的目标
                            class_match = labels[:, 0] == p[5]
                            if class_match.any():
                                # 在类别匹配的目标中找IoU最大的
                                iou_match = iou[:, i] * class_match.float()
                                max_iou, max_idx = iou_match.max(0)
                                
                                # 检查是否超过各个IoU阈值
                                for j, threshold in enumerate(iouv):
                                    if max_iou >= threshold:
                                        correct[i, j] = True
                        
                        all_correct.append(correct.cpu())
                        all_conf.append(pred[:, 4].cpu())
                        all_pred_cls.append(pred[:, 5].cpu())
                        all_target_cls.extend(tcls)
                    else:
                        # 没有目标,所有预测都是FP
                        all_correct.append(torch.zeros(len(pred), niou, dtype=torch.bool))
                        all_conf.append(pred[:, 4].cpu())
                        all_pred_cls.append(pred[:, 5].cpu())
        
        LOGGER.info(f'Validated {seen} images')
        
        # 合并所有结果
        if len(all_correct) == 0:
            LOGGER.warning('No predictions made')
            return np.array([[0.0, 0.0, 0.0, 0.0]])
        
        correct = torch.cat(all_correct, 0)
        conf = torch.cat(all_conf, 0)
        pred_cls = torch.cat(all_pred_cls, 0)
        target_cls = torch.tensor(all_target_cls)
        
        LOGGER.info(f'Total predictions: {len(correct)}')
        LOGGER.info(f'Total targets: {len(target_cls)}')
        
        # 计算AP
        stats = [correct.numpy(), conf.numpy(), pred_cls.numpy(), target_cls.numpy()]
        
        if len(stats) and stats[0].any():
            p, r, ap, f1, ap_class = ap_per_class(*stats, plot=False, save_dir=self.save_dir, names=self.data_dict['names'])
            ap50, ap = ap[:, 0], ap.mean(1)
            mp, mr, map50, map = p.mean(), r.mean(), ap50.mean(), ap.mean()
            LOGGER.info(f'Validation results: P={mp:.3f}, R={mr:.3f}, mAP@0.5={map50:.3f}, mAP@0.5:0.95={map:.3f}')
        else:
            mp, mr, map50, map = 0.0, 0.0, 0.0, 0.0
            LOGGER.warning('No valid predictions')
        
        return np.array([[mp, mr, map50, map]])
    
    def _validate_multimodal(self):
        """多模态验证 - 修复版，确保stats格式正确"""
        from utils.metrics import ap_per_class
        from utils.general import non_max_suppression, xywh2xyxy, box_iou
        
        model = self.ema.ema if self.ema else self.model
        model.eval()
        
        seen = 0
        iouv = torch.linspace(0.5, 0.95, 10).to(self.device)  # IoU阈值
        niou = iouv.numel()
        
        # 使用列表分别收集，避免拼接问题
        stats_correct = []
        stats_conf = []
        stats_pred_cls = []
        stats_target_cls = []
        
        LOGGER.info(colorstr('Validating multimodal model...'))
        pbar = tqdm(self.val_loader, desc=colorstr('Validation'), total=len(self.val_loader))
        
        total_predictions = 0
        total_targets = 0
        
        with torch.no_grad():
            for batch_i, (rgb_imgs, thermal_imgs, targets, paths, shapes) in enumerate(pbar):
                rgb_imgs = rgb_imgs.to(self.device, non_blocking=True).float() / 255.0
                thermal_imgs = thermal_imgs.to(self.device, non_blocking=True).float()
                targets = targets.to(self.device)
                nb, _, height, width = rgb_imgs.shape
                
                # 前向传播
                out, train_out = model([rgb_imgs, thermal_imgs])
                
                # NMS
                targets[:, 2:] *= torch.Tensor([width, height, width, height]).to(self.device)  # 转换为像素坐标
                out = non_max_suppression(out, conf_thres=0.001, iou_thres=0.6, labels=[], multi_label=True, agnostic=False)
                
                # 统计
                for si, pred in enumerate(out):
                    labels = targets[targets[:, 0] == si, 1:]
                    nl = len(labels)
                    tcls = labels[:, 0].tolist() if nl else []
                    seen += 1
                    total_targets += nl
                    
                    if len(pred) == 0:
                        if nl:
                            # 有目标但无预测：记录目标类别
                            stats_target_cls.extend(tcls)
                        continue
                    
                    total_predictions += len(pred)
                    
                    # 预测框
                    predn = pred.clone()
                    
                    # 评估
                    if nl:
                        tbox = xywh2xyxy(labels[:, 1:5])  # 目标框
                        labelsn = torch.cat((labels[:, 0:1], tbox), 1)  # 原生空间标签
                        
                        # 计算正确预测
                        correct = torch.zeros(pred.shape[0], niou, dtype=torch.bool, device=self.device)
                        
                        if len(pred):
                            # 匹配预测和目标
                            iou = box_iou(labelsn[:, 1:], predn[:, :4])
                            x = torch.where((iou >= iouv[0]) & (labelsn[:, 0:1] == pred[:, 5]))
                            if x[0].shape[0]:
                                matches = torch.cat((torch.stack(x, 1), iou[x[0], x[1]][:, None]), 1).cpu().numpy()
                                if x[0].shape[0] > 1:
                                    matches = matches[matches[:, 2].argsort()[::-1]]
                                    matches = matches[np.unique(matches[:, 1], return_index=True)[1]]
                                    matches = matches[np.unique(matches[:, 0], return_index=True)[1]]
                                matches = torch.Tensor(matches).to(self.device)
                                correct[matches[:, 1].long()] = matches[:, 2:3] >= iouv
                        
                        # 添加到stats
                        stats_correct.append(correct.cpu())
                        stats_conf.append(pred[:, 4].cpu())
                        stats_pred_cls.append(pred[:, 5].cpu())
                        stats_target_cls.extend(tcls)
                    else:
                        # 无目标但有预测：所有预测都是FP
                        stats_correct.append(torch.zeros(pred.shape[0], niou, dtype=torch.bool))
                        stats_conf.append(pred[:, 4].cpu())
                        stats_pred_cls.append(pred[:, 5].cpu())
                
                # 更新进度条
                if batch_i % 10 == 0:
                    pbar.set_postfix({'images': seen, 'preds': total_predictions})
        
        LOGGER.info(f'Validated {seen} images')
        LOGGER.info(f'Total predictions: {total_predictions}')
        LOGGER.info(f'Total targets: {total_targets}')
        
        # 计算指标
        if len(stats_correct) == 0:
            LOGGER.error('No predictions made during validation!')
            return np.array([[0.0, 0.0, 0.0, 0.0]])
        
        # 拼接所有stats
        stats_correct = torch.cat(stats_correct, 0).numpy()
        stats_conf = torch.cat(stats_conf, 0).numpy()
        stats_pred_cls = torch.cat(stats_pred_cls, 0).numpy()
        stats_target_cls = np.array(stats_target_cls)
        
        LOGGER.info(f'Stats shapes: correct={stats_correct.shape}, conf={stats_conf.shape}, pred_cls={stats_pred_cls.shape}, target_cls={stats_target_cls.shape}')
        
        if stats_correct.any():
            p, r, ap, f1, ap_class = ap_per_class(stats_correct, stats_conf, stats_pred_cls, stats_target_cls, 
                                                   plot=False, save_dir=self.save_dir, names=self.data_dict['names'])
            ap50, ap = ap[:, 0], ap.mean(1)
            mp, mr, map50, map = p.mean(), r.mean(), ap50.mean(), ap.mean()
            LOGGER.info(f'Validation results: P={mp:.3f}, R={mr:.3f}, mAP@0.5={map50:.3f}, mAP@0.5:0.95={map:.3f}')
        else:
            mp, mr, map50, map = 0.0, 0.0, 0.0, 0.0
            LOGGER.warning(f'No valid predictions in validation (predictions={total_predictions}, targets={total_targets})')
        
        # 返回格式: [[mp, mr, map50, map]]
        return np.array([[mp, mr, map50, map]])
    
    def _process_batch(self, detections, labels, iou_thres=0.5):
        """处理一个batch的检测结果"""
        from utils.metrics import box_iou
        
        correct = torch.zeros(detections.shape[0], 10, dtype=torch.bool, device=detections.device)
        iou = box_iou(labels[:, 1:], detections[:, :4])
        x = torch.where(iou >= iou_thres)
        if x[0].shape[0]:
            matches = torch.cat((torch.stack(x, 1), iou[x[0], x[1]][:, None]), 1).cpu().numpy()
            if x[0].shape[0] > 1:
                matches = matches[matches[:, 2].argsort()[::-1]]
                matches = matches[np.unique(matches[:, 1], return_index=True)[1]]
                matches = matches[np.unique(matches[:, 0], return_index=True)[1]]
            matches = torch.Tensor(matches).to(detections.device)
            correct[matches[:, 1].long()] = matches[:, 2:3] >= iou_thres
        return correct
    
    def save_checkpoint(self, epoch, best=False):
        """保存检查点"""
        # 保存模型的state_dict而不是整个模型对象，避免pickle问题
        model_state = self.ema.ema.state_dict() if self.ema else self.model.state_dict()
        
        ckpt = {
            'epoch': epoch,
            'model': model_state,  # 只保存state_dict
            'optimizer': self.optimizer.state_dict(),
            'opt': vars(self.opt),
            'hyp': self.hyp
        }
        
        # 保存last
        torch.save(ckpt, self.save_dir / 'weights' / 'last.pt')
        
        # 保存best
        if best:
            torch.save(ckpt, self.save_dir / 'weights' / 'best.pt')
    
    def train(self):
        """主训练循环"""
        LOGGER.info(f'\n{colorstr("Training mode:")} '
                   f'{"Multimodal" if self.multimodal else "Single-modal"} + '
                   f'{"Knowledge Distillation" if self.distillation else "Baseline"}')
        
        best_fitness = 0.0
        start_epoch = 0
        
        # 检查是否需要resume
        last_checkpoint = self.save_dir / 'weights' / 'last.pt'
        if self.opt.resume and last_checkpoint.exists():
            LOGGER.info(f'🔄 恢复训练从: {last_checkpoint}')
            
            try:
                # 首先尝试安全加载
                ckpt = torch.load(last_checkpoint, map_location=self.device, weights_only=True)
            except:
                # 如果安全加载失败，使用非安全模式（信任的checkpoint）
                ckpt = torch.load(last_checkpoint, map_location=self.device, weights_only=False)
            
            # 恢复模型状态
            if hasattr(ckpt, 'model'):
                self.model.load_state_dict(ckpt['model'].state_dict())
            elif 'model' in ckpt:
                if hasattr(ckpt['model'], 'state_dict'):
                    self.model.load_state_dict(ckpt['model'].state_dict())
                else:
                    # 如果ckpt['model']本身就是state_dict
                    self.model.load_state_dict(ckpt['model'])
            
            # 恢复优化器状态
            if 'optimizer' in ckpt and hasattr(self, 'optimizer'):
                try:
                    self.optimizer.load_state_dict(ckpt['optimizer'])
                except:
                    LOGGER.warning("无法恢复优化器状态，将使用新的优化器")
            
            # 恢复epoch
            start_epoch = ckpt.get('epoch', 0) + 1
            LOGGER.info(f'✅ 从第 {start_epoch} 轮继续训练')
        else:
            if self.opt.resume:
                LOGGER.warning(f"未找到checkpoint文件: {last_checkpoint}")
            LOGGER.info("🆕 开始新的训练")
        
        for epoch in range(start_epoch, self.opt.epochs):
            # 训练一个epoch
            mloss = self.train_epoch(epoch)
            
            # 验证
            if epoch % self.opt.val_interval == 0:
                val_results = self.validate()
                
                # _validate_multimodal返回: [[mp, mr, map50, map]]
                # 单模态val_run返回: (mp, mr, map50, map, ...)
                if isinstance(val_results, np.ndarray):
                    # 多模态返回格式: [[mp, mr, map50, map]]
                    results = val_results
                    mp, mr, map50, map = results[0, 0], results[0, 1], results[0, 2], results[0, 3]
                elif isinstance(val_results, tuple) and len(val_results) >= 3:
                    # 单模态返回格式: (mp, mr, map50, map, ...)
                    mp, mr, map50 = val_results[0], val_results[1], val_results[2]
                    map = val_results[3] if len(val_results) > 3 else 0.0
                    results = np.array([[mp, mr, map50, map]])
                else:
                    # 如果格式不对，使用默认值
                    results = np.array([[0.0, 0.0, 0.0, 0.0]])
                    mp, mr, map50, map = 0.0, 0.0, 0.0, 0.0
                
                # 计算fitness
                fi = fitness(results)
                
                LOGGER.info(f'Epoch {epoch}: P={mp:.3f}, R={mr:.3f}, mAP@0.5={map50:.3f}, mAP@0.5:0.95={map:.3f}, fitness={fi[0]:.3f}')
                
                # 记录验证指标到TensorBoard
                if hasattr(self.loggers, 'tb') and self.loggers.tb:
                    self.loggers.tb.add_scalar('metrics/precision', mp, epoch)
                    self.loggers.tb.add_scalar('metrics/recall', mr, epoch)
                    self.loggers.tb.add_scalar('metrics/mAP_0.5', map50, epoch)
                    self.loggers.tb.add_scalar('metrics/mAP_0.5:0.95', map, epoch)
                    self.loggers.tb.add_scalar('metrics/fitness', fi[0], epoch)
                
                # 保存最佳模型
                if fi > best_fitness:
                    best_fitness = fi
                    self.save_checkpoint(epoch, best=True)
            
            # 保存检查点
            self.save_checkpoint(epoch)
        
        LOGGER.info(f'\n{colorstr("Training complete!")} Results saved to {self.save_dir}')


def parse_opt():
    parser = argparse.ArgumentParser()
    
    # 基础参数
    parser.add_argument('--weights', type=str, default='yolov5s.pt', help='initial weights path')
    parser.add_argument('--cfg', type=str, default='models/yolov5s.yaml', help='model.yaml path')
    parser.add_argument('--data', type=str, default='data/mydata.yaml', help='dataset.yaml path')
    parser.add_argument('--hyp', type=str, default='data/hyps/hyp.scratch.yaml', help='hyperparameters path')
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--batch-size', type=int, default=16, help='total batch size')
    parser.add_argument('--imgsz', '--img', '--img-size', type=int, default=640, help='train image size')
    parser.add_argument('--device', default='', help='cuda device, i.e. 0 or 0,1,2,3 or cpu')
    parser.add_argument('--workers', type=int, default=8, help='max dataloader workers')
    
    # 多模态参数
    parser.add_argument('--multimodal', type=bool, default=False, help='use multimodal model')
    parser.add_argument('--modal-data', type=str, default='', help='path to additional modal data (thermal, depth, etc.)')
    parser.add_argument('--modal-channels', type=int, default=1, help='number of channels for additional modality')
    parser.add_argument('--fusion-type', type=str, default='concat', choices=['concat', 'attention', 'cross_attention'], 
                       help='fusion type for multimodal')
    parser.add_argument('--fusion-layers', type=int, nargs='+', default=[2, 4, 6], help='layers to fuse modalities')
    
    # 知识蒸馏参数
    parser.add_argument('--distillation', type=bool, default=False, help='use knowledge distillation')
    parser.add_argument('--teacher-weights', type=str, default='', help='teacher model weights path')
    parser.add_argument('--teacher-cfg', type=str, default='', help='teacher model.yaml path')
    parser.add_argument('--teacher-multimodal', type=bool, default=False, help='teacher is multimodal model')
    parser.add_argument('--teacher-modal-data', type=str, default='', help='teacher modal data path')
    parser.add_argument('--teacher-modal-channels', type=int, default=1, help='teacher modal channels')
    parser.add_argument('--teacher-fusion-type', type=str, default='attention', help='teacher fusion type')
    parser.add_argument('--teacher-fusion-layers', type=int, nargs='+', default=[2, 4], help='teacher fusion layers')
    parser.add_argument('--distill-weight', type=float, default=10.0, help='distillation loss weight')
    
    # 其他参数
    parser.add_argument('--project', default='runs/train', help='save to project/name')
    parser.add_argument('--name', default='exp', help='save to project/name')
    parser.add_argument('--exist-ok', action='store_true', help='existing project/name ok, do not increment')
    parser.add_argument('--rect', action='store_true', help='rectangular training')
    parser.add_argument('--resume', nargs='?', const=True, default=False, help='resume most recent training')
    parser.add_argument('--nosave', action='store_true', help='only save final checkpoint')
    parser.add_argument('--noval', action='store_true', help='only validate final epoch')
    parser.add_argument('--cache', type=str, nargs='?', const='ram', help='--cache images in "ram" (default) or "disk"')
    parser.add_argument('--image-weights', action='store_true', help='use weighted image selection for training')
    parser.add_argument('--quad', action='store_true', help='quad dataloader')
    parser.add_argument('--ema', action='store_true', help='use EMA')
    parser.add_argument('--val-interval', type=int, default=1, help='validation interval (epochs)')
    parser.add_argument('--world-size', type=int, default=1, help='number of GPUs')
    
    return parser.parse_args()


def main(opt):
    # 初始化随机种子
    init_seeds(1)
    
    # 创建训练器
    trainer = UnifiedTrainer(opt)
    
    # 开始训练
    trainer.train()


if __name__ == '__main__':
    opt = parse_opt()
    main(opt)
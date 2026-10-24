

import os
import sys
import time
import datetime
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from collections import OrderedDict

# ---- 导入本地模块 ----
from hsr_dataset import HSISRDataset
from hsr_net import build_model
from hsr_loss import HSIReconstructionLoss, calculate_psnr, calculate_sam
from hsr_metrics import calculate_ssim, calculate_ergas, calculate_rmse, calculate_cc


#  命令行参数

def parse_args():
    parser = argparse.ArgumentParser(description='HSI Super-Resolution Training')

    # ---- 数据 ----
    parser.add_argument('--data_base', type=str,
                        default=r'D:\hyper image restoration dataset',
                        help='数据集根目录')
    parser.add_argument('--gt_train', type=str, default='train_min/GT',
                        help='训练 GT 相对路径')
    parser.add_argument('--lq_train', type=str, default='train_min/LQ',
                        help='训练 LQ 相对路径')
    parser.add_argument('--gt_val', type=str, default='Val_min/GT',
                        help='验证 GT 相对路径')
    parser.add_argument('--lq_val', type=str, default='Val_min/LQ',
                        help='验证 LQ 相对路径')
    parser.add_argument('--data_peak', type=float, default=0.008,
                        help='数据归一化峰值：GT/LQ 除以该值归一化到 [0,1]（本数据集约 0.008）。'
                             '设为 None 则不做归一化。')

    # ---- 模型 ----
    parser.add_argument('--in_chans', type=int, default=32, help='高光谱波段数')
    parser.add_argument('--scale', type=int, default=2, help='超分倍数')
    parser.add_argument('--swin_embed_dim', type=int, default=180)
    parser.add_argument('--swin_depths', type=int, nargs='+', default=[6, 6, 6, 6])
    parser.add_argument('--swin_num_heads', type=int, nargs='+', default=[6, 6, 6, 6])
    parser.add_argument('--swin_window_size', type=int, default=8)
    parser.add_argument('--swin_img_size', type=int, default=64,
                        help='SwinIR patch_embed 的 img_size 参数（应为 LQ patch 大小）')
    parser.add_argument('--hyper_ckpt', type=str, default=None,
                        help='HyperSIGMA (Spectral MAE) 预训练权重路径，如 spec-vit-base-ultra-checkpoint-1599.pth')
    parser.add_argument('--model_type', type=str, default='dual',
                        choices=['dual', 'swinir_only', 'hypersigma_only'],
                        help='模型类型: dual(完整双分支) / swinir_only(消融A) / hypersigma_only(消融B)')

    # ---- 训练 ----
    parser.add_argument('--batch_size', type=int, default=2, help='batch size')
    parser.add_argument('--num_epochs', type=int, default=60, help='训练轮数')
    parser.add_argument('--lr', type=float, default=2e-4, help='初始学习率')
    parser.add_argument('--weight_decay', type=float, default=0.0)
    parser.add_argument('--lr_milestones', type=int, nargs='+', default=[30, 45],
                        help='学习率衰减的 epoch 节点')
    parser.add_argument('--lr_gamma', type=float, default=0.5, help='学习率衰减比例')
    parser.add_argument('--patch_size', type=int, default=128, help='训练 GT patch 大小')
    parser.add_argument('--sam_weight', type=float, default=0.1,
                        help='SAM loss 权重 (0 = 只用 L1)')
    parser.add_argument('--psnr_max', type=float, default=1.0,
                        help='PSNR 动态范围（max_val）。数据归一化到 [0,1] 后应为 1.0。')
    parser.add_argument('--num_workers', type=int, default=0,
                        help='DataLoader workers (CPU 上建议 0)')

    # ---- 输出 ----
    parser.add_argument('--exp_name', type=str, default='HSI_SR_dual_branch',
                        help='实验名称')
    parser.add_argument('--save_dir', type=str, default='./experiments',
                        help='模型和日志保存目录')
    parser.add_argument('--val_every', type=int, default=10, help='每隔 N epoch 验证一次')
    parser.add_argument('--save_every', type=int, default=20, help='每隔 N epoch 保存一次')
    parser.add_argument('--print_every', type=int, default=10,
                        help='每隔 N iteration 打印一次训练 log')

    # ---- Debug ----
    parser.add_argument('--debug', action='store_true', default=False,
                        help='Debug 模式：只用少量数据，不保存所有模型')
    parser.add_argument('--debug_samples', type=int, default=10,
                        help='Debug 模式下加载的样本数')
    parser.add_argument('--debug_epochs', type=int, default=5,
                        help='Debug 模式下训练轮数')

    # ---- 其他 ----
    parser.add_argument('--resume', type=str, default=None, help='恢复训练的 checkpoint 路径')
    parser.add_argument('--seed', type=int, default=42)

    return parser.parse_args()


#  工具函数

def set_seed(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def format_time(seconds: float) -> str:
    return str(datetime.timedelta(seconds=int(seconds)))


class AverageMeter:
    """滚动平均值追踪器。"""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


#  验证函数

@torch.no_grad()
def validate(model, val_loader, criterion, device, scale=2, max_val=1.0):
    """在验证集上计算 L1、PSNR、SSIM、SAM、ERGAS、RMSE、CC。"""
    model.eval()

    meters = {
        'loss': AverageMeter(),
        'l1': AverageMeter(),
        'sam_loss': AverageMeter(),
        'psnr': AverageMeter(),
        'ssim': AverageMeter(),
        'sam_metric': AverageMeter(),
        'ergas': AverageMeter(),
        'rmse': AverageMeter(),
        'cc': AverageMeter(),
    }

    for batch in val_loader:
        lq = batch['lq'].to(device)
        gt = batch['gt'].to(device)

        # 前向
        pred = model(lq)

        # Loss
        loss, loss_dict = criterion(pred, gt)
        meters['loss'].update(loss.item(), lq.size(0))
        meters['l1'].update(loss_dict['l1'], lq.size(0))
        if 'sam' in loss_dict:
            meters['sam_loss'].update(loss_dict['sam'], lq.size(0))

        # 指标
        meters['psnr'].update(calculate_psnr(pred, gt, max_val=max_val), lq.size(0))
        meters['ssim'].update(calculate_ssim(pred, gt), lq.size(0))
        meters['sam_metric'].update(calculate_sam(pred, gt), lq.size(0))
        meters['ergas'].update(calculate_ergas(pred, gt, scale), lq.size(0))
        meters['rmse'].update(calculate_rmse(pred, gt), lq.size(0))
        meters['cc'].update(calculate_cc(pred, gt), lq.size(0))

    model.train()
    return {k: v.avg for k, v in meters.items()}


#  主训练函数

def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('=' * 60)
    print(f'设备: {device}')
    print(f'PyTorch 版本: {torch.__version__}')
    if device.type == 'cuda':
        print(f'GPU: {torch.cuda.get_device_name(0)}')
        print(f'显存: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB')
    print('=' * 60)

    set_seed(args.seed)

    # ---- Debug 模式覆盖 ----
    if args.debug:
        print('[DEBUG MODE] 开启 Debug 模式！')
        args.num_epochs = args.debug_epochs
        args.val_every = 1
        args.save_every = 9999  # 不保存中间模型
        args.batch_size = 1
        args.num_workers = 0
        args.swin_depths = [2, 2]
        args.swin_num_heads = [6, 6]
        args.swin_embed_dim = 60
        args.exp_name = args.exp_name + '_DEBUG'
        print(f'  → epochs={args.num_epochs}, batch_size={args.batch_size}')
        print(f'  → SwinIR: depths={list(args.swin_depths)}, embed_dim={args.swin_embed_dim}')
        print(f'  → hyper_ckpt={args.hyper_ckpt}')

    
    #  1. 数据集
    print('\n[1/5] 加载数据集...')

    gt_train_dir = os.path.join(args.data_base, args.gt_train)
    lq_train_dir = os.path.join(args.data_base, args.lq_train)
    gt_val_dir = os.path.join(args.data_base, args.gt_val)
    lq_val_dir = os.path.join(args.data_base, args.lq_val)

    train_set = HSISRDataset(
        gt_dir=gt_train_dir,
        lq_dir=lq_train_dir,
        scale=args.scale,
        phase='train',
        patch_size=args.patch_size,
        use_hflip=True,
        use_rot=True,
        data_peak=args.data_peak,
        debug_mode=args.debug,
        debug_samples=args.debug_samples,
    )

    val_set = HSISRDataset(
        gt_dir=gt_val_dir,
        lq_dir=lq_val_dir,
        scale=args.scale,
        phase='val',
        patch_size=args.patch_size,
        use_hflip=False,
        use_rot=False,
        data_peak=args.data_peak,
        debug_mode=args.debug,
        debug_samples=max(2, args.debug_samples // 5),
    )

    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == 'cuda'),
        drop_last=True,
    )

    val_loader = DataLoader(
        val_set,
        batch_size=1,  # 验证时 batch=1 避免 padding 问题
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )

    # 打印数据形状
    sample = train_set[0]
    print(f'  训练样本数: {len(train_set)}')
    print(f'  验证样本数: {len(val_set)}')
    print(f'  LQ shape:   {sample["lq"].shape}  (C, H, W)')
    print(f'  GT shape:   {sample["gt"].shape}  (C, H, W)')
    print(f'  Scale:      {args.scale}')
    print(f'  GT 范围:    [{sample["gt"].min():.4f}, {sample["gt"].max():.4f}]')
    
    #  2. 模型
    print('\n[2/5] 构建模型...')

    model = build_model(
        model_type=args.model_type,
        in_chans=args.in_chans,
        scale=args.scale,
        swin_embed_dim=args.swin_embed_dim,
        swin_depths=tuple(args.swin_depths),
        swin_num_heads=tuple(args.swin_num_heads),
        swin_window_size=args.swin_window_size,
        swin_img_size=args.swin_img_size,
        hyper_ckpt=args.hyper_ckpt,
    )
    model = model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'  模型类型:    {args.model_type}')
    print(f'  总参数量:    {total_params:,}')
    print(f'  可训练参数:  {trainable_params:,}')
    if hasattr(model, 'hypersigma'):
        hyper_frozen = not any(p.requires_grad for p in model.hypersigma.parameters())
        print(f'  HyperSIGMA 分支已冻结: {hyper_frozen}')

    #  3. 损失函数 & 优化器 & 调度器
    print('\n[3/5] 设置损失函数 & 优化器...')

    criterion = HSIReconstructionLoss(
        sam_weight=args.sam_weight,
        l1_weight=1.0,
        use_sam=(args.sam_weight > 0),
    )
    print(f'  Loss: L1 + {args.sam_weight} * SAM')

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.99),
    )

    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=args.lr_milestones,
        gamma=args.lr_gamma,
    )
    print(f'  Optimizer: Adam (lr={args.lr}, wd={args.weight_decay})')
    print(f'  Scheduler: MultiStepLR (milestones={args.lr_milestones}, gamma={args.lr_gamma})')

    #  4. 输出目录
    print('\n[4/5] 准备输出目录...')

    exp_dir = os.path.join(args.save_dir, args.exp_name)
    ckpt_dir = os.path.join(exp_dir, 'checkpoints')
    log_dir = os.path.join(exp_dir, 'logs')
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    print(f'  实验目录: {exp_dir}')

    # 保存配置
    config_path = os.path.join(exp_dir, 'config.txt')
    with open(config_path, 'w', encoding='utf-8') as f:
        for k, v in sorted(vars(args).items()):
            f.write(f'{k}: {v}\n')

    #  5. 恢复训练 (可选)
    start_epoch = 0
    best_psnr = 0.0

    if args.resume and os.path.isfile(args.resume):
        print(f'\n[5/5] 从 checkpoint 恢复: {args.resume}')
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_psnr = checkpoint.get('best_psnr', 0.0)
        print(f'  恢复到 epoch {start_epoch}, best PSNR = {best_psnr:.2f} dB')
    else:
        print('\n[5/5] 从头开始训练。')

    #  训练循环
    print('\n' + '=' * 60)
    print('开始训练！')
    print(f'  Epochs:  {start_epoch + 1} → {args.num_epochs}')
    print(f'  Batch:   {args.batch_size}')
    print(f'  Device:  {device}')
    print('=' * 60 + '\n')

    train_start_time = time.time()

    for epoch in range(start_epoch, args.num_epochs):
        epoch_start = time.time()

        # ---- 训练一个 epoch ----
        model.train()
        train_loss_meter = AverageMeter()
        train_l1_meter = AverageMeter()
        train_sam_meter = AverageMeter()

        for batch_idx, batch in enumerate(train_loader):
            lq = batch['lq'].to(device)
            gt = batch['gt'].to(device)

            # 前向
            pred = model(lq)

            # 计算损失
            loss, loss_dict = criterion(pred, gt)

            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # 记录
            train_loss_meter.update(loss.item(), lq.size(0))
            train_l1_meter.update(loss_dict['l1'], lq.size(0))
            if 'sam' in loss_dict:
                train_sam_meter.update(loss_dict['sam'], lq.size(0))

            # 打印
            if args.print_every > 0 and (batch_idx + 1) % args.print_every == 0:
                lr_now = optimizer.param_groups[0]['lr']
                print(f'  Epoch [{epoch+1}/{args.num_epochs}] '
                      f'Iter [{batch_idx+1}/{len(train_loader)}] '
                      f'Loss: {train_loss_meter.avg:.6f} '
                      f'L1: {train_l1_meter.avg:.6f} '
                      f'SAM: {train_sam_meter.avg:.6f} '
                      f'LR: {lr_now:.2e}')

        # 更新学习率
        scheduler.step()

        epoch_time = time.time() - epoch_start

        # ---- 日志打印 ----
        log_msg = (f'Epoch [{epoch+1:3d}/{args.num_epochs}] '
                   f'| Loss: {train_loss_meter.avg:.6f} '
                   f'| L1: {train_l1_meter.avg:.6f}')
        if args.sam_weight > 0:
            log_msg += f' | SAM: {train_sam_meter.avg:.6f}'
        log_msg += f' | Time: {format_time(epoch_time)}'
        print(log_msg)

        # ---- 验证 ----
        if (epoch + 1) % args.val_every == 0:
            val_start = time.time()
            metrics = validate(model, val_loader, criterion, device, scale=args.scale,
                               max_val=args.psnr_max)
            val_time = time.time() - val_start

            val_msg = (f'  >>> VAL [{epoch+1:3d}] '
                       f'| Loss: {metrics["loss"]:.6f} '
                       f'| PSNR: {metrics["psnr"]:.2f} dB '
                       f'| SSIM: {metrics["ssim"]:.4f} '
                       f'| SAM: {metrics["sam_metric"]:.6f} rad '
                       f'| ERGAS: {metrics["ergas"]:.2f} '
                       f'| RMSE: {metrics["rmse"]:.6f} '
                       f'| CC: {metrics["cc"]:.4f} '
                       f'| Time: {format_time(val_time)}')
            print(val_msg)

            # 保存最佳模型
            if metrics['psnr'] > best_psnr:
                best_psnr = metrics['psnr']
                best_path = os.path.join(ckpt_dir, 'best_model.pth')
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'best_psnr': best_psnr,
                    'metrics': metrics,
                }, best_path)
                print(f'  >>> 新最佳模型已保存 (PSNR={best_psnr:.2f} dB) → {best_path}')

            # 写入日志文件
            log_path = os.path.join(log_dir, 'train_log.txt')
            with open(log_path, 'a', encoding='utf-8') as f:
                f.write(f'{epoch+1},{train_loss_meter.avg:.6f},'
                        f'{train_l1_meter.avg:.6f},')
                if args.sam_weight > 0:
                    f.write(f'{train_sam_meter.avg:.6f},')
                f.write(f'{metrics["psnr"]:.4f},{metrics["sam_metric"]:.6f}\n')

        # ---- 周期性保存 ----
        if (epoch + 1) % args.save_every == 0 and not args.debug:
            save_path = os.path.join(ckpt_dir, f'epoch_{epoch+1}.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'best_psnr': best_psnr,
            }, save_path)
            print(f'  [Checkpoint] 已保存 epoch {epoch+1} → {save_path}')

        print()  # 空行分隔 epoch

    #  训练结束
    total_time = time.time() - train_start_time
    print('=' * 60)
    print(f'训练完成！')
    print(f'  总用时:       {format_time(total_time)}')
    print(f'  最佳 PSNR:    {best_psnr:.2f} dB')
    print(f'  模型目录:     {ckpt_dir}')
    print('=' * 60)

    # 保存最终模型
    if not args.debug:
        final_path = os.path.join(ckpt_dir, 'final_model.pth')
        torch.save({
            'epoch': args.num_epochs - 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'best_psnr': best_psnr,
        }, final_path)
        print(f'最终模型已保存: {final_path}')

    return best_psnr


#  单步前向 Debug 测试

def debug_forward_pass(args):
    """只做一次前向 + 反向传播，验证整个 pipeline 不报错。"""
    print('\n' + '=' * 60)
    print('? DEBUG FORWARD PASS — 验证数据→模型→Loss→Backward 流程')
    print('=' * 60)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    set_seed(args.seed)

    # 数据
    gt_train_dir = os.path.join(args.data_base, args.gt_train)
    lq_train_dir = os.path.join(args.data_base, args.lq_train)

    ds = HSISRDataset(
        gt_dir=gt_train_dir, lq_dir=lq_train_dir,
        scale=args.scale, phase='train',
        patch_size=args.patch_size,
        data_peak=args.data_peak,
        debug_mode=True, debug_samples=4,
    )
    loader = DataLoader(ds, batch_size=2, shuffle=True)
    batch = next(iter(loader))
    print(f'LQ: {batch["lq"].shape}, GT: {batch["gt"].shape}')

    # 模型 (用 debug 小模型)
    model = build_model(
        model_type=args.model_type,
        in_chans=args.in_chans, scale=args.scale,
        swin_embed_dim=60, swin_depths=(2, 2), swin_num_heads=(6, 6),
        swin_window_size=8, swin_img_size=args.swin_img_size,
        hyper_ckpt=args.hyper_ckpt,
    ).to(device)
    print(f'参数量: {sum(p.numel() for p in model.parameters()):,}')

    # 前向
    lq = batch['lq'].to(device)
    gt = batch['gt'].to(device)
    pred = model(lq)
    print(f'Input:  {lq.shape} → Output: {pred.shape}')

    assert pred.shape == gt.shape, \
        f'Shape mismatch: pred {pred.shape} vs gt {gt.shape}'

    # Loss
    criterion = HSIReconstructionLoss(sam_weight=0.1)
    loss, loss_dict = criterion(pred, gt)
    print(f'Loss: {loss.item():.6f} (L1={loss_dict["l1"]:.6f}, SAM={loss_dict.get("sam", 0):.6f})')

    # 反向
    loss.backward()
    print('Backward: ? 梯度计算成功')

    # 检查梯度
    has_grad = False
    for name, p in model.named_parameters():
        if p.grad is not None and p.grad.abs().sum() > 0:
            has_grad = True
            break
    print(f'梯度检查: {"? 有非零梯度" if has_grad else "?? 梯度全为零！"}')

    print('\n? DEBUG FORWARD PASS 全部通过！Pipeline 可正常训练。')
    print('=' * 60)


#  入口
if __name__ == '__main__':
    args = parse_args()

    # 先跑一次 debug forward pass 确保 pipeline 正确
    debug_forward_pass(args)

    # 如果只是测试，到这里就可以停了
    if args.debug:
        print('\n[INFO] Debug forward pass 完成。现在开始 Debug 训练...\n')

    # 正式开始训练
    train(args)

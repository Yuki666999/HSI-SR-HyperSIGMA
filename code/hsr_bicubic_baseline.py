"""纯双三次插值基线评估。

对验证集做无学习的 bicubic 上采样，用与训练/消融评估完全一致的指标函数
（HSISRDataset + compute_all_metrics，batch=1 逐样本），输出同口径的平均指标，
用于和 SwinIR-only / HyperSIGMA-only 的 PSNR 等直接对比。

用法：
    python hsr_bicubic_baseline.py --data_base /root/autodl-tmp --scale 2
"""

import os
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from hsr_dataset import HSISRDataset
from hsr_metrics import compute_all_metrics, METRIC_NAMES, format_metrics_table


def main():
    parser = argparse.ArgumentParser(description='纯双三次插值基线')
    parser.add_argument('--data_base', type=str, default='/root/autodl-tmp')
    parser.add_argument('--gt_val', type=str, default='Val_min/GT')
    parser.add_argument('--lq_val', type=str, default='Val_min/LQ')
    parser.add_argument('--scale', type=int, default=2)
    parser.add_argument('--psnr_max', type=float, default=1.0,
                        help='PSNR 动态范围（数据归一化到 [0,1] 后为 1.0）')
    parser.add_argument('--data_peak', type=float, default=0.008,
                        help='数据归一化峰值（GT/LQ 除以该值，本数据集约 0.008）')
    parser.add_argument('--mat_key', type=str, default='imggt')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    val_set = HSISRDataset(
        gt_dir=os.path.join(args.data_base, args.gt_val),
        lq_dir=os.path.join(args.data_base, args.lq_val),
        scale=args.scale, phase='val', patch_size=128,
        use_hflip=False, use_rot=False, mat_key=args.mat_key,
        data_peak=args.data_peak,
    )
    loader = DataLoader(val_set, batch_size=1, shuffle=False, num_workers=0)
    print(f'验证样本数: {len(val_set)}')

    agg = {k: [] for k in METRIC_NAMES}
    with torch.no_grad():
        for i, batch in enumerate(loader):
            lq = batch['lq'].to(device)
            gt = batch['gt'].to(device)
            pred = F.interpolate(
                lq, scale_factor=args.scale, mode='bicubic', align_corners=False,
            )
            m = compute_all_metrics(pred, gt, scale=args.scale, max_val=args.psnr_max)
            for k in METRIC_NAMES:
                agg[k].append(m[k])
            print(f'[{i+1:2d}/{len(val_set)}] PSNR={m["PSNR"]:.2f} dB  RMSE={m["RMSE"]:.6f}')

    avg = {k: float(np.nanmean(agg[k])) for k in METRIC_NAMES}
    print('\n' + '=' * 50)
    print('纯双三次插值基线（验证集平均）:')
    print(format_metrics_table(avg))
    print('=' * 50)
    print('逐样本 PSNR:', '  '.join(f'{v:.2f}' for v in agg['PSNR']))


if __name__ == '__main__':
    main()

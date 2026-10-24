# -*- coding: utf-8 -*-
"""Bicubic 基线在难退化(hard_spec)全量 Val 上的正确口径评估。

数据在 data_peak=0.008 口径读取，bicubic 上采样后按正确口径换算：
  PSNR: max_val = 0.0155/0.008 = 1.9375
  SSIM: data_range = 1.9375
  RMSE: ×(0.008/0.0155)
  SAM/CC/ERGAS 尺度不变。
"""
import os
import sys
import io
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

from hsr_dataset import HSISRDataset
from hsr_metrics import calculate_psnr, calculate_ssim, calculate_sam, calculate_cc, calculate_ergas, calculate_rmse

DATA_BASE = r'D:\hyper image restoration dataset'
DATA_PEAK_TRAIN = 0.008
DATA_PEAK_TRUE = 0.0155
RANGE = DATA_PEAK_TRUE / DATA_PEAK_TRAIN   # 1.9375

def main():
    val_set = HSISRDataset(
        gt_dir=os.path.join(DATA_BASE, 'Val', 'GT'),
        lq_dir=os.path.join(DATA_BASE, 'Val', 'LQ_hard_spec'),
        scale=2, phase='val', patch_size=128,
        use_hflip=False, use_rot=False, mat_key='imggt',
        data_peak=DATA_PEAK_TRAIN,
    )
    loader = DataLoader(val_set, batch_size=1, shuffle=False, num_workers=0)
    n = len(val_set)
    print(f'验证样本数: {n}', flush=True)

    agg = {'PSNR': [], 'SSIM': [], 'SAM': [], 'CC': [], 'ERGAS': [], 'RMSE': []}
    with torch.no_grad():
        for i, batch in enumerate(loader):
            lq = batch['lq']
            gt = batch['gt']
            pred = F.interpolate(lq, scale_factor=2, mode='bicubic', align_corners=False)

            agg['PSNR'].append(calculate_psnr(pred, gt, max_val=RANGE))
            agg['SSIM'].append(calculate_ssim(pred, gt, data_range=RANGE))
            agg['SAM'].append(calculate_sam(pred, gt))
            agg['CC'].append(calculate_cc(pred, gt))
            agg['ERGAS'].append(calculate_ergas(pred, gt, scale=2))
            agg['RMSE'].append(calculate_rmse(pred, gt) * (DATA_PEAK_TRAIN / DATA_PEAK_TRUE))

            if (i + 1) % 100 == 0:
                print(f'[{i+1}/{n}]', flush=True)

    avg = {k: float(np.nanmean(v)) for k, v in agg.items()}
    print('\n==== Bicubic hard_spec 正确口径全量平均 ====', flush=True)
    print(f"PSNR  = {avg['PSNR']:.4f} dB", flush=True)
    print(f"SSIM  = {avg['SSIM']:.4f}", flush=True)
    print(f"SAM   = {avg['SAM']:.4f}", flush=True)
    print(f"CC    = {avg['CC']:.4f}", flush=True)
    print(f"ERGAS = {avg['ERGAS']:.4f}", flush=True)
    print(f"RMSE  = {avg['RMSE']:.5f}", flush=True)
    print('SUMMARY: ' + '  '.join(f'{k}={v:.6f}' for k, v in avg.items()), flush=True)

if __name__ == '__main__':
    main()

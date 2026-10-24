# -*- coding: utf-8 -*-
"""在 hard_spec 全量 Val 上，对 swinir_only(best=160) 与 dual(best=190) 做正确口径评估。

模型在 data_peak=0.008 训练口径下运行，再换算到正确口径 0.0155：
  PSNR max_val=1.9375, SSIM data_range=1.9375, RMSE×(0.008/0.0155), SAM/CC/ERGAS 尺度不变。
"""
import os
import sys
import io
import numpy as np
import torch
from torch.utils.data import DataLoader

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

from hsr_dataset import HSISRDataset
from hsr_metrics import calculate_psnr, calculate_ssim, calculate_sam, calculate_cc, calculate_ergas, calculate_rmse
from hsr_net import build_model

DATA_BASE = '/root/autodl-tmp'
DATA_PEAK_TRAIN = 0.008
DATA_PEAK_TRUE = 0.0155
RANGE = DATA_PEAK_TRUE / DATA_PEAK_TRAIN   # 1.9375


def eval_one(model_type, ckpt_path):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    val_set = HSISRDataset(
        gt_dir=os.path.join(DATA_BASE, 'Val', 'GT'),
        lq_dir=os.path.join(DATA_BASE, 'Val', 'LQ_hard_spec'),
        scale=2, phase='val', patch_size=128,
        use_hflip=False, use_rot=False, mat_key='imggt',
        data_peak=DATA_PEAK_TRAIN,
    )
    loader = DataLoader(val_set, batch_size=1, shuffle=False, num_workers=0)
    n = len(val_set)
    print(f'[{model_type}] 验证样本数: {n}', flush=True)

    model = build_model(
        model_type=model_type, in_chans=32, scale=2,
        swin_embed_dim=180, swin_depths=(6, 6, 6, 6), swin_num_heads=(6, 6, 6, 6),
        swin_window_size=8, swin_img_size=64,
    ).to(device)
    ck = torch.load(ckpt_path, map_location=device)
    state = ck.get('model_state_dict', ck.get('model', ck))
    model.load_state_dict(state)
    model.eval()
    print(f'[{model_type}] 已加载 epoch={ck.get("epoch")} best_psnr(训练口径)={ck.get("best_psnr")}', flush=True)

    agg = {'PSNR': [], 'SSIM': [], 'SAM': [], 'CC': [], 'ERGAS': [], 'RMSE': []}
    with torch.no_grad():
        for i, batch in enumerate(loader):
            lq = batch['lq'].to(device)
            gt = batch['gt'].to(device)
            pred = model(lq)
            pred = pred[:, :, :gt.shape[2], :gt.shape[3]]

            agg['PSNR'].append(calculate_psnr(pred, gt, max_val=RANGE))
            agg['SSIM'].append(calculate_ssim(pred, gt, data_range=RANGE))
            agg['SAM'].append(calculate_sam(pred, gt))
            agg['CC'].append(calculate_cc(pred, gt))
            agg['ERGAS'].append(calculate_ergas(pred, gt, scale=2))
            agg['RMSE'].append(calculate_rmse(pred, gt) * (DATA_PEAK_TRAIN / DATA_PEAK_TRUE))

            if (i + 1) % 100 == 0:
                print(f'  [{model_type}] {i+1}/{n}', flush=True)

    avg = {k: float(np.nanmean(v)) for k, v in agg.items()}
    print(f'\n==== [{model_type}] 正确口径全量平均 ====', flush=True)
    print(f"PSNR  = {avg['PSNR']:.4f} dB", flush=True)
    print(f"SSIM  = {avg['SSIM']:.4f}", flush=True)
    print(f"SAM   = {avg['SAM']:.4f}", flush=True)
    print(f"CC    = {avg['CC']:.4f}", flush=True)
    print(f"ERGAS = {avg['ERGAS']:.4f}", flush=True)
    print(f"RMSE  = {avg['RMSE']:.5f}", flush=True)
    print(f'RESULT[{model_type}]: ' + '  '.join(f'{k}={v:.6f}' for k, v in avg.items()), flush=True)
    return avg


if __name__ == '__main__':
    base = '/root/autodl-tmp/experiments_full_hardspec'
    r1 = eval_one('swinir_only', f'{base}/HSI_SR_hardspec_full_swinir/checkpoints/final_model.pth')
    r2 = eval_one('dual', f'{base}/HSI_SR_hardspec_full_dual/checkpoints/final_model.pth')
    print('\nALL_EVAL_DONE', flush=True)

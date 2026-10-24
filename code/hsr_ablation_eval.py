"""消融实验对比评估脚本。

对完整双分支模型与两个消融对照组（仅 SwinIR / 仅 HyperSIGMA）在同一验证集上评估，
输出并排对比表（PSNR/SSIM/SAM/ERGAS/RMSE/CC），并保存 CSV。

用法：
    python hsr_ablation_eval.py \
        --dual_ckpt        experiments/xxx/checkpoints/best_model.pth \
        --swinir_ckpt      experiments/swinir_only/checkpoints/best_model.pth \
        --hypersigma_ckpt  experiments/hypersigma_only/checkpoints/best_model.pth \
        --data_base "D:/hyper image restoration dataset"
"""

import os
import argparse
import numpy as np
import torch

from hsr_net import build_model
from hsr_metrics import compute_all_metrics, METRIC_NAMES
from hsr_eval import load_val_pairs


def build_and_load(model_type, ckpt_path, args, device):
    """按 model_type 构建模型并加载权重。"""
    model = build_model(
        model_type=model_type,
        in_chans=args.in_chans, scale=args.scale,
        swin_embed_dim=args.swin_embed_dim,
        swin_depths=tuple(args.swin_depths),
        swin_num_heads=tuple(args.swin_num_heads),
        swin_window_size=args.swin_window_size,
        swin_img_size=args.swin_img_size,
    ).to(device)
    ck = torch.load(ckpt_path, map_location=device)
    state = ck.get('model_state_dict', ck.get('model', ck))
    model.load_state_dict(state)
    model.eval()
    return model


@torch.no_grad()
def evaluate(model, pairs, device, scale):
    """在整个验证集上求平均指标。"""
    agg = {k: [] for k in METRIC_NAMES}
    for name, lq, gt in pairs:
        lq_t = torch.from_numpy(lq).unsqueeze(0).to(device)
        gt_t = torch.from_numpy(gt).unsqueeze(0).to(device)
        sr_t = model(lq_t)
        sr_t = sr_t[:, :, :gt_t.shape[2], :gt_t.shape[3]]   # 裁剪到 GT 尺寸
        m = compute_all_metrics(sr_t, gt_t, scale=scale, max_val=args.psnr_max)
        for k in METRIC_NAMES:
            agg[k].append(m[k])
    return {k: float(np.nanmean(agg[k])) for k in METRIC_NAMES}


def main():
    parser = argparse.ArgumentParser(description='消融实验对比评估')
    parser.add_argument('--dual_ckpt', type=str, required=True, help='完整双分支模型权重')
    parser.add_argument('--swinir_ckpt', type=str, required=True, help='仅 SwinIR 模型权重')
    parser.add_argument('--hypersigma_ckpt', type=str, required=True, help='仅 HyperSIGMA 模型权重')
    parser.add_argument('--data_base', type=str, default=r'D:\hyper image restoration dataset')
    parser.add_argument('--val_gt', type=str, default='Val_min/GT')
    parser.add_argument('--val_lq', type=str, default='Val_min/LQ')
    parser.add_argument('--mat_key', type=str, default='imggt')
    parser.add_argument('--scale', type=int, default=2)
    parser.add_argument('--psnr_max', type=float, default=0.00683,
                        help='PSNR 动态范围（信号峰值约 0.00683）')
    parser.add_argument('--in_chans', type=int, default=32)
    parser.add_argument('--swin_embed_dim', type=int, default=180)
    parser.add_argument('--swin_depths', type=int, nargs='+', default=[6, 6, 6, 6])
    parser.add_argument('--swin_num_heads', type=int, nargs='+', default=[6, 6, 6, 6])
    parser.add_argument('--swin_window_size', type=int, default=8)
    parser.add_argument('--swin_img_size', type=int, default=64)
    parser.add_argument('--out_csv', type=str, default='./ablation_results.csv')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    pairs = load_val_pairs(args.data_base, args.val_gt, args.val_lq, args.mat_key)
    print(f'验证集样本数: {len(pairs)}')

    configs = [
        ('dual',            args.dual_ckpt),
        ('swinir_only',     args.swinir_ckpt),
        ('hypersigma_only', args.hypersigma_ckpt),
    ]

    results = {}
    for model_type, ckpt in configs:
        print(f'\n评估 {model_type} ...')
        model = build_and_load(model_type, ckpt, args, device)
        avg = evaluate(model, pairs, device, args.scale)
        results[model_type] = avg
        for k in METRIC_NAMES:
            print(f'  {k:<6}: {avg[k]:.4f}')

    # ---- 并排对比表 ----
    col_names = [m for m, _ in configs]
    print('\n' + '=' * 70)
    print('消融对比（验证集平均）')
    print('=' * 70)
    print(f'{"Metric":<8}' + ''.join(f'{m:>22}' for m in col_names))
    for k in METRIC_NAMES:
        print(f'{k:<8}' + ''.join(f'{results[m][k]:>22.4f}' for m in col_names))
    print('=' * 70)

    # ---- 保存 CSV ----
    out_dir = os.path.dirname(os.path.abspath(args.out_csv))
    os.makedirs(out_dir, exist_ok=True)
    with open(args.out_csv, 'w', encoding='utf-8') as f:
        f.write('metric,' + ','.join(col_names) + '\n')
        for k in METRIC_NAMES:
            f.write(k + ',' + ','.join(f'{results[m][k]:.4f}' for m in col_names) + '\n')
    print(f'\n对比表已保存: {args.out_csv}')


if __name__ == '__main__':
    main()

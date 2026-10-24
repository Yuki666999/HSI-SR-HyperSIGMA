"""评估 + 可视化脚本。

加载训练好的 SwinIR+HyperSIGMA 模型，对验证集做超分推理，
计算多指标（PSNR/SSIM/SAM/ERGAS/RMSE/CC），并生成图像对比图。

用法：
    python hsr_eval.py --ckpt <模型路径>
"""

import os
import argparse
import glob
import numpy as np
import scipy.io as sio
import torch
import torch.nn.functional as F

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from hsr_net import build_model
from hsr_metrics import compute_all_metrics, METRIC_NAMES, format_metrics_table


MODEL_LABELS = {
    'dual': 'SwinIR + HyperSIGMA',
    'swinir_only': 'SwinIR only',
    'hypersigma_only': 'HyperSIGMA only',
}


#  ---------------------------------------------------------------- 可视化工具


def _stretch_band(x, lo=2, hi=98):
    """2%~98% 百分位对比度拉伸到 [0,1]。"""
    p_lo, p_hi = np.percentile(x, lo), np.percentile(x, hi)
    return np.clip((x - p_lo) / (p_hi - p_lo + 1e-8), 0.0, 1.0)


def make_rgb(img, bands):
    """从 (C,H,W) 高光谱图生成 RGB 假彩色 (H,W,3)。

    bands=None 时用 PCA 前 3 主成分（颜色更均衡、不偏色，推荐）。
    """
    if bands is None:
        C, H, W = img.shape
        X = img.reshape(C, -1).T.astype(np.float64)
        X = X - X.mean(0, keepdims=True)
        _, _, Vt = np.linalg.svd(X, full_matrices=False)
        pc = X @ Vt[:3].T
        return np.stack([_stretch_band(pc[:, i].reshape(H, W)) for i in range(3)], axis=-1)
    rgb = np.stack([_stretch_band(img[bands[0]]),
                    _stretch_band(img[bands[1]]),
                    _stretch_band(img[bands[2]])], axis=-1)
    return rgb


def plot_sample(lq, sr, gt, bands, scale, metrics, save_path, name, title='SR'):
    """单样本对比图：LR(真实小图) / SR / GT + 残差热图 + 光谱曲线。"""
    C, H, W = gt.shape

    # LR 上采样到 GT 尺寸（仅用于光谱曲线对齐）
    lq_up = F.interpolate(
        torch.from_numpy(lq).unsqueeze(0), size=(H, W), mode='bicubic', align_corners=False
    ).squeeze(0).numpy()

    # 第一行按真实比例：LR(64x64小图) / SR(128x128) / GT(128x128) / 残差
    fig = plt.figure(figsize=(16, 10), facecolor='white')
    gs = fig.add_gridspec(2, 4, width_ratios=[1, 2, 2, 1.5], height_ratios=[1, 0.55],
                          hspace=0.3, wspace=0.1)

    ax_lq = fig.add_subplot(gs[0, 0])
    ax_lq.imshow(make_rgb(lq, bands), aspect='equal')
    ax_lq.set_title(f'LR input\n({lq.shape[1]}x{lq.shape[2]})', fontsize=11)
    ax_lq.axis('off')

    ax_sr = fig.add_subplot(gs[0, 1])
    ax_sr.imshow(make_rgb(sr, bands), aspect='equal')
    ax_sr.set_title(f'SR output\n({sr.shape[1]}x{sr.shape[2]})', fontsize=11)
    ax_sr.axis('off')

    ax_gt = fig.add_subplot(gs[0, 2])
    ax_gt.imshow(make_rgb(gt, bands), aspect='equal')
    ax_gt.set_title(f'GT\n({gt.shape[1]}x{gt.shape[2]})', fontsize=11)
    ax_gt.axis('off')

    ax_res = fig.add_subplot(gs[0, 3])
    res = np.abs(sr - gt).mean(axis=0)
    im = ax_res.imshow(res, cmap='hot', aspect='equal')
    ax_res.set_title('|SR - GT|', fontsize=11)
    ax_res.axis('off')
    fig.colorbar(im, ax=ax_res, fraction=0.046)

    # 第二行：中心像素光谱曲线（横跨 3 列）+ 指标文本
    ax_spec = fig.add_subplot(gs[1, :3])
    cy, cx = H // 2, W // 2
    bands_idx = np.arange(C)
    ax_spec.plot(bands_idx, lq_up[:, cy, cx], 'g.-', label='LR', linewidth=1.5)
    ax_spec.plot(bands_idx, sr[:, cy, cx], 'r.-', label='SR', linewidth=1.5)
    ax_spec.plot(bands_idx, gt[:, cy, cx], 'b.-', label='GT', linewidth=1.5)
    ax_spec.set_xlabel('Band'); ax_spec.set_ylabel('Value')
    ax_spec.set_title(f'Central pixel spectrum  ({name})')
    ax_spec.legend(); ax_spec.grid(True, alpha=0.3)

    ax_info = fig.add_subplot(gs[1, 3])
    ax_info.axis('off')
    info = ['Metrics:', '']
    for k in METRIC_NAMES:
        v = metrics.get(k, float('nan'))
        info.append(f'{k}: {v:.4f}' if np.isfinite(v) else f'{k}: nan')
    ax_info.text(0.02, 0.95, '\n'.join(info), transform=ax_info.transAxes,
                 fontsize=11, fontfamily='monospace', verticalalignment='top')

    fig.suptitle(f'{title} SR  (scale x{scale})', fontsize=15, fontweight='bold')
    fig.savefig(save_path, facecolor='white', edgecolor='none')
    plt.close(fig)


#  ---------------------------------------------------------------- 主流程


def load_val_pairs(data_base, val_gt, val_lq, mat_key):
    gt_dir = os.path.join(data_base, val_gt)
    lq_dir = os.path.join(data_base, val_lq)
    gt_files = sorted(glob.glob(os.path.join(gt_dir, '*.mat')))
    lq_files = sorted(glob.glob(os.path.join(lq_dir, '*.mat')))
    # 按文件名配对（取 GT/LQ 交集），避免 zip 顺序错位
    lq_map = {os.path.basename(f): f for f in lq_files}
    pairs = []
    for gf in gt_files:
        name = os.path.basename(gf)
        if name not in lq_map:
            continue
        lf = lq_map[name]
        gt = sio.loadmat(gf)[mat_key].astype(np.float32)      # (H, W, C)
        lq = sio.loadmat(lf)[mat_key].astype(np.float32)      # (H, W, C)
        if gt.max() > 1.0:
            gt /= 65535.0
        if lq.max() > 1.0:
            lq /= 65535.0
        gt = gt.transpose(2, 0, 1)                            # (C, H, W)
        lq = lq.transpose(2, 0, 1)
        pairs.append((name, lq, gt))
    return pairs


def main():
    parser = argparse.ArgumentParser(description='评估 + 可视化 SwinIR+HyperSIGMA 超分模型')
    parser.add_argument('--ckpt', type=str, required=True, help='模型权重路径 (.pth)')
    parser.add_argument('--data_base', type=str, default=r'D:\hyper image restoration dataset')
    parser.add_argument('--val_gt', type=str, default='Val_min/GT')
    parser.add_argument('--val_lq', type=str, default='Val_min/LQ')
    parser.add_argument('--scale', type=int, default=2)
    parser.add_argument('--psnr_max', type=float, default=0.00683,
                        help='PSNR 动态范围（信号峰值约 0.00683）')
    parser.add_argument('--in_chans', type=int, default=32)
    parser.add_argument('--swin_embed_dim', type=int, default=180)
    parser.add_argument('--swin_depths', type=int, nargs='+', default=[6, 6, 6, 6])
    parser.add_argument('--swin_num_heads', type=int, nargs='+', default=[6, 6, 6, 6])
    parser.add_argument('--swin_window_size', type=int, default=8)
    parser.add_argument('--swin_img_size', type=int, default=64)
    parser.add_argument('--model_type', type=str, default='dual',
                        choices=['dual', 'swinir_only', 'hypersigma_only'],
                        help='模型类型: dual(完整双分支) / swinir_only(消融A) / hypersigma_only(消融B)')
    parser.add_argument('--out_dir', type=str, default='./eval_results')
    parser.add_argument('--n_vis', type=int, default=4, help='可视化样本数')
    parser.add_argument('--bands', type=int, nargs=3, default=None,
                        help='RGB 假彩色用到的 3 个波段索引 (0-based)；不传则用 PCA 前 3 主成分')
    parser.add_argument('--mat_key', type=str, default='imggt')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(args.out_dir, exist_ok=True)
    vis_dir = os.path.join(args.out_dir, 'images')
    os.makedirs(vis_dir, exist_ok=True)

    # ---- 构建模型（配置需与训练时一致），不加载 hyper_ckpt，直接 load state_dict ----
    print('构建模型...')
    model = build_model(
        model_type=args.model_type,
        in_chans=args.in_chans, scale=args.scale,
        swin_embed_dim=args.swin_embed_dim,
        swin_depths=tuple(args.swin_depths),
        swin_num_heads=tuple(args.swin_num_heads),
        swin_window_size=args.swin_window_size,
        swin_img_size=args.swin_img_size,
    ).to(device)

    ck = torch.load(args.ckpt, map_location=device)
    state = ck.get('model_state_dict', ck.get('model', ck))
    model.load_state_dict(state)
    model.eval()
    print(f'已加载权重: {args.ckpt}  (epoch={ck.get("epoch", "?")}, best_psnr={ck.get("best_psnr", "?")})')

    # ---- 遍历验证集 ----
    pairs = load_val_pairs(args.data_base, args.val_gt, args.val_lq, args.mat_key)
    print(f'验证集样本数: {len(pairs)}')

    all_metrics = {k: [] for k in METRIC_NAMES}
    rows = []
    with torch.no_grad():
        for i, (name, lq, gt) in enumerate(pairs):
            lq_t = torch.from_numpy(lq).unsqueeze(0).to(device)   # (1, C, H, W)
            gt_t = torch.from_numpy(gt).unsqueeze(0).to(device)
            sr_t = model(lq_t)
            sr_t = sr_t[:, :, :gt_t.shape[2], :gt_t.shape[3]]     # 裁剪到 GT 尺寸

            m = compute_all_metrics(sr_t, gt_t, scale=args.scale, max_val=args.psnr_max)
            for k in METRIC_NAMES:
                all_metrics[k].append(m[k])
            rows.append([name] + [f'{m[k]:.4f}' for k in METRIC_NAMES])
            print(f'[{i+1:2d}/{len(pairs)}] {name}:  ' + '  '.join(f'{k}={m[k]:.4f}' for k in METRIC_NAMES))

            if i < args.n_vis:
                plot_sample(lq, sr_t.squeeze(0).cpu().numpy(), gt, args.bands, args.scale, m,
                            os.path.join(vis_dir, f'{os.path.splitext(name)[0]}.png'), name,
                            title=MODEL_LABELS.get(args.model_type, args.model_type))

    # ---- 汇总输出 ----
    avg = {k: float(np.nanmean(all_metrics[k])) for k in METRIC_NAMES}
    print('\n' + '=' * 50)
    print('平均指标（验证集）:')
    print(format_metrics_table(avg))
    print('=' * 50)

    # 保存 CSV（逐样本 + 平均行）
    csv_path = os.path.join(args.out_dir, 'metrics.csv')
    with open(csv_path, 'w', encoding='utf-8') as f:
        f.write('sample,' + ','.join(METRIC_NAMES) + '\n')
        for r in rows:
            f.write(','.join(r) + '\n')
        f.write('AVERAGE,' + ','.join(f'{avg[k]:.4f}' for k in METRIC_NAMES) + '\n')
    print(f'指标表已保存: {csv_path}')
    print(f'可视化图已保存: {vis_dir}')


if __name__ == '__main__':
    main()

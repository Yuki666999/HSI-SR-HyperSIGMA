"""难退化数据生成：从 GT 生成「空间退化 + 光谱退化」的难 LQ。

空间退化：逐波段高斯模糊 -> cubic 下采样 -> 加高斯噪声 -> 截断到非负。
光谱退化（保持波段数不变，网络结构无需改动）：
    spec_ds   : 光谱下采样插值——把 C 波段下采样到 C//spec_ds 再插值回 C，
                模拟低光谱分辨率传感器导致的光谱高频信息丢失（不可逆）。
    spec_sigma: 跨波段高斯模糊——模拟光谱响应函数展宽 / 相邻波段串扰。

用于消融实验：纯空间退化无法区分空间分支与光谱分支（光谱信息完整保留），
引入光谱退化后，HyperSIGMA（光谱 MAE）才承担“恢复光谱细节”的本职任务。

用法：
    # 纯空间退化（旧）
    python hsr_degrade.py --gt_dir train_min/GT --out_dir train_min/LQ_hard \
        --scale 2 --sigma 1.0 --noise_std 0.0002 --seed 0
    # 空间 + 光谱退化
    python hsr_degrade.py --gt_dir train_min/GT --out_dir train_min/LQ_hard_spec \
        --scale 2 --sigma 1.0 --noise_std 0.0002 --spec_ds 2 --seed 0
"""

import os
import argparse
import glob
import numpy as np
import scipy.io as sio
from scipy.ndimage import gaussian_filter, gaussian_filter1d, zoom


def degrade(gt, scale=2, sigma=1.0, noise_std=0.0002,
            spec_ds=1, spec_sigma=0.0, rng=None):
    """gt: (H, W, C) float32。返回 (H//scale, W//scale, C) 难 LQ。

    退化流程：空间逐波段高斯模糊 -> 空间 cubic 下采样
             -> 光谱退化（spec_ds / spec_sigma）-> 加高斯噪声 -> 截断到非负。
    """
    x = gt.astype(np.float64)

    # 1) 逐波段（空间）高斯模糊
    if sigma > 0:
        for c in range(x.shape[2]):
            x[:, :, c] = gaussian_filter(x[:, :, c], sigma=sigma)

    # 2) 空间下采样（order=3 cubic，近似 bicubic，与现有 LQ 的降采样方式一致）
    lq = zoom(x, (1.0 / scale, 1.0 / scale, 1.0), order=3)

    # 3) 光谱退化（保持 C 不变）
    if spec_ds > 1:
        # 光谱下采样到 C//spec_ds 再插值回 C（线性，避免振铃）
        lq = zoom(lq, (1.0, 1.0, 1.0 / spec_ds), order=1)
        lq = zoom(lq, (1.0, 1.0, spec_ds), order=1)
    if spec_sigma > 0:
        # 跨波段光谱高斯模糊
        lq = gaussian_filter1d(lq, sigma=spec_sigma, axis=2, mode='nearest')

    # 4) 加高斯噪声（逐像素逐波段独立）
    if noise_std > 0:
        lq = lq + rng.normal(0.0, noise_std, lq.shape)

    # 辐射值非负
    lq = np.clip(lq, 0.0, None)
    return lq.astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description='难退化 LQ 生成')
    parser.add_argument('--gt_dir', type=str, required=True)
    parser.add_argument('--out_dir', type=str, required=True)
    parser.add_argument('--scale', type=int, default=2)
    parser.add_argument('--sigma', type=float, default=1.0, help='空间高斯模糊 sigma')
    parser.add_argument('--noise_std', type=float, default=0.0002, help='空间高斯噪声 std')
    parser.add_argument('--spec_ds', type=int, default=1,
                        help='光谱下采样倍率（>1 时把 C 下采样到 C//spec_ds 再插值回 C）')
    parser.add_argument('--spec_sigma', type=float, default=0.0,
                        help='跨波段光谱高斯模糊 sigma（>0 时沿光谱轴模糊）')
    parser.add_argument('--mat_key', type=str, default='imggt')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    files = sorted(glob.glob(os.path.join(args.gt_dir, '*.mat')))
    print(f'GT 文件数: {len(files)}')
    rng = np.random.default_rng(args.seed)

    for i, f in enumerate(files):
        gt = sio.loadmat(f)[args.mat_key].astype(np.float32)  # (H, W, C)
        lq = degrade(gt, args.scale, args.sigma, args.noise_std,
                     args.spec_ds, args.spec_sigma, rng)
        out_path = os.path.join(args.out_dir, os.path.basename(f))
        sio.savemat(out_path, {args.mat_key: lq})
        if (i + 1) % 20 == 0 or i == len(files) - 1:
            print(f'  [{i+1}/{len(files)}] done', flush=True)

    print(f'完成：{args.out_dir}  ({len(files)} 个文件)')


if __name__ == '__main__':
    main()

"""高光谱图像超分辨率常用评价指标。

输入约定：pred / gt 均为 torch.Tensor，形状 (B, C, H, W)，值域 [0, 1]。
指标：PSNR、SSIM、SAM、ERGAS、RMSE、CC。
"""

import torch
import torch.nn.functional as F
import numpy as np
from skimage.metrics import structural_similarity as _ssim


def calculate_psnr(pred: torch.Tensor, gt: torch.Tensor, max_val: float = 1.0) -> float:
    """峰值信噪比 (dB)。"""
    mse = F.mse_loss(pred, gt, reduction='mean')
    if mse == 0:
        return float('inf')
    return float(10.0 * torch.log10(max_val ** 2 / mse))


def calculate_rmse(pred: torch.Tensor, gt: torch.Tensor) -> float:
    """均方根误差。"""
    return float(torch.sqrt(F.mse_loss(pred, gt, reduction='mean')))


def calculate_sam(pred: torch.Tensor, gt: torch.Tensor, eps: float = 1e-8) -> float:
    """光谱角映射器 SAM (rad)，逐像素光谱向量夹角平均。"""
    dot = (pred * gt).sum(dim=1)                     # (B, H, W)
    n1 = torch.norm(pred, p=2, dim=1)                # (B, H, W)
    n2 = torch.norm(gt, p=2, dim=1)                  # (B, H, W)
    cos_sim = torch.clamp(dot / (n1 * n2 + eps), -1.0 + eps, 1.0 - eps)
    return float(torch.acos(cos_sim).mean())


def calculate_ssim(pred: torch.Tensor, gt: torch.Tensor, data_range: float = 1.0) -> float:
    """结构相似性 SSIM，逐波段计算后平均。"""
    pred_np = pred.detach().cpu().numpy()            # (B, C, H, W)
    gt_np = gt.detach().cpu().numpy()
    B, C = pred_np.shape[:2]
    vals = []
    for b in range(B):
        for c in range(C):
            vals.append(_ssim(pred_np[b, c], gt_np[b, c], data_range=data_range))
    return float(np.mean(vals))


def calculate_cc(pred: torch.Tensor, gt: torch.Tensor) -> float:
    """相关系数 CC，逐波段计算后平均（忽略常数波段的 NaN）。"""
    pred_np = pred.detach().cpu().numpy()
    gt_np = gt.detach().cpu().numpy()
    B, C = pred_np.shape[:2]
    vals = []
    with np.errstate(divide='ignore', invalid='ignore'):
        for b in range(B):
            for c in range(C):
                p = pred_np[b, c].ravel()
                g = gt_np[b, c].ravel()
                if p.std() == 0 or g.std() == 0:
                    continue
                vals.append(float(np.corrcoef(p, g)[0, 1]))
    return float(np.mean(vals)) if vals else float('nan')


def calculate_ergas(pred: torch.Tensor, gt: torch.Tensor, scale: int = 2) -> float:
    """相对全局合成误差 ERGAS。

    ERGAS = 100 * (1/scale) * sqrt( mean_b( RMSE_b^2 / mean_b^2 ) )
    """
    pred_np = pred.detach().cpu().numpy()
    gt_np = gt.detach().cpu().numpy()
    B, C = pred_np.shape[:2]
    acc = 0.0
    n_valid = 0
    for b in range(B):
        for c in range(C):
            rmse2 = np.mean((pred_np[b, c] - gt_np[b, c]) ** 2)
            mean_gt = gt_np[b, c].mean()
            if mean_gt > 1e-12:
                acc += rmse2 / (mean_gt ** 2)
                n_valid += 1
    if n_valid == 0:
        return float('nan')
    return float(100.0 / scale * np.sqrt(acc / n_valid))


def compute_all_metrics(pred: torch.Tensor, gt: torch.Tensor, scale: int = 2,
                        max_val: float = 1.0) -> dict:
    """一次计算全部指标，返回 dict。

    max_val: PSNR 的动态范围。本数据集信号峰值约 0.00683（GT 的 p99.9），
             默认 1.0 会让 PSNR 虚高约 43 dB。
    """
    return {
        'PSNR': calculate_psnr(pred, gt, max_val=max_val),
        'SSIM': calculate_ssim(pred, gt),
        'SAM': calculate_sam(pred, gt),
        'ERGAS': calculate_ergas(pred, gt, scale),
        'RMSE': calculate_rmse(pred, gt),
        'CC': calculate_cc(pred, gt),
    }


METRIC_NAMES = ['PSNR', 'SSIM', 'SAM', 'ERGAS', 'RMSE', 'CC']


def format_metrics_table(metrics: dict) -> str:
    """把指标 dict 格式化为可打印的多行字符串。"""
    lines = []
    for k in METRIC_NAMES:
        v = metrics.get(k, float('nan'))
        if v is None or (isinstance(v, float) and np.isnan(v)):
            lines.append(f'  {k:<6}: {"nan":>10}')
        else:
            lines.append(f'  {k:<6}: {v:>10.4f}')
    return '\n'.join(lines)


if __name__ == '__main__':
    # 快速自测：完美重建应 PSNR=inf, SAM=0, RMSE=0, CC=1, ERGAS=0
    torch.manual_seed(0)
    gt = torch.rand(2, 32, 128, 128)
    pred = gt.clone()

    m = compute_all_metrics(pred, gt, scale=2)
    print(format_metrics_table(m))
    assert np.isinf(m['PSNR']) or m['PSNR'] > 60, 'PSNR 应接近无穷大'
    assert m['SAM'] < 1e-3, 'SAM 应接近 0'
    assert m['RMSE'] < 1e-6, 'RMSE 应接近 0'
    assert abs(m['CC'] - 1.0) < 1e-4, 'CC 应接近 1'
    assert m['ERGAS'] < 1e-4, 'ERGAS 应接近 0'
    print('指标自测通过')

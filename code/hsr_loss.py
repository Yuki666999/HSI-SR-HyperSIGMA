

import torch
import torch.nn as nn
import torch.nn.functional as F


class SAMLoss(nn.Module):
    """Spectral Angle Mapper (SAM) Loss。

    衡量预测光谱与真实光谱之间的角度差异。
    SAM = arccos( <pred, gt> / (||pred|| * ||gt||) )

    值域 [0, π]，越小越好。
    完美重建时 SAM = 0。

    Args:
        eps (float): 数值稳定项，防止除零。
        reduction (str): 'mean' | 'sum' | 'none'。
    """

    def __init__(self, eps: float = 1e-8, reduction: str = 'mean'):
        super().__init__()
        self.eps = eps
        self.reduction = reduction

    def forward(self, pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: (B, C, H, W) 预测超分图像。
            gt:   (B, C, H, W) 真实高分辨图像。

        Returns:
            SAM loss (标量 或 逐像素值取决于 reduction)。
        """
        # 沿通道维度的点积: <pred, gt>
        dot_product = (pred * gt).sum(dim=1)  # (B, H, W)

        # L2 范数
        norm_pred = torch.norm(pred, p=2, dim=1)  # (B, H, W)
        norm_gt = torch.norm(gt, p=2, dim=1)      # (B, H, W)

        # 余弦相似度
        denominator = norm_pred * norm_gt + self.eps
        cos_sim = dot_product / denominator

        # Clamp 防止 arccos 数值溢出
        cos_sim = torch.clamp(cos_sim, -1.0 + self.eps, 1.0 - self.eps)

        # SAM 角度 (弧度)
        sam = torch.acos(cos_sim)  # (B, H, W)

        if self.reduction == 'mean':
            return sam.mean()
        elif self.reduction == 'sum':
            return sam.sum()
        else:
            return sam


class HSIReconstructionLoss(nn.Module):
    """HSI 联合重建损失 = L1 + λ_sam * SAM。

    L1 负责空间像素级保真度，
    SAM 负责光谱形状保真度。

    Args:
        sam_weight (float): SAM 损失权重 λ_sam。
        l1_weight (float): L1 损失权重。
        use_sam (bool): 是否启用 SAM loss。
    """

    def __init__(self, sam_weight: float = 0.1, l1_weight: float = 1.0,
                 use_sam: bool = True):
        super().__init__()
        self.l1 = nn.L1Loss(reduction='mean')
        self.sam = SAMLoss(reduction='mean')
        self.sam_weight = sam_weight
        self.l1_weight = l1_weight
        self.use_sam = use_sam

    def forward(self, pred: torch.Tensor, gt: torch.Tensor):
        """
        Returns:
            total_loss: 总损失标量。
            loss_dict: {'l1': ..., 'sam': ...} 各分量值（Python float）。
        """
        l1_val = self.l1(pred, gt)
        loss = self.l1_weight * l1_val

        loss_dict = {'l1': l1_val.item()}

        if self.use_sam:
            sam_val = self.sam(pred, gt)
            loss = loss + self.sam_weight * sam_val
            loss_dict['sam'] = sam_val.item()

        return loss, loss_dict


#  PSNR 计算工具

def calculate_psnr(pred: torch.Tensor, gt: torch.Tensor,
                   max_val: float = 1.0) -> float:
    """计算 PSNR (Peak Signal-to-Noise Ratio)。

    Args:
        pred: (B, C, H, W) 预测。
        gt:   (B, C, H, W) 真实。
        max_val: 数据最大值 (归一化数据为 1.0)。

    Returns:
        PSNR 值 (float, dB)。
    """
    mse = F.mse_loss(pred, gt, reduction='mean')
    if mse == 0:
        return float('inf')
    psnr = 10.0 * torch.log10(max_val ** 2 / mse)
    return psnr.item()


def calculate_sam(pred: torch.Tensor, gt: torch.Tensor,
                  eps: float = 1e-8) -> float:
    """计算 SAM (Spectral Angle Mapper) 指标值（弧度）。

    Args:
        pred: (B, C, H, W) 预测。
        gt:   (B, C, H, W) 真实。

    Returns:
        SAM 平均值 (弧度)。
    """
    dot = (pred * gt).sum(dim=1)
    norm_pred = torch.norm(pred, p=2, dim=1)
    norm_gt = torch.norm(gt, p=2, dim=1)
    cos_sim = dot / (norm_pred * norm_gt + eps)
    cos_sim = torch.clamp(cos_sim, -1.0 + eps, 1.0 - eps)
    sam = torch.acos(cos_sim)
    return sam.mean().item()


#  快速测试

if __name__ == '__main__':
    print('=' * 50)
    print('Loss Function 测试')
    print('=' * 50)

    B, C, H, W = 4, 32, 128, 128

    # 完美预测
    gt = torch.rand(B, C, H, W)
    pred_perfect = gt.clone()

    # 随机预测
    pred_random = torch.rand(B, C, H, W)

    criterion = HSIReconstructionLoss(sam_weight=0.1)

    # 完美预测
    loss_p, d_p = criterion(pred_perfect, gt)
    print(f'\n完美预测: L1={d_p["l1"]:.8f}, SAM={d_p.get("sam", 0):.8f}')
    assert d_p['l1'] < 1e-5, f'完美预测 L1 应接近 0，实际 {d_p["l1"]}'

    # 随机预测
    loss_r, d_r = criterion(pred_random, gt)
    print(f'随机预测: L1={d_r["l1"]:.6f}, SAM={d_r.get("sam", 0):.6f}')

    # PSNR 测试
    psnr_p = calculate_psnr(pred_perfect, gt)
    psnr_r = calculate_psnr(pred_random, gt)
    print(f'\n完美预测 PSNR: {psnr_p:.2f} dB (期望 inf)')
    print(f'随机预测 PSNR: {psnr_r:.2f} dB')

    # SAM 指标测试
    sam_p = calculate_sam(pred_perfect, gt)
    sam_r = calculate_sam(pred_random, gt)
    print(f'\n完美预测 SAM:  {sam_p:.8f} rad (期望 ~0)')
    print(f'随机预测 SAM:  {sam_r:.6f} rad')

    print('\n? Loss 模块测试通过！')

import os
import random
import numpy as np
import scipy.io as sio
import torch
from torch.utils.data import Dataset


class HSISRDataset(Dataset):
    """高光谱超分辨率数据集。

    从 GT/ 和 LQ/ 文件夹加载 .mat 配对文件。

    Args:
        gt_dir (str): GT .mat 文件所在目录。
        lq_dir (str): LQ .mat 文件所在目录。
        scale (int): 超分辨率倍数。用于训练时的 random crop 计算。
        phase (str): 'train' 或 'val'。
        patch_size (int): 训练时 GT patch 大小 (仅 phase='train')。
        use_hflip (bool): 随机水平翻转。
        use_rot (bool): 随机 90° 旋转。
        mat_key (str): .mat 文件中数据数组的键名，默认 'imggt'。
        data_peak (float): 若不为 None，GT/LQ 除以该值归一化到 [0,1]（本数据集约 0.008）。
        debug_mode (bool): 若为 True，只加载前 debug_samples 对数据。
        debug_samples (int): debug 模式下加载的样本数量。
    """

    def __init__(
        self,
        gt_dir: str,
        lq_dir: str,
        scale: int = 4,
        phase: str = 'train',
        patch_size: int = 128,
        use_hflip: bool = True,
        use_rot: bool = True,
        mat_key: str = 'imggt',
        data_peak: float = None,
        debug_mode: bool = False,
        debug_samples: int = 10,
    ):
        super().__init__()
        self.gt_dir = gt_dir
        self.lq_dir = lq_dir
        self.scale = scale
        self.phase = phase
        self.patch_size = patch_size
        self.use_hflip = use_hflip
        self.use_rot = use_rot
        self.mat_key = mat_key
        self.data_peak = data_peak

        # ---- 收集配对文件路径 ----
        gt_files = sorted([
            f for f in os.listdir(gt_dir) if f.endswith('.mat')
        ])
        lq_files = sorted([
            f for f in os.listdir(lq_dir) if f.endswith('.mat')
        ])

        # 取交集以保证 GT/LQ 文件名一一对应
        gt_basenames = set(gt_files)
        lq_basenames = set(lq_files)
        common = sorted(gt_basenames & lq_basenames)

        if len(common) == 0:
            raise RuntimeError(
                f'GT ({gt_dir}) 和 LQ ({lq_dir}) 目录中没有同名 .mat 文件！'
            )

        self.paths = [
            {
                'gt': os.path.join(gt_dir, fname),
                'lq': os.path.join(lq_dir, fname),
                'name': os.path.splitext(fname)[0],
            }
            for fname in common
        ]

        # ---- Debug 模式：只保留少量样本 ----
        if debug_mode:
            self.paths = self.paths[:min(debug_samples, len(self.paths))]
            print(f'[DEBUG] 数据集于 debug 模式，仅加载 {len(self.paths)} 对样本。')

        if phase == 'train':
            print(f'[Train] 加载 {len(self.paths)} 对训练样本。')
        else:
            print(f'[Val]   加载 {len(self.paths)} 对验证样本。')

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        pair = self.paths[index]

        # ---- 读取 .mat 文件 ----
        try:
            gt_data = sio.loadmat(pair['gt'])
            lq_data = sio.loadmat(pair['lq'])
        except Exception as e:
            raise IOError(f'读取 .mat 文件失败: {pair["gt"]} / {pair["lq"]}\n{e}')

        img_gt = gt_data[self.mat_key].astype(np.float32)  # (H_gt, W_gt, C)
        img_lq = lq_data[self.mat_key].astype(np.float32)  # (H_lq, W_lq, C)

        # ---- 归一化 ----
        if self.data_peak is not None:
            # 归一化到 [0, 1]：除以信号峰值（本数据集约 0.008）
            img_gt = img_gt / self.data_peak
            img_lq = img_lq / self.data_peak
        else:
            # 兼容 16-bit [0, 65535] 数据
            if img_gt.max() > 1.0:
                img_gt /= 65535.0
            if img_lq.max() > 1.0:
                img_lq /= 65535.0

        # ---- 训练增强 ----
        if self.phase == 'train':
            # Random crop
            img_gt, img_lq = self._paired_random_crop(img_gt, img_lq)
            # Flip / Rot
            img_gt, img_lq = self._augment_pair(img_gt, img_lq)
        else:
            # Val: 裁剪 GT 以对齐 LQ 的 scale 倍数
            h_lq, w_lq = img_lq.shape[:2]
            img_gt = img_gt[:h_lq * self.scale, :w_lq * self.scale, :]

        # ---- HWC → CHW, numpy → tensor ----
        img_gt = torch.from_numpy(img_gt).permute(2, 0, 1).contiguous()  # (C, H, W)
        img_lq = torch.from_numpy(img_lq).permute(2, 0, 1).contiguous()

        return {
            'lq': img_lq,
            'gt': img_gt,
            'lq_path': pair['lq'],
            'gt_path': pair['gt'],
        }

    # 内部工具方法

    def _paired_random_crop(self, img_gt, img_lq):
        """随机裁剪 GT 和对应的 LQ patch。"""
        h_gt, w_gt = img_gt.shape[:2]
        h_lq, w_lq = img_lq.shape[:2]

        lq_patch_size = self.patch_size // self.scale

        if h_lq < lq_patch_size or w_lq < lq_patch_size:
            # LQ 太小：回退到整个图像
            return img_gt, img_lq

        top = random.randint(0, h_lq - lq_patch_size)
        left = random.randint(0, w_lq - lq_patch_size)

        img_lq = img_lq[top:top + lq_patch_size, left:left + lq_patch_size, :]
        top_gt, left_gt = top * self.scale, left * self.scale
        img_gt = img_gt[
            top_gt:top_gt + self.patch_size,
            left_gt:left_gt + self.patch_size,
            :,
        ]
        return img_gt, img_lq

    def _augment_pair(self, img_gt, img_lq):
        """对 GT/LQ 配对图像做相同的数据增强。"""
        # 水平翻转
        if self.use_hflip and random.random() < 0.5:
            img_gt = np.ascontiguousarray(img_gt[:, ::-1, :])
            img_lq = np.ascontiguousarray(img_lq[:, ::-1, :])

        # 垂直翻转
        if self.use_rot and random.random() < 0.5:
            img_gt = np.ascontiguousarray(img_gt[::-1, :, :])
            img_lq = np.ascontiguousarray(img_lq[::-1, :, :])

        # 90° 旋转
        if self.use_rot and random.random() < 0.5:
            img_gt = np.ascontiguousarray(img_gt.transpose(1, 0, 2))
            img_lq = np.ascontiguousarray(img_lq.transpose(1, 0, 2))

        return img_gt, img_lq


# 快速测试
if __name__ == '__main__':
    import sys

    BASE = r'D:\hyper image restoration dataset'

    # ---- Debug 模式测试 ----
    ds = HSISRDataset(
        gt_dir=os.path.join(BASE, 'train_min', 'GT'),
        lq_dir=os.path.join(BASE, 'train_min', 'LQ'),
        scale=2,  # 注意：train_min 数据实际 scale=2
        phase='train',
        patch_size=128,
        debug_mode=True,
        debug_samples=4,
    )
    print(f'数据集长度: {len(ds)}')

    sample = ds[0]
    print(f'LQ shape : {sample["lq"].shape}  (应为 [32, 64, 64] 对 scale=2)')
    print(f'GT shape : {sample["gt"].shape}  (应为 [32, 128, 128])')
    print(f'LQ dtype : {sample["lq"].dtype}')
    print(f'GT range : [{sample["gt"].min():.6f}, {sample["gt"].max():.6f}]')

    # 创建 DataLoader 测试
    from torch.utils.data import DataLoader
    loader = DataLoader(ds, batch_size=2, shuffle=True)
    batch = next(iter(loader))
    print(f'\nBatch LQ: {batch["lq"].shape}')
    print(f'Batch GT: {batch["gt"].shape}')
    print('? 数据集模块测试通过！')

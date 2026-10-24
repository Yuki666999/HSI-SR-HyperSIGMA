# HSI-SR-HyperSIGMA

基于预训练基础模型的高光谱图像超分辨率（增强）。

采用**双分支融合**网络：空间分支 **SwinIR**（Swin Transformer 图像恢复网络）提取多尺度空间细节，光谱分支 **HyperSIGMA**（光谱掩码自编码器视觉 Transformer，冻结）提取全局光谱特征，二者经波段级仿射校正模块融合，完成 **2 倍超分辨率重建（32 波段）**。

## 目录结构

```
├── code/        程序代码
│     hsr_net.py           模型定义（SwinIR + HyperSIGMA 双分支 / SwinIR-only / HyperSIGMA-only）
│     hsr_hypersigma.py    光谱编码器（HyperSIGMA Spectral MAE ViT）
│     hsr_train.py         训练主程序
│     hsr_dataset.py       数据集加载
│     hsr_degrade.py       难退化（hard_spec）流水线
│     hsr_loss.py          损失函数
│     hsr_metrics.py       评价指标（PSNR/SSIM/SAM/CC/ERGAS/RMSE）
│     hsr_eval.py          通用评估
│     hsr_bicubic_baseline.py   Bicubic 基线
│     hsr_ablation_eval.py      消融实验评估
│     eval_hardspec_full.py     最终正确口径全量评估
│     bicubic_hardspec_full.py  Bicubic 全量评估
└── results/     结果
      vis_*.png、loss_curve.png、metrics_curve.png 等可视化图
      results.txt   最终指标汇总
```

## 环境

- Python 3 + PyTorch + CUDA
- 训练环境：AutoDL

## 数据与退化（hard_spec）

- 数据：5484 训练 / 600 验证，32 波段，scale = 2
- 退化流程（`hsr_degrade.py`）：逐波段高斯模糊（σ=1.0）→ 2 倍双三次下采样 → 光谱下采样（2×）→ 高斯噪声（σ=0.0002）→ 非负截断

## 主要结果（600 验证样本，epoch 200）

| 方法 | PSNR | SSIM | SAM | CC | ERGAS | RMSE |
|------|------|------|-----|-----|-------|------|
| Bicubic | 32.07 | 0.8375 | 0.1226 | 0.4614 | 12.089 | 0.0250 |
| SwinIR-only | 43.64 | 0.9656 | 0.0291 | 0.6886 | 2.481 | 0.0069 |
| **Dual (Ours)** | **44.04** | **0.9675** | **0.0288** | **0.7063** | **2.121** | **0.0064** |

> 指标口径：data_peak = 0.0155（训练 data_peak = 0.008，PSNR +5.746 dB 校准）。

## 权重

训练所得 200 轮权重文件体积较大（约 3.7 GB），未包含在本仓库中，如有需要可联系作者提供。

"""HyperSIGMA (Spectral MAE) 光谱编码器 —— 仅 encoder，用于方案 B 的冻结光谱分支。

从官方 spec-vit-base-ultra-checkpoint-1599.pth 中抽取 encoder 部分
(spat_map + pos_embed + blocks.0~11 + norm)，丢弃 MAE decoder
(mask_token / decoder_pos_embed / decoder_blocks.* / decoder_norm / decoder_pred)。

自包含实现，不依赖官方 Spectral.py 的 SSA(deformable) 稀疏采样 ——
checkpoint 中 blocks 的 attn 参数是标准 ViT 的 qkv/proj，全局注意力完全兼容；
本分支序列仅 num_tokens(32) 个 token，全局注意力开销可忽略。

数据流（输入 (B, C, H, W)）：
    flatten  -> (B, H*W, C)
    spec_embed(AdaptiveAvgPool1d(num_tokens))  -> (B, H*W, num_tokens)   # 在波段维重采样
    transpose -> (B, num_tokens, H*W)
    spat_map(Linear(H*W -> embed_dim))          -> (B, num_tokens, embed_dim)  # 空间压成向量
    + pos_embed
    12 x ViTBlock（波段间全局注意力）
    norm       -> (B, num_tokens, embed_dim)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def _trunc_normal_(tensor, mean=0., std=1., a=-2., b=2.):
    """截断正态初始化（对齐 timm 行为）。"""
    import math

    def norm_cdf(x):
        return (1. + math.erf(x / math.sqrt(2.))) / 2.

    with torch.no_grad():
        l = norm_cdf((a - mean) / std)
        u = norm_cdf((b - mean) / std)
        tensor.uniform_(2 * l - 1, 2 * u - 1)
        tensor.erfinv_()
        tensor.mul_(std * math.sqrt(2.))
        tensor.add_(mean)
        tensor.clamp_(min=a, max=b)
    return tensor


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features, out_features, drop=0.):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class Attention(nn.Module):
    """标准多头全局注意力（与 checkpoint 的 qkv/proj 权重完全兼容）。"""

    def __init__(self, dim, num_heads=12, qkv_bias=True, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class Block(nn.Module):
    """标准 MAE ViT block（pre-norm 残差）。"""

    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=True, drop=0., attn_drop=0.):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias,
                              attn_drop=attn_drop, proj_drop=drop)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        mlp_hidden = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden, out_features=dim, drop=drop)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class SpectralEncoder(nn.Module):
    """HyperSIGMA Spectral MAE encoder（加载预训练权重后可整体冻结）。"""

    def __init__(self, in_chans=32, img_size=64, num_tokens=32,
                 embed_dim=768, depth=12, num_heads=12, mlp_ratio=4.):
        super().__init__()
        self.in_chans = in_chans
        self.img_size = img_size
        self.num_tokens = num_tokens
        self.embed_dim = embed_dim
        self.depth = depth

        # 零参数层：patch_embed 在 forward 里做 flatten；spec_embed 把波段维重采样为 num_tokens
        self.spec_embed = nn.AdaptiveAvgPool1d(num_tokens)

        # spat_map: 把每个 token 的空间 H*W 压成 embed_dim 维（预训练为 Linear(4096->768)）
        self.spat_map = nn.Linear(int(img_size * img_size), embed_dim)

        # 位置编码（预训练为 (1, 100, 768)，加载时插值到 num_tokens）
        self.pos_embed = nn.Parameter(torch.zeros(1, num_tokens, embed_dim))
        _trunc_normal_(self.pos_embed, std=.02)

        self.pos_drop = nn.Dropout(p=0.)

        # 12 层标准 ViT block（波段间全局注意力）
        self.blocks = nn.ModuleList([
            Block(dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio,
                  qkv_bias=True, drop=0., attn_drop=0.)
            for _ in range(depth)
        ])

        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)

    def forward(self, x):
        """x: (B, C, H, W) -> (B, num_tokens, embed_dim)"""
        B, C, H, W = x.shape
        # patch_embed: flatten 空间 -> (B, H*W, C)
        x = x.flatten(2).transpose(1, 2)
        # spec_embed: 在波段维(C)上自适应池化为 num_tokens -> (B, H*W, num_tokens)
        x = self.spec_embed(x)
        # transpose -> (B, num_tokens, H*W)
        x = x.transpose(1, 2)
        # spat_map: 每个 token 的空间 H*W -> embed_dim -> (B, num_tokens, embed_dim)
        x = self.spat_map(x)
        x = x + self.pos_embed
        x = self.pos_drop(x)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        return x

    def load_pretrained(self, ckpt_path):
        """从 spec-vit-base checkpoint 加载 encoder 权重。

        只取 spat_map / blocks.0~{depth-1} / norm；pos_embed 从 100 插值到 num_tokens；
        丢弃 mask_token / decoder_*。
        """
        ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        if isinstance(ck, dict) and 'model' in ck:
            sd = ck['model']
        elif isinstance(ck, dict) and 'state_dict' in ck:
            sd = ck['state_dict']
        else:
            sd = ck

        # 去掉 DataParallel 前缀
        if list(sd.keys())[0].startswith('module.'):
            sd = {k[7:]: v for k, v in sd.items()}

        new_sd = {}
        for k, v in sd.items():
            if k in ('spat_map.weight', 'spat_map.bias', 'norm.weight', 'norm.bias'):
                new_sd[k] = v
            elif k.startswith('blocks.'):
                idx = int(k.split('.')[1])
                if idx < self.depth:
                    new_sd[k] = v
            elif k == 'pos_embed':
                pos = v  # (1, 100, 768)
                if pos.shape[1] != self.num_tokens:
                    pos = pos.permute(0, 2, 1)  # (1, 768, 100)
                    pos = F.interpolate(pos, size=self.num_tokens,
                                        mode='linear', align_corners=False)
                    pos = pos.permute(0, 2, 1)  # (1, num_tokens, 768)
                new_sd['pos_embed'] = pos

        msg = self.load_state_dict(new_sd, strict=False)
        return msg

    def freeze(self):
        """冻结全部参数（作为预训练特征提取器）。"""
        for p in self.parameters():
            p.requires_grad = False
        return self


if __name__ == '__main__':
    print('=' * 60)
    print('SpectralEncoder 单测')
    print('=' * 60)

    enc = SpectralEncoder(in_chans=32, img_size=64, num_tokens=32,
                          embed_dim=768, depth=12, num_heads=12, mlp_ratio=4)

    total = sum(p.numel() for p in enc.parameters())
    print(f'参数量: {total:,}')

    # 前向
    x = torch.randn(1, 32, 64, 64)
    with torch.no_grad():
        out = enc(x)
    print(f'输入 {tuple(x.shape)} -> 输出 {tuple(out.shape)}  (期望 [1, 32, 768])')
    assert out.shape == (1, 32, 768), f'shape 不匹配: {out.shape}'

    # 加载预训练权重
    ckpt = r'D:\swinir\spec-vit-base-ultra-checkpoint-1599.pth'
    import os
    if os.path.exists(ckpt):
        before = enc.blocks[0].attn.qkv.weight.data.clone()
        msg = enc.load_pretrained(ckpt)
        after = enc.blocks[0].attn.qkv.weight.data
        diff = (before - after).abs().mean().item()
        print(f'加载权重后 blocks.0.attn.qkv.weight 平均变化: {diff:.6e} (>0 说明已加载)')
        assert diff > 0, '权重似乎未加载！'
        print('missing keys:', len(msg.missing_keys), '| unexpected keys:', len(msg.unexpected_keys))
    else:
        print(f'[跳过] 未找到权重文件 {ckpt}')

    print('单测通过')

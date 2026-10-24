import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint

from hsr_hypersigma import SpectralEncoder


#  工具函数

def to_2tuple(x):
    if isinstance(x, (tuple, list)):
        return tuple(x)
    return (x, x)


def trunc_normal_(tensor, mean=0., std=1., a=-2., b=2.):
    """截断正态初始化 (来自 timm / SwinIR)。"""
    import math as _math

    def norm_cdf(x):
        return (1. + _math.erf(x / _math.sqrt(2.))) / 2.

    with torch.no_grad():
        l = norm_cdf((a - mean) / std)
        u = norm_cdf((b - mean) / std)
        tensor.uniform_(2 * l - 1, 2 * u - 1)
        tensor.erfinv_()
        tensor.mul_(std * _math.sqrt(2.))
        tensor.add_(mean)
        tensor.clamp_(min=a, max=b)
    return tensor


class DropPath(nn.Module):
    """Stochastic Depth (DropPath)。"""
    def __init__(self, drop_prob=None):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if self.drop_prob == 0. or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        return x.div(keep_prob) * random_tensor


#  SwinIR 组件 
class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None,
                 act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


def window_partition(x, window_size):
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
    return windows


def window_reverse(windows, window_size, H, W):
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x


class WindowAttention(nn.Module):
    """W-MSA / SW-MSA，含相对位置偏置。"""
    def __init__(self, dim, window_size, num_heads, qkv_bias=True,
                 qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.dim = dim
        self.window_size = to_2tuple(window_size)
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * self.window_size[0] - 1) * (2 * self.window_size[1] - 1), num_heads))

        coords_h = torch.arange(self.window_size[0])
        coords_w = torch.arange(self.window_size[1])
        coords = torch.stack(torch.meshgrid([coords_h, coords_w], indexing='ij'))
        coords_flatten = torch.flatten(coords, 1)
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += self.window_size[0] - 1
        relative_coords[:, :, 1] += self.window_size[1] - 1
        relative_coords[:, :, 0] *= 2 * self.window_size[1] - 1
        relative_position_index = relative_coords.sum(-1)
        self.register_buffer("relative_position_index", relative_position_index)

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        trunc_normal_(self.relative_position_bias_table, std=.02)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x, mask=None):
        B_, N, C = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))

        relative_position_bias = self.relative_position_bias_table[
            self.relative_position_index.view(-1)
        ].view(self.window_size[0] * self.window_size[1], self.window_size[0] * self.window_size[1], -1)
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
        attn = attn + relative_position_bias.unsqueeze(0)

        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)
            attn = self.softmax(attn)
        else:
            attn = self.softmax(attn)

        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class SwinTransformerBlock(nn.Module):
    def __init__(self, dim, input_resolution, num_heads, window_size=7,
                 shift_size=0, mlp_ratio=4., qkv_bias=True, qk_scale=None,
                 drop=0., attn_drop=0., drop_path=0., act_layer=nn.GELU,
                 norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio

        if min(self.input_resolution) <= self.window_size:
            self.shift_size = 0
            self.window_size = min(self.input_resolution)

        self.norm1 = norm_layer(dim)
        self.attn = WindowAttention(
            dim, window_size=self.window_size, num_heads=num_heads,
            qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)

        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        self.mlp = Mlp(in_features=dim, hidden_features=int(dim * mlp_ratio),
                       act_layer=act_layer, drop=drop)

        if self.shift_size > 0:
            self.register_buffer("attn_mask", self._calculate_mask(input_resolution))
        else:
            self.attn_mask = None

    def _calculate_mask(self, x_size):
        H, W = x_size
        img_mask = torch.zeros((1, H, W, 1))
        h_slices = (slice(0, -self.window_size),
                    slice(-self.window_size, -self.shift_size),
                    slice(-self.shift_size, None))
        w_slices = (slice(0, -self.window_size),
                    slice(-self.window_size, -self.shift_size),
                    slice(-self.shift_size, None))
        cnt = 0
        for h in h_slices:
            for w in w_slices:
                img_mask[:, h, w, :] = cnt
                cnt += 1
        mask_windows = window_partition(img_mask, self.window_size)
        mask_windows = mask_windows.view(-1, self.window_size * self.window_size)
        attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
        attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))
        return attn_mask

    def forward(self, x, x_size):
        H, W = x_size
        B, L, C = x.shape
        shortcut = x
        x = self.norm1(x).view(B, H, W, C)

        if self.shift_size > 0:
            shifted_x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
        else:
            shifted_x = x

        x_windows = window_partition(shifted_x, self.window_size)
        x_windows = x_windows.view(-1, self.window_size * self.window_size, C)

        if self.input_resolution == x_size:
            attn_windows = self.attn(x_windows, mask=self.attn_mask)
        else:
            attn_windows = self.attn(x_windows, mask=self._calculate_mask(x_size).to(x.device))

        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, C)
        shifted_x = window_reverse(attn_windows, self.window_size, H, W)

        if self.shift_size > 0:
            x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            x = shifted_x
        x = x.view(B, H * W, C)

        x = shortcut + self.drop_path(x)
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class PatchEmbed(nn.Module):
    """Image → Patch 序列。"""
    def __init__(self, img_size=224, patch_size=1, in_chans=3, embed_dim=96, norm_layer=None):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        self.img_size = img_size
        self.patch_size = patch_size
        self.patches_resolution = [img_size[0] // patch_size[0], img_size[1] // patch_size[1]]
        self.num_patches = self.patches_resolution[0] * self.patches_resolution[1]
        self.in_chans = in_chans
        self.embed_dim = embed_dim
        self.norm = norm_layer(embed_dim) if norm_layer is not None else None

    def forward(self, x):
        x = x.flatten(2).transpose(1, 2)  # B, H*W, C
        if self.norm is not None:
            x = self.norm(x)
        return x


class PatchUnEmbed(nn.Module):
    """Patch 序列 → Image。"""
    def __init__(self, img_size=224, patch_size=1, in_chans=3, embed_dim=96, norm_layer=None):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        self.img_size = img_size
        self.patch_size = patch_size
        self.patches_resolution = [img_size[0] // patch_size[0], img_size[1] // patch_size[1]]
        self.num_patches = self.patches_resolution[0] * self.patches_resolution[1]
        self.in_chans = in_chans
        self.embed_dim = embed_dim

    def forward(self, x, x_size):
        B, HW, C = x.shape
        x = x.transpose(1, 2).view(B, self.embed_dim, x_size[0], x_size[1])
        return x


class BasicLayer(nn.Module):
    """一层 Swin Transformer (多个 block + 可选 downsample)。"""
    def __init__(self, dim, input_resolution, depth, num_heads, window_size,
                 mlp_ratio=4., qkv_bias=True, qk_scale=None, drop=0.,
                 attn_drop=0., drop_path=0., norm_layer=nn.LayerNorm,
                 downsample=None, use_checkpoint=False):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.depth = depth
        self.use_checkpoint = use_checkpoint

        self.blocks = nn.ModuleList([
            SwinTransformerBlock(
                dim=dim, input_resolution=input_resolution,
                num_heads=num_heads, window_size=window_size,
                shift_size=0 if (i % 2 == 0) else window_size // 2,
                mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale,
                drop=drop, attn_drop=attn_drop,
                drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                norm_layer=norm_layer)
            for i in range(depth)])

        self.downsample = downsample(input_resolution, dim=dim, norm_layer=norm_layer) if downsample else None

    def forward(self, x, x_size):
        for blk in self.blocks:
            if self.use_checkpoint:
                x = checkpoint.checkpoint(blk, x, x_size)
            else:
                x = blk(x, x_size)
        if self.downsample is not None:
            x = self.downsample(x)
        return x


class RSTB(nn.Module):
    """Residual Swin Transformer Block。"""
    def __init__(self, dim, input_resolution, depth, num_heads, window_size,
                 mlp_ratio=4., qkv_bias=True, qk_scale=None, drop=0.,
                 attn_drop=0., drop_path=0., norm_layer=nn.LayerNorm,
                 downsample=None, use_checkpoint=False,
                 img_size=224, patch_size=4, resi_connection='1conv'):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution

        self.residual_group = BasicLayer(
            dim=dim, input_resolution=input_resolution, depth=depth,
            num_heads=num_heads, window_size=window_size,
            mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale,
            drop=drop, attn_drop=attn_drop, drop_path=drop_path,
            norm_layer=norm_layer, downsample=downsample,
            use_checkpoint=use_checkpoint)

        if resi_connection == '1conv':
            self.conv = nn.Conv2d(dim, dim, 3, 1, 1)
        elif resi_connection == '3conv':
            self.conv = nn.Sequential(
                nn.Conv2d(dim, dim // 4, 3, 1, 1), nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(dim // 4, dim // 4, 1, 1, 0), nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(dim // 4, dim, 3, 1, 1))

        self.patch_embed = PatchEmbed(img_size=img_size, patch_size=patch_size,
                                       in_chans=0, embed_dim=dim, norm_layer=None)
        self.patch_unembed = PatchUnEmbed(img_size=img_size, patch_size=patch_size,
                                           in_chans=0, embed_dim=dim, norm_layer=None)

    def forward(self, x, x_size):
        return self.patch_embed(self.conv(self.patch_unembed(
            self.residual_group(x, x_size), x_size))) + x


class SwinIRBackbone(nn.Module):
    """SwinIR 特征提取主干（去掉了重建头）。

    输入 (B, C, H, W) → 输出 (B, embed_dim, H, W)，分辨率不变。
    """

    def __init__(self, in_chans=32, embed_dim=180, depths=(6, 6, 6, 6),
                 num_heads=(6, 6, 6, 6), window_size=8, mlp_ratio=2.,
                 qkv_bias=True, qk_scale=None, drop_rate=0., attn_drop_rate=0.,
                 drop_path_rate=0.1, norm_layer=nn.LayerNorm,
                 ape=False, patch_norm=True, use_checkpoint=False,
                 img_size=64, patch_size=1, resi_connection='1conv'):
        super().__init__()
        self.window_size = window_size
        self.embed_dim = embed_dim
        self.num_layers = len(depths)

        # ---- 浅层特征提取 ----
        self.conv_first = nn.Conv2d(in_chans, embed_dim, 3, 1, 1)

        # ---- Patch embedding / unembedding ----
        self.patch_embed = PatchEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=embed_dim,
            embed_dim=embed_dim, norm_layer=norm_layer if patch_norm else None)
        patches_resolution = self.patch_embed.patches_resolution
        self.patches_resolution = patches_resolution

        self.patch_unembed = PatchUnEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=embed_dim,
            embed_dim=embed_dim, norm_layer=norm_layer if patch_norm else None)

        # ---- 绝对位置编码 ----
        self.ape = ape
        if ape:
            self.absolute_pos_embed = nn.Parameter(
                torch.zeros(1, self.patch_embed.num_patches, embed_dim))
            trunc_normal_(self.absolute_pos_embed, std=.02)

        self.pos_drop = nn.Dropout(p=drop_rate)

        # ---- 随机深度 ----
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]

        # ---- RSTB 层 ----
        self.layers = nn.ModuleList()
        for i_layer in range(self.num_layers):
            layer = RSTB(
                dim=embed_dim,
                input_resolution=(patches_resolution[0], patches_resolution[1]),
                depth=depths[i_layer],
                num_heads=num_heads[i_layer],
                window_size=window_size,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias, qk_scale=qk_scale,
                drop=drop_rate, attn_drop=attn_drop_rate,
                drop_path=dpr[sum(depths[:i_layer]):sum(depths[:i_layer + 1])],
                norm_layer=norm_layer, downsample=None,
                use_checkpoint=use_checkpoint,
                img_size=img_size, patch_size=patch_size,
                resi_connection=resi_connection)
            self.layers.append(layer)

        self.norm = norm_layer(embed_dim)

        # ---- 深层特征收尾卷积 ----
        if resi_connection == '1conv':
            self.conv_after_body = nn.Conv2d(embed_dim, embed_dim, 3, 1, 1)
        elif resi_connection == '3conv':
            self.conv_after_body = nn.Sequential(
                nn.Conv2d(embed_dim, embed_dim // 4, 3, 1, 1),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(embed_dim // 4, embed_dim // 4, 1, 1, 0),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(embed_dim // 4, embed_dim, 3, 1, 1))

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def check_image_size(self, x):
        """将 H, W pad 到 window_size 的整数倍。"""
        _, _, h, w = x.size()
        mod_pad_h = (self.window_size - h % self.window_size) % self.window_size
        mod_pad_w = (self.window_size - w % self.window_size) % self.window_size
        if mod_pad_h != 0 or mod_pad_w != 0:
            x = F.pad(x, (0, mod_pad_w, 0, mod_pad_h), 'reflect')
        return x

    def forward(self, x):
        """返回 (B, embed_dim, H, W) 特征图，分辨率与输入相同。"""
        # 记录原始尺寸，用于后续裁剪
        H_orig, W_orig = x.shape[2], x.shape[3]
        x = self.check_image_size(x)

        # 浅层特征
        x = self.conv_first(x)  # (B, embed_dim, H, W)

        # 深层特征
        x_size = (x.shape[2], x.shape[3])
        x = self.patch_embed(x)
        if self.ape:
            x = x + self.absolute_pos_embed
        x = self.pos_drop(x)

        for layer in self.layers:
            x = layer(x, x_size)

        x = self.norm(x)
        x = self.patch_unembed(x, x_size)

        # 残差连接
        x = self.conv_after_body(x) + x[:, :, :x_size[0], :x_size[1]]

        # 裁剪回原始尺寸 (去掉 padding)
        x = x[:, :, :H_orig, :W_orig]
        return x


#  HyperSigma 模块 — 专注于光谱相关性与局部连续性

class SpectralAttention(nn.Module):
    """光谱通道注意力 (SE-like)。

    对 C 个光谱波段做全局池化 → FC → Sigmoid → 按通道加权。
    强调重要的光谱波段，抑制噪声波段。
    """

    def __init__(self, dim, reduction=4):
        super().__init__()
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, dim // reduction, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim // reduction, dim, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.gate(x)


class SpectralConv1D(nn.Module):
    """沿光谱维度的 1D 卷积，捕获相邻波段间的局部连续性。

    实现方式：用 1×1 Conv2d 模拟光谱方向上的 1D 卷积。
    由于波段间没有空间关系，1×1 卷积在通道维度上就是全连接混频。
    这里使用分组卷积 + 小 kernel 来强调局部波段连续性。
    """

    def __init__(self, dim, kernel_size=3):
        super().__init__()
        assert kernel_size % 2 == 1, "kernel_size 必须为奇数"
        self.pad = kernel_size // 2
        self.kernel_size = kernel_size
        # 用 1×1 Conv 做通道混频 (所有波段参与，权重学习局部相关性)
        self.conv = nn.Conv2d(dim, dim, 1, groups=1)

    def forward(self, x):
        # x: (B, C, H, W)
        # 在通道维度上做 1D 卷积风格的混频
        # 简单但有效：1×1 卷积已经可以做任意通道混频
        return self.conv(x)


class SpectralMixingBlock(nn.Module):
    """光谱混合块 — HyperSigma 的基本构建单元。
    设计理念:
    - 1×1 卷积：在通道维度上做全混频，捕获波段间非线性相关
    - SpectralAttention：自适应地强调/抑制特定波段
    - 残差连接：保证梯度流动
    """

    def __init__(self, dim, attn_reduction=4):
        super().__init__()
        self.norm = nn.LayerNorm(dim)  # 在通道维度上归一化

        self.spectral_mix = nn.Sequential(
            nn.Conv2d(dim, dim, 1),       # 光谱混频
            nn.GELU(),
            nn.Conv2d(dim, dim, 1),       # 再次混频
        )

        self.spectral_attn = SpectralAttention(dim, reduction=attn_reduction)

        # 局部空间上下文 (3×3 depthwise conv, 轻量)
        self.spatial_ctx = nn.Conv2d(dim, dim, 3, 1, 1, groups=dim)

    def forward(self, x):
        # x: (B, C, H, W)
        shortcut = x

        # LayerNorm 在通道维: permute → norm → permute back
        B, C, H, W = x.shape
        x_norm = x.permute(0, 2, 3, 1).contiguous().view(B, H * W, C)
        x_norm = self.norm(x_norm)
        x_norm = x_norm.view(B, H, W, C).permute(0, 3, 1, 2).contiguous()

        # 光谱混频
        x = self.spectral_mix(x_norm)

        # 光谱注意力
        x = self.spectral_attn(x)

        # 局部空间上下文
        x = self.spatial_ctx(x)

        # 残差
        x = x + shortcut
        return x


class HyperSigma(nn.Module):
    """HyperSigma：专注于光谱相关性的分支。

    Args:
        in_chans (int): 输入光谱波段数。
        dim (int): 特征维度。
        num_blocks (int): SpectralMixingBlock 的数量。
        attn_reduction (int): SpectralAttention 中的 reduction ratio。
    """

    def __init__(self, in_chans=32, dim=64, num_blocks=6, attn_reduction=4):
        super().__init__()
        self.dim = dim

        # 浅层特征提取
        self.conv_first = nn.Conv2d(in_chans, dim, 3, 1, 1)

        # 深层光谱处理
        self.blocks = nn.ModuleList([
            SpectralMixingBlock(dim, attn_reduction=attn_reduction)
            for _ in range(num_blocks)
        ])

        # 收尾卷积
        self.conv_after_body = nn.Conv2d(dim, dim, 3, 1, 1)

    def forward(self, x):
        """返回 (B, dim, H, W) 特征图，分辨率与输入相同。"""
        x = self.conv_first(x)

        shortcut = x
        for blk in self.blocks:
            x = blk(x)
        x = self.conv_after_body(x) + shortcut

        return x

#  上采样模块

class Upsample(nn.Sequential):
    """PixelShuffle 上采样。

    scale=2^n: 多次 Conv2d(C, 4C) → PixelShuffle(2)
    scale=3:   Conv2d(C, 9C) → PixelShuffle(3)
    """

    def __init__(self, scale, num_feat):
        m = []
        if (scale & (scale - 1)) == 0:  # 2^n
            for _ in range(int(math.log(scale, 2))):
                m.append(nn.Conv2d(num_feat, 4 * num_feat, 3, 1, 1))
                m.append(nn.PixelShuffle(2))
        elif scale == 3:
            m.append(nn.Conv2d(num_feat, 9 * num_feat, 3, 1, 1))
            m.append(nn.PixelShuffle(3))
        else:
            raise ValueError(f'scale {scale} 不支持。支持的 scale: 2^n 和 3。')
        super().__init__(*m)


def _make_recon_head(in_dim, scale, out_chans, num_feat=64):
    """构建共享重建头：conv(降维) → PixelShuffle 上采样 → conv(输出波段)。

    完整模型与「仅 SwinIR」对照组共用同一个重建头，保证消融实验只差在特征分支。
    """
    conv_before_upsample = nn.Sequential(
        nn.Conv2d(in_dim, num_feat, 3, 1, 1),
        nn.LeakyReLU(inplace=True),
    )
    upsample = Upsample(scale, num_feat)
    conv_last = nn.Conv2d(num_feat, out_chans, 3, 1, 1)
    return conv_before_upsample, upsample, conv_last


#  双分支融合网络：SwinIR + HyperSigma

class SwinIR_HyperSigma_Net(nn.Module):

    def __init__(
        self,
        in_chans: int = 32,
        scale: int = 4,
        # SwinIR 参数
        swin_embed_dim: int = 180,
        swin_depths: tuple = (6, 6, 6, 6),
        swin_num_heads: tuple = (6, 6, 6, 6),
        swin_window_size: int = 8,
        swin_mlp_ratio: float = 2.0,
        swin_img_size: int = 64,
        swin_resi_connection: str = '1conv',
        # HyperSIGMA 参数
        hyper_ckpt: str = None,
        # 通用
        img_range: float = 1.0,
    ):
        super().__init__()

        self.in_chans = in_chans
        self.scale = scale
        self.img_range = img_range
        self.window_size = swin_window_size
        self.hyper_img_size = swin_img_size  # SpectralEncoder 输入尺寸（spat_map 固定 64*64）

        # 不需要 RGB mean，HSI 各波段用零均值
        self.mean = torch.zeros(1, 1, 1, 1)

        #  分支 A: SwinIR (空间纹理)
        self.swinir = SwinIRBackbone(
            in_chans=in_chans,
            embed_dim=swin_embed_dim,
            depths=swin_depths,
            num_heads=swin_num_heads,
            window_size=swin_window_size,
            mlp_ratio=swin_mlp_ratio,
            img_size=swin_img_size,
            resi_connection=swin_resi_connection,
        )

        #  分支 B: HyperSigma (光谱相关)
   
        self.hypersigma = SpectralEncoder(
            in_chans=in_chans,
            img_size=swin_img_size,
            num_tokens=in_chans,
            embed_dim=768,
            depth=12,
            num_heads=12,
            mlp_ratio=4.0,
        )

        # 光谱校正头：每个波段 token -> (scale, bias)，作用在 32 波段输出维
        # 初始接近 0（tanh 输出小 + 权重小初始化），即初始等价于纯 SwinIR 重建
        self.spec_head = nn.Sequential(
            nn.Linear(768, 256),
            nn.ReLU(),
            nn.Linear(256, 2),
            nn.Tanh(),
        )

        #  共享重建头（融合后通道数保持 swin_embed_dim）
        self.conv_before_upsample, self.upsample, self.conv_last = \
            _make_recon_head(swin_embed_dim, scale, in_chans)

        # 权重初始化
        self.apply(self._init_weights)

        # 加载预训练权重并冻结光谱分支（覆盖 SpectralEncoder 的随机初始化）
        if hyper_ckpt is not None:
            self.hypersigma.load_pretrained(hyper_ckpt)
            self.hypersigma.freeze()

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def check_image_size(self, x):
        """Pad 到 window_size 的整数倍（SwinIR 需要）。"""
        _, _, h, w = x.size()
        mod_pad_h = (self.window_size - h % self.window_size) % self.window_size
        mod_pad_w = (self.window_size - w % self.window_size) % self.window_size
        if mod_pad_h != 0 or mod_pad_w != 0:
            x = F.pad(x, (0, mod_pad_w, 0, mod_pad_h), 'reflect')
        return x

    def forward(self, x):
        """
        Args:
            x: (B, C, H, W) 低分辨率 HSI 输入，范围 [0, 1]。

        Returns:
            (B, C, H*scale, W*scale) 超分辨率 HSI 输出。
        """
        # 记录原始尺寸
        H_in, W_in = x.shape[2], x.shape[3]

        # Padding 到 window_size 倍数
        x_pad = self.check_image_size(x)

        # 零均值化
        self.mean = self.mean.type_as(x_pad)
        x_norm = (x_pad - self.mean) * self.img_range

        # ---- 分支 A: SwinIR 空间特征提取 ----
        f_spatial = self.swinir(x_norm)  # (B, swin_embed_dim, H_pad, W_pad)

        # ---- 分支 B: HyperSIGMA 光谱特征提取（冻结，输入 resize 到 img_size）----
        x_spec = F.interpolate(
            x_norm, size=(self.hyper_img_size, self.hyper_img_size),
            mode='bilinear', align_corners=False,
        )
        spec_tok = self.hypersigma(x_spec)  # (B, num_tokens, 768)

        # ---- 空间分支重建（不调制特征，直接重建）----
        f = self.conv_before_upsample(f_spatial)
        out = self.conv_last(self.upsample(f))

        # ---- 光谱分支：逐波段 (scale, bias) 校正，作用在 32 波段输出维 ----
        spec_ab = self.spec_head(spec_tok)          # (B, num_tokens=32, 2)，范围 [-1,1]
        spec_scale = spec_ab[..., 0:1].unsqueeze(-1)  # (B, 32, 1, 1)
        spec_bias  = spec_ab[..., 1:2].unsqueeze(-1)  # (B, 32, 1, 1)
        out = out * (1.0 + spec_scale) + spec_bias   # 逐波段仿射校正

        # 恢复均值
        out = out / self.img_range + self.mean

        # 裁剪回原始输出尺寸
        out = out[:, :, :H_in * self.scale, :W_in * self.scale]

        return out


#  消融对照组 A：仅 SwinIR

class SwinIR_Only_Net(nn.Module):
    """消融对照组 A：仅 SwinIR 分支（空间纹理），去掉 HyperSIGMA 光谱调制。

    与完整模型 SwinIR_HyperSigma_Net 的唯一区别：
    删除 SpectralEncoder + spec_head，f_spatial 直接送入共享重建头。
    """

    def __init__(
        self,
        in_chans: int = 32,
        scale: int = 4,
        swin_embed_dim: int = 180,
        swin_depths: tuple = (6, 6, 6, 6),
        swin_num_heads: tuple = (6, 6, 6, 6),
        swin_window_size: int = 8,
        swin_mlp_ratio: float = 2.0,
        swin_img_size: int = 64,
        swin_resi_connection: str = '1conv',
        img_range: float = 1.0,
    ):
        super().__init__()
        self.in_chans = in_chans
        self.scale = scale
        self.img_range = img_range
        self.window_size = swin_window_size
        self.mean = torch.zeros(1, 1, 1, 1)

        self.swinir = SwinIRBackbone(
            in_chans=in_chans,
            embed_dim=swin_embed_dim,
            depths=swin_depths,
            num_heads=swin_num_heads,
            window_size=swin_window_size,
            mlp_ratio=swin_mlp_ratio,
            img_size=swin_img_size,
            resi_connection=swin_resi_connection,
        )

        self.conv_before_upsample, self.upsample, self.conv_last = \
            _make_recon_head(swin_embed_dim, scale, in_chans)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def check_image_size(self, x):
        _, _, h, w = x.size()
        mod_pad_h = (self.window_size - h % self.window_size) % self.window_size
        mod_pad_w = (self.window_size - w % self.window_size) % self.window_size
        if mod_pad_h != 0 or mod_pad_w != 0:
            x = F.pad(x, (0, mod_pad_w, 0, mod_pad_h), 'reflect')
        return x

    def forward(self, x):
        H_in, W_in = x.shape[2], x.shape[3]
        x_pad = self.check_image_size(x)
        self.mean = self.mean.type_as(x_pad)
        x_norm = (x_pad - self.mean) * self.img_range

        # 仅 SwinIR 空间特征，无光谱调制
        f = self.swinir(x_norm)                       # (B, swin_embed_dim, H_pad, W_pad)
        f = self.conv_before_upsample(f)
        out = self.conv_last(self.upsample(f))

        out = out / self.img_range + self.mean
        out = out[:, :, :H_in * self.scale, :W_in * self.scale]
        return out


#  消融对照组 B：仅 HyperSIGMA（双三次插值空间重建 + 光谱调制）

class HyperSigma_Only_Net(nn.Module):
    """消融对照组 B：仅 HyperSIGMA 光谱分支。

    空间上采样用无学习的双三次插值（bicubic），HyperSIGMA 只输出逐波段光谱权重，
    证明「光谱分支单独无法恢复空间细节、必须依赖 SwinIR」。
    """

    def __init__(
        self,
        in_chans: int = 32,
        scale: int = 4,
        swin_img_size: int = 64,
        hyper_ckpt: str = None,
        img_range: float = 1.0,
    ):
        super().__init__()
        self.in_chans = in_chans
        self.scale = scale
        self.img_range = img_range
        self.hyper_img_size = swin_img_size  # SpectralEncoder 输入固定 64*64
        self.mean = torch.zeros(1, 1, 1, 1)

        # HyperSIGMA 光谱编码器（与完整模型一致）
        self.hypersigma = SpectralEncoder(
            in_chans=in_chans,
            img_size=swin_img_size,
            num_tokens=in_chans,
            embed_dim=768,
            depth=12,
            num_heads=12,
            mlp_ratio=4.0,
        )

        # 光谱调制头：全局光谱向量 -> 逐波段权重
        self.spec_head = nn.Sequential(
            nn.Linear(768, in_chans),
            nn.Sigmoid(),
        )

        self.apply(self._init_weights)

        if hyper_ckpt is not None:
            self.hypersigma.load_pretrained(hyper_ckpt)
            self.hypersigma.freeze()

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        H_in, W_in = x.shape[2], x.shape[3]
        self.mean = self.mean.type_as(x)
        x_norm = (x - self.mean) * self.img_range

        # 空间：双三次插值上采样到 HR（无学习）
        x_hr = F.interpolate(
            x_norm, scale_factor=self.scale, mode='bicubic', align_corners=False,
        )

        # 光谱：HyperSIGMA 全局光谱编码 -> 逐波段权重
        x_spec = F.interpolate(
            x_norm, size=(self.hyper_img_size, self.hyper_img_size),
            mode='bilinear', align_corners=False,
        )
        spec_tok = self.hypersigma(x_spec)                 # (B, num_tokens, 768)
        spec_weights = self.spec_head(spec_tok.mean(dim=1))  # (B, in_chans)
        spec_weights = spec_weights.unsqueeze(-1).unsqueeze(-1)  # (B, in_chans, 1, 1)

        out = (1.0 + spec_weights) * x_hr                  # 逐波段光谱调制

        out = out / self.img_range + self.mean
        out = out[:, :, :H_in * self.scale, :W_in * self.scale]
        return out


#  模型工厂：训练/评估脚本统一调用

def build_model(model_type='dual', in_chans=32, scale=4, swin_embed_dim=180,
                swin_depths=(6, 6, 6, 6), swin_num_heads=(6, 6, 6, 6),
                swin_window_size=8, swin_mlp_ratio=2.0, swin_img_size=64,
                swin_resi_connection='1conv', hyper_ckpt=None, img_range=1.0):
    """按 model_type 构建模型。

    model_type:
        'dual'            完整双分支 SwinIR + HyperSIGMA
        'swinir_only'     消融对照组 A：仅 SwinIR
        'hypersigma_only' 消融对照组 B：仅 HyperSIGMA
    """
    if model_type == 'dual':
        return SwinIR_HyperSigma_Net(
            in_chans=in_chans, scale=scale, swin_embed_dim=swin_embed_dim,
            swin_depths=swin_depths, swin_num_heads=swin_num_heads,
            swin_window_size=swin_window_size, swin_mlp_ratio=swin_mlp_ratio,
            swin_img_size=swin_img_size, swin_resi_connection=swin_resi_connection,
            hyper_ckpt=hyper_ckpt, img_range=img_range,
        )
    if model_type == 'swinir_only':
        return SwinIR_Only_Net(
            in_chans=in_chans, scale=scale, swin_embed_dim=swin_embed_dim,
            swin_depths=swin_depths, swin_num_heads=swin_num_heads,
            swin_window_size=swin_window_size, swin_mlp_ratio=swin_mlp_ratio,
            swin_img_size=swin_img_size, swin_resi_connection=swin_resi_connection,
            img_range=img_range,
        )
    if model_type == 'hypersigma_only':
        return HyperSigma_Only_Net(
            in_chans=in_chans, scale=scale, swin_img_size=swin_img_size,
            hyper_ckpt=hyper_ckpt, img_range=img_range,
        )
    raise ValueError(f'未知的 model_type: {model_type}')


#  形状测试

if __name__ == '__main__':
    print('=' * 60)
    print('SwinIR_HyperSigma_Net 形状测试')
    print('=' * 60)

    # 模拟输入
    B, C, H, W = 2, 32, 64, 64
    x = torch.randn(B, C, H, W)

    # ---- 测试 scale=2 ----
    print('\n[Test 1] scale=2, input (2, 32, 64, 64)')
    model2 = SwinIR_HyperSigma_Net(
        in_chans=32, scale=2,
        swin_embed_dim=180, swin_depths=(6, 6, 6, 6),
        swin_num_heads=(6, 6, 6, 6), swin_window_size=8,
    )
    with torch.no_grad():
        out2 = model2(x)
    print(f'  Output shape: {out2.shape}  (期望: [{B}, 32, 128, 128])')
    assert out2.shape == (B, C, H * 2, W * 2), f'Shape 不匹配！{out2.shape}'
    print('  ? scale=2 通过')

    # ---- 测试 scale=4 ----
    print(f'\n[Test 2] scale=4, input (2, 32, 64, 64)')
    model4 = SwinIR_HyperSigma_Net(
        in_chans=32, scale=4,
        swin_embed_dim=180, swin_depths=(6, 6, 6, 6),
        swin_num_heads=(6, 6, 6, 6), swin_window_size=8,
    )
    with torch.no_grad():
        out4 = model4(x)
    print(f'  Output shape: {out4.shape}  (期望: [{B}, 32, 256, 256])')
    assert out4.shape == (B, C, H * 4, W * 4), f'Shape 不匹配！{out4.shape}'
    print('  ? scale=4 通过')

    # ---- 测试奇数尺寸 + window padding ----
    print(f'\n[Test 3] 奇数尺寸 input (1, 32, 63, 63), scale=4, window_size=8')
    x_odd = torch.randn(1, C, 63, 63)
    model_test = SwinIR_HyperSigma_Net(
        in_chans=32, scale=4,
        swin_window_size=8,
        swin_embed_dim=180, swin_depths=(6, 6),
        swin_num_heads=(6, 6),
    )
    with torch.no_grad():
        out_odd = model_test(x_odd)
    print(f'  Output shape: {out_odd.shape}  (期望: [1, 32, 252, 252])')
    assert out_odd.shape == (1, C, 63 * 4, 63 * 4), f'Shape 不匹配！{out_odd.shape}'
    print('  ? 奇数尺寸通过')

    # ---- 消融对照组形状测试 ----
    print(f'\n[Test 4] SwinIR-only (scale=4)')
    swinir_only = SwinIR_Only_Net(
        in_chans=32, scale=4, swin_embed_dim=180,
        swin_depths=(6, 6, 6, 6), swin_num_heads=(6, 6, 6, 6), swin_window_size=8,
    )
    with torch.no_grad():
        out_so = swinir_only(x)
    print(f'  Output shape: {out_so.shape}  (期望: [2, 32, 256, 256])')
    assert out_so.shape == (B, C, H * 4, W * 4), f'Shape 不匹配！{out_so.shape}'
    print('  ? SwinIR-only 通过')

    print(f'\n[Test 5] HyperSIGMA-only (scale=4)')
    hypersigma_only = HyperSigma_Only_Net(in_chans=32, scale=4, swin_img_size=64)
    with torch.no_grad():
        out_hso = hypersigma_only(x)
    print(f'  Output shape: {out_hso.shape}  (期望: [2, 32, 256, 256])')
    assert out_hso.shape == (B, C, H * 4, W * 4), f'Shape 不匹配！{out_hso.shape}'
    print('  ? HyperSIGMA-only 通过')

    # ---- 参数量统计 ----
    print(f'\n[参数量]')
    total = sum(p.numel() for p in model4.parameters())
    trainable = sum(p.numel() for p in model4.parameters() if p.requires_grad)
    swin_params = sum(p.numel() for p in model4.swinir.parameters())
    hyper_params = sum(p.numel() for p in model4.hypersigma.parameters())
    head_params = sum(p.numel() for p in model4.spec_head.parameters())
    recon_params = (sum(p.numel() for p in model4.conv_before_upsample.parameters())
                    + sum(p.numel() for p in model4.upsample.parameters())
                    + sum(p.numel() for p in model4.conv_last.parameters()))
    frozen = not any(p.requires_grad for p in model4.hypersigma.parameters())
    print(f'  SwinIR:      {swin_params:>10,}')
    print(f'  HyperSIGMA:  {hyper_params:>10,}  (frozen={frozen})')
    print(f'  SpecHead:    {head_params:>10,}')
    print(f'  Recon:       {recon_params:>10,}')
    print(f'  Total:       {total:>10,}')
    print(f'  Trainable:   {trainable:>10,}')

    print('\n' + '=' * 60)
    print('? 所有测试通过！网络形状正确。')
    print('=' * 60)

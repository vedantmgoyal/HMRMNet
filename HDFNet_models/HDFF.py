import torchvision
from thop import profile, clever_format
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import logging
import copy
from torch.nn import Dropout, Softmax, Linear, Conv2d, LayerNorm
from torchvision.ops import DeformConv2d
import os # 引入os模块，用于路径检查

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s')

# DropPath相关函数和类 (无变动)
def drop_path(x, drop_prob: float = 0., training: bool = False):
    """随机丢弃多分支结构中的子路径，防止过拟合"""
    if drop_prob == 0. or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()  # 二值化
    output = x.div(keep_prob) * random_tensor
    return output


class DropPath(nn.Module):
    """DropPath模块，封装drop_path函数"""

    def __init__(self, drop_prob=None):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)


# 深度卷积模块 (无变动)
class dwconv(nn.Module):
    """深度卷积模块，处理空间特征"""

    def __init__(self, hidden_features):
        super(dwconv, self).__init__()
        self.depthwise_conv = nn.Sequential(
            nn.Conv2d(hidden_features, hidden_features, kernel_size=3, stride=1, padding=1, dilation=1,
                      groups=hidden_features),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_features, hidden_features, kernel_size=3, stride=1, padding=1, dilation=1,
                      groups=hidden_features),
        )
        self.hidden_features = hidden_features

    def forward(self, x, x_size):
        x = x.transpose(1, 2).view(x.shape[0], self.hidden_features, x_size[0], x_size[1]).contiguous()
        x = self.depthwise_conv(x)
        x = x.flatten(2).transpose(1, 2).contiguous()
        return x


# 窗口划分和反转函数 (无变动)
def window_partition(x, window_size):
    b, h, w, c = x.shape
    x = x.view(b, h // window_size[0], window_size[0], w // window_size[1], window_size[1], c)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size[0], window_size[1], c)
    return windows


def window_reverse(windows, window_size, h, w):
    b = int(windows.shape[0] / (h * w / window_size[0] / window_size[1]))
    x = windows.view(b, h // window_size[0], w // window_size[1], window_size[0], window_size[1], -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(b, h, w, -1)
    return x

class DepthwiseSeparableConv(nn.Module):
    """
    深度可分离卷积模块：
    一个深度卷积 + 一个逐点卷积，后接BN和ReLU
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, bias=False):
        super(DepthwiseSeparableConv, self).__init__()
        self.depthwise = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=in_channels,  # 分组数等于输入通道数，实现深度卷积
            bias=bias
        )
        self.pointwise = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=1,
            bias=bias
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

class WeightGenerator(nn.Module):
    """
    局部+全局融合的权重生成模块。
    局部权重模块：1*1卷积 -> 3*3卷积+ReLU+BN -> 残差加融合 -> 1*1卷积输出
    全局权重模块：与原结构相同，全局池化+MLP通道注意力
    """
    def __init__(self, in_channels, out_channels):
        super(WeightGenerator, self).__init__()

        # 局部分支
        self.local_conv_1x1 = nn.Conv2d(in_channels, in_channels, kernel_size=1, bias=False)
        self.local_conv_3x3 = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )
        self.local_conv_out = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)

        # 全局分支: 全局池化+MLP提取语义先验
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.global_mlp = nn.Sequential(
            nn.Linear(in_channels, in_channels // 4, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // 4, out_channels, bias=False)
        )

        # 融合比例alpha，初始化为0.5，可学习
        self.alpha = nn.Parameter(torch.tensor(0.5))

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x: [B, C, H, W]

        # 局部权重计算
        feat_1x1 = self.local_conv_1x1(x)         # [B, C, H, W]
        feat_3x3 = self.local_conv_3x3(feat_1x1)  # [B, C, H, W]
        feat_sum = feat_1x1 + feat_3x3             # 残差加融合
        local_weight = self.local_conv_out(feat_sum)  # [B, out_c, H, W]

        # 全局权重计算
        b, c, _, _ = x.size()
        global_feat = self.global_pool(x).view(b, c)    # [B, C]
        global_weight = self.global_mlp(global_feat)    # [B, out_c]
        global_weight = global_weight.unsqueeze(-1).unsqueeze(-1)  # [B, out_c, 1, 1]

        # 融合：加权合成局部+全局权重
        weight = self.alpha * local_weight + (1 - self.alpha) * global_weight

        # 激活限制权重范围
        weight = self.sigmoid(weight)

        return weight

class ModalAdaptiveScaleAggregation(nn.Module):
    def __init__(self, fused_channels, num_scales=3):
        super(ModalAdaptiveScaleAggregation, self).__init__()
        self.num_scales = num_scales
        dilations = [1, 3, 5]

        self.atrous_convs = nn.ModuleList([
            DepthwiseSeparableConv(
                fused_channels, fused_channels,
                kernel_size=3,
                padding=d,
                dilation=d
            )
            for d in dilations[:num_scales]
        ])

        # 差异映射网络，输入通道=1，输出与卷积分支数量相同尺度通道数
        self.diff_conv = nn.Sequential(
            nn.Conv2d(1, fused_channels // 4, kernel_size=1, bias=False),
            nn.BatchNorm2d(fused_channels // 4),
            nn.ReLU(inplace=True)
        )

        # 局部+全局融合的权重生成器，输出尺度权重 num_scales通道
        self.weight_generator = WeightGenerator(fused_channels // 4, num_scales)

        # 对尺度权重最后softmax归一化
        self.softmax = nn.Softmax(dim=1)

    def forward(self, fused_feat, rgb_feat, dsm_feat):
        # rgb_norm = F.normalize(rgb_feat, p=2, dim=1)
        # dsm_norm = F.normalize(dsm_feat, p=2, dim=1)

        cos_sim = (rgb_feat * dsm_feat).sum(dim=1, keepdim=True)  # [B,1,H,W]
        cos_diff = 1 - cos_sim  # [B,1,H,W]

        diff_feat = self.diff_conv(cos_diff)  # [B,C//4,H,W]

        # 权重生成（局部+全局融合）
        raw_weights = self.weight_generator(diff_feat)  # [B,num_scales,H,W]

        # 归一化尺度权重，让同一空间位置尺度权重和为1
        rates_scores = self.softmax(raw_weights)  # [B,num_scales,H,W]

        scale_feats = [conv(fused_feat) for conv in self.atrous_convs]

        aggregated = sum(scale_feats[i] * rates_scores[:, i:i+1, :, :]
                         for i in range(self.num_scales))

        return aggregated

class ScaleAdaptiveFusion(nn.Module):
    """
    多模态尺度感知特征融合模块
    """
    def __init__(self, channels, out_channels, kernel_size=3, padding=1):
        super(ScaleAdaptiveFusion, self).__init__()

        fused_channels = channels * 2  # 拼接后通道数

        # 使用改进的多模态尺度聚合模块
        self.scale_aggregator = ModalAdaptiveScaleAggregation(
            fused_channels = fused_channels,
            num_scales=3  # 可选，默认是3，可省略
        )

        # 残差连接的投影，线性层无激活
        self.residual_proj = nn.Conv2d(fused_channels, fused_channels, kernel_size=1, bias=False)

        # 最终融合卷积层，包括BN和ReLU激活
        self.final_conv = nn.Sequential(
            nn.Conv2d(fused_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, rgb_feat, dsm_feat):

        # 拼接形成融合特征
        fused_feat = torch.cat([rgb_feat, dsm_feat], dim=1)

        # 多模态尺度自适应聚合
        attention_out = self.scale_aggregator(fused_feat, rgb_feat, dsm_feat)

        # 通过最终卷积层做BN+ReLU统一激活
        output = self.final_conv(attention_out)

        return output


# 【重要修改】: 简化解码器模块 (DecoderBlock), 回归经典U-Net结构
class DecoderBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        # 使用转置卷积2倍上采样替代PixelShuffle
        self.up_conv = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2, bias=False)

        # 跳跃连接通道调整
        self.skip_adjust = nn.Conv2d(skip_channels, out_channels, kernel_size=1,
                                     bias=False) if skip_channels > 0 and skip_channels != out_channels else nn.Identity()

        # 融合后卷积处理
        conv_block_in_ch = out_channels * 2 if skip_channels > 0 else out_channels
        self.conv_block = nn.Sequential(
            nn.Conv2d(conv_block_in_ch, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x, skip):
        x_upsampled = self.up_conv(x)

        if skip is not None:
            if skip.shape[2:] != x_upsampled.shape[2:]:
                skip = F.interpolate(skip, size=x_upsampled.shape[2:], mode='bilinear', align_corners=False)
            skip_adjusted = self.skip_adjust(skip)
            x_fused = torch.cat([x_upsampled, skip_adjusted], dim=1)
        else:
            x_fused = x_upsampled

        return self.conv_block(x_fused)


class SegmentationHead(nn.Module):
    def __init__(self, in_channels, mid_channels, out_channels, upsample_factor=4):
        super().__init__()
        self.upsample = nn.Upsample(scale_factor=upsample_factor, mode='bilinear', align_corners=False)

        self.conv_block = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, mid_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True)
        )

        # 最终分类卷积
        self.final_conv = nn.Conv2d(mid_channels, out_channels, kernel_size=1)

    def forward(self, x):
        x = self.conv_block(x)
        x = self.upsample(x)
        return self.final_conv(x)


# Embeddings (无变动)
class Embeddings(nn.Module):
    def __init__(self, input_channels=1024, hidden_size=512, img_size=512, patch_size=2, dropout_rate=0.1):
        super().__init__()
        feature_size = img_size // 16
        self.patch_embeddings = Conv2d(in_channels=input_channels, out_channels=hidden_size,
                                       kernel_size=patch_size, stride=patch_size)
        # 删除了原来独立的 patch_embeddingsd，因为共享权重
        self.dropout = Dropout(dropout_rate)
        self.feature_size = feature_size

    def forward(self, x, y):
        # 共享权重处理两个模态
        x = self.patch_embeddings(x)
        y = self.patch_embeddings(y)
        x = x.flatten(2).transpose(-1, -2)
        y = y.flatten(2).transpose(-1, -2)
        embeddingsx = self.dropout(x)
        embeddingsy = self.dropout(y)
        return embeddingsx, embeddingsy, None


# RoPE 辅助函数 (无变动)
def rotate_half(x):
    x1, x2 = x[..., :x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, positions, head_dim):
    N_windows = q.shape[2]
    inv_freq = 1.0 / (10000 ** (torch.arange(0, head_dim, 2).float() / head_dim)).to(q.device)
    t = torch.arange(N_windows, device=q.device, dtype=inv_freq.dtype)
    freqs = torch.einsum('i,j->ij', t, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    cos_emb = emb.cos()[None, None, :, :]
    sin_emb = emb.sin()[None, None, :, :]
    q_out = q * cos_emb + rotate_half(q) * sin_emb
    k_out = k * cos_emb + rotate_half(k) * sin_emb
    return q_out, k_out


# SelfAttention (无变动)
class SelfAttention(nn.Module):
    def __init__(self, hidden_size=512, num_heads=8, dropout_rate=0.1, vis=False,
                 img_size=(32, 32), window_size=[8, 8], shift_size=[4, 4]):
        super().__init__()
        self.vis = vis
        self.num_attention_heads = num_heads
        self.attention_head_size = hidden_size // num_heads
        self.all_head_size = num_heads * self.attention_head_size
        self.hidden_size = hidden_size

        self.window_size = window_size
        self.shift_size = shift_size
        self.img_size = img_size

        self.q_proj = Linear(hidden_size, self.all_head_size, bias=True)
        self.k_proj = Linear(hidden_size, self.all_head_size, bias=True)
        self.v_proj = Linear(hidden_size, self.all_head_size, bias=True)
        self.out_proj = Linear(self.all_head_size, hidden_size, bias=True)

        self.attn_dropout = Dropout(dropout_rate)
        self.proj_dropout = Dropout(dropout_rate)
        self.softmax = Softmax(dim=-1)

        if self.shift_size[0] > 0 or self.shift_size[1] > 0:
            attn_mask = self._calculate_mask(self.img_size)
        else:
            attn_mask = None
        self.register_buffer('attn_mask', attn_mask)

    def _calculate_mask(self, x_size):
        h, w = x_size
        img_mask = torch.zeros((1, h, w, 1))
        h_slices = (slice(0, -self.window_size[0]),
                    slice(-self.window_size[0], -self.shift_size[0]),
                    slice(-self.shift_size[0], None))
        w_slices = (slice(0, -self.window_size[1]),
                    slice(-self.window_size[1], -self.shift_size[1]),
                    slice(-self.shift_size[1], None))
        cnt = 0
        for hs in h_slices:
            for ws in w_slices:
                img_mask[:, hs, ws, :] = cnt
                cnt += 1
        mask_windows = window_partition(img_mask, self.window_size)
        mask_windows = mask_windows.view(-1, self.window_size[0] * self.window_size[1])
        attn_mask = mask_windows.unsqueeze(2) - mask_windows.unsqueeze(1)
        attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))
        return attn_mask

    def forward(self, x_seq, x_size):
        h, w = x_size
        b, n, c = x_seq.shape

        x_2d = x_seq.view(b, h, w, c)
        if self.shift_size[0] > 0 or self.shift_size[1] > 0:
            shifted_x = torch.roll(x_2d, shifts=(-self.shift_size[0], -self.shift_size[1]), dims=(1, 2))
        else:
            shifted_x = x_2d
        shifted_x_windows = window_partition(shifted_x, self.window_size)
        shifted_x_flat = shifted_x_windows.view(shifted_x_windows.shape[0], -1, c)

        q = self.q_proj(shifted_x_flat)
        k = self.k_proj(shifted_x_flat)
        v = self.v_proj(shifted_x_flat)

        q = q.view(-1, shifted_x_flat.shape[1], self.num_attention_heads, self.attention_head_size).permute(0, 2, 1, 3)
        k = k.view(-1, shifted_x_flat.shape[1], self.num_attention_heads, self.attention_head_size).permute(0, 2, 1, 3)
        v = v.view(-1, shifted_x_flat.shape[1], self.num_attention_heads, self.attention_head_size).permute(0, 2, 1, 3)

        q, k = apply_rotary_pos_emb(q, k, None, self.attention_head_size)

        attn = (q @ k.transpose(-2, -1)) / math.sqrt(self.attention_head_size)
        if self.attn_mask is not None:
            num_windows = shifted_x_flat.shape[0] // b
            attn = attn.view(b, num_windows, self.num_attention_heads, shifted_x_flat.shape[1],
                             shifted_x_flat.shape[1]) + self.attn_mask.unsqueeze(1)
            attn = attn.view(-1, self.num_attention_heads, shifted_x_flat.shape[1], shifted_x_flat.shape[1])
        attn = self.softmax(attn)
        attn = self.attn_dropout(attn)

        out = (attn @ v).transpose(1, 2).reshape(-1, shifted_x_flat.shape[1], self.all_head_size)
        out = self.out_proj(out)
        out = self.proj_dropout(out)

        attn_windows = out.view(-1, self.window_size[0], self.window_size[1], c)
        x_unshifted = window_reverse(attn_windows, self.window_size, h, w)
        if self.shift_size[0] > 0 or self.shift_size[1] > 0:
            x_final_2d = torch.roll(x_unshifted, shifts=(self.shift_size[0], self.shift_size[1]), dims=(1, 2))
        else:
            x_final_2d = x_unshifted
        return x_final_2d.view(b, n, c)

# PerceiverAttention (无变动)
class PerceiverAttention(nn.Module):
    def __init__(self, hidden_size, num_heads=8, dropout_rate=0.1):
        super().__init__()
        self.num_attention_heads = num_heads
        self.attention_head_size = hidden_size // num_heads
        self.all_head_size = self.num_attention_heads * self.attention_head_size

        self.query = Linear(hidden_size, self.all_head_size)
        self.key = Linear(hidden_size, self.all_head_size)
        self.value = Linear(hidden_size, self.all_head_size)

        self.out = Linear(hidden_size, hidden_size)
        self.attn_dropout = Dropout(dropout_rate)
        self.proj_dropout = Dropout(dropout_rate)
        self.softmax = Softmax(dim=-1)

    def transpose_for_scores(self, x):
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(*new_x_shape)
        return x.permute(0, 2, 1, 3)

    def forward(self, query, context):
        mixed_query_layer = self.query(query)
        mixed_key_layer = self.key(context)
        mixed_value_layer = self.value(context)

        query_layer = self.transpose_for_scores(mixed_query_layer)
        key_layer = self.transpose_for_scores(mixed_key_layer)
        value_layer = self.transpose_for_scores(mixed_value_layer)

        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))
        attention_scores = attention_scores / math.sqrt(self.attention_head_size)
        attention_probs = self.softmax(attention_scores)
        attention_probs = self.attn_dropout(attention_probs)

        context_layer = torch.matmul(attention_probs, value_layer)
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(*new_context_layer_shape)

        attention_output = self.out(context_layer)
        attention_output = self.proj_dropout(attention_output)
        return attention_output


# Mlp 和 MlpLatent (无变动)
class Mlp(nn.Module):
    def __init__(self, hidden_size=512, mlp_dim=2048, dropout_rate=0.1):
        super().__init__()
        self.fc1 = Linear(hidden_size, mlp_dim)
        self.fc2 = Linear(mlp_dim, hidden_size)
        self.act_fn = F.relu
        self.dropout = Dropout(dropout_rate)
        self.dwconv_module = dwconv(hidden_features=mlp_dim)
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.normal_(self.fc1.bias, std=1e-6)
        nn.init.normal_(self.fc2.bias, std=1e-6)

    def forward(self, x, x_size):
        x = self.fc1(x)
        x = self.act_fn(x)
        x = x + self.dwconv_module(x, x_size)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x


class MlpLatent(nn.Module):
    def __init__(self, hidden_size=512, mlp_dim=2048, dropout_rate=0.1):
        super().__init__()
        self.fc1 = Linear(hidden_size, mlp_dim)
        self.fc2 = Linear(mlp_dim, hidden_size)
        self.act_fn = F.relu
        self.dropout = Dropout(dropout_rate)
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.normal_(self.fc1.bias, std=1e-6)
        nn.init.normal_(self.fc2.bias, std=1e-6)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act_fn(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x


# 【阶段一 Block】: 信息吸收模块 (基本无变动，保持原逻辑)
class AbsorptionBlock(nn.Module):
    def __init__(self, hidden_size=512, num_heads=8, mlp_dim=2048, dropout_rate=0.1, vis=False,
                 img_size=(32, 32), window_size=[8, 8], shift_size=[4, 4]):
        super().__init__()
        self.drop_path = DropPath(dropout_rate) if dropout_rate > 0. else nn.Identity()

        # 1. 各自模态的自注意力
        self.sa_norm_x = LayerNorm(hidden_size, eps=1e-6)
        self.sa_norm_y = LayerNorm(hidden_size, eps=1e-6)

        # 2. 信息吸收 (特征 -> 融合令牌)
        self.latent_norm_absorb = LayerNorm(hidden_size, eps=1e-6)
        self.context_norm_x_absorb = LayerNorm(hidden_size, eps=1e-6)
        self.context_norm_y_absorb = LayerNorm(hidden_size, eps=1e-6)
        self.attn_x_to_latent = PerceiverAttention(hidden_size, num_heads, dropout_rate)
        self.attn_y_to_latent = PerceiverAttention(hidden_size, num_heads, dropout_rate)

        # 3. 信息广播 (融合令牌 -> 特征)
        self.latent_norm_broadcast = LayerNorm(hidden_size, eps=1e-6)
        self.context_norm_x_broadcast = LayerNorm(hidden_size, eps=1e-6)
        self.context_norm_y_broadcast = LayerNorm(hidden_size, eps=1e-6)
        self.attn_latent_to_x = PerceiverAttention(hidden_size, num_heads, dropout_rate)
        self.attn_latent_to_y = PerceiverAttention(hidden_size, num_heads, dropout_rate)

        # 融合令牌自己的MLP
        self.latent_norm_mlp = LayerNorm(hidden_size, eps=1e-6)
        self.mlp_latent = MlpLatent(hidden_size, mlp_dim, dropout_rate)

        # 4. 各自模态的FFN
        self.ffn_norm_x = LayerNorm(hidden_size, eps=1e-6)
        self.ffn_norm_y = LayerNorm(hidden_size, eps=1e-6)
        self.ffn_x = Mlp(hidden_size, mlp_dim, dropout_rate)
        self.ffn_y = Mlp(hidden_size, mlp_dim, dropout_rate)

    def forward(self, x, y, fusion_tokens, x_size):
        # 2. 信息吸收 (特征 -> 融合令牌)
        ft_from_x = self.attn_x_to_latent(query=self.latent_norm_absorb(fusion_tokens),
                                          context=self.context_norm_x_absorb(x))
        ft_from_y = self.attn_y_to_latent(query=self.latent_norm_absorb(fusion_tokens),
                                          context=self.context_norm_y_absorb(y))
        fusion_tokens = fusion_tokens + self.drop_path(ft_from_x) + self.drop_path(ft_from_y)

        # 3. 信息广播 (融合令牌 -> 特征)
        x_from_latent = self.attn_latent_to_x(query=self.context_norm_x_broadcast(x),
                                              context=self.latent_norm_broadcast(fusion_tokens))
        y_from_latent = self.attn_latent_to_y(query=self.context_norm_y_broadcast(y),
                                              context=self.latent_norm_broadcast(fusion_tokens))
        x = x + self.drop_path(x_from_latent)
        y = y + self.drop_path(y_from_latent)

        # 4. FFN
        # 模态特征FFN
        x = x + self.drop_path(self.ffn_x(self.ffn_norm_x(x), x_size))
        y = y + self.drop_path(self.ffn_y(self.ffn_norm_y(y), x_size))
        # 融合令牌FFN
        fusion_tokens = fusion_tokens + self.drop_path(self.mlp_latent(self.latent_norm_mlp(fusion_tokens)))

        return x, y, fusion_tokens, None


# 【新增-阶段二 Block】: 融合令牌信息提炼模块
class LatentRefinementBlock(nn.Module):
    def __init__(self, hidden_size=512, num_heads=8, mlp_dim=2048, dropout_rate=0.1):
        super().__init__()
        self.drop_path = DropPath(dropout_rate) if dropout_rate > 0. else nn.Identity()

        # 提炼模块核心: 融合令牌的自注意力
        self.norm1 = LayerNorm(hidden_size, eps=1e-6)
        # 使用一个标准的（非窗口化）自注意力
        self.attn = PerceiverAttention(hidden_size, num_heads, dropout_rate)

        # 提炼模块核心: 融合令牌的MLP
        self.norm2 = LayerNorm(hidden_size, eps=1e-6)
        self.mlp = MlpLatent(hidden_size, mlp_dim, dropout_rate)

    def forward(self, x, y, fusion_tokens, x_size):
        # 在此模块中，x和y特征流仅被透传，不参与计算

        # 融合令牌进行自注意力，对自己进行信息提炼
        refined_fusion_tokens = self.attn(query=self.norm1(fusion_tokens), context=self.norm1(fusion_tokens))
        fusion_tokens = fusion_tokens + self.drop_path(refined_fusion_tokens)

        # 经过MLP进一步处理
        fusion_tokens = fusion_tokens + self.drop_path(self.mlp(self.norm2(fusion_tokens)))

        # x, y 原样返回, weights为None
        return x, y, fusion_tokens, None


# 【核心重构】: Encoder, 实现分层融合策略
# =========================================================================
# 【核心重构】: Encoder, 实现分层融合策略
# =========================================================================
class Encoder(nn.Module):
    def __init__(self, num_layers=6, hidden_size=512, num_heads=8, mlp_dim=2048, dropout_rate=0.1, vis=False,
                 encoder_img_size=(16, 16), num_refinement_layers=3):
        super().__init__()
        self.vis = vis
        self.encoder_norm = LayerNorm(hidden_size, eps=1e-6)
        self.encoder_normd = LayerNorm(hidden_size, eps=1e-6)
        self.encoder_norm_latent = LayerNorm(hidden_size, eps=1e-6)

        # 【修复第一步】: 将 encoder_img_size 保存为类的属性
        self.encoder_img_size = encoder_img_size

        self.layers = nn.ModuleList()
        _window_size = [8, 8]
        num_absorption_layers = num_layers - num_refinement_layers

        # 阶段一：信息吸收层
        for i in range(num_absorption_layers):
            # 注意：这里的 shift_size 和 window_size 仅为占位，因为我们已移除了使用它们的地方
            # 如果未来希望重新加入窗口自注意力，这些参数仍然有用
            shift_size = [4, 4] if i % 2 == 0 else [0, 0]
            layer = AbsorptionBlock(hidden_size, num_heads, mlp_dim, dropout_rate, vis,
                                    img_size=encoder_img_size, window_size=_window_size, shift_size=shift_size)
            self.layers.append(copy.deepcopy(layer))

        # 阶段二：信息提炼层
        for i in range(num_refinement_layers):
            layer = LatentRefinementBlock(hidden_size, num_heads, mlp_dim, dropout_rate)
            self.layers.append(copy.deepcopy(layer))

    def forward(self, hidden_statesx, hidden_statesy, fusion_tokens):
        attn_weights = []

        # 【修复第二步】: 直接从类的属性获取图像尺寸，不再依赖子模块
        x_size = self.encoder_img_size

        for layer_block in self.layers:
            hidden_statesx, hidden_statesy, fusion_tokens, weights = layer_block(hidden_statesx, hidden_statesy,
                                                                                 fusion_tokens, x_size)
            if self.vis and weights is not None:
                attn_weights.append(weights)

        encodedx = self.encoder_norm(hidden_statesx)
        encodedy = self.encoder_normd(hidden_statesy)
        encoded_fusion = self.encoder_norm_latent(fusion_tokens)

        return encodedx, encodedy, encoded_fusion, attn_weights


# 【核心重构】: Transformer, 实现动态权重融合
class LatentDynamicFusion(nn.Module):
    '''
    Hierarchical Feature Coupling and Dynamic Latent Fusion Network for Cross-Modal Remote Sensing Image Semantic Segmentation
    '''
    def __init__(self, img_size=512, vis=False, num_fusion_tokens=64, num_encoder_layers=6, num_refinement_layers=3):
        super().__init__()
        self.hidden_size = 1024
        self.num_heads = 16
        self.mlp_dim = 2048
        self.dropout_rate = 0.1
        self.patch_size = 2

        # 确保 num_fusion_tokens 是一个正整数
        self.num_fusion_tokens = max(1, num_fusion_tokens)


        feature_map_h = img_size // 16
        feature_map_w = img_size // 16
        encoder_input_h = feature_map_h // self.patch_size
        encoder_input_w = feature_map_w // self.patch_size
        self.encoder_img_size = (encoder_input_h, encoder_input_w)

        self.embeddings = Embeddings(input_channels=1024, hidden_size=self.hidden_size,
                                     img_size=img_size, patch_size=self.patch_size, dropout_rate=self.dropout_rate)

        # 融合令牌，作为可学习参数初始化
        self.fusion_tokens = nn.Parameter(torch.zeros(1, self.num_fusion_tokens, self.hidden_size))
        nn.init.trunc_normal_(self.fusion_tokens, std=.02) # 使用截断正态分布进行初始化

        self.encoder = Encoder(num_encoder_layers, self.hidden_size, self.num_heads, self.mlp_dim, self.dropout_rate,
                               vis, encoder_img_size=self.encoder_img_size, num_refinement_layers=num_refinement_layers)


        # 【新设计】: 输出3个权重并使用Softmax进行归一化
        self.dynamic_weight_generator = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size // 4),
            nn.ReLU(inplace=True),
            # 输出三个权重，分别对应 RGB、DSM 和 Fusion Token
            nn.Linear(self.hidden_size // 4, 3),
            nn.Softmax(dim=1)
        )

        self.reshape_conv = nn.Conv2d(self.hidden_size, 2048, kernel_size=1)

    def forward(self, input_ids, dsm_ids):
        embeddingsx, embeddingsy, features = self.embeddings(input_ids, dsm_ids)
        B = embeddingsx.shape[0]

        # 确保融合令牌的批次维度与输入匹配
        fusion_tokens = self.fusion_tokens.expand(B, -1, -1)

        encodedx, encodedy, final_fusion_tokens, attn_weights = self.encoder(embeddingsx, embeddingsy, fusion_tokens)

        # 1. 从精炼的融合令牌中生成全局上下文向量
        global_fusion_vector = torch.mean(final_fusion_tokens, dim=1)  # 形状: (B, C)

        # 2. 通过新的权重生成器得到三个归一化的权重
        dynamic_weights = self.dynamic_weight_generator(global_fusion_vector)  # 形状: (B, 3)

        # 将权重塑形以便广播
        weight_x = dynamic_weights[:, 0].unsqueeze(1).unsqueeze(2)  # (B, 1, 1)
        weight_y = dynamic_weights[:, 1].unsqueeze(1).unsqueeze(2)  # (B, 1, 1)
        weight_fusion = dynamic_weights[:, 2].unsqueeze(1).unsqueeze(2)  # (B, 1, 1)

        # 3. 【核心融合策略】执行自适应加权注入
        # 准备注入的向量，它会被广播加到每一个空间位置上
        injection_vector = global_fusion_vector.unsqueeze(1)  # (B, 1, C)

        # 将三者加权融合
        bottleneck_fused = (weight_x * encodedx +
                            weight_y * encodedy +
                            weight_fusion * injection_vector)

        # --- 后续处理保持不变 ---
        B, N, C = bottleneck_fused.shape
        H, W = self.encoder_img_size
        bottleneck_fused = bottleneck_fused.transpose(1, 2).view(B, C, H, W)
        bottleneck_fused = self.reshape_conv(bottleneck_fused)

        return bottleneck_fused, attn_weights, features


# Latent Dynamic Fuser 主模型 (修改Transformer的初始化参数以匹配新设计)
class HDFNet(nn.Module):
    def __init__(self, num_classes, pretrained=True, input_image_size=512, num_fusion_tokens=128,
                 num_encoder_layers=6, num_refinement_layers=3, checkpoint_path=None): # 新增 checkpoint_path 参数
        super().__init__()
        self.num_classes = num_classes
        self.input_image_size = input_image_size

        _ch_stem = 64
        _ch_l1 = 256
        _ch_l2 = 512
        _ch_l3 = 1024
        _ch_l4 = 2048

        res_rgb = torchvision.models.resnet50(
            weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None)
        self.enc_rgb_stem = nn.Sequential(res_rgb.conv1, res_rgb.bn1, res_rgb.relu, res_rgb.maxpool)
        self.enc_rgb_layer1 = res_rgb.layer1
        self.enc_rgb_layer2 = res_rgb.layer2
        self.enc_rgb_layer3 = res_rgb.layer3

        self.dsm_conv1_custom = nn.Conv2d(in_channels=1,
                                          out_channels=_ch_stem,
                                          kernel_size=7,
                                          stride=2,
                                          padding=3,
                                          bias=False)
        res_dsm_base = torchvision.models.resnet50(
            weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None)
        self.enc_dsm_stem = nn.Sequential(
            self.dsm_conv1_custom,
            res_dsm_base.bn1,
            res_dsm_base.relu,
            res_dsm_base.maxpool
        )
        self.enc_dsm_layer1 = res_dsm_base.layer1
        self.enc_dsm_layer2 = res_dsm_base.layer2
        self.enc_dsm_layer3 = res_dsm_base.layer3

        self.fusion_stem = ScaleAdaptiveFusion(_ch_stem, _ch_stem)
        self.fusion1 = ScaleAdaptiveFusion(_ch_l1, _ch_l1)
        self.fusion2 = ScaleAdaptiveFusion(_ch_l2, _ch_l2)
        self.fusion3 = ScaleAdaptiveFusion(_ch_l3, _ch_l3)

        # 在这里传入新的Transformer参数
        self.transformer = LatentDynamicFusion(img_size=input_image_size, vis=False,
                                       num_fusion_tokens=num_fusion_tokens,
                                       num_encoder_layers=num_encoder_layers,
                                       num_refinement_layers=num_refinement_layers)

        self.decoder4 = DecoderBlock(_ch_l4, _ch_l3, 512)
        self.decoder3 = DecoderBlock(512, _ch_l2, 256)
        self.decoder2 = DecoderBlock(256, _ch_l1, 128)
        self.decoder1 = DecoderBlock(128, _ch_stem, 64)  # 注意跳跃连接来自fused_stem

        self.segmentation_head = SegmentationHead(
            in_channels=64,
            mid_channels=32,
            out_channels=num_classes,
            upsample_factor=2  # 从 128x128 -> 512x512
        )

        # 【新增权重加载逻辑】
        if checkpoint_path is not None:
            if os.path.exists(checkpoint_path):
                logging.info(f"Loading weights from checkpoint: {checkpoint_path}")
                # 使用 map_location='cpu' 可以先加载到CPU，避免GPU内存问题
                checkpoint = torch.load(checkpoint_path, map_location='cpu')
                try:
                    self.load_state_dict(checkpoint)
                    logging.info("Model weights loaded successfully from checkpoint.")
                except RuntimeError as e:
                    logging.warning(f"Failed to load weights directly: {e}. Attempting to remove 'module.' prefix.")
                    # 尝试移除DataParallel保存的'module.'前缀
                    new_state_dict = {}
                    for k, v in checkpoint.items():
                        if k.startswith('module.'):
                            new_state_dict[k[7:]] = v
                        else:
                            new_state_dict[k] = v
                    try:
                        self.load_state_dict(new_state_dict)
                        logging.info("Model weights loaded successfully after removing 'module.' prefix.")
                    except Exception as inner_e:
                        logging.error(f"Failed to load state_dict even after adjusting 'module.' prefix: {inner_e}")
                        raise inner_e # 如果仍然失败，则抛出异常

            else:
                logging.warning(f"Checkpoint path '{checkpoint_path}' does not exist. Model will be initialized from scratch (or ImageNet pretrained ResNet parts if 'pretrained=True').")
        else:
            logging.info("No checkpoint_path provided. Model will be initialized from scratch (or ImageNet pretrained ResNet parts if 'pretrained=True').")


    def forward(self, x_rgb, x_dsm_original):
        # --- 编码过程 ---
        r_s0_stem = self.enc_rgb_stem(x_rgb)
        d_s0_stem = self.enc_dsm_stem(x_dsm_original)
        fused_stem_for_skip = self.fusion_stem(r_s0_stem, d_s0_stem)

        r1 = self.enc_rgb_layer1(r_s0_stem);
        d1 = self.enc_dsm_layer1(d_s0_stem)
        fused1_for_skip = self.fusion1(r1, d1)

        r2 = self.enc_rgb_layer2(r1);
        d2 = self.enc_dsm_layer2(d1)
        fused2_for_skip = self.fusion2(r2, d2)

        r3 = self.enc_rgb_layer3(r2);
        d3 = self.enc_dsm_layer3(d2)
        fused3_for_skip = self.fusion3(r3, d3)

        # --- Transformer 瓶颈 ---
        bottleneck_fused, _, _ = self.transformer(r3, d3)

        # --- 解码过程 ---
        dec_out4 = self.decoder4(bottleneck_fused, fused3_for_skip)
        dec_out3 = self.decoder3(dec_out4, fused2_for_skip)
        dec_out2 = self.decoder2(dec_out3, fused1_for_skip)
        dec_out1 = self.decoder1(dec_out2, fused_stem_for_skip)  # size: B, 64, 128, 128

        # --- 分割头输出 ---
        logits = self.segmentation_head(dec_out1)  # size: B, num_classes, 512, 512

        return logits


# 主函数 (更新以测试优化后的模型)
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用的设备: {device}")

    num_classes = 6
    batch_size = 1
    input_size = 512
    num_encoder_layers = 6
    # 假设总共6个encoder layer，前3个用于吸收，后3个用于提炼
    num_refinement_layers = num_encoder_layers // 2

    print(f"模型参数: num_classes={num_classes}, input_size={input_size}, batch_size={batch_size}")
    print(
        f"Transformer 结构: {num_encoder_layers} 总层数 = {num_encoder_layers - num_refinement_layers} 吸收层 + {num_refinement_layers} 提炼层")
    print("融合策略: 基于融合令牌的动态权重融合")

    # =====================================================================
    # 【如何使用】: 指定预训练权重文件路径
    # 请将下面的 'path/to/your/trained_model.pth' 替换为你的实际权重文件路径。
    # 如果没有预训练权重，或者想从头训练，可以将其设置为 None。
    checkpoint_to_load = None # 例如: "checkpoints/best_model.pth"
    # =====================================================================

    # 初始化优化后的模型
    model = HDFNet(num_classes=num_classes, pretrained=True, input_image_size=input_size,
                   num_encoder_layers=num_encoder_layers, num_refinement_layers=num_refinement_layers,
                   checkpoint_path=checkpoint_to_load) # 在这里传入 checkpoint_path
    model = model.to(device)

    in_rgb_shape = (batch_size, 3, input_size, input_size)
    in_dsm_shape = (batch_size, 1, input_size, input_size)

    x_rgb = torch.randn(in_rgb_shape).to(device)
    x_dsm = torch.randn(in_dsm_shape).to(device)
    print(f"输入 RGB 形状: {x_rgb.shape}, 输入 DSM 形状: {x_dsm.shape}")

    try:
        use_amp = device.type == 'cuda' and hasattr(torch.cuda.amp, 'autocast')
        model.eval()

        # 计算 FLOPs 和参数量
        # 注意: thop 库在遇到新的 nn.Parameter 初始化（如 fusion_tokens）时可能会有警告，
        # 但这不影响计算结果。
        flops, params = profile(model, inputs=(x_rgb, x_dsm), verbose=False)
        flops, params = clever_format([flops, params], "%.3f")
        print(f"FLOPs: {flops}, 参数量: {params}")

        # 移除 thop 注册的钩子，避免影响后续操作（通常在训练脚本中不需要手动移除）
        for module in model.modules():
            if hasattr(module, '_forward_hooks') and module._forward_hooks:
                module._forward_hooks.clear()

        # 前向传播评估
        with torch.no_grad():
            if use_amp:
                print("使用 AMP 进行前向传播评估...")
                with torch.cuda.amp.autocast():
                    out = model(x_rgb, x_dsm)
            else:
                print("使用标准精度进行前向传播评估...")
                out = model(x_rgb, x_dsm)
        print("模型前向传播成功!")
        print("输出形状:", out.shape)
        expected_shape = (batch_size, num_classes, input_size, input_size)
        assert out.shape == expected_shape, f"输出形状错误! 期望: {expected_shape}, 得到: {out.shape}"
        print(f"输出形状符合预期: {expected_shape}")
    except Exception as e:
        logging.error(f"模型前向/FLOPs计算时发生错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()


import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import math
from timm.layers import trunc_normal_
from einops import rearrange
from mamba_ssm import Mamba


# ==============================================================================
#  PART 1: 特征校正模块 (保持上一轮的优化成果)
#  Optimized FrequencyAwareRectifier & AdaptiveLiftingUnit
# ==============================================================================

class AdaptiveLiftingUnit(nn.Module):
    """
    优化后的自适应提升单元：统一了 Predictor/Updater，引入 DW-Conv 和 SE 注意力
    """

    def __init__(self, dim, reduction=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.ReflectionPad2d((0, 0, 1, 1)),
            nn.Conv2d(dim, dim, kernel_size=(3, 1), stride=1, padding=0, groups=dim, bias=False),
            nn.BatchNorm2d(dim),
            nn.GELU()
        )
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, dim // reduction, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim // reduction, dim, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        feat = self.net(x)
        return feat * self.se(feat)


class OptimizedLLWT_2D(nn.Module):
    """
    优化的 2D 提升小波变换
    """

    def __init__(self, dim):
        super().__init__()
        self.predictor_h = AdaptiveLiftingUnit(dim)
        self.updater_h = AdaptiveLiftingUnit(dim)
        self.predictor_w = AdaptiveLiftingUnit(dim)
        self.updater_w = AdaptiveLiftingUnit(dim)

    def forward_decompose(self, x):
        # 垂直分解
        x_even_h = x[:, :, 0::2, :]
        x_odd_h = x[:, :, 1::2, :]
        d_h = x_odd_h - self.predictor_h(x_even_h)
        c_h = x_even_h + self.updater_h(d_h)

        # 水平分解
        x_even_w = c_h[:, :, :, 0::2]
        x_odd_w = c_h[:, :, :, 1::2]

        x_even_w_t = x_even_w.permute(0, 1, 3, 2)
        x_odd_w_t = x_odd_w.permute(0, 1, 3, 2)

        d_w_t = x_odd_w_t - self.predictor_w(x_even_w_t)
        c_w_t = x_even_w_t + self.updater_w(d_w_t)

        # 细节分量分解 (简化版)
        d_h_even = d_h[:, :, :, 0::2].permute(0, 1, 3, 2)
        d_h_odd = d_h[:, :, :, 1::2].permute(0, 1, 3, 2)
        d_hh_t = d_h_odd - self.predictor_w(d_h_even)
        d_hl_t = d_h_even + self.updater_w(d_hh_t)

        c_w = c_w_t.permute(0, 1, 3, 2)  # LL
        d_w = d_w_t.permute(0, 1, 3, 2)  # LH
        d_hl = d_hl_t.permute(0, 1, 3, 2)  # HL
        d_hh = d_hh_t.permute(0, 1, 3, 2)  # HH

        return c_w, (d_w, d_hl, d_hh)

    def forward_reconstruct(self, c_w, details):
        d_w, d_hl, d_hh = details
        # 水平重构
        d_h_even_t = d_hl.permute(0, 1, 3, 2) - self.updater_w(d_hh.permute(0, 1, 3, 2))
        d_h_odd_t = d_hh.permute(0, 1, 3, 2) + self.predictor_w(d_h_even_t)

        d_h_even = d_h_even_t.permute(0, 1, 3, 2)
        d_h_odd = d_h_odd_t.permute(0, 1, 3, 2)

        d_h = torch.zeros((c_w.size(0), c_w.size(1), c_w.size(2), c_w.size(3) * 2), device=c_w.device)
        d_h[:, :, :, 0::2] = d_h_even
        d_h[:, :, :, 1::2] = d_h_odd

        x_even_w_t = c_w.permute(0, 1, 3, 2) - self.updater_w(d_w.permute(0, 1, 3, 2))
        x_odd_w_t = d_w.permute(0, 1, 3, 2) + self.predictor_w(x_even_w_t)

        x_even_w = x_even_w_t.permute(0, 1, 3, 2)
        x_odd_w = x_odd_w_t.permute(0, 1, 3, 2)

        c_h = torch.zeros_like(d_h)
        c_h[:, :, :, 0::2] = x_even_w
        c_h[:, :, :, 1::2] = x_odd_w

        # 垂直重构
        x_even_h = c_h - self.updater_h(d_h)
        x_odd_h = d_h + self.predictor_h(x_even_h)

        x = torch.zeros((c_h.size(0), c_h.size(1), c_h.size(2) * 2, c_h.size(3)), device=c_h.device)
        x[:, :, 0::2, :] = x_even_h
        x[:, :, 1::2, :] = x_odd_h

        return x


class FrequencyAwareRectifier(nn.Module):
    """
    优化的频率感知校正模块 (替换原 FSCR_LLWT)
    """

    def __init__(self, dim, lambda_f=0.5):
        super().__init__()
        self.lambda_f = lambda_f
        self.llwt = OptimizedLLWT_2D(dim)

        self.low_freq_mixer = nn.Sequential(
            nn.Conv2d(dim * 2, dim, 1, bias=False),
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim, dim * 2, 1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x_rgb, x_dsm):
        LL_rgb, H_rgb_tuple = self.llwt.forward_decompose(x_rgb)
        LL_dsm, H_dsm_tuple = self.llwt.forward_decompose(x_dsm)

        LL_cat = torch.cat([LL_rgb, LL_dsm], dim=1)
        weights = self.low_freq_mixer(LL_cat)
        w_rgb, w_dsm = torch.chunk(weights, 2, dim=1)

        LL_rgb_rect = LL_rgb + LL_dsm * w_rgb
        LL_dsm_rect = LL_dsm + LL_rgb * w_dsm

        # 简单的自适应门控: 使用 DSM 高频能量抑制 RGB 噪声
        dsm_high_energy = sum([t.abs() for t in H_dsm_tuple]) / 3.0
        spatial_gate = torch.sigmoid(dsm_high_energy)

        H_rgb_rect_tuple = []
        for h_rgb in H_rgb_tuple:
            H_rgb_rect_tuple.append(h_rgb * spatial_gate + h_rgb)

        out_rgb = self.llwt.forward_reconstruct(LL_rgb_rect, tuple(H_rgb_rect_tuple))
        out_dsm = self.llwt.forward_reconstruct(LL_dsm_rect, H_dsm_tuple)

        return x_rgb + self.lambda_f * out_rgb, x_dsm + self.lambda_f * out_dsm


# ==============================================================================
#  PART 2: 特征融合模块 (保持不变)
#  SS2D_Mamba, HyperGeometricFusion, FeatureFusion
# ==============================================================================

class SS2D_Mamba(nn.Module):
    def __init__(self, dim, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.dim = dim
        self.mamba = Mamba(d_model=dim, d_state=d_state, d_conv=d_conv, expand=expand)
        self.in_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        B, C, H, W = x.shape
        x_reshaped = x.permute(0, 2, 3, 1)
        x_norm = self.norm(x_reshaped)
        x_in = self.in_proj(x_norm)
        v1 = x_in
        v2 = torch.flip(x_in, dims=[2])
        v3 = torch.flip(x_in, dims=[1])
        v4 = torch.flip(x_in, dims=[1, 2])
        xs = torch.stack([v1, v2, v3, v4], dim=1)
        xs = rearrange(xs, 'b k h w c -> (b k) (h w) c')
        xs_out = self.mamba(xs)
        xs_out = rearrange(xs_out, '(b k) (h w) c -> b k h w c', b=B, k=4, h=H, w=W)
        y1 = xs_out[:, 0]
        y2 = torch.flip(xs_out[:, 1], dims=[2])
        y3 = torch.flip(xs_out[:, 2], dims=[1])
        y4 = torch.flip(xs_out[:, 3], dims=[1, 2])
        y = y1 + y2 + y3 + y4
        y = self.out_proj(y)
        y = y.permute(0, 3, 1, 2)
        return y + x


class HyperSS2D(nn.Module):
    def __init__(self, dim, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.dim = dim
        self.mamba = Mamba(d_model=dim, d_state=d_state, d_conv=d_conv, expand=expand)
        self.in_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        mid_dim = dim // 4 if dim > 64 else dim
        self.guide_generator = nn.Sequential(
            nn.Linear(dim, mid_dim),
            nn.SiLU(),
            nn.Linear(mid_dim, dim),
            nn.Tanh()
        )
        self._init_zero_weights()

    def _init_zero_weights(self):
        nn.init.constant_(self.guide_generator[-2].weight, 0)
        nn.init.constant_(self.guide_generator[-2].bias, 0)

    def forward(self, x, guide):
        B, C, H, W = x.shape
        x_reshaped = x.permute(0, 2, 3, 1)
        guide_reshaped = guide.permute(0, 2, 3, 1)
        guide_gate = self.guide_generator(guide_reshaped)
        x_norm = self.norm(x_reshaped)
        x_modulated = x_norm + (x_norm * guide_gate)
        x_in = self.in_proj(x_modulated)
        v1 = x_in
        v2 = torch.flip(x_in, dims=[2])
        v3 = torch.flip(x_in, dims=[1])
        v4 = torch.flip(x_in, dims=[1, 2])
        xs = torch.stack([v1, v2, v3, v4], dim=1)
        xs = rearrange(xs, 'b k h w c -> (b k) (h w) c')
        xs_out = self.mamba(xs)
        xs_out = rearrange(xs_out, '(b k) (h w) c -> b k h w c', b=B, k=4, h=H, w=W)
        y1 = xs_out[:, 0]
        y2 = torch.flip(xs_out[:, 1], dims=[2])
        y3 = torch.flip(xs_out[:, 2], dims=[1])
        y4 = torch.flip(xs_out[:, 3], dims=[1, 2])
        y = y1 + y2 + y3 + y4
        y = self.out_proj(y)
        y = y.permute(0, 3, 1, 2)
        return y + x


class HyperGeometricFusion(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.hyper_rgb = HyperSS2D(dim)
        self.ss2d_dsm = SS2D_Mamba(dim)
        self.fusion_conv_rgb = nn.Sequential(
            nn.Conv2d(dim, dim, 1),
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True)
        )
        self.fusion_conv_dsm = nn.Sequential(
            nn.Conv2d(dim, dim, 1),
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True)
        )

    def forward(self, x_rgb, x_dsm):
        out_rgb = self.hyper_rgb(x=x_rgb, guide=x_dsm)
        out_dsm = self.ss2d_dsm(x_dsm)
        return self.fusion_conv_rgb(out_rgb), self.fusion_conv_dsm(out_dsm)


class CrossPath(nn.Module):
    def __init__(self, dim, reduction=1, num_heads=None, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.reduction_dim = dim // reduction
        self.channel_proj1 = nn.Linear(dim, self.reduction_dim * 2)
        self.channel_proj2 = nn.Linear(dim, self.reduction_dim * 2)
        self.act1 = nn.ReLU(inplace=True)
        self.act2 = nn.ReLU(inplace=True)
        self.cross_fusion = HyperGeometricFusion(self.reduction_dim)
        self.end_proj1 = nn.Linear(self.reduction_dim * 2, dim)
        self.end_proj2 = nn.Linear(self.reduction_dim * 2, dim)
        self.norm1 = norm_layer(dim)
        self.norm2 = norm_layer(dim)

    def forward(self, x1, x2):
        B, N, C = x1.shape
        H = W = int(math.sqrt(N))
        y1, u1 = self.act1(self.channel_proj1(x1)).chunk(2, dim=-1)
        y2, u2 = self.act2(self.channel_proj2(x2)).chunk(2, dim=-1)
        u1_img = u1.permute(0, 2, 1).reshape(B, -1, H, W)
        u2_img = u2.permute(0, 2, 1).reshape(B, -1, H, W)
        v1_img, v2_img = self.cross_fusion(u1_img, u2_img)
        v1 = v1_img.flatten(2).permute(0, 2, 1)
        v2 = v2_img.flatten(2).permute(0, 2, 1)
        y1 = torch.cat((y1, v1), dim=-1)
        y2 = torch.cat((y2, v2), dim=-1)
        return self.norm1(x1 + self.end_proj1(y1)), self.norm2(x2 + self.end_proj2(y2))


class ChannelEmbed(nn.Module):
    def __init__(self, in_channels, out_channels, reduction=1, norm_layer=nn.BatchNorm2d):
        super().__init__()
        self.out_channels = out_channels
        self.residual = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.channel_embed = nn.Sequential(
            nn.Conv2d(in_channels, out_channels // reduction, 1, bias=True),
            nn.Conv2d(out_channels // reduction, out_channels // reduction, 3, 1, 1, bias=True,
                      groups=out_channels // reduction),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels // reduction, out_channels, 1, bias=True),
            norm_layer(out_channels)
        )
        self.norm = norm_layer(out_channels)

    def forward(self, x, H, W):
        B, N, C = x.shape
        x = x.permute(0, 2, 1).reshape(B, C, H, W)
        return self.norm(self.residual(x) + self.channel_embed(x))


class FeatureFusion(nn.Module):
    def __init__(self, dim, reduction=1, num_heads=None, norm_layer=nn.BatchNorm2d):
        super().__init__()
        self.cross = CrossPath(dim=dim, reduction=reduction)
        self.channel_emb = ChannelEmbed(in_channels=dim * 2, out_channels=dim, reduction=reduction,
                                        norm_layer=norm_layer)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def forward(self, x1, x2):
        B, C, H, W = x1.shape
        x1_token = x1.flatten(2).transpose(1, 2)
        x2_token = x2.flatten(2).transpose(1, 2)
        x1_token, x2_token = self.cross(x1_token, x2_token)
        merge = torch.cat((x1_token, x2_token), dim=-1)
        return self.channel_emb(merge, H, W)


# ==============================================================================
#  PART 3: 解码器部分 (【本次核心优化】)
#  UnifiedEfficientDecoder (替换原 SegFormerDecoder + SegmentationHead)
# ==============================================================================

class SCSEBlock(nn.Module):
    """
    SCSE (Spatial and Channel Squeeze & Excitation) 模块
    用于在特征融合后动态调整特征的重要性，增强对多尺度拼接特征的表达能力。
    """

    def __init__(self, in_channels, reduction=16):
        super().__init__()
        # Channel SE
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.channel_excitation = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction, in_channels, 1, bias=False),
            nn.Sigmoid()
        )
        # Spatial SE
        self.spatial_se = nn.Sequential(
            nn.Conv2d(in_channels, 1, kernel_size=1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        # Channel Attention
        chn_se = self.avg_pool(x)
        chn_se = self.channel_excitation(chn_se)
        x_chn = x * chn_se

        # Spatial Attention
        spa_se = self.spatial_se(x)
        x_spa = x * spa_se

        # 融合两者 (Add or Max)
        return x_chn + x_spa


class UnifiedEfficientDecoder(nn.Module):
    """
    优化的一体化解码器：
    1. 多尺度特征投影对齐。
    2. SCSE 注意力融合。
    3. 直接分类输出，去除多余的 SegmentationHead。
    """

    def __init__(self, encoder_channels, num_classes, embed_dim=256, dropout=0.1):
        super().__init__()

        # 1. 投影层: 将不同层级的特征 (96, 192, 384, 768) 统一映射到 embed_dim
        self.projections = nn.ModuleList()
        for in_ch in encoder_channels:
            self.projections.append(nn.Sequential(
                nn.Conv2d(in_ch, embed_dim, kernel_size=1, bias=False),
                nn.BatchNorm2d(embed_dim),
                nn.ReLU(inplace=True)
            ))

        # 2. 融合层: 拼接后的 Conv
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(embed_dim * len(encoder_channels), embed_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(embed_dim),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout)
        )

        # 3. 注意力校正 (优化点)
        self.attention = SCSEBlock(embed_dim)

        # 4. 最终分类头
        self.cls_head = nn.Conv2d(embed_dim, num_classes, kernel_size=1)

    def forward(self, features):
        # features: [f1(1/4), f2(1/8), f3(1/16), f4(1/32)]

        # 目标尺寸统一对齐到 f1 (1/4分辨率)
        target_size = features[0].shape[2:]

        unified_features = []
        for i, feat in enumerate(features):
            # 投影
            x = self.projections[i](feat)
            # 上采样 (双线性插值)
            if x.shape[2:] != target_size:
                x = F.interpolate(x, size=target_size, mode='bilinear', align_corners=False)
            unified_features.append(x)

        # 拼接 (B, embed_dim*4, H/4, W/4)
        aggregated = torch.cat(unified_features, dim=1)

        # 融合
        fused = self.fusion_conv(aggregated)

        # 注意力增强 (优化点)
        fused = self.attention(fused)

        # 分类预测 (B, num_classes, H/4, W/4)
        logits = self.cls_head(fused)

        # 最终一次性上采样回原图 (B, num_classes, H, W)
        output = F.interpolate(logits, scale_factor=4, mode='bilinear', align_corners=False)

        return output


# ==============================================================================
#  HDFNet 主模型 (集成 Part 1, Part 2, Part 3)
# ==============================================================================

class HDFNet(nn.Module):
    def __init__(self, num_classes, pretrained=True,
                 frm_lambda_f=0.5,
                 decoder_embed_dim=256, decoder_dropout=0.1):
        super().__init__()
        self.num_classes = num_classes

        ch_s1, ch_s2, ch_s3, ch_s4 = 96, 192, 384, 768
        encoder_channels = [ch_s1, ch_s2, ch_s3, ch_s4]

        # 1. 编码器 (保持不变)
        base_model_rgb = torchvision.models.convnext_tiny(
            weights=torchvision.models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None)
        rgb_layers = list(base_model_rgb.features.children())
        self.encoder_rgb_s1 = nn.Sequential(*rgb_layers[:2])
        self.encoder_rgb_s2 = nn.Sequential(*rgb_layers[2:4])
        self.encoder_rgb_s3 = nn.Sequential(*rgb_layers[4:6])
        self.encoder_rgb_s4 = nn.Sequential(*rgb_layers[6:8])

        base_model_dsm = torchvision.models.convnext_tiny(weights=None)
        dsm_layers = list(base_model_dsm.features.children())
        stem_conv = dsm_layers[0][0]
        dsm_layers[0][0] = nn.Conv2d(1, stem_conv.out_channels, kernel_size=stem_conv.kernel_size,
                                     stride=stem_conv.stride, padding=stem_conv.padding,
                                     bias=(stem_conv.bias is not None))
        self.encoder_dsm_s1 = nn.Sequential(*dsm_layers[:2])
        self.encoder_dsm_s2 = nn.Sequential(*dsm_layers[2:4])
        self.encoder_dsm_s3 = nn.Sequential(*dsm_layers[4:6])
        self.encoder_dsm_s4 = nn.Sequential(*dsm_layers[6:8])

        # 2. 特征矫正 (Optimized FrequencyAwareRectifier)
        self.frm1 = FrequencyAwareRectifier(dim=ch_s1, lambda_f=frm_lambda_f)
        self.frm2 = FrequencyAwareRectifier(dim=ch_s2, lambda_f=frm_lambda_f)
        self.frm3 = FrequencyAwareRectifier(dim=ch_s3, lambda_f=frm_lambda_f)
        self.frm4 = FrequencyAwareRectifier(dim=ch_s4, lambda_f=frm_lambda_f)

        # 3. 特征融合 (保持不变)
        self.fusion1 = FeatureFusion(dim=ch_s1)
        self.fusion2 = FeatureFusion(dim=ch_s2)
        self.fusion3 = FeatureFusion(dim=ch_s3)
        self.fusion4 = FeatureFusion(dim=ch_s4)

        # 4. 解码器 (Optimized UnifiedEfficientDecoder)
        # 替换了原有的 Separate Decoder + Head
        self.decoder = UnifiedEfficientDecoder(
            encoder_channels=encoder_channels,
            num_classes=num_classes,
            embed_dim=decoder_embed_dim,
            dropout=decoder_dropout
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x_rgb, x_dsm):
        r1_raw = self.encoder_rgb_s1(x_rgb)
        d1_raw = self.encoder_dsm_s1(x_dsm)
        r1_rect, d1_rect = self.frm1(r1_raw, d1_raw)
        f1 = self.fusion1(r1_rect, d1_rect)

        r2_raw = self.encoder_rgb_s2(r1_rect)
        d2_raw = self.encoder_dsm_s2(d1_rect)
        r2_rect, d2_rect = self.frm2(r2_raw, d2_raw)
        f2 = self.fusion2(r2_rect, d2_rect)

        r3_raw = self.encoder_rgb_s3(r2_rect)
        d3_raw = self.encoder_dsm_s3(d2_rect)
        r3_rect, d3_rect = self.frm3(r3_raw, d3_raw)
        f3 = self.fusion3(r3_rect, d3_rect)

        r4_raw = self.encoder_rgb_s4(r3_rect)
        d4_raw = self.encoder_dsm_s4(d3_rect)
        r4_rect, d4_rect = self.frm4(r4_raw, d4_raw)
        f4 = self.fusion4(r4_rect, d4_rect)

        # 解码器直接输出最终结果
        output = self.decoder([f1, f2, f3, f4])
        return output


if __name__ == "__main__":
    import torch
    from thop import profile, clever_format

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🖥️ 使用设备: {device}")

    # ===============================
    # 1. 构建模型
    # ===============================
    model = HDFNet(
        num_classes=6,
        pretrained=False,
        frm_lambda_f=0.5,
        decoder_embed_dim=256,
        decoder_dropout=0.1
    ).to(device)
    model.eval()

    # ===============================
    # 2. 构造标准输入（一定要和论文一致）
    # ===============================
    # 遥感语义分割常用：512×512
    x_rgb = torch.randn(1, 3, 256, 256).to(device)
    x_dsm = torch.randn(1, 1, 256, 256).to(device)

    # ===============================
    # 3. 参数量统计（最准确）
    # ===============================
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print("📌 参数量统计:")
    print(f"   总参数量 (Total Params): {total_params / 1e6:.2f} M")
    print(f"   可训练参数量 (Trainable Params): {trainable_params / 1e6:.2f} M")

    # ===============================
    # 4. FLOPs / MACs 统计
    # ===============================
    with torch.no_grad():
        macs, params = profile(
            model,
            inputs=(x_rgb, x_dsm),
            verbose=False
        )

    # 格式化输出
    macs, params = clever_format([macs, params], "%.3f")

    print("📊 计算量统计:")
    print(f"   MACs: {macs}")
    print(f"   FLOPs: {macs} × 2")

    # ===============================
    # 5. 前向验证（防止统计假成功）
    # ===============================
    with torch.no_grad():
        output = model(x_rgb, x_dsm)

    print(f"✅ 前向推理成功，输出尺寸: {output.shape}")


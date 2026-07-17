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
        # 1. 使用 PixelShuffle 实现可学习的上采样
        self.scale_factor = 2
        self.conv_upsample = nn.Conv2d(in_channels, out_channels * self.scale_factor ** 2, kernel_size=1, bias=False)
        self.pixel_shuffle = nn.PixelShuffle(self.scale_factor)

        # 2. 调整跳跃连接通道数以匹配 out_channels (如果需要)
        self.skip_adjust = nn.Conv2d(skip_channels, out_channels, kernel_size=1,
                                     bias=False) if skip_channels > 0 and skip_channels != out_channels else nn.Identity()

        # 3. 后续的卷积处理层 (输入通道为上采样特征+跳跃连接特征)
        # 经典U-Net结构：拼接后通道数为 out_channels + out_channels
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
        # 可学习上采样
        x_upsampled = self.pixel_shuffle(self.conv_upsample(x))

        if skip is not None:
            # 保证空间尺寸一致
            if skip.shape[2:] != x_upsampled.shape[2:]:
                skip = F.interpolate(skip, size=x_upsampled.shape[2:], mode='bilinear', align_corners=False)

            # 调整跳跃连接通道
            skip_adjusted = self.skip_adjust(skip)

            # 经典融合：沿通道维度拼接
            x_fused = torch.cat([x_upsampled, skip_adjusted], dim=1)
        else:
            x_fused = x_upsampled

        return self.conv_block(x_fused)


# 解码器模块 (无变动)
class DecoderBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.scale_factor = 2
        self.conv_upsample = nn.Conv2d(in_channels, out_channels * self.scale_factor ** 2, kernel_size=1, bias=False)
        self.pixel_shuffle = nn.PixelShuffle(self.scale_factor)
        self.skip_adjust = nn.Conv2d(skip_channels, out_channels, kernel_size=1,
                                     bias=False) if skip_channels > 0 and skip_channels != out_channels else nn.Identity()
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
        x_upsampled = self.pixel_shuffle(self.conv_upsample(x))
        if skip is not None:
            if skip.shape[2:] != x_upsampled.shape[2:]:
                skip = F.interpolate(skip, size=x_upsampled.shape[2:], mode='bilinear', align_corners=False)
            skip_adjusted = self.skip_adjust(skip)
            x_fused = torch.cat([x_upsampled, skip_adjusted], dim=1)
        else:
            x_fused = x_upsampled
        return self.conv_block(x_fused)


# 分割头 (无变动)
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
        self.final_conv = nn.Conv2d(mid_channels, out_channels, kernel_size=1)

    def forward(self, x):
        x = self.conv_block(x)
        x = self.upsample(x)
        return self.final_conv(x)


# =================================================================================
#               Experiment 2 Model (HDFNet_Exp2_with_ASTC)
# =================================================================================

class HDFNet(nn.Module):
    """
    实验二: 验证分层特征融合 (Ablation on ASTC)

    该模型用于单独验证 ASTC 模块的有效性。
    主要改动:
    1. 在编码器各层级重新引入 ASTC 模块，进行精细化的分层特征融合。
    2. 瓶颈处依然不使用 Transformer，保持与基线模型一致的简单融合方式。
    """
    def __init__(self, num_classes, pretrained=True, input_image_size=512):
        super().__init__()
        self.num_classes = num_classes
        self.input_image_size = input_image_size

        _ch_stem = 64
        _ch_l1 = 256
        _ch_l2 = 512
        _ch_l3 = 1024
        _ch_l4 = 2048

        # --- RGB & DSM 编码器 (与基线模型一致) ---
        res_rgb = torchvision.models.resnet50(
            weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None)
        self.enc_rgb_stem = nn.Sequential(res_rgb.conv1, res_rgb.bn1, res_rgb.relu, res_rgb.maxpool)
        self.enc_rgb_layer1 = res_rgb.layer1
        self.enc_rgb_layer2 = res_rgb.layer2
        self.enc_rgb_layer3 = res_rgb.layer3

        self.dsm_conv1_custom = nn.Conv2d(in_channels=1, out_channels=_ch_stem, kernel_size=7, stride=2, padding=3, bias=False)
        res_dsm_base = torchvision.models.resnet50(
            weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None)
        self.enc_dsm_stem = nn.Sequential(
            self.dsm_conv1_custom, res_dsm_base.bn1, res_dsm_base.relu, res_dsm_base.maxpool
        )
        self.enc_dsm_layer1 = res_dsm_base.layer1
        self.enc_dsm_layer2 = res_dsm_base.layer2
        self.enc_dsm_layer3 = res_dsm_base.layer3

        # 【核心修改点 1】: 重新实例化所有 ASTC 融合模块
        self.fusion_stem = ScaleAdaptiveFusion(_ch_stem, _ch_stem)
        self.fusion1 = ScaleAdaptiveFusion(_ch_l1, _ch_l1)
        self.fusion2 = ScaleAdaptiveFusion(_ch_l2, _ch_l2)
        self.fusion3 = ScaleAdaptiveFusion(_ch_l3, _ch_l3)

        # 【核心修改点 2】: 保持瓶颈处理器与基线模型一致 (无 Transformer)
        # 注意: fusion3 输出通道为 _ch_l3 (1024)，解码器输入为 _ch_l4 (2048)
        # 所以需要这个处理器来匹配通道数。
        self.bottleneck_processor = nn.Sequential(
            nn.Conv2d(_ch_l3, _ch_l4, kernel_size=1, bias=False),
            nn.BatchNorm2d(_ch_l4),
            nn.ReLU(inplace=True)
        )

        # --- 解码器与分割头 (与基线模型一致) ---
        self.decoder4 = DecoderBlock(_ch_l4, _ch_l3, 512)
        self.decoder3 = DecoderBlock(512, _ch_l2, 256)
        self.decoder2 = DecoderBlock(256, _ch_l1, 128)
        self.decoder1 = DecoderBlock(128, _ch_stem, 64)

        self.segmentation_head = SegmentationHead(
            in_channels=64, mid_channels=32, out_channels=num_classes, upsample_factor=1
        )

    def forward(self, x_rgb, x_dsm_original):
        # --- 编码过程 ---
        r_s0_stem = self.enc_rgb_stem(x_rgb)
        d_s0_stem = self.enc_dsm_stem(x_dsm_original)

        r1 = self.enc_rgb_layer1(r_s0_stem)
        d1 = self.enc_dsm_layer1(d_s0_stem)

        r2 = self.enc_rgb_layer2(r1)
        d2 = self.enc_dsm_layer2(d1)

        r3 = self.enc_rgb_layer3(r2)
        d3 = self.enc_dsm_layer3(d2)

        # 【核心修改点 3】: 使用 ASTC 模块生成用于跳跃连接的融合特征
        fused_stem_for_skip = self.fusion_stem(r_s0_stem, d_s0_stem)
        fused1_for_skip = self.fusion1(r1, d1)
        fused2_for_skip = self.fusion2(r2, d2)
        # fusion3 同时为跳跃连接和瓶颈处理提供输入
        fused3_for_skip = self.fusion3(r3, d3)

        # --- 简单瓶颈融合 (与基线模型逻辑一致) ---
        # 【核心修改点 4】: 将 ASTC 在第3层的融合输出送入瓶颈处理器
        # 此处输入为 fused3_for_skip，而不是 r3+d3
        bottleneck_fused = self.bottleneck_processor(fused3_for_skip)

        # --- 解码过程 (无变动) ---
        dec_out4 = self.decoder4(bottleneck_fused, fused3_for_skip)
        dec_out3 = self.decoder3(dec_out4, fused2_for_skip)
        dec_out2 = self.decoder2(dec_out3, fused1_for_skip)
        dec_out1 = self.decoder1(dec_out2, fused_stem_for_skip)

        # --- 分割头输出 (无变动) ---
        logits = self.segmentation_head(dec_out1)

        return logits


# 主函数 (更新以测试实验二的模型)
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用的设备: {device}")

    num_classes = 6
    batch_size = 1
    input_size = 512

    print(f"模型参数: num_classes={num_classes}, input_size={input_size}, batch_size={batch_size}")
    print("正在测试模型: HDFNet_Exp2_with_ASTC (实验二)")
    print("融合策略: 编码器使用ASTC分层融合，瓶颈处使用简单融合")

    # 初始化实验二模型
    model = HDFNet(num_classes=num_classes, pretrained=False, input_image_size=input_size)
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
        flops, params = profile(model, inputs=(x_rgb, x_dsm), verbose=False)
        flops, params = clever_format([flops, params], "%.3f")
        print(f"FLOPs: {flops}, 参数量: {params}")

        # 移除 thop 注册的钩子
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
        print(f"模型前向/FLOPs计算时发生错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format='%(asctime)s - %(levelname)s - [%(filename)s:%(lineno)d] - %(message)s')
    main()

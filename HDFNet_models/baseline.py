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

# =================================================================================
#               Helper Modules (大部分在此基线模型中未使用，但为保持文件完整性而保留)
# =================================================================================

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


# 注意力模块 (在此基线模型中未使用)
class SpatialAttention(nn.Module):
    """模块A的子组件：空间注意力"""

    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=(kernel_size - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        concat_feat = torch.cat([avg_out, max_out], dim=1)
        attention_map = self.conv(concat_feat)
        attention_map = self.sigmoid(attention_map)
        return x * attention_map


class SqueezeExcite(nn.Module):
    """模块B的子组件：通道注意力"""

    def __init__(self, in_channels, reduction=16):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // reduction, in_channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)

# 原始融合模块 (在此基线模型中未使用)
class ASTC(nn.Module):
    """
    混合式非对称结构-纹理耦合模块 (Asymmetric Structure-Texture Coupling Module)
    此模块在基线模型中被 '逐元素相加' 替代。
    """
    def __init__(self, channels, device='cuda'):
        super().__init__()
        # ... 原始 ASTC 代码 ...
        pass
    def forward(self, rgb_feat, dsm_feat):
        # ... 原始 ASTC 代码 ...
        pass


# 【重要修改】: 简化解码器模块 (DecoderBlock), 回归经典U-Net结构 (无变动)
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


# Transformer 相关模块 (在此基线模型中未使用)
# Embeddings, SelfAttention, PerceiverAttention, Mlp, AbsorptionBlock,
# LatentRefinementBlock, Encoder, LatentDynamicFusion 等类在此省略，
# 因为它们在基线模型中完全被更简单的操作替代了。

# =================================================================================
#               Baseline Model (HDFNet_Baseline)
# =================================================================================

class HDFNet(nn.Module):
    """
    基线模型 (Baseline Model)

    该模型用于消融实验，验证后续复杂融合策略的有效性。
    主要改动:
    1. 移除了所有 ASTC 模块，采用简单的逐元素相加进行分层特征融合。
    2. 移除了 Transformer 瓶颈，同样采用逐元素相加 + 1x1卷积进行融合。
    """
    def __init__(self, num_classes, pretrained=True, input_image_size=512):
        super().__init__()
        self.num_classes = num_classes
        self.input_image_size = input_image_size

        # 定义ResNet各阶段的输出通道数
        _ch_stem = 64
        _ch_l1 = 256
        _ch_l2 = 512
        _ch_l3 = 1024
        _ch_l4 = 2048 # 瓶颈层输出通道数

        # --- RGB 特征提取器 (基于 ResNet50) ---
        res_rgb = torchvision.models.resnet50(
            weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None)
        self.enc_rgb_stem = nn.Sequential(res_rgb.conv1, res_rgb.bn1, res_rgb.relu, res_rgb.maxpool)
        self.enc_rgb_layer1 = res_rgb.layer1
        self.enc_rgb_layer2 = res_rgb.layer2
        self.enc_rgb_layer3 = res_rgb.layer3

        # --- DSM 特征提取器 (基于 ResNet50) ---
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

        # 【核心修改点 1】: 移除所有 ASTC 和 Transformer 模块
        # self.fusion_stem = ASTC(...) -> 被逐元素相加替代
        # self.fusion1 = ASTC(...) -> 被逐元素相加替代
        # self.fusion2 = ASTC(...) -> 被逐元素相加替代
        # self.fusion3 = ASTC(...) -> 被逐元素相加替代
        # self.transformer = LatentDynamicFusion(...) -> 被逐元素相加 + 1x1 Conv替代

        # 【核心修改点 2】: 定义简单的瓶颈处理器
        # 用于在相加后，将通道数从 layer3 的 1024 调整为解码器期望的 2048
        self.bottleneck_processor = nn.Sequential(
            nn.Conv2d(_ch_l3, _ch_l4, kernel_size=1, bias=False),
            nn.BatchNorm2d(_ch_l4),
            nn.ReLU(inplace=True)
        )

        # --- 解码器部分 (无变动) ---
        self.decoder4 = DecoderBlock(_ch_l4, _ch_l3, 512)
        self.decoder3 = DecoderBlock(512, _ch_l2, 256)
        self.decoder2 = DecoderBlock(256, _ch_l1, 128)
        self.decoder1 = DecoderBlock(128, _ch_stem, 64)

        # --- 分割头部分 (无变动) ---
        self.segmentation_head = SegmentationHead(
            in_channels=64,
            mid_channels=32,
            out_channels=num_classes,
            upsample_factor=1
        )

    def forward(self, x_rgb, x_dsm_original):
        # --- 编码过程 ---
        # 提取各层级的 RGB 和 DSM 特征
        r_s0_stem = self.enc_rgb_stem(x_rgb)
        d_s0_stem = self.enc_dsm_stem(x_dsm_original)

        r1 = self.enc_rgb_layer1(r_s0_stem)
        d1 = self.enc_dsm_layer1(d_s0_stem)

        r2 = self.enc_rgb_layer2(r1)
        d2 = self.enc_dsm_layer2(d1)

        r3 = self.enc_rgb_layer3(r2)
        d3 = self.enc_dsm_layer3(d2)

        # 【核心修改点 3】: 使用逐元素相加生成用于跳跃连接的融合特征
        fused_stem_for_skip = r_s0_stem + d_s0_stem
        fused1_for_skip = r1 + d1
        fused2_for_skip = r2 + d2
        fused3_for_skip = r3 + d3

        # --- 简单瓶颈融合 ---
        # 【核心修改点 4】: 使用逐元素相加和1x1卷积处理瓶颈特征
        bottleneck_input = r3 + d3 # 两个1024通道的特征相加，结果仍为1024通道
        bottleneck_fused = self.bottleneck_processor(bottleneck_input) # 通过1x1卷积将通道从1024提升到2048

        # --- 解码过程 ---
        # 将瓶颈特征和各层级的融合跳跃连接送入解码器
        dec_out4 = self.decoder4(bottleneck_fused, fused3_for_skip)
        dec_out3 = self.decoder3(dec_out4, fused2_for_skip)
        dec_out2 = self.decoder2(dec_out3, fused1_for_skip)
        dec_out1 = self.decoder1(dec_out2, fused_stem_for_skip)

        # --- 分割头输出 ---
        logits = self.segmentation_head(dec_out1)

        return logits


# 主函数 (更新以测试基线模型)
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用的设备: {device}")

    num_classes = 6
    batch_size = 1
    input_size = 512

    print(f"模型参数: num_classes={num_classes}, input_size={input_size}, batch_size={batch_size}")
    print("正在测试模型: HDFNet_Baseline")
    print("融合策略: 所有融合点均使用'逐元素相加'")

    # 初始化基线模型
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

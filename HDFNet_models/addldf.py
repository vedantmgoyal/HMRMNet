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
#               Helper Modules (Transformer部分有核心修正)
# =================================================================================

# DropPath等辅助模块无变动
def drop_path(x, drop_prob: float = 0., training: bool = False):
    if drop_prob == 0. or not training: return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()
    output = x.div(keep_prob) * random_tensor
    return output

class DropPath(nn.Module):
    def __init__(self, drop_prob=None):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob
    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)

# Transformer 子模块无变动
class Embeddings(nn.Module):
    def __init__(self, in_channels, hidden_size, patch_size):
        super().__init__()
        self.patch_embeddings = Conv2d(in_channels=in_channels, out_channels=hidden_size, kernel_size=patch_size, stride=patch_size)
        self.norm = LayerNorm(hidden_size)
    def forward(self, x):
        x = self.patch_embeddings(x); x = x.flatten(2); x = x.transpose(-1, -2); x = self.norm(x)
        return x

class Mlp(nn.Module):
    def __init__(self, hidden_size, mlp_dim, dropout_rate):
        super().__init__()
        self.fc1 = Linear(hidden_size, mlp_dim); self.fc2 = Linear(mlp_dim, hidden_size)
        self.act_fn = F.gelu; self.dropout = Dropout(dropout_rate)
    def forward(self, x):
        x = self.fc1(x); x = self.act_fn(x); x = self.dropout(x); x = self.fc2(x); x = self.dropout(x)
        return x

class SelfAttention(nn.Module):
    def __init__(self, hidden_size, num_heads, dropout_rate):
        super().__init__()
        self.num_attention_heads = num_heads; self.attention_head_size = int(hidden_size / num_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size
        self.query = Linear(hidden_size, self.all_head_size); self.key = Linear(hidden_size, self.all_head_size); self.value = Linear(hidden_size, self.all_head_size)
        self.out = Linear(hidden_size, hidden_size); self.attn_dropout = Dropout(dropout_rate); self.proj_dropout = Dropout(dropout_rate)
        self.softmax = Softmax(dim=-1)
    def transpose_for_scores(self, x):
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(*new_x_shape); return x.permute(0, 2, 1, 3)
    def forward(self, hidden_states):
        query_layer = self.transpose_for_scores(self.query(hidden_states)); key_layer = self.transpose_for_scores(self.key(hidden_states)); value_layer = self.transpose_for_scores(self.value(hidden_states))
        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2)) / math.sqrt(self.attention_head_size)
        context_layer = torch.matmul(self.attn_dropout(self.softmax(attention_scores)), value_layer)
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(*new_context_layer_shape)
        return self.proj_dropout(self.out(context_layer))

class PerceiverAttention(nn.Module):
    def __init__(self, hidden_size, num_heads, dropout_rate):
        super().__init__()
        self.num_attention_heads = num_heads; self.attention_head_size = int(hidden_size / num_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size
        self.query = Linear(hidden_size, self.all_head_size); self.key = Linear(hidden_size, self.all_head_size); self.value = Linear(hidden_size, self.all_head_size)
        self.out = Linear(hidden_size, hidden_size); self.attn_dropout = Dropout(dropout_rate); self.proj_dropout = Dropout(dropout_rate)
        self.softmax = Softmax(dim=-1)
    def transpose_for_scores(self, x):
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(*new_x_shape); return x.permute(0, 2, 1, 3)
    def forward(self, latent_tensor, context_tensor):
        query_layer = self.transpose_for_scores(self.query(latent_tensor)); key_layer = self.transpose_for_scores(self.key(context_tensor)); value_layer = self.transpose_for_scores(self.value(context_tensor))
        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2)) / math.sqrt(self.attention_head_size)
        context_layer = torch.matmul(self.attn_dropout(self.softmax(attention_scores)), value_layer)
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(*new_context_layer_shape)
        return self.proj_dropout(self.out(context_layer))

class AbsorptionBlock(nn.Module):
    def __init__(self, hidden_size, num_heads, mlp_dim, dropout_rate):
        super().__init__(); self.attention_norm = LayerNorm(hidden_size); self.ffn_norm = LayerNorm(hidden_size)
        self.ffn = Mlp(hidden_size, mlp_dim, dropout_rate); self.attn = PerceiverAttention(hidden_size, num_heads, dropout_rate)
    def forward(self, fusion_token, modality_token):
        x = fusion_token + self.attn(self.attention_norm(fusion_token), modality_token)
        x = x + self.ffn(self.ffn_norm(x)); return x

class LatentRefinementBlock(nn.Module):
    def __init__(self, hidden_size, num_heads, mlp_dim, dropout_rate):
        super().__init__(); self.attention_norm = LayerNorm(hidden_size); self.ffn_norm = LayerNorm(hidden_size)
        self.ffn = Mlp(hidden_size, mlp_dim, dropout_rate); self.attn = SelfAttention(hidden_size, num_heads, dropout_rate)
    def forward(self, x):
        x = x + self.attn(self.attention_norm(x)); x = x + self.ffn(self.ffn_norm(x)); return x

class Encoder(nn.Module):
    def __init__(self, num_layers, block_class, **block_args):
        super().__init__(); self.layer = nn.ModuleList([copy.deepcopy(block_class(**block_args)) for _ in range(num_layers)])
    def forward(self, *args):
        hidden_states = args[0]
        for layer_block in self.layer:
            hidden_states = layer_block(hidden_states, *args[1:])
        return hidden_states

# --- 【核心修正区域】: LatentDynamicFusion ---
class LatentDynamicFusion(nn.Module):
    def __init__(self, in_channels, out_channels, num_fusion_tokens=256,
                 hidden_size=512, num_heads=8, num_abs_layers=2, num_ref_layers=2,
                 mlp_dim=2048, dropout_rate=0.1):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_fusion_tokens = num_fusion_tokens
        self.fusion_tokens = nn.Parameter(torch.zeros(1, self.num_fusion_tokens, hidden_size))

        self.rgb_embedding = Embeddings(in_channels, hidden_size, patch_size=1)
        self.dsm_embedding = Embeddings(in_channels, hidden_size, patch_size=1)

        self.absorb_rgb = Encoder(num_abs_layers, AbsorptionBlock, hidden_size=hidden_size, num_heads=num_heads, mlp_dim=mlp_dim, dropout_rate=dropout_rate)
        self.absorb_dsm = Encoder(num_abs_layers, AbsorptionBlock, hidden_size=hidden_size, num_heads=num_heads, mlp_dim=mlp_dim, dropout_rate=dropout_rate)
        self.refinement = Encoder(num_ref_layers, LatentRefinementBlock, hidden_size=hidden_size, num_heads=num_heads, mlp_dim=mlp_dim, dropout_rate=dropout_rate)

        # 【修正点 1】: 修正动态权重生成器
        # (移除不正确的池化层，并使最终输出为2个权重)
        self.dynamic_weight_generator = nn.Sequential(
            LayerNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size // 4),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_size // 4, 2), # <-- 输出2个权重
            nn.Softmax(dim=-1)
        )

        self.to_feature_map = nn.Sequential(
            LayerNorm(hidden_size),
            Linear(hidden_size, out_channels),
        )

    def forward(self, x_rgb, x_dsm):
        B, C, H, W = x_rgb.shape
        x_rgb_tokens = self.rgb_embedding(x_rgb)
        x_dsm_tokens = self.dsm_embedding(x_dsm)

        fusion_tokens = self.fusion_tokens.expand(B, -1, -1)
        fusion_from_rgb = self.absorb_rgb(fusion_tokens, x_rgb_tokens)
        fusion_from_dsm = self.absorb_dsm(fusion_tokens, x_dsm_tokens)
        refined_tokens = self.refinement(fusion_from_rgb + fusion_from_dsm)

        # 【修正点 2】: 修正生成动态权重的过程
        # (显式地在token序列维度上进行平均池化)
        pooled_refined_tokens = torch.mean(refined_tokens, dim=1)  # Shape: (B, hidden_size)
        weights = self.dynamic_weight_generator(pooled_refined_tokens) # Shape: (B, 2)

        # 【修正点 3】: 修正最终的加权融合逻辑
        # (只融合原始模态，不再添加refined_tokens)
        w_rgb, w_dsm = weights.chunk(2, dim=-1)
        w_rgb = w_rgb.unsqueeze(-1)  # Shape: (B, 1, 1) for broadcasting
        w_dsm = w_dsm.unsqueeze(-1)  # Shape: (B, 1, 1) for broadcasting

        final_tokens = w_rgb * x_rgb_tokens + w_dsm * x_dsm_tokens

        # 转换回2D特征图 (无变动)
        output_feat = self.to_feature_map(final_tokens)
        output_feat = output_feat.permute(0, 2, 1).contiguous()
        output_feat = output_feat.view(B, -1, H, W)

        return output_feat


# 解码器和分割头无变动
class DecoderBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.scale_factor = 2
        self.conv_upsample = nn.Conv2d(in_channels, out_channels * self.scale_factor ** 2, kernel_size=1, bias=False)
        self.pixel_shuffle = nn.PixelShuffle(self.scale_factor)
        self.skip_adjust = nn.Conv2d(skip_channels, out_channels, kernel_size=1, bias=False) if skip_channels > 0 and skip_channels != out_channels else nn.Identity()
        conv_block_in_ch = out_channels * 2 if skip_channels > 0 else out_channels
        self.conv_block = nn.Sequential(
            nn.Conv2d(conv_block_in_ch, out_channels, 3, padding=1, bias=False), nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False), nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True)
        )
    def forward(self, x, skip):
        x_upsampled = self.pixel_shuffle(self.conv_upsample(x));
        if skip is not None:
            if skip.shape[2:] != x_upsampled.shape[2:]: skip = F.interpolate(skip, size=x_upsampled.shape[2:], mode='bilinear', align_corners=False)
            x_fused = torch.cat([x_upsampled, self.skip_adjust(skip)], dim=1)
        else: x_fused = x_upsampled
        return self.conv_block(x_fused)

class SegmentationHead(nn.Module):
    def __init__(self, in_channels, mid_channels, out_channels, upsample_factor=1):
        super().__init__()
        self.upsample = nn.Upsample(scale_factor=upsample_factor, mode='bilinear', align_corners=False)
        self.conv_block = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, 3, padding=1, bias=False), nn.BatchNorm2d(mid_channels), nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, mid_channels, 3, padding=1, bias=False), nn.BatchNorm2d(mid_channels), nn.ReLU(inplace=True)
        )
        self.final_conv = nn.Conv2d(mid_channels, out_channels, kernel_size=1)
    def forward(self, x):
        return self.final_conv(self.upsample(self.conv_block(x)))


# =================================================================================
#            Experiment 3 Model (HDFNet_Exp3_with_Transformer)
# =================================================================================

class HDFNet(nn.Module):
    """
    实验三: 验证Transformer动态瓶颈融合策略 (Ablation on LatentDynamicFusion)
    (已修正)
    """
    def __init__(self, num_classes, pretrained=True, input_image_size=512):
        super().__init__()
        self.num_classes = num_classes
        self.input_image_size = input_image_size

        _ch_stem, _ch_l1, _ch_l2, _ch_l3, _ch_l4 = 64, 256, 512, 1024, 2048

        # --- 编码器 (无变动) ---
        res_rgb = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None)
        self.enc_rgb_stem = nn.Sequential(res_rgb.conv1, res_rgb.bn1, res_rgb.relu, res_rgb.maxpool)
        self.enc_rgb_layer1, self.enc_rgb_layer2, self.enc_rgb_layer3 = res_rgb.layer1, res_rgb.layer2, res_rgb.layer3

        self.dsm_conv1_custom = nn.Conv2d(1, _ch_stem, 7, 2, 3, bias=False)
        res_dsm_base = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None)
        self.enc_dsm_stem = nn.Sequential(self.dsm_conv1_custom, res_dsm_base.bn1, res_dsm_base.relu, res_dsm_base.maxpool)
        self.enc_dsm_layer1, self.enc_dsm_layer2, self.enc_dsm_layer3 = res_dsm_base.layer1, res_dsm_base.layer2, res_dsm_base.layer3

        # --- Transformer瓶颈 (使用修正后的模块) ---
        self.transformer_bottleneck = LatentDynamicFusion(
            in_channels=_ch_l3, out_channels=_ch_l4, num_fusion_tokens=256,
            hidden_size=512, num_heads=8, num_abs_layers=2, num_ref_layers=2,
            mlp_dim=2048, dropout_rate=0.1
        )

        # --- 解码器与分割头 (无变动) ---
        self.decoder4 = DecoderBlock(_ch_l4, _ch_l3, 512)
        self.decoder3 = DecoderBlock(512, _ch_l2, 256)
        self.decoder2 = DecoderBlock(256, _ch_l1, 128)
        self.decoder1 = DecoderBlock(128, _ch_stem, 64)

        self.segmentation_head = SegmentationHead(
            in_channels=64, mid_channels=32, out_channels=num_classes, upsample_factor=1
        )

    def forward(self, x_rgb, x_dsm_original):
        r_s0 = self.enc_rgb_stem(x_rgb)
        d_s0 = self.enc_dsm_stem(x_dsm_original)
        r1 = self.enc_rgb_layer1(r_s0); d1 = self.enc_dsm_layer1(d_s0)
        r2 = self.enc_rgb_layer2(r1); d2 = self.enc_dsm_layer2(d1)
        r3 = self.enc_rgb_layer3(r2); d3 = self.enc_dsm_layer3(d2)

        # 简单融合用于跳跃连接
        fused_stem_for_skip = r_s0 + d_s0
        fused1_for_skip = r1 + d1
        fused2_for_skip = r2 + d2
        fused3_for_skip = r3 + d3

        # Transformer进行瓶颈融合
        bottleneck_fused = self.transformer_bottleneck(r3, d3)

        # 解码
        dec_out4 = self.decoder4(bottleneck_fused, fused3_for_skip)
        dec_out3 = self.decoder3(dec_out4, fused2_for_skip)
        dec_out2 = self.decoder2(dec_out3, fused1_for_skip)
        dec_out1 = self.decoder1(dec_out2, fused_stem_for_skip)
        logits = self.segmentation_head(dec_out1)

        return logits


# 主函数 (现在可以成功运行)
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用的设备: {device}")

    num_classes = 6; batch_size = 1; input_size = 512
    print(f"模型参数: num_classes={num_classes}, input_size={input_size}, batch_size={batch_size}")
    print("正在测试模型: HDFNet_Exp3_with_Transformer (实验三 - 已修正)")
    print("融合策略: 编码器使用简单融合(逐元素相加)，瓶颈处使用修正后的Transformer动态融合")

    model = HDFNet(num_classes=num_classes, pretrained=False, input_image_size=input_size)
    model = model.to(device)

    x_rgb = torch.randn(batch_size, 3, input_size, input_size).to(device)
    x_dsm = torch.randn(batch_size, 1, input_size, input_size).to(device)
    print(f"输入 RGB 形状: {x_rgb.shape}, 输入 DSM 形状: {x_dsm.shape}")

    try:
        model.eval()
        flops, params = profile(model, inputs=(x_rgb, x_dsm), verbose=False)
        flops, params = clever_format([flops, params], "%.3f")
        print(f"FLOPs: {flops}, 参数量: {params}")

        for m in model.modules():
            if hasattr(m, '_forward_hooks') and m._forward_hooks: m._forward_hooks.clear()

        with torch.no_grad():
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
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - [%(filename)s:%(lineno)d] - %(message)s')
    main()

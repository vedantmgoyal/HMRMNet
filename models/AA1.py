import torch
import torch.nn as nn
import torch.nn.functional as F
from models.res2net import res2net
from mamba_ssm import Mamba
from ptflops import get_model_complexity_info
from thop import profile

class ConvModule(nn.Module):
    """标准卷积封装"""

    def __init__(self, in_channels, out_channels, kernel_size=1, padding=0, norm_layer=nn.BatchNorm2d,
                 act_layer=nn.ReLU):
        super(ConvModule, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=1, padding=padding, bias=False)
        self.bn = norm_layer(out_channels)
        self.act = act_layer(inplace=True) if act_layer else nn.Identity()

    def forward(self, x): return self.act(self.bn(self.conv(x)))


class uc(nn.Module):
    """FPN 上采样"""

    def __init__(self, in_channels):
        super(uc, self).__init__()
        self.uc = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(in_channels, in_channels // 2, 1, 1, 0)
        )

    def forward(self, x): return self.uc(x)


# ==========================================
# 1. 局部分支: Local CNN Branch (GDBM 的精简版)
# ==========================================
class LocalCNNBranch(nn.Module):
    """
    负责提取高频细节、边缘和纹理。
    结构: 3x3 Conv -> DW-Conv (增大一点感受野) -> 1x1 Conv
    """

    def __init__(self, in_dim, out_dim):
        super(LocalCNNBranch, self).__init__()
        self.conv1 = ConvModule(in_dim, out_dim, 3, 1)  # 局部特征
        self.dw_conv = nn.Conv2d(out_dim, out_dim, 3, 1, 1, groups=out_dim, bias=False)
        self.norm = nn.BatchNorm2d(out_dim)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv1(x)
        x = self.act(self.norm(self.dw_conv(x) + x))  # Residual inside local branch
        return x


# ==========================================
# 2. 全局分支: SS2D Mamba Branch (你目前的方案)
# ==========================================
class GlobalMambaBranch(nn.Module):
    """
    负责提取全局语义、长距离依赖。
    使用 4 方向 SS2D 扫描。
    """

    def __init__(self, dim):
        super(GlobalMambaBranch, self).__init__()
        if Mamba is not None:
            self.mamba = Mamba(d_model=dim, d_state=16, d_conv=4, expand=2)
            self.proj_norm = nn.LayerNorm(dim)
        else:
            self.mamba = nn.Identity()

    def forward(self, x):
        # Input: [B, C, H, W]
        if Mamba is None: return x

        B, C, H, W = x.shape
        x_flat = x.flatten(2).transpose(1, 2)
        x_norm = self.proj_norm(x_flat)

        # SS2D Strategy (Batch Merging)
        xs_1 = x_norm
        xs_2 = torch.flip(x_norm, dims=[1])
        xs_3 = x.transpose(2, 3).flatten(2).transpose(1, 2)
        xs_3 = self.proj_norm(xs_3)
        xs_4 = torch.flip(xs_3, dims=[1])

        xs_combined = torch.cat([xs_1, xs_2, xs_3, xs_4], dim=0)
        out_combined = self.mamba(xs_combined)
        out_1, out_2, out_3, out_4 = torch.split(out_combined, B, dim=0)

        out_1 = out_1.transpose(1, 2).view(B, C, H, W)
        out_2 = torch.flip(out_2, dims=[1]).transpose(1, 2).view(B, C, H, W)
        out_3 = out_3.transpose(1, 2).view(B, C, W, H).transpose(2, 3)
        out_4 = torch.flip(out_4, dims=[1]).transpose(1, 2).view(B, C, W, H).transpose(2, 3)

        return out_1 + out_2 + out_3 + out_4


# ==========================================
# 3. 核心融合模块: LGP-Fusion (Local-Global Parallel)
# ==========================================
class LGPFusion(nn.Module):
    def __init__(self, in_dim, out_dim):
        super(LGPFusion, self).__init__()

        # --- Pre-processing (Gate Mechanism from GDBM) ---
        self.rgb_conv = ConvModule(in_dim, out_dim, 3, 1)
        self.dsm_conv = ConvModule(in_dim, out_dim, 3, 1)
        self.dsm_gate = nn.Sequential(nn.Conv2d(in_dim, 1, 3, 1, 1), nn.Sigmoid())

        # --- Fusion Reduction ---
        self.fusion_reduce = ConvModule(out_dim * 2, out_dim, 1, 0)

        # --- PARALLEL BRANCHES ---
        # 1. Local Branch (CNN) - 保底精度
        self.local_branch = LocalCNNBranch(out_dim, out_dim)

        # 2. Global Branch (SS2D Mamba) - 拔高上限
        self.global_branch = GlobalMambaBranch(out_dim)

        # --- Aggregation ---
        # 使用 1x1 卷积来学习如何组合局部和全局特征
        self.aggregate = nn.Sequential(
            nn.Conv2d(out_dim, out_dim, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_dim),
            nn.SiLU(inplace=True)  # SiLU works well with Mamba
        )

        # Optional: Learnable scaling factors
        self.alpha = nn.Parameter(torch.ones(1) * 0.5)
        self.beta = nn.Parameter(torch.ones(1) * 0.5)

    def forward(self, rgb, dsm):
        # 1. Gate & Fuse Input
        x_rgb = self.rgb_conv(rgb)
        x_dsm = self.dsm_conv(dsm) * self.dsm_gate(dsm)
        x = self.fusion_reduce(torch.cat([x_rgb, x_dsm], dim=1))

        # 2. Parallel Processing
        x_local = self.local_branch(x)  # [B, C, H, W] - 细节
        x_global = self.global_branch(x)  # [B, C, H, W] - 全局

        # 3. Aggregation (Summation with learnable weights)
        # 这样模型可以自己决定是多看局部还是多看全局
        out = (self.alpha * x_local) + (self.beta * x_global)

        return self.aggregate(out) + x  # Residual connection


# ==========================================
# 4. 解码器与主模型
# ==========================================
class IntegratedStarBlock(nn.Module):
    """
    [高度集成模块] - 修正版
    将 Local CNN + Global Strip Pooling + Spatial Attention 融合在一个类中。
    """

    def __init__(self, dim, k=7):
        super().__init__()
        # 1. 局部路径 (Local Path): 大核深度卷积
        self.local_dw = nn.Conv2d(dim, dim, k, padding=k // 2, groups=dim, bias=False)
        self.local_norm = nn.BatchNorm2d(dim)

        # 2. 全局路径 (Global Path): 条纹池化 (Strip Pooling) 的组件
        # 这里的逻辑是: 两个分支分别压缩H和W，然后广播回来
        self.strip_conv1 = nn.Conv2d(dim, dim // 2, 1, bias=False)  # 输出通道减半
        self.strip_conv2 = nn.Conv2d(dim, dim // 2, 1, bias=False)  # 输出通道减半

        # --- [修正点在此] ---
        # 输入必须是 dim // 2 (因为上面减半了)，输出恢复为 dim 以便和局部特征相加
        self.strip_conv_out = nn.Conv2d(dim // 2, dim, 1, bias=False)

        # 3. 细化路径 (Refine Path): 空间注意力 (Spatial Attention) 的组件
        self.sa_conv = nn.Conv2d(2, 1, 7, padding=3, bias=False)

        # 4. 通用组件
        self.act = nn.ReLU6(True)
        self.proj = nn.Linear(dim, dim)  # 通道混合

    def forward(self, x):
        identity = x
        B, C, H, W = x.shape

        # --- A. 局部特征提取 (Local) ---
        x_local = self.local_norm(self.local_dw(x))

        # --- B. 全局条纹池化 (Strip Pooling) ---
        # 1. 水平池化 (1, W) -> 扩充 -> 插值回原图
        x_h = F.adaptive_avg_pool2d(x, (1, None))
        x_h = self.strip_conv1(x_h)
        x_h = F.interpolate(x_h, (H, W), mode='bilinear', align_corners=True)

        # 2. 垂直池化 (H, 1) -> 扩充 -> 插值回原图
        x_v = F.adaptive_avg_pool2d(x, (None, 1))
        x_v = self.strip_conv2(x_v)
        x_v = F.interpolate(x_v, (H, W), mode='bilinear', align_corners=True)

        # 3. 融合
        # 此时 x_h + x_v 的通道数是 dim // 2，strip_conv_out 将其升维回 dim
        x_global = self.strip_conv_out(x_h + x_v)

        # --- C. 初始特征融合 ---
        x_feat = self.act(x_local + x_global)

        # --- D. 空间注意力细化 (Spatial Attention) ---
        avg_out = torch.mean(x_feat, dim=1, keepdim=True)
        max_out, _ = torch.max(x_feat, dim=1, keepdim=True)
        sa_map = torch.sigmoid(self.sa_conv(torch.cat([avg_out, max_out], dim=1)))

        out = (x_feat * sa_map) * x

        # --- E. 投影输出 ---
        out = self.proj(out.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)

        return out + identity


class StarStripDecoder(nn.Module):
    """
    主解码器类：结构扁平化，流程清晰。
    """

    def __init__(self, in_channels_list, out_channels=128, num_classes=6):
        super().__init__()
        c1, c2, c3, c4 = in_channels_list

        # 1. 通道统一层 (MLP)
        self.linear_c4 = ConvModule(c4, out_channels, 1)
        self.linear_c3 = ConvModule(c3, out_channels, 1)
        self.linear_c2 = ConvModule(c2, out_channels, 1)
        self.linear_c1 = ConvModule(c1, out_channels, 1)

        # 2. 融合降维
        self.fusion = ConvModule(out_channels * 4, out_channels * 2, 1)

        # 3. 核心集成模块 (Star-Strip-Spatial)
        self.block = IntegratedStarBlock(out_channels * 2, k=7)

        # 4. 预测头 (Refine Head)
        self.dropout = nn.Dropout(0.1)
        self.head = nn.Sequential(
            nn.Conv2d(out_channels * 2, out_channels, 3, 1, 1, bias=False),  # 3x3 平滑
            nn.BatchNorm2d(out_channels),
            nn.ReLU(True),
            nn.Conv2d(out_channels, num_classes, 1)
        )

    def forward(self, inputs):
        c1, c2, c3, c4 = inputs

        # 1. 调整通道
        _c4, _c3, _c2, _c1 = self.linear_c4(c4), self.linear_c3(c3), self.linear_c2(c2), self.linear_c1(c1)

        # 2. 统一尺寸 (全部上采样到 C1 的 1/4 尺寸)
        size = _c1.shape[2:]
        _c4 = F.interpolate(_c4, size=size, mode='bilinear', align_corners=True)
        _c3 = F.interpolate(_c3, size=size, mode='bilinear', align_corners=True)
        _c2 = F.interpolate(_c2, size=size, mode='bilinear', align_corners=True)

        # 3. 拼接与融合
        x = self.fusion(torch.cat([_c4, _c3, _c2, _c1], dim=1))

        # 4. 核心增强 (Local + Global + Attention)
        x = self.block(x)

        # 5. 输出预测
        return self.head(self.dropout(x))


class HDFNet(nn.Module):
    def __init__(self, num_classes=6, in_ch=3, d_ch=1, ind=50):
        super(HDFNet, self).__init__()
        # Backbone
        self.layer_rgb = res2net(ind)
        self.layer_dsm = res2net(ind)
        self.trans = nn.Conv2d(d_ch, 3, 1, 1)

        # Intra-FPN
        self.rgb2_conv = nn.Conv2d(256, 64, 1, 1, 0);
        self.dsm2_conv = nn.Conv2d(256, 64, 1, 1, 0)
        self.UC_R_2048 = uc(2048);
        self.UC_R_1024 = uc(1024);
        self.UC_R_512 = uc(512)
        self.UC_D_2048 = uc(2048);
        self.UC_D_1024 = uc(1024);
        self.UC_D_512 = uc(512)

        # Fusion: Use New LGPFusion
        self.fu_1 = LGPFusion(64, 32)
        self.fu_2 = LGPFusion(256, 128)
        self.fu_3 = LGPFusion(512, 256)
        self.fu_4 = LGPFusion(1024, 512)

        # Decoder
        self.decoder = StarStripDecoder([32, 128, 256, 512], 128, num_classes)
        self.up4 = nn.Upsample(scale_factor=4, mode='bilinear', align_corners=True)

    def forward(self, rgb, dsm):
        rgb_1, rgb_2, rgb_3, rgb_4, rgb_5 = self.layer_rgb(rgb)
        dsm_1, dsm_2, dsm_3, dsm_4, dsm_5 = self.layer_dsm(self.trans(dsm))

        rgb_12 = rgb_1 + self.rgb2_conv(rgb_2)
        rgb_23 = rgb_2 + self.UC_R_512(rgb_3)
        rgb_34 = rgb_3 + self.UC_R_1024(rgb_4)
        rgb_45 = rgb_4 + self.UC_R_2048(rgb_5)

        dsm_12 = dsm_1 + self.dsm2_conv(dsm_2)
        dsm_23 = dsm_2 + self.UC_D_512(dsm_3)
        dsm_34 = dsm_3 + self.UC_D_1024(dsm_4)
        dsm_45 = dsm_4 + self.UC_D_2048(dsm_5)

        fu_4 = self.fu_4(rgb_45, dsm_45)
        fu_3 = self.fu_3(rgb_34, dsm_34)
        fu_2 = self.fu_2(rgb_23, dsm_23)
        fu_1 = self.fu_1(rgb_12, dsm_12)

        return self.up4(self.decoder([fu_1, fu_2, fu_3, fu_4]))


# ==========================================
# 5. 测试代码
# ==========================================
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"当前运行设备: {device}")

    # 实例化
    model = HDFNet(num_classes=6, in_ch=3, d_ch=1).to(device)
    model.eval()

    # 模拟数据
    x_rgb = torch.randn(1, 3, 512, 512).to(device)
    x_dsm = torch.randn(1, 1, 512, 512).to(device)

    print(">> 正在执行 Forward Pass 测试 (SS2D Mode)...")
    with torch.no_grad():
        out = model(x_rgb, x_dsm)

    print(f"输入尺寸: RGB {x_rgb.shape}")
    print(f"输出尺寸: {out.shape}")

    # 算力分析
    if profile:
        print("\n>> 正在计算 FLOPs...")
        try:
            flops, params = profile(model, inputs=(x_rgb, x_dsm), verbose=False)
            print(f"----------------------------------------")
            print(f"总参数量 (Params): {params / 1e6:.2f} M")
            print(f"计算量 (FLOPs) : {flops / 1e9:.2f} G")
            print(f"----------------------------------------")
        except Exception as e:
            print(f"FLOPs 分析跳过: {e}")


if __name__ == "__main__":
    main()

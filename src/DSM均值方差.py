import os
import numpy as np
from PIL import Image


def calculate_mean_std_dsm(image_folder):
    # 获取文件夹中的所有 .tif 图像文件
    image_files = [f for f in os.listdir(image_folder) if f.endswith('.tif')]
    print(f"找到的图像数量: {len(image_files)}")

    if len(image_files) == 0:
        raise ValueError("指定文件夹中未找到任何 .tif 图像！")

    # 初始化变量
    pixel_sum = np.zeros(1)  # 单通道的像素和
    pixel_sum_sq = np.zeros(1)  # 单通道的像素平方和
    num_pixels = 0  # 总像素数

    for image_file in image_files:
        image_path = os.path.join(image_folder, image_file)
        # 打开图像并转换为灰度模式
        image = Image.open(image_path).convert('L')
        # 将图像转换为 NumPy 数组并归一化到 [0, 1]
        image_np = np.array(image).astype(np.float32) / 255.0
        # 调整形状以便统一处理
        image_np = image_np[..., np.newaxis]
        print(f"正在处理 {image_file}, 形状: {image_np.shape}")
        # 累加像素和
        pixel_sum += np.sum(image_np, axis=(0, 1))
        # 累加像素平方和
        pixel_sum_sq += np.sum(image_np ** 2, axis=(0, 1))
        # 累加像素数
        num_pixels += image_np.shape[0] * image_np.shape[1]

    if num_pixels == 0:
        raise ValueError("所有图像的像素数为零！")

    # 计算 mean
    mean = pixel_sum / num_pixels
    # 计算 std
    std = np.sqrt(pixel_sum_sq / num_pixels - mean ** 2)
    return mean, std


# 指定 DSM 文件夹路径
dsm_folder = '/home/pc/dataset/DSM'  # 请替换为您实际的 DSM 文件夹路径
# 计算 mean 和 std
mean, std = calculate_mean_std_dsm(dsm_folder)
print(f'DSM Mean: {mean}')
print(f'DSM Std: {std}')

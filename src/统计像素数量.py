import os
import numpy as np
from PIL import Image
from collections import defaultdict
import time

# 定义你提供的颜色映射 RGB -> 类别索引
color_map = {
    (255, 0, 0): 0,     # 红色 -> 类别 0
    (255, 255, 255): 1, # 白色 -> 类别 1
    (0, 0, 255): 2,     # 蓝色 -> 类别 2
    (0, 255, 255): 3,   # 青色 -> 类别 3
    (0, 255, 0): 4,     # 绿色 -> 类别 4
    (255, 255, 0): 5    # 黄色 -> 类别 5
}

# 标准 Vaihingen 类别名称 (按索引 0-5 对应)
STANDARD_VAIHINGEN_CLASS_NAMES = {
    0: 'Clutter',
    1: 'Impervious',
    2: 'Building',
    3: 'Vegetation',
    4: 'Tree',
    5: 'Car'
}

# 反向映射：类别索引 -> 标准类别名称
class_index_to_name = STANDARD_VAIHINGEN_CLASS_NAMES

# 将 RGB tuple 映射为单个整数 (使用 64位整数以防溢出)
def rgb_to_int(rgb_tuple):
    """Converts an RGB tuple to a single integer."""
    return int(rgb_tuple[0]) * (256**2) + int(rgb_tuple[1]) * 256 + int(rgb_tuple[2])

# 将整数映射回 RGB tuple
def int_to_rgb(rgb_int):
    """Converts a single integer back to an RGB tuple."""
    r = (rgb_int >> 16) & 255
    g = (rgb_int >> 8) & 255
    b = rgb_int & 255
    return (r, g, b)

# 将 color_map 转换为整数映射
int_color_map = {rgb_to_int(rgb): index for rgb, index in color_map.items()}


def count_pixels_in_split_rgb_optimized(split_path, int_color_map, int_to_rgb_func):
    """
    统计指定路径下所有 RGB 真值图中各类别像素的数量 (优化版)。

    Args:
        split_path (str): 包含真值图图像文件的目录路径。
        int_color_map (dict): RGB 整数值到类别索引的映射字典。
        int_to_rgb_func (function): 用于将整数映射回 RGB tuple 的函数。

    Returns:
        tuple: (各类别像素总数的字典 {类别索引: 数量}, 未知颜色及其数量的字典 {RGB tuple: 数量})。
    """
    print(f"--- 开始统计数据集分割: {split_path} ---")

    if not os.path.isdir(split_path):
        print(f"错误: 路径不存在或不是一个目录: {split_path}")
        print(f"--- 统计数据集分割 {split_path} 结束 (失败) ---")
        return defaultdict(int), defaultdict(int)

    print(f"正在列出目录 {split_path} 中的文件...")
    try:
        # 查找支持的图片文件，并确保文件名匹配是小写
        image_files = [f for f in os.listdir(split_path) if f.lower().endswith(('.png', '.tif', '.tiff', '.jpg', '.jpeg'))]
        print(f"成功找到 {len(image_files)} 个图片文件。")
    except Exception as e:
        print(f"列出目录 {split_path} 时出错: {e}")
        print(f"--- 统计数据集分割 {split_path} 结束 (失败) ---")
        return defaultdict(int), defaultdict(int)

    if not image_files:
        print(f"警告: 在路径 {split_path} 中没有找到支持的图片文件。请检查路径和文件格式。")
        print(f"--- 统计数据集分割 {split_path} 结束 ---")
        return defaultdict(int), defaultdict(int)

    # 使用 defaultdict 方便地处理未知类别
    total_counts = defaultdict(int)
    unknown_color_counts = defaultdict(int) # 统计未识别的 RGB 颜色及其数量

    print(f"开始逐个处理 {len(image_files)} 张图片 (优化模式)...")
    start_time = time.time()

    for i, filename in enumerate(image_files):
        filepath = os.path.join(split_path, filename)

        # 每处理一定数量图片打印一次进度
        if (i + 1) % 50 == 0: # 将进度打印频率调高，例如每处理 50 张就打印
             elapsed_time = time.time() - start_time
             print(f"  已处理 {i + 1}/{len(image_files)} 张图片. 耗时: {elapsed_time:.2f} 秒. 正在处理文件: {filename}")
        elif i == 0: # 特别打印第一张图片的处理信息
             print(f"  [{i + 1}/{len(image_files)}] 正在处理第一个文件: {filename}")


        try:
            # 使用 Pillow 读取图片，确保是 RGB 格式
            img = Image.open(filepath).convert('RGB')
            img_array = np.array(img) # shape will be (height, width, 3)

            if img_array.shape[-1] != 3:
                 print(f"警告: 文件 {filepath} 不是 RGB 格式 ({img_array.shape}), 跳过。")
                 continue

            # 优化核心：将 RGB 数组转换为整数数组，然后统计
            # 将 img_array reshape 成 (N, 3)，N = height * width
            img_flat = img_array.reshape(-1, 3) # Shape (N, 3)

            # 将 (N, 3) 的 RGB 数组转换为 (N,) 的整数数组
            # 使用 np.dot 或直接乘法+加法进行向量化计算
            # astype(np.int64) 确保结果不会溢出
            pixel_ints = img_flat[:, 0].astype(np.int64) * (256**2) + \
                         img_flat[:, 1].astype(np.int64) * 256 + \
                         img_flat[:, 2].astype(np.int64)

            # 使用 np.unique 快速统计每个整数值的数量
            unique_ints, counts = np.unique(pixel_ints, return_counts=True)

            # 根据统计结果更新总计数
            for pixel_int, count in zip(unique_ints, counts):
                if pixel_int in int_color_map:
                    class_index = int_color_map[pixel_int]
                    total_counts[class_index] += count
                else:
                    # 未知颜色，将其整数值转换回 RGB tuple 进行统计
                    unknown_rgb = int_to_rgb_func(pixel_int)
                    unknown_color_counts[unknown_rgb] += count


        except Exception as e:
            print(f"\n!!! 处理文件 {filepath} 时发生错误: {e}")
            print(f"!!! 文件 {filename} 处理失败，跳过.")
            continue # 继续处理下一张图片

    end_time = time.time()
    print(f"--- 完成统计数据集分割: {split_path} ---")
    print(f"总处理时间: {end_time - start_time:.2f} 秒")

    return total_counts, unknown_color_counts

def print_pixel_counts_rgb(counts, unknown_counts, index_to_name, split_name):
    """
    打印 RGB 像素统计结果。
    """
    print(f"\n--- {split_name} 数据集像素统计结果 ---")
    if not counts and not unknown_counts:
        print("没有统计到像素数据。")
        return

    # total_pixels = sum(counts.values()) + sum(unknown_counts.values()) # 重新计算总像素数，更保险
    # 在 optimized 函数中已经计算过，这里可以使用 unknown_counts 来确定总数
    total_pixels = sum(counts.values()) + sum(unknown_counts.values())
    print(f"总像素数: {total_pixels}")
    if total_pixels == 0:
        print("总像素数为0，无法计算比例。")
        return

    # 打印已知类别
    if counts:
        print("\n已知类别像素分布:")
        # 按类别索引排序输出
        sorted_class_indices = sorted(counts.keys())
        for class_index in sorted_class_indices:
            count = counts[class_index]
            # 如果该类别有像素，才打印
            if count > 0:
                class_name = index_to_name.get(class_index, f"类别 {class_index}")
                percentage = (count / total_pixels) * 100 if total_pixels > 0 else 0
                print(f"  - {class_name} (索引 {class_index}): {count} 像素 ({percentage:.2f}%)")
            else:
                 # 如果某个已知类别在当前分割中没有像素，也打印一下
                 class_name = index_to_name.get(class_index, f"类别 {class_index}")
                 print(f"  - {class_name} (索引 {class_index}): 0 像素 (0.00%)")


    # 打印未知颜色统计
    if unknown_counts:
        print("\n未知/忽略类别像素分布 (未在 color_map 中的颜色):")
        # 按数量排序，方便查看主要的未知颜色
        sorted_unknown_colors = sorted(unknown_counts.items(), key=lambda item: item[1], reverse=True)
        unknown_total = sum(unknown_counts.values())
        unknown_percentage = (unknown_total / total_pixels) * 100 if total_pixels > 0 else 0
        print(f"  - 总未知/忽略像素数: {unknown_total} 像素 ({unknown_percentage:.2f}%)")
        # 打印前N个最常见的未知颜色 (例如前10个)
        print("  前 10 个最常见的未知颜色:")
        # 确保列表有至少10个元素再切片
        num_to_print = min(10, len(sorted_unknown_colors))
        for color, count in sorted_unknown_colors[:num_to_print]:
             percentage = (count / total_pixels) * 100 if total_pixels > 0 else 0
             print(f"    - 颜色 {color}: {count} 像素 ({percentage:.2f}%)")
        if len(sorted_unknown_colors) > 10:
             print("    ...")


    print("-" * 20)


# ============================================================================
# TODO: 请修改以下路径为你的数据集真值图实际存放路径
# 请确保这些路径是正确的，并且包含你的 RGB 真值图文件。
# **重要提示: 这里应该填写你训练模型时实际使用的**
# **裁剪后的小图真值图所在的目录，而不是原始大图目录！**
# 例如，如果你的裁剪数据集结构类似：
# your_dataset_root/
# ├── train_patches/
# │   └── Label/
# │       ├── patch1_gt.png
# │       ├── patch2_gt.png
# │       ...
# ├── val_patches/
# │   └── Label/
# │       ├── patchA_gt.png
# │       ├── patchB_gt.png
# │       ...
# └── test_patches/
#     └── Label/
#         ├── patchX_gt.png
#         ├── patchY_gt.png
#         ...
# 则你需要将下面的路径修改为 train_patches/Label, val_patches/Label, test_patches/Label 对应的实际路径。
# ============================================================================

# 请修改为你实际的训练集裁剪小图真值图路径
# train_gt_path = '/home/pc/桌面/YL/vew/data/vaihingen/train/Label' # <-- 这是原始大图路径，请修改为小图路径
# val_gt_path = '/home/pc/桌面/YL/vew/data/vaihingen/val/Label'   # <-- 这是原始大图路径，请修改为小图路径
# test_gt_path = '/home/pc/桌面/YL/vew/data/vaihingen/test/Label' # <-- 这是原始大图路径，请修改为小图路径

# 以下是示例的小图路径，请根据你的实际文件结构进行修改
train_gt_path = '/home/pc/桌面/YL/pew/data/potsdam/train/Label'
# 请修改为你实际的验证集真值图路径
val_gt_path = '/home/pc/桌面/YL/pew/data/potsdam/val/Label'
# 请修改为你实际的测试集真值图路径
test_gt_path = '/home/pc/桌面/YL/pew/data/potsdam/test/Label'


if __name__ == "__main__":
    print("--- 像素统计脚本开始运行 (优化版) ---")

    # 统计训练集 (使用优化函数)
    train_counts, train_unknown_counts = count_pixels_in_split_rgb_optimized(train_gt_path, int_color_map, int_to_rgb)
    print_pixel_counts_rgb(train_counts, train_unknown_counts, class_index_to_name, "训练集")

    print("\n" + "="*30 + " 下一个分割 " + "="*30 + "\n") # 分隔符

    # 统计验证集 (使用优化函数)
    val_counts, val_unknown_counts = count_pixels_in_split_rgb_optimized(val_gt_path, int_color_map, int_to_rgb)
    print_pixel_counts_rgb(val_counts, val_unknown_counts, class_index_to_name, "验证集")

    print("\n" + "="*30 + " 下一个分割 " + "="*30 + "\n") # 分隔符

    # 统计测试集 (使用优化函数)
    test_counts, test_unknown_counts = count_pixels_in_split_rgb_optimized(test_gt_path, int_color_map, int_to_rgb)
    print_pixel_counts_rgb(test_counts, test_unknown_counts, class_index_to_name, "测试集")

    print("\n--- 像素统计脚本运行结束 ---")


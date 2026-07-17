import os
from PIL import Image
import numpy as np

def generate_palette_and_count(folder_path):
    """
    从文件夹中的所有 .tif 标签文件中生成一个颜色值的 palette 并统计每个类别的像素数量
    :param folder_path: 包含 .tif 文件的文件夹路径
    :return: 一个字典，键为颜色值 (R, G, B)，值为类别编号；一个字典，键为类别编号，值为像素数量
    """
    palette = {}  # 用于存储颜色值与类别编号的映射
    class_counts = {}  # 用于统计每个类别的像素数量
    current_class = 0  # 类别编号从 0 开始

    # 遍历文件夹中的所有 .tif 文件
    for filename in os.listdir(folder_path):
        if filename.endswith(".tif"):
            file_path = os.path.join(folder_path, filename)

            # 打开 .tif 文件
            try:
                img = Image.open(file_path).convert("RGB")  # 转换为 RGB 模式
                img_array = np.array(img)

                # 找到图像中的唯一颜色
                unique_colors = np.unique(img_array.reshape(-1, 3), axis=0)

                for color in unique_colors:
                    color_tuple = tuple(color)
                    # 如果颜色还未加入 palette，则分配一个类别编号
                    if color_tuple not in palette:
                        palette[color_tuple] = current_class
                        current_class += 1

                    # 统计像素数量
                    cls = palette[color_tuple]
                    pixel_count = np.sum(
                        (img_array[:, :, 0] == color[0]) &
                        (img_array[:, :, 1] == color[1]) &
                        (img_array[:, :, 2] == color[2])
                    )
                    class_counts[cls] = class_counts.get(cls, 0) + pixel_count

            except Exception as e:
                print(f"无法处理文件 {file_path}: {e}")
                continue

    return palette, class_counts


# 示例使用
folder_path = r"E:\VPYL\DFC2018\Label"  # 替换为你的 .tif 文件夹路径
palette, class_counts = generate_palette_and_count(folder_path)

# 打印生成的 palette
print("生成的 Palette:")
for color, cls in palette.items():
    print(f"类别 {cls}: 颜色 {color}")

# 打印每个类别的像素数量
print("\n各类别的像素数量：")
for cls, count in sorted(class_counts.items()):
    print(f"类别 {cls}: {count} 像素")

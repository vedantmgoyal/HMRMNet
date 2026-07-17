import os
import shutil
import random

def split_dataset(potsdam_folder, train_ratio=0.7, val_ratio=0.1, test_ratio=0.2):
    """
    将数据集按指定比例划分为训练集、验证集和测试集，并将文件移动到对应文件夹。
    :param potsdam_folder: Potsdam文件夹路径（包含RGB、Label、DSM文件夹）
    :param train_ratio: 训练集占比
    :param val_ratio: 验证集占比
    :param test_ratio: 测试集占比
    """
    # 设置RGB、Label、DSM文件夹路径
    rgb_folder = os.path.join(potsdam_folder, 'RGB')
    label_folder = os.path.join(potsdam_folder, 'Label')
    dsm_folder = os.path.join(potsdam_folder, 'DSM')

    # 获取文件夹中所有文件的列表
    rgb_files = [f for f in os.listdir(rgb_folder) if f.endswith('.tif')]
    label_files = [f for f in os.listdir(label_folder) if f.endswith('.tif')]
    dsm_files = [f for f in os.listdir(dsm_folder) if f.endswith('.tif')]

    # 确保RGB、Label和DSM文件数量一致
    assert len(rgb_files) == len(label_files) == len(dsm_files), "RGB, Label, and DSM files count must be the same."

    # 随机打乱文件列表
    combined_files = list(zip(rgb_files, label_files, dsm_files))
    random.shuffle(combined_files)

    # 计算分割点
    total_files = len(combined_files)
    train_end = int(train_ratio * total_files)
    val_end = int((train_ratio + val_ratio) * total_files)

    # 划分数据集
    train_files = combined_files[:train_end]
    val_files = combined_files[train_end:val_end]
    test_files = combined_files[val_end:]

    # 移动文件到相应的文件夹
    def move_files(file_list, target_folder):
        for rgb_file, label_file, dsm_file in file_list:
            # 构建源文件路径
            rgb_src = os.path.join(rgb_folder, rgb_file)
            label_src = os.path.join(label_folder, label_file)
            dsm_src = os.path.join(dsm_folder, dsm_file)

            # 构建目标文件夹路径
            target_rgb_folder = os.path.join(target_folder, 'RGB')
            target_label_folder = os.path.join(target_folder, 'Label')
            target_dsm_folder = os.path.join(target_folder, 'DSM')

            # 创建目标文件夹（如果不存在）
            os.makedirs(target_rgb_folder, exist_ok=True)
            os.makedirs(target_label_folder, exist_ok=True)
            os.makedirs(target_dsm_folder, exist_ok=True)

            # 构建目标文件路径
            rgb_dest = os.path.join(target_rgb_folder, rgb_file)
            label_dest = os.path.join(target_label_folder, label_file)
            dsm_dest = os.path.join(target_dsm_folder, dsm_file)

            # 移动文件
            shutil.copy(rgb_src, rgb_dest)
            shutil.copy(label_src, label_dest)
            shutil.copy(dsm_src, dsm_dest)

    # 为训练集、验证集、测试集创建相应的文件夹
    train_folder = os.path.join(potsdam_folder, 'train')
    val_folder = os.path.join(potsdam_folder, 'val')
    test_folder = os.path.join(potsdam_folder, 'test')

    # 移动文件
    move_files(train_files, train_folder)
    move_files(val_files, val_folder)
    move_files(test_files, test_folder)

    print(
        f"Dataset split completed: {len(train_files)} training, {len(val_files)} validation, {len(test_files)} testing.")


# 执行数据集划分
if __name__ == '__main__':
    potsdam_folder = r"/home/pc/桌面/YL/vew/data/vaihingen1"  # Potsdam文件夹路径

    # 调用函数进行数据集划分
    split_dataset(potsdam_folder)

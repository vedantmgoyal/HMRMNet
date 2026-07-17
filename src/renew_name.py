# import os
#
# # 文件夹路径
# folder_path = 'F:/data_process/potsdam/DSM_1'
#
# # 获取文件夹内所有文件
# for filename in os.listdir(folder_path):
#     # 检查文件名是否符合格式
#     if filename.startswith("dsm_potsdam_") and filename.endswith(""):
#         # 提取数字部分并重命名
#         parts = filename.split('_')
#         new_name = f"{parts[2]}_{parts[3].replace('.tif', '')}.tif"
#
#         # 构造完整路径
#         old_file = os.path.join(folder_path, filename)
#         new_file = os.path.join(folder_path, new_name)
#
#         # 重命名文件
#         os.rename(old_file, new_file)
#         print(f'Renamed {filename} to {new_name}')
#
import os

# 替换成你文件夹的路径
folder_path = 'F:/data_process/potsdam/DSM_1'

# 遍历文件夹中的所有文件
for filename in os.listdir(folder_path):
    if filename.endswith('.tif'):  # 仅处理以 .tif 结尾的文件
        # 分割文件名
        parts = filename.split('_')

        # 确保文件名符合预期格式
        if len(parts) == 2:
            # 去掉数字前面的零
            new_name = f"{int(parts[0])}_{parts[1]}"  # 将第一个部分转换为整数，去掉前导零

            # 获取旧文件和新文件的完整路径
            old_file = os.path.join(folder_path, filename)
            new_file = os.path.join(folder_path, new_name)

            # 重命名文件
            os.rename(old_file, new_file)
            print(f'已将 {filename} 重命名为 {new_name}.tif')


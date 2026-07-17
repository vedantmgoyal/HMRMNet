import os
from PIL import Image

# 配置参数
root_dir = r'/home/pc/桌面/YL/vew/data/potsdam'
crop_dir = os.path.join(root_dir, 'crop')
modalities = ['RGB', 'DSM', 'Label']
subsets = ['train', 'val', 'test']
# subsets = ['train', 'test']
# subsets = ['train', 'val']
# subsets = ['test']
crop_size = 512
stride = 512

# 统一tif格式配置
format_settings = {
    'RGB': {'ext': '.tif', 'format': 'TIFF', 'params': {'compression': 'tiff_deflate'}},
    'DSM': {'ext': '.tif', 'format': 'TIFF', 'params': {'compression': 'tiff_deflate'}},
    'Label': {'ext': '.tif', 'format': 'TIFF', 'params': {'compression': 'tiff_deflate'}}
}

for subset in subsets:
    print(f"Processing subset: {subset}")

    src_dirs = {
        mod: os.path.join(root_dir, subset, mod)
        for mod in modalities
    }

    if not os.path.exists(src_dirs['RGB']):
        print(f"RGB目录不存在: {src_dirs['RGB']}")
        continue

    # 修改1：遍历tif文件
    for rgb_file in os.listdir(src_dirs['RGB']):
        if not rgb_file.lower().endswith('.tif'):  # 扩展名改为tif
            continue

        base_name = os.path.splitext(rgb_file)[0]
        print(f"处理图像: {base_name}")

        # 修改2：所有模态使用tif扩展名
        file_paths = {
            'RGB': os.path.join(src_dirs['RGB'], rgb_file),
            'DSM': os.path.join(src_dirs['DSM'], f"{base_name}.tif"),
            'Label': os.path.join(src_dirs['Label'], f"{base_name}.tif")  # 改为tif
        }

        missing_mods = [k for k, v in file_paths.items() if not os.path.exists(v)]
        if missing_mods:
            print(f"缺少模态数据: {base_name} [{', '.join(missing_mods)}], 跳过")
            continue

        try:
            # 修改3：统一使用TIFF loader
            images = {mod: Image.open(path) for mod, path in file_paths.items()}
        except Exception as e:
            print(f"无法打开图像: {base_name}: {e}")
            continue

        w, h = images['RGB'].size
        if any(img.size != (w, h) for img in images.values()):
            print(f"尺寸不一致: {base_name}")
            for img in images.values():
                img.close()
            continue

        def get_starts(dim):
            starts = list(range(0, dim - crop_size + 1, stride))
            if (dim - crop_size) % stride != 0:
                starts.append(dim - crop_size)
            return starts

        x_coords = get_starts(w)
        y_coords = get_starts(h)

        for y in y_coords:
            for x in x_coords:
                for mod in modalities:
                    fmt = format_settings[mod]
                    output_dir = os.path.join(crop_dir, subset, mod)
                    os.makedirs(output_dir, exist_ok=True)
                    crop_filename = f"{base_name}_{x}_{y}{fmt['ext']}"
                    output_path = os.path.join(output_dir, crop_filename)

                    try:
                        crop = images[mod].crop((x, y, x + crop_size, y + crop_size))
                        # 修改4：统一使用TIFF保存参数
                        crop.save(
                            output_path,
                            format=fmt['format'],
                            **fmt['params']
                        )
                        crop.close()
                    except Exception as e:
                        print(f"保存失败: {crop_filename} - {str(e)}")

        for img in images.values():
            img.close()

print("处理完成！")



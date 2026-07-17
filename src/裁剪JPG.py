import os
from PIL import Image

# 配置参数
root_dir = r'/home/pc/桌面/YL/pew/data/vaihingen'
crop_dir = os.path.join(root_dir, 'crop')
modalities = ['RGB', 'DSM', 'Label']
subsets = ['train', 'val', 'test']
crop_size = 512
stride = 512

# 统一jpg格式配置
format_settings = {
    'RGB': {'ext': '.jpg', 'format': 'JPEG', 'params': {'quality': 95}},
    'DSM': {'ext': '.jpg', 'format': 'JPEG', 'params': {'quality': 95}},
    'Label': {'ext': '.jpg', 'format': 'JPEG', 'params': {'quality': 95}}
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

    # 遍历RGB tif文件
    for rgb_file in os.listdir(src_dirs['RGB']):
        if not rgb_file.lower().endswith('.tif'):
            continue

        base_name = os.path.splitext(rgb_file)[0]
        print(f"处理图像: {base_name}")

        # DSM使用jpg扩展名，其他使用tif
        file_paths = {
            'RGB': os.path.join(src_dirs['RGB'], rgb_file),
            'DSM': os.path.join(src_dirs['DSM'], f"{base_name}.jpg"),  # DSM输入为jpg
            'Label': os.path.join(src_dirs['Label'], f"{base_name}.tif")
        }

        missing_mods = [k for k, v in file_paths.items() if not os.path.exists(v)]
        if missing_mods:
            print(f"缺少模态数据: {base_name} [{', '.join(missing_mods)}], 跳过")
            continue

        try:
            # 打开所有模态图像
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
                        # 保存为jpg格式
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
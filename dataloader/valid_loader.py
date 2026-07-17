from PIL import Image
from torchvision import transforms
import torchvision.transforms.functional as TF  # 虽然这里可能不用，但保持导入以防万一
from torchvision.transforms import InterpolationMode
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
import rasterio  # <--- 确保导入
import logging  # <--- 建议添加日志
import random

# 配置日志 (如果这是主脚本的一部分，日志配置可能在别处)
# logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class ValImageLoader(Dataset):
    """
    验证数据加载器，不进行数据增强，使用外部传入的（训练集计算得到的）mean和std。
    DSM数据将使用rasterio加载，并基于其原始float32值进行归一化。
    """

    def __init__(self, image_paths, target_paths, dsm_paths,  # dsm_paths 现在是必需的
                 rgb_mean, rgb_std,  # 从训练集获取
                 dsm_raw_mean, dsm_raw_std,  # 从训练集获取，针对原始DSM浮点值
                 input_size=(256,256),
                 ignore_index=255):  # 保持与训练一致

        assert len(image_paths) == len(target_paths), "图像与标签数量不一致"
        assert dsm_paths is not None and len(image_paths) == len(dsm_paths), "必须提供DSM路径，且数量应与图像一致"
        assert rgb_mean is not None and rgb_std is not None, "必须提供RGB的mean和std值"
        assert dsm_raw_mean is not None and dsm_raw_std is not None, "必须提供DSM的原始mean和std值"

        self.image_paths = image_paths
        self.target_paths = target_paths
        self.dsm_paths = dsm_paths
        self.input_size = input_size if isinstance(input_size, tuple) else tuple(input_size)
        self.ignore_index = ignore_index

        self.rgb_mean = rgb_mean
        self.rgb_std = rgb_std
        self.dsm_raw_mean = dsm_raw_mean  # 例如 [280.5]
        self.dsm_raw_std = dsm_raw_std  # 例如 [15.2]

        # RGB图像预处理
        self.image_pil_transform = transforms.Resize(self.input_size, interpolation=InterpolationMode.BILINEAR)
        self.image_tensor_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=self.rgb_mean, std=self.rgb_std)
        ])

        # 标签预处理
        self.mask_pil_transform = transforms.Resize(self.input_size, interpolation=InterpolationMode.NEAREST)

        # DSM预处理: Resize在PIL 'F'模式图像上，ToTensor和Normalize在__getitem__中处理
        self.dsm_pil_transform = transforms.Resize(self.input_size, interpolation=InterpolationMode.NEAREST)
        self.dsm_tensor_transform = transforms.Normalize(mean=self.dsm_raw_mean, std=self.dsm_raw_std)

    @staticmethod
    def rgb_to_label(arr_3d, ignore_index_val=255):  # 与训练加载器中的函数保持一致

        color_map = {
            (255, 255, 0): 0,  # 农田 - 黄色
            (0, 255, 0): 1,  # 森林 - 绿色
            (0, 255, 255): 2,  # 草地 - 青色
            (128, 0, 128): 3,  # 湿地 - 紫色
            (0, 0, 255): 4,  # 水域 - 蓝色
            (165, 42, 42): 5,  # 未利用的土地 - 棕色
            (255, 255, 255): 6,  # 建成区 - 白色
        }
        # 确保输入是HxWx3
        if arr_3d.ndim != 3 or arr_3d.shape[2] != 3:
            raise ValueError(f"输入数组形状应为 (H, W, 3), 得到 {arr_3d.shape}")

        arr_flat = arr_3d.reshape(-1, 3)
        # 默认为 ignore_index
        label_flat = np.full(arr_flat.shape[0], ignore_index_val, dtype=np.uint8)

        for color, idx in color_map.items():
            # 确保颜色元组中的值是 uint8，以便与图像数据比较
            mask = np.all(arr_flat == np.array(color, dtype=np.uint8), axis=1)
            label_flat[mask] = idx
        return label_flat.reshape(arr_3d.shape[:2])  # 返回 HxW 数组

    def __getitem__(self, idx, max_retries=3):  # 添加重试逻辑以保持健壮性
        retries = 0
        original_idx = idx
        while retries < max_retries:
            try:
                image_path = self.image_paths[idx]
                target_path = self.target_paths[idx]
                dsm_path = self.dsm_paths[idx]

                # 1. 加载RGB和Mask为PIL Image
                image_pil = Image.open(image_path).convert("RGB")
                mask_pil = Image.open(target_path).convert("RGB")

                # 2. 加载DSM为float32 NumPy数组
                with rasterio.open(dsm_path) as src:
                    dsm_array_raw = src.read(1).astype(np.float32)
                    nodata_value_src = src.nodata  # 获取原始nodata值

                    # 处理nodata值: 用训练集的原始DSM均值填充
                    # self.dsm_raw_mean 是一个列表，例如 [mean_val]
                    fill_val_for_nodata = np.array(self.dsm_raw_mean[0], dtype=np.float32)

                    if nodata_value_src is not None:
                        # print(f"Val Idx {idx}: Found nodata {nodata_value_src}, filling with {fill_val_for_nodata}")
                        dsm_array_raw[dsm_array_raw == nodata_value_src] = fill_val_for_nodata

                    # 检查并填充NaN值 (以防万一)
                    if np.isnan(dsm_array_raw).any():
                        logging.debug(f"Val Idx {idx}: NaN值发现于 {dsm_path}，将用均值 {fill_val_for_nodata} 填充。")
                        dsm_array_raw = np.nan_to_num(dsm_array_raw, nan=fill_val_for_nodata)

                # 3. 尺寸调整 (Resize)
                image_pil_resized = self.image_pil_transform(image_pil)
                mask_pil_resized = self.mask_pil_transform(mask_pil)

                # 将DSM NumPy数组转换为PIL 'F'模式以进行Resize
                dsm_pil_f_mode = Image.fromarray(dsm_array_raw, mode='F')
                dsm_pil_f_resized = self.dsm_pil_transform(dsm_pil_f_mode)
                dsm_array_resized = np.array(dsm_pil_f_resized, dtype=np.float32)

                # 4. 转换为Tensor并进行必要处理
                image_tensor = self.image_tensor_transform(image_pil_resized)  # ToTensor & Normalize

                mask_np_resized = self.rgb_to_label(np.array(mask_pil_resized), self.ignore_index)
                mask_tensor = torch.from_numpy(mask_np_resized).long()

                # DSM: NumPy -> Tensor -> Normalize
                # 确保DSM是单通道 (1, H, W)
                if dsm_array_resized.ndim == 2:
                    dsm_array_resized = np.expand_dims(dsm_array_resized, axis=0)  # H,W -> 1,H,W

                dsm_tensor = torch.from_numpy(dsm_array_resized.copy())  # 使用 .copy()
                dsm_tensor = self.dsm_tensor_transform(dsm_tensor)  # Normalize

                return image_tensor, mask_tensor, dsm_tensor

            except Exception as e:
                retries += 1
                logging.error(
                    f"加载验证集索引 {idx} (原始索引 {original_idx}) 失败 (尝试 {retries}/{max_retries}): {str(e)}, 图像路径: {self.image_paths[idx]}, DSM路径: {self.dsm_paths[idx]}")
                if retries == max_retries:
                    # 验证/测试时通常不希望因单个文件失败而中断整个评估
                    # 可以考虑返回None，并在collate_fn中处理，或者直接抛出错误
                    raise RuntimeError(
                        f"加载验证集索引 {idx} (原始索引 {original_idx}) 失败超过最大重试次数: {str(e)}") from e
                # 尝试加载下一个索引或随机索引 (对于验证集，通常按顺序，所以可能只记录错误并跳过)
                # 为了简单，这里如果重试，就尝试不同的随机索引（尽管对于验证集顺序通常很重要）
                idx = random.randint(0, len(self) - 1)  # 或者直接抛出错误
                logging.info(f"验证集加载重试: 尝试新索引 {idx}")
        return None  # 理论上不应到达这里

    def __len__(self):
        return len(self.image_paths)


def create_val_loader(image_paths, target_paths, dsm_paths, batch_size=16,
                      rgb_mean=None, rgb_std=None,
                      dsm_raw_mean=None, dsm_raw_std=None,  # 使用原始DSM统计量
                      input_size=(256,256),
                      num_workers=4,
                      ignore_index=255):
    """创建验证数据加载器，传入训练集的 mean 和 std"""
    if rgb_mean is None or rgb_std is None or dsm_raw_mean is None or dsm_raw_std is None:
        raise ValueError("必须为验证加载器提供RGB和原始DSM的均值与标准差!")

    dataset = ValImageLoader(
        image_paths=image_paths,
        target_paths=target_paths,
        dsm_paths=dsm_paths,
        rgb_mean=rgb_mean,
        rgb_std=rgb_std,
        dsm_raw_mean=dsm_raw_mean,
        dsm_raw_std=dsm_raw_std,
        input_size=input_size,
        ignore_index=ignore_index
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, pin_memory=True, num_workers=num_workers)


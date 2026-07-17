from PIL import Image
from torchvision import transforms
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode
import random
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
import math
import logging
from collections import Counter
import rasterio  # <--- 新增导入
from tqdm import tqdm  # <--- 确保导入 tqdm


# 配置日志 (如果这是主脚本的一部分，日志配置可能在别处)
# logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# --- 高斯噪声类 (保持不变) ---
class AddGaussianNoise:
    """可调用的类，用于添加高斯噪声"""

    def __init__(self, mean=0., std=0.05, p=0.5):
        self.mean = mean
        self.std = std
        self.p = p

    def __call__(self, tensor):
        if random.random() < self.p:
            noise = torch.randn_like(tensor) * self.std + self.mean
            return torch.clamp(tensor + noise, 0., 1.)
        return tensor


# --- 随机擦除类 (保持不变) ---
class RandomErasing:
    """随机擦除类，用于在图像上随机遮挡区域"""

    def __init__(self, p=0.5, scale=(0.01, 0.05), ratio=(0.3, 3.3), value=0):
        self.p = p
        self.scale = scale
        self.ratio = ratio
        self.value = value

    def __call__(self, img):
        if random.random() < self.p:
            img_c, img_h, img_w = img.shape
            area = img_h * img_w
            for _ in range(10):
                erase_area = random.uniform(self.scale[0], self.scale[1]) * area
                aspect_ratio = random.uniform(self.ratio[0], self.ratio[1])
                h = int(round(math.sqrt(erase_area * aspect_ratio)))
                w = int(round(math.sqrt(erase_area / aspect_ratio)))
                if h < img_h and w < img_w:
                    i = random.randint(0, img_h - h)
                    j = random.randint(0, img_w - w)
                    if isinstance(self.value, (int, float)):
                        img[:, i:i + h, j:j + w] = self.value
                    elif self.value == 'random':
                        img[:, i:i + h, j:j + w] = torch.randn(img_c, h, w)
                    return img
        return img


class TrainImageLoader(Dataset):
    """
    训练数据加载器，应用数据增强策略，并处理RGB和DSM（原始浮点值）数据。
    DSM数据将使用rasterio加载，并基于其原始值进行归一化。
    """

    def __init__(self, image_paths, target_paths, dsm_paths,  # dsm_paths 现在是必需的
                 input_size=(256,256),
                 manual_weight_scales=None,
                 ignore_index=255,
                 hflip_prob=0.5,
                 vflip_prob=0.5,
                 rotation_degrees=(-30, 30),
                 scale_range=(0.7, 1.4),
                 # crop_ratio_range=(0.7, 1.0), # 此参数在 synchronized_augment 中未直接使用
                 color_jitter_params=(0.3, 0.3, 0.3, 0.1),
                 gaussian_noise_std=0.05,
                 gaussian_noise_prob=0.5,
                 random_erase_prob=0.5,
                 random_erase_scale=(0.01, 0.05)
                 ):
        assert len(image_paths) == len(target_paths), "图像与标签数量不一致"
        assert dsm_paths is not None and len(image_paths) == len(dsm_paths), "必须提供DSM路径，且数量应与图像一致"

        self.image_paths = image_paths
        self.target_paths = target_paths
        self.dsm_paths = dsm_paths
        self.input_size = input_size
        self.manual_weight_scales = manual_weight_scales if manual_weight_scales else {}
        self.ignore_index = ignore_index

        self.hflip_prob = hflip_prob
        self.vflip_prob = vflip_prob
        self.rotation_degrees = rotation_degrees
        self.scale_range = scale_range
        self.color_jitter_params = color_jitter_params
        self.gaussian_noise_std = gaussian_noise_std
        self.gaussian_noise_prob = gaussian_noise_prob
        self.random_erase_prob = random_erase_prob
        self.random_erase_scale = random_erase_scale

        logging.info("开始计算数据集均值和标准差 (DSM使用原始float32值)...")
        self.rgb_mean, self.rgb_std, self.dsm_raw_mean, self.dsm_raw_std = self.calculate_mean_std()
        logging.info(f"RGB 均值: {self.rgb_mean}, 标准差: {self.rgb_std}")
        logging.info(f"DSM (原始浮点值) 均值: {self.dsm_raw_mean}, 标准差: {self.dsm_raw_std}")
        logging.info("均值和标准差计算完成。")

        self.pixel_level_transforms = transforms.Compose([
            transforms.ColorJitter(brightness=self.color_jitter_params[0],
                                   contrast=self.color_jitter_params[1],
                                   saturation=self.color_jitter_params[2],
                                   hue=self.color_jitter_params[3]),
            transforms.ToTensor(),
            AddGaussianNoise(std=self.gaussian_noise_std, p=self.gaussian_noise_prob),
            RandomErasing(p=self.random_erase_prob, scale=self.random_erase_scale, value=0),
            transforms.Normalize(mean=self.rgb_mean, std=self.rgb_std)
        ])

        # DSM 变换: 只进行 Normalize，因为 ToTensor 会在 __getitem__ 中从 numpy 完成
        # 使用从原始 float32 DSM 计算得到的均值和标准差
        self.dsm_pixel_transform = transforms.Compose([
            transforms.Normalize(mean=self.dsm_raw_mean, std=self.dsm_raw_std)
        ])

        logging.info("开始分析类别分布并计算权重...")
        self.label_distribution = self.analyze_class_distribution()
        self.class_weights = self.calculate_class_weights(self.manual_weight_scales)
        logging.info(f"计算得到的类别权重 (已应用手动缩放): {self.class_weights}")
        logging.info("类别权重计算完成。")

    def calculate_mean_std(self):
        rgb_sums = torch.zeros(3)
        rgb_sq_sums = torch.zeros(3)
        rgb_pixel_count = 0

        # 用于原始 float32 DSM 数据的统计
        dsm_raw_values_sum = 0.0  # 使用更明确的名称
        dsm_raw_values_sq_sum = 0.0
        dsm_raw_pixel_count = 0

        num_samples = len(self.image_paths)
        pbar = tqdm(total=num_samples, desc="计算均值/标准差")

        for i in range(num_samples):
            try:
                # RGB 图像处理
                img_pil = Image.open(self.image_paths[i]).convert("RGB")
                img_tensor_for_stats = transforms.ToTensor()(img_pil)
                rgb_sums += torch.sum(img_tensor_for_stats, dim=[1, 2])
                rgb_sq_sums += torch.sum(img_tensor_for_stats ** 2, dim=[1, 2])
                rgb_pixel_count += img_tensor_for_stats.shape[1] * img_tensor_for_stats.shape[2]

                # DSM 处理: 使用 rasterio 读取原始 float32 数据
                with rasterio.open(self.dsm_paths[i]) as src:
                    dsm_array_raw = src.read(1).astype(np.float32)
                    nodata_value = src.nodata

                    if nodata_value is not None:
                        valid_pixels = dsm_array_raw[dsm_array_raw != nodata_value]
                        if valid_pixels.size == 0:
                            logging.debug(f"DSM 文件 {self.dsm_paths[i]} 只包含 NoData 值或为空，跳过其统计。")
                            pbar.update(1)
                            continue
                    else:
                        valid_pixels = dsm_array_raw.flatten()

                    if valid_pixels.size > 0:
                        dsm_raw_values_sum += np.sum(valid_pixels)
                        dsm_raw_values_sq_sum += np.sum(valid_pixels ** 2)
                        dsm_raw_pixel_count += valid_pixels.size
                    else:
                        logging.debug(f"DSM 文件 {self.dsm_paths[i]} 没有有效数据点，跳过其统计。")

            except Exception as e:
                logging.warning(f"计算均值/标准差时处理文件 {self.image_paths[i]} 或 {self.dsm_paths[i]} 失败: {e}")
            pbar.update(1)
        pbar.close()

        # RGB 统计计算
        rgb_mean_calc = rgb_sums / rgb_pixel_count if rgb_pixel_count > 0 else torch.zeros(3)
        rgb_var_calc = (rgb_sq_sums / rgb_pixel_count) - (rgb_mean_calc ** 2) if rgb_pixel_count > 0 else torch.ones(3)
        rgb_var_calc = torch.clamp(rgb_var_calc, min=1e-6)
        rgb_std_calc = torch.sqrt(rgb_var_calc)

        # DSM 原始值统计计算
        if dsm_raw_pixel_count > 0:
            dsm_raw_mean_val = dsm_raw_values_sum / dsm_raw_pixel_count
            dsm_raw_var_val = (dsm_raw_values_sq_sum / dsm_raw_pixel_count) - (dsm_raw_mean_val ** 2)
            # 使用 np.clip 处理 NumPy 数组的方差
            dsm_raw_var_val = np.clip(dsm_raw_var_val, a_min=1e-6, a_max=None)
            dsm_raw_std_val = np.sqrt(dsm_raw_var_val)
            # 返回包含单个元素的列表，以匹配 Normalize 的期望格式
            final_dsm_raw_mean = [float(dsm_raw_mean_val)]
            final_dsm_raw_std = [float(dsm_raw_std_val)]
        else:
            logging.warning("未能计算DSM的有效统计数据，将使用默认值 (mean=0, std=1)。请检查DSM数据路径和内容。")
            final_dsm_raw_mean = [0.0]  # 默认值
            final_dsm_raw_std = [1.0]  # 默认值

        return rgb_mean_calc.tolist(), rgb_std_calc.tolist(), final_dsm_raw_mean, final_dsm_raw_std

    def analyze_class_distribution(self):
        class_counter = Counter()
        pbar = tqdm(total=len(self.target_paths), desc="分析类别分布")
        for label_path in self.target_paths:
            try:
                mask_pil = Image.open(label_path).convert("RGB")
                mask_array = self.rgb_to_label(np.array(mask_pil))
                mask_array_filtered = mask_array[mask_array != self.ignore_index]
                unique, counts = np.unique(mask_array_filtered, return_counts=True)
                class_counter.update(dict(zip(unique, counts)))
            except Exception as e:
                logging.warning(f"分析类别分布时跳过文件 {label_path}: {e}")
            pbar.update(1)
        pbar.close()
        logging.info(f"原始像素计数: {dict(class_counter)}")
        return class_counter

    def calculate_class_weights(self, manual_scales):
        if not self.label_distribution:
            logging.warning("无法计算类别权重，标签分布为空。返回均等权重。")
            num_classes = 6  # 假设的类别数量，最好从配置中获取
            return {cls: 1.0 for cls in range(num_classes)}

        total_pixels = sum(self.label_distribution.values())
        # +1 是因为类别索引从0开始
        num_classes = max(self.label_distribution.keys()) + 1 if self.label_distribution else 0
        if num_classes == 0 and total_pixels == 0:  # 处理完全没有标签数据的情况
            num_classes = 6  # 回退到假设的类别数量
            logging.warning(f"标签分布中没有找到任何类别，回退到假设的 {num_classes} 个类别，权重均为1.0。")
            return {cls: 1.0 for cls in range(num_classes)}

        weights = {}
        # 如果 total_pixels 为0，max_freq 会出错。
        max_freq = max(
            self.label_distribution.values()) / total_pixels if total_pixels > 0 and self.label_distribution else 0.0

        for cls in range(num_classes):
            count = self.label_distribution.get(cls, 0)
            freq = count / total_pixels if total_pixels > 0 else 0
            base_weight = math.log(1.02 + max_freq / (freq + 1e-6))
            scale_factor = manual_scales.get(cls, 1.0)
            weights[cls] = base_weight * scale_factor
            if scale_factor != 1.0:
                logging.info(f"手动调整类别 {cls} 的权重，比例因子: {scale_factor}")

        final_weights = {cls: weights.get(cls, 1.0) for cls in range(num_classes)}  # 确保所有类都有权重
        return final_weights

    @staticmethod
    def rgb_to_label(arr_3d):
        color_map = {
            (255, 255, 0): 0,  # 农田 - 黄色
            (0, 255, 0): 1,  # 森林 - 绿色
            (0, 255, 255): 2,  # 草地 - 青色
            (128, 0, 128): 3,  # 湿地 - 紫色
            (0, 0, 255): 4,  # 水域 - 蓝色
            (165, 42, 42): 5,  # 未利用的土地 - 棕色
            (255, 255, 255): 6,  # 建成区 - 白色
        }
        arr_flat = arr_3d.reshape(-1, 3)
        label_flat = np.full(arr_flat.shape[0], 255, dtype=np.uint8)
        for color, idx in color_map.items():
            mask = np.all(arr_flat == np.array(color, dtype=np.uint8), axis=1)
            label_flat[mask] = idx
        return label_flat.reshape(arr_3d.shape[:2])

    def synchronized_augment(self, image_pil, mask_pil, dsm_pil_f_mode):  # dsm 现在是 PIL 'F' 模式
        # 1. 随机翻转
        if random.random() < self.hflip_prob:
            image_pil = TF.hflip(image_pil)
            mask_pil = TF.hflip(mask_pil)
            dsm_pil_f_mode = TF.hflip(dsm_pil_f_mode)
        if random.random() < self.vflip_prob:
            image_pil = TF.vflip(image_pil)
            mask_pil = TF.vflip(mask_pil)
            dsm_pil_f_mode = TF.vflip(dsm_pil_f_mode)

        # 2. 随机旋转
        angle = random.uniform(self.rotation_degrees[0], self.rotation_degrees[1])
        # 对RGB使用双线性插值，黑色填充
        image_pil = TF.rotate(image_pil, angle, interpolation=InterpolationMode.BILINEAR, fill=0)
        # 对mask和DSM使用最近邻插值，以保持离散值和原始浮点值
        mask_pil = TF.rotate(mask_pil, angle, interpolation=InterpolationMode.NEAREST, fill=self.ignore_index)
        # 对于 'F' 模式的 PIL Image，fill=0 表示用浮点数0.0填充。
        # 这将在原始高程空间中为0，归一化后会是 (0 - dsm_raw_mean) / dsm_raw_std
        dsm_pil_f_mode = TF.rotate(dsm_pil_f_mode, angle, interpolation=InterpolationMode.NEAREST, fill=0.0)

        # 3. 随机缩放和裁剪
        scale_factor = random.uniform(self.scale_range[0], self.scale_range[1])
        orig_h, orig_w = image_pil.height, image_pil.width  # 使用 PIL 图像的尺寸
        scaled_h, scaled_w = int(orig_h * scale_factor), int(orig_w * scale_factor)

        image_pil = TF.resize(image_pil, (scaled_h, scaled_w), interpolation=InterpolationMode.BILINEAR)
        mask_pil = TF.resize(mask_pil, (scaled_h, scaled_w), interpolation=InterpolationMode.NEAREST)
        dsm_pil_f_mode = TF.resize(dsm_pil_f_mode, (scaled_h, scaled_w), interpolation=InterpolationMode.NEAREST)

        pad_h = max(0, self.input_size[0] - scaled_h)
        pad_w = max(0, self.input_size[1] - scaled_w)
        if pad_h > 0 or pad_w > 0:
            padding = (pad_w // 2, pad_h // 2, pad_w - pad_w // 2, pad_h - pad_h // 2)
            image_pil = TF.pad(image_pil, padding, fill=0, padding_mode='constant')
            mask_pil = TF.pad(mask_pil, padding, fill=self.ignore_index, padding_mode='constant')
            dsm_pil_f_mode = TF.pad(dsm_pil_f_mode, padding, fill=0.0, padding_mode='constant')  # fill=0.0 for 'F' mode

        i, j, h, w = transforms.RandomCrop.get_params(image_pil, output_size=self.input_size)
        image_pil = TF.crop(image_pil, i, j, h, w)
        mask_pil = TF.crop(mask_pil, i, j, h, w)
        dsm_pil_f_mode = TF.crop(dsm_pil_f_mode, i, j, h, w)

        return image_pil, mask_pil, dsm_pil_f_mode

    def __getitem__(self, idx, max_retries=3):
        retries = 0
        original_idx = idx
        while retries < max_retries:
            try:
                image_path = self.image_paths[idx]
                target_path = self.target_paths[idx]
                dsm_path = self.dsm_paths[idx]  # DSM 路径现在总是被使用

                # 1. 加载 RGB 和 Mask 为 PIL Image
                image_pil = Image.open(image_path).convert("RGB")
                mask_pil = Image.open(target_path).convert("RGB")

                # 2. 加载 DSM 为 float32 NumPy 数组，然后转为 PIL 'F' 模式
                with rasterio.open(dsm_path) as src:
                    dsm_array_raw = src.read(1).astype(np.float32)
                    nodata_value = src.nodata
                    # 如果存在NoData值，用该DSM文件的原始均值填充 (或整个数据集的原始均值)
                    # 注意: self.dsm_raw_mean 是一个列表 [value]
                    fill_val_for_nodata = np.array(self.dsm_raw_mean[0], dtype=np.float32)
                    if nodata_value is not None:
                        dsm_array_raw[dsm_array_raw == nodata_value] = fill_val_for_nodata
                    # 检查是否有 NaN 值 (某些处理可能引入NaN)
                    if np.isnan(dsm_array_raw).any():
                        logging.debug(f"NaN值发现于 {dsm_path}，将用均值填充。")
                        dsm_array_raw = np.nan_to_num(dsm_array_raw, nan=fill_val_for_nodata)

                dsm_pil_f_mode = Image.fromarray(dsm_array_raw, mode='F')

                # 3. 应用同步的几何变换
                image_pil, mask_pil, dsm_pil_f_mode = self.synchronized_augment(image_pil, mask_pil, dsm_pil_f_mode)

                # 4. 处理掩码 (从 RGB PIL -> Label Tensor)
                mask_np = self.rgb_to_label(np.array(mask_pil))
                mask_tensor = torch.from_numpy(mask_np).long()  # (H, W)

                # 5. 应用像素级变换到RGB图像 (颜色抖动, ToTensor, 噪声, 擦除, Normalize)
                image_tensor = self.pixel_level_transforms(image_pil)  # (C, H, W)

                # 6. 处理增强后的DSM
                #    从 PIL 'F' 模式转回 NumPy float32 数组
                dsm_aug_np = np.array(dsm_pil_f_mode, dtype=np.float32)
                #    确保DSM是单通道 (H, W) -> (1, H, W)
                if dsm_aug_np.ndim == 2:
                    dsm_aug_np = np.expand_dims(dsm_aug_np, axis=0)

                dsm_tensor = torch.from_numpy(dsm_aug_np.copy())  # 使用 .copy() 避免潜在的 strides 问题
                dsm_tensor = self.dsm_pixel_transform(dsm_tensor)  # 应用Normalize

                return image_tensor, mask_tensor, dsm_tensor

            except Exception as e:
                retries += 1
                logging.error(
                    f"加载索引 {idx} (原始索引 {original_idx}) 失败 (尝试 {retries}/{max_retries}): {str(e)}, 图像路径: {self.image_paths[idx]}, DSM路径: {self.dsm_paths[idx]}")
                if retries == max_retries:
                    raise RuntimeError(
                        f"加载索引 {idx} (原始索引 {original_idx}) 失败超过最大重试次数: {str(e)}") from e
                idx = random.randint(0, len(self) - 1)
                logging.info(f"重试加载随机索引: {idx}")
        return None  # 理论上不会到达这里

    def __len__(self):
        return len(self.image_paths)

    def get_rgb_mean_std(self):
        return self.rgb_mean, self.rgb_std

    def get_dsm_mean_std(self):  # 现在返回原始DSM的统计数据
        return self.dsm_raw_mean, self.dsm_raw_std


# --- 更新 create_loader ---
def create_loader(image_paths, target_paths, dsm_paths, batch_size=16,  # dsm_paths is now required
                  config=None,
                  num_workers=4):
    """创建 DataLoader，传递配置中的增强和权重参数。"""

    # 从 config 获取参数，如果未提供 config，则使用 TrainImageLoader 的默认值
    dataset_config = config.get('dataset', {}) if config else {}
    training_config = config.get('training', {}) if config else {}
    loader_config = config.get('data_loader', {}) if config else {}

    manual_weight_scales = dataset_config.get('manual_weight_scales', None)
    # 确保 input_size 是元组
    input_size_cfg = training_config.get('image_size', (256,256))
    input_size = tuple(input_size_cfg) if isinstance(input_size_cfg, list) else input_size_cfg

    ignore_index = dataset_config.get('ignore_index', 255)

    # 你可以从 config 中读取 TrainImageLoader 的其他增强参数来覆盖默认值
    # 例如: hflip_prob = training_config.get('augmentations', {}).get('hflip_prob', 0.5)

    dataset = TrainImageLoader(
        image_paths,
        target_paths,
        dsm_paths=dsm_paths,  # 必须提供
        input_size=input_size,
        manual_weight_scales=manual_weight_scales,
        ignore_index=ignore_index,
        # hflip_prob=hflip_prob, # 如果从config加载则传入
    )

    shuffle = True  # 训练时通常随机打乱
    num_workers = loader_config.get('num_workers', num_workers)  # 使用传入的num_workers或config中的值

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        pin_memory=True,
        num_workers=num_workers,
        persistent_workers=True if num_workers > 0 else False,
        drop_last=True
    )
    return loader


from PIL import Image
from torchvision import transforms
from torchvision.transforms import InterpolationMode
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
import rasterio  # <--- 确保导入
import logging  # <--- 建议添加日志
import random


# 配置日志（如果需要取消注释）
# logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class TestImageLoader(Dataset):
    """
    测试数据加载器，使用外部传入的（训练集计算得到的）mean和std。
    DSM数据将使用rasterio加载，并基于其原始float32值进行归一化。
    包含可选的DSM高斯模糊。
    通过 use_dsm 参数控制是否加载和使用DSM数据。
    """

    def __init__(self, image_paths, target_paths, dsm_paths,  # dsm_paths 始终传入，但处理逻辑取决于 use_dsm
                 rgb_mean, rgb_std,  # 从训练集获取
                 dsm_raw_mean, dsm_raw_std,  # 从训练集获取，针对原始DSM浮点值
                 input_size=(256,256),
                 ignore_index=255,  # 保持与训练一致
                 apply_dsm_gaussian_blur=False,  # 控制是否对DSM应用高斯模糊
                 dsm_gaussian_blur_kernel=3,
                 dsm_gaussian_blur_sigma=(0.1, 2.0),
                 use_dsm=True  # 【新增】控制是否使用DSM数据
                 ):

        assert len(image_paths) == len(target_paths), "图像与标签数量不一致"
        self.use_dsm = use_dsm  # 保存 use_dsm 标志

        # 根据 use_dsm 标志，条件性地断言DSM相关参数
        if self.use_dsm:
            assert dsm_paths is not None and len(image_paths) == len(dsm_paths), "如果 use_dsm 为 True，必须提供 DSM 路径且数量与图像一致"
            assert dsm_raw_mean is not None and dsm_raw_std is not None, "如果 use_dsm 为 True，必须提供 DSM 的原始均值和标准差"
            self.dsm_paths = dsm_paths
            self.dsm_raw_mean = dsm_raw_mean
            self.dsm_raw_std = dsm_raw_std
        else:
            # 如果不使用DSM，dsm_paths可能是一个由None组成的列表（由create_test_loader传入），
            # 仍需赋值以避免AttributeError，但不会被实际使用
            self.dsm_paths = dsm_paths  # 会是 [None] * len(image_paths)
            # 为确保Normalize等Transforms即使不使用DSM也能正常初始化（尽管实际上不会被调用），设置虚拟值
            self.dsm_raw_mean = [0.0]
            self.dsm_raw_std = [1.0]

        self.image_paths = image_paths
        self.target_paths = target_paths
        self.input_size = input_size if isinstance(input_size, tuple) else tuple(input_size)
        self.ignore_index = ignore_index
        self.apply_dsm_gaussian_blur = apply_dsm_gaussian_blur

        self.rgb_mean = rgb_mean
        self.rgb_std = rgb_std

        # RGB图像预处理
        self.image_pil_transform = transforms.Resize(self.input_size, interpolation=InterpolationMode.BILINEAR)
        self.image_tensor_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=self.rgb_mean, std=self.rgb_std)
        ])

        # 标签预处理
        self.mask_pil_transform = transforms.Resize(self.input_size, interpolation=InterpolationMode.NEAREST)

        # DSM预处理：仅在使用DSM时才初始化这些transforms
        if self.use_dsm:
            self.dsm_pil_transform = transforms.Resize(self.input_size, interpolation=InterpolationMode.NEAREST)
            dsm_transforms_list = []
            if self.apply_dsm_gaussian_blur:
                dsm_transforms_list.append(
                    transforms.GaussianBlur(kernel_size=dsm_gaussian_blur_kernel, sigma=dsm_gaussian_blur_sigma))
            dsm_transforms_list.append(transforms.Normalize(mean=self.dsm_raw_mean, std=self.dsm_raw_std))
            self.dsm_tensor_transform = transforms.Compose(dsm_transforms_list)
        else:
            self.dsm_pil_transform = None  # 不使用时设置为None
            self.dsm_tensor_transform = None  # 不使用时设置为None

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
        if arr_3d.ndim != 3 or arr_3d.shape[2] != 3:
            raise ValueError(f"输入数组形状应为 (H, W, 3), 得到 {arr_3d.shape}")
        arr_flat = arr_3d.reshape(-1, 3)
        label_flat = np.full(arr_flat.shape[0], ignore_index_val, dtype=np.uint8)
        for color, idx in color_map.items():
            mask = np.all(arr_flat == np.array(color, dtype=np.uint8), axis=1)
            label_flat[mask] = idx
        return label_flat.reshape(arr_3d.shape[:2])

    def _transform_mask_pil_to_tensor(self, mask_pil_resized):  # 辅助函数
        mask_np_resized = self.rgb_to_label(np.array(mask_pil_resized), self.ignore_index)
        return torch.from_numpy(mask_np_resized).long()

    def __getitem__(self, idx, max_retries=3):
        retries = 0
        original_idx = idx
        current_image_path_for_return = self.image_paths[idx]  # 获取文件名以供返回

        while retries < max_retries:
            try:
                image_path = self.image_paths[idx]
                target_path = self.target_paths[idx]

                # 1. 加载 RGB 图像和标签
                image_pil = Image.open(image_path).convert("RGB")
                mask_pil = Image.open(target_path).convert("RGB")

                dsm_tensor = None  # 初始化 dsm_tensor

                # 2. 根据 use_dsm 标志处理 DSM 数据
                if self.use_dsm:
                    dsm_path = self.dsm_paths[idx]  # 使用实际的DSM路径
                    with rasterio.open(dsm_path) as src:
                        dsm_array_raw = src.read(1).astype(np.float32)
                        nodata_value_src = src.nodata
                        fill_val_for_nodata = np.array(self.dsm_raw_mean[0], dtype=np.float32)
                        if nodata_value_src is not None:
                            dsm_array_raw[dsm_array_raw == nodata_value_src] = fill_val_for_nodata
                        if np.isnan(dsm_array_raw).any():
                            logging.debug(
                                f"Test Idx {idx}: NaN值发现于 {dsm_path}，将用均值 {fill_val_for_nodata} 填充。")
                            dsm_array_raw = np.nan_to_num(dsm_array_raw, nan=fill_val_for_nodata)

                    # 尺寸调整 DSM
                    dsm_pil_f_mode = Image.fromarray(dsm_array_raw, mode='F')
                    dsm_pil_f_resized = self.dsm_pil_transform(dsm_pil_f_mode)  # 使用 DSM PIL transform
                    dsm_array_resized = np.array(dsm_pil_f_resized, dtype=np.float32)

                    # 转换为Tensor并处理 DSM
                    if dsm_array_resized.ndim == 2:
                        dsm_array_resized = np.expand_dims(dsm_array_resized, axis=0)  # 增加通道维度
                    dsm_tensor = torch.from_numpy(dsm_array_resized.copy())
                    dsm_tensor = self.dsm_tensor_transform(dsm_tensor)  # 使用 DSM tensor transform
                else:
                    # 如果不使用DSM，创建一个形状一致的零张量作为占位符
                    # (通道数, 高, 宽) - 单通道DSM通常是1
                    dsm_tensor = torch.zeros(1, self.input_size[0], self.input_size[1], dtype=torch.float32)

                # 3. 尺寸调整 RGB 图像和标签
                image_pil_resized = self.image_pil_transform(image_pil)
                mask_pil_resized = self.mask_pil_transform(mask_pil)

                # 4. 转换为Tensor并处理 RGB 图像和标签
                image_tensor = self.image_tensor_transform(image_pil_resized)
                mask_tensor = self._transform_mask_pil_to_tensor(mask_pil_resized)

                return image_tensor, mask_tensor, dsm_tensor, current_image_path_for_return

            except Exception as e:
                retries += 1
                # 错误日志中也加入use_dsm状态
                dsm_info_for_log = self.dsm_paths[idx] if self.use_dsm else 'N/A (DSM not used)'
                logging.error(
                    f"加载测试集索引 {idx} (原始索引 {original_idx}) 失败 (尝试 {retries}/{max_retries}), use_dsm={self.use_dsm}: {str(e)}, 图像路径: {self.image_paths[idx]}, DSM路径: {dsm_info_for_log}")
                if retries == max_retries:
                    raise RuntimeError(
                        f"加载测试集索引 {idx} (原始索引 {original_idx}) 失败超过最大重试次数: {str(e)}") from e
                idx = random.randint(0, len(self) - 1)
                logging.info(f"测试集加载重试: 尝试新索引 {idx}")
        return None

    def __len__(self):
        return len(self.image_paths)


def create_test_loader(image_paths, target_paths, dsm_paths, batch_size=16,  # 通常测试时 batch_size=1 或适合评估的值
                       rgb_mean=None, rgb_std=None,
                       dsm_raw_mean=None, dsm_raw_std=None,
                       input_size=(256,256),
                       num_workers=4,
                       ignore_index=255,
                       apply_dsm_gaussian_blur=False,  # 新增参数传递
                       dsm_gaussian_blur_kernel=3,
                       dsm_gaussian_blur_sigma=(0.1, 2.0),
                       use_dsm=True  # 【新增】控制是否使用DSM数据的参数
                       ):
    """创建测试数据加载器，传入训练集的 mean 和 std"""
    # RGB 的均值和标准差总是必需的
    if rgb_mean is None or rgb_std is None:
        raise ValueError("必须为测试加载器提供RGB的均值与标准差!")

    # 如果 use_dsm 为 True，则检查 DSM 相关的参数
    if use_dsm and (dsm_raw_mean is None or dsm_raw_std is None):
        raise ValueError("如果 use_dsm 为 True，必须为测试加载器提供原始DSM的均值与标准差!")

    # 准备传递给 TestImageLoader 的 DSM 相关参数
    # 如果不使用DSM，则传递虚拟值，避免 TestImageLoader 内部报错
    _dsm_paths = dsm_paths if use_dsm else [None] * len(image_paths)  # 传递一个由None组成的列表
    _dsm_raw_mean = dsm_raw_mean if use_dsm else [0.0]  # 虚拟均值
    _dsm_raw_std = dsm_raw_std if use_dsm else [1.0]  # 虚拟标准差

    dataset = TestImageLoader(
        image_paths=image_paths,
        target_paths=target_paths,
        dsm_paths=_dsm_paths,  # 使用条件准备好的DSM路径
        rgb_mean=rgb_mean,
        rgb_std=rgb_std,
        dsm_raw_mean=_dsm_raw_mean,  # 使用条件准备好的DSM均值
        dsm_raw_std=_dsm_raw_std,  # 使用条件准备好的DSM标准差
        input_size=input_size,
        ignore_index=ignore_index,
        apply_dsm_gaussian_blur=apply_dsm_gaussian_blur,
        dsm_gaussian_blur_kernel=dsm_gaussian_blur_kernel,
        dsm_gaussian_blur_sigma=dsm_gaussian_blur_sigma,
        use_dsm=use_dsm  # 【关键】将 use_dsm 传递给 TestImageLoader
    )
    # 测试时通常 shuffle=False
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, pin_memory=True, num_workers=num_workers)


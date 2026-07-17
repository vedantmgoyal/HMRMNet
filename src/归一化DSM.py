import os
import numpy as np
from osgeo import gdal
import logging
from tqdm import tqdm

os.environ['GTIFF_SRS_SOURCE'] = 'EPSG'

# 配置日志
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(message)s')


class DSMProcessor:
    def __init__(self, no_data=-9999, lower_percent=2, upper_percent=98):
        """
        初始化DSM处理器
        :param no_data: 无效值占位符
        :param lower_percent: 下限百分比（用于去除异常低值）
        :param upper_percent: 上限百分比（用于去除异常高值）
        """
        self.no_data = no_data
        self.lower_percent = lower_percent
        self.upper_percent = upper_percent

    def read_dsm(self, dsm_path):
        """
        读取带有地理信息的DSM数据
        :return: (数据数组, 元数据字典)
        """
        try:
            dataset = gdal.Open(dsm_path, gdal.GA_ReadOnly)
            if dataset is None:
                raise IOError(f"无法打开文件: {dsm_path}")

            band = dataset.GetRasterBand(1)
            data = band.ReadAsArray()

            # 获取地理信息元数据
            metadata = {
                "geotransform": dataset.GetGeoTransform(),
                "projection": dataset.GetProjection(),
                "data_type": band.DataType
            }

            # 处理无效值
            nodata = band.GetNoDataValue()
            if nodata is not None:
                data = np.where(data == nodata, self.no_data, data)

            return data.astype(np.float32), metadata

        except Exception as e:
            logging.error(f"读取 {dsm_path} 失败: {str(e)}")
            return None, None

    def percentile_normalization(self, data):
        """
        基于百分位的鲁棒归一化
        :param data: 输入数据数组
        :return: 归一化后的数据
        """
        # 排除无效值
        valid_mask = (data != self.no_data)
        if np.sum(valid_mask) == 0:
            return np.zeros_like(data)

        valid_data = data[valid_mask]

        # 计算百分比截断值
        lower = np.percentile(valid_data, self.lower_percent)
        upper = np.percentile(valid_data, self.upper_percent)

        # 应用截断式归一化
        normalized = (data - lower) / (upper - lower + 1e-8)  # 避免除以0
        normalized = np.clip(normalized, 0, 1)  # 限制到[0,1]

        # 恢复无效区域
        normalized[~valid_mask] = self.no_data
        return normalized.astype(np.float32)

    def save_dsm(self, data, output_path, metadata):
        """
        保存带有地理信息的归一化DSM
        """
        try:
            driver = gdal.GetDriverByName('GTiff')
            out_dataset = driver.Create(
                output_path,
                data.shape[1],
                data.shape[0],
                1,
                gdal.GDT_Float32  # 保持浮点精度
            )

            # 设置地理信息
            out_dataset.SetGeoTransform(metadata["geotransform"])
            out_dataset.SetProjection(metadata["projection"])
            out_band = out_dataset.GetRasterBand(1)
            out_band.WriteArray(data)
            out_band.SetNoDataValue(self.no_data)
            out_band.FlushCache()

            logging.info(f"成功保存: {output_path}")

        except Exception as e:
            logging.error(f"保存 {output_path} 失败: {str(e)}")
        finally:
            out_dataset = None  # 确保写入磁盘

    def process_folder(self, input_folder, output_folder):
        """
        批量处理文件夹中的DSM文件
        """
        os.makedirs(output_folder, exist_ok=True)

        # 获取待处理文件列表
        file_list = [f for f in os.listdir(input_folder) if f.lower().endswith('.tif')]
        if not file_list:
            logging.warning(f"未发现TIFF文件: {input_folder}")
            return

        # 使用进度条
        pbar = tqdm(file_list, desc="处理DSM文件")
        for filename in pbar:
            input_path = os.path.join(input_folder, filename)
            output_path = os.path.join(output_folder, f"{filename}")

            try:
                # 读取原始数据
                dsm_data, metadata = self.read_dsm(input_path)
                if dsm_data is None:
                    continue

                # 显示处理进度
                pbar.set_postfix(file=filename[:15] + "...")

                # 执行归一化
                normalized = self.percentile_normalization(dsm_data)

                # 保存结果
                self.save_dsm(normalized, output_path, metadata)

            except Exception as e:
                logging.error(f"处理 {filename} 时出错: {str(e)}")
                continue


if __name__ == '__main__':
    # 配置参数
    input_folder = r"/home/pc/桌面/YL/vew/data/vaihingen/DSM_1"
    output_folder = r"/home/pc/桌面/YL/vew/data/vaihingen/DSM"

    # 初始化处理器
    processor = DSMProcessor(
        no_data = -9999,  # 根据实际数据调整
        lower_percent=1,  # 截断最低2%的数值
        upper_percent=99  # 截断最高2%的数值
    )

    # 执行处理
    processor.process_folder(input_folder, output_folder)
    logging.info("处理完成！")

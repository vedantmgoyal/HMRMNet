import os
import numpy as np
from osgeo import gdal
import logging
from tqdm import tqdm
from PIL import Image  # 添加PIL库用于保存JPG

os.environ['GTIFF_SRS_SOURCE'] = 'EPSG'

# 配置日志
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(message)s')


class DSMProcessor:
    def __init__(self, no_data=-9999, lower_percent=2, upper_percent=98, jpg_quality=95):
        """
        初始化DSM处理器
        :param no_data: 无效值占位符
        :param lower_percent: 下限百分比（用于去除异常低值）
        :param upper_percent: 上限百分比（用于去除异常高值）
        :param jpg_quality: JPG输出质量（1-100）
        """
        self.no_data = no_data
        self.lower_percent = lower_percent
        self.upper_percent = upper_percent
        self.jpg_quality = jpg_quality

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
                "data_type": band.DataType,
                "width": dataset.RasterXSize,
                "height": dataset.RasterYSize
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
        normalized[~valid_mask] = 0  # JPG需要0作为背景
        return normalized

    def save_as_jpg(self, data, output_path):
        """
        将归一化数据保存为JPG格式
        :param data: 归一化后的浮点数据（0-1范围）
        :param output_path: 输出路径
        """
        try:
            # 转换为0-255范围的8位整数
            img_data = (data * 255).astype(np.uint8)

            # 使用PIL创建并保存图像
            img = Image.fromarray(img_data)
            img.save(output_path, quality=self.jpg_quality)
            logging.info(f"成功保存JPG: {output_path} (质量: {self.jpg_quality}%)")

        except Exception as e:
            logging.error(f"保存JPG {output_path} 失败: {str(e)}")

    def save_dsm(self, data, output_path, metadata, format='TIFF'):
        """
        保存归一化DSM数据
        :param format: 输出格式 ('TIFF' 或 'JPG')
        """
        if format.upper() == 'TIFF':
            try:
                driver = gdal.GetDriverByName('GTiff')
                out_dataset = driver.Create(
                    output_path,
                    metadata["width"],
                    metadata["height"],
                    1,
                    gdal.GDT_Float32
                )

                # 设置地理信息
                out_dataset.SetGeoTransform(metadata["geotransform"])
                out_dataset.SetProjection(metadata["projection"])
                out_band = out_dataset.GetRasterBand(1)
                out_band.WriteArray(data)
                out_band.SetNoDataValue(self.no_data)
                out_band.FlushCache()

                logging.info(f"成功保存TIFF: {output_path}")

            except Exception as e:
                logging.error(f"保存TIFF {output_path} 失败: {str(e)}")
            finally:
                out_dataset = None  # 确保写入磁盘

        elif format.upper() == 'JPG':
            self.save_as_jpg(data, output_path)

    def process_folder(self, input_folder, output_folder, output_format='JPG'):
        """
        批量处理文件夹中的DSM文件
        :param output_format: 输出格式 ('TIFF' 或 'JPG')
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
            base_name = os.path.splitext(filename)[0]

            # 根据输出格式确定文件扩展名
            if output_format.upper() == 'JPG':
                output_path = os.path.join(output_folder, f"{base_name}.jpg")
            else:
                output_path = os.path.join(output_folder, f"{base_name}.tif")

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
                self.save_dsm(normalized, output_path, metadata, format=output_format)

            except Exception as e:
                logging.error(f"处理 {filename} 时出错: {str(e)}")
                continue


if __name__ == '__main__':
    # 配置参数
    input_folder = r"F:\data_process\vaihingen\DSM_1"
    output_folder = r"F:\data_process\vaihingen\DSMJPG"

    # 初始化处理器
    processor = DSMProcessor(
        no_data=-9999,  # 根据实际数据调整
        lower_percent=0,  # 截断最低1%的数值
        upper_percent=100,  # 截断最高1%的数值
        jpg_quality=95  # JPG输出质量
    )

    # 执行处理（指定输出为JPG格式）
    processor.process_folder(input_folder, output_folder, output_format='JPG')
    logging.info("处理完成！")
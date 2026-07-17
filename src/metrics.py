import numpy as np

def compute_confusion_matrix(num_classes, preds, labels, ignore_index=None):
    """
    计算给定预测和标签的混淆矩阵，支持忽略特定标签。

    参数:
        num_classes (int): 分类任务中的类别数。
        preds (np.ndarray): 预测标签，可以是任意形状（将被展平）。
        labels (np.ndarray): 真实标签，与 preds 形状相同（将被展平）。
        ignore_index (int, optional): 需要忽略的标签索引（如无效标签）。默认值为 None。

    返回:
        np.ndarray: 混淆矩阵，形状为 (num_classes, num_classes)。

    异常:
        ValueError: 如果 preds 和 labels 的长度不匹配或展平后为空。
    """
    # 转换为 NumPy 数组并展平
    preds = np.asarray(preds, dtype=np.int64).flatten()
    labels = np.asarray(labels, dtype=np.int64).flatten()

    # 检查输入有效性
    if len(preds) == 0 or len(labels) == 0:
        raise ValueError("预测值和标签值不能为空。")
    if len(preds) != len(labels):
        raise ValueError(f"预测值 (长度 {len(preds)}) 和标签值 (长度 {len(labels)}) 的长度必须相同。")

    # 掩码：忽略无效标签（ignore_index 以及 <0 或 >= num_classes）
    if ignore_index is not None:
        mask = (labels != ignore_index) & (labels >= 0) & (labels < num_classes)
    else:
        mask = (labels >= 0) & (labels < num_classes)

    valid_preds = preds[mask]
    valid_labels = labels[mask]

    # 如果没有有效数据，返回全零矩阵并记录警告
    if len(valid_preds) == 0:
        print("警告: 未发现有效的预测值或标签值，返回全零混淆矩阵。")
        return np.zeros((num_classes, num_classes), dtype=np.int64)

    # 使用 np.bincount 计算混淆矩阵
    conf_matrix = np.bincount(
        num_classes * valid_labels + valid_preds,
        minlength=num_classes ** 2
    ).reshape(num_classes, num_classes)

    return conf_matrix

def compute_iou(conf_matrix, nan_replacement=0):
    """
    从混淆矩阵计算每个类别的 IoU。

    参数:
        conf_matrix (np.ndarray): 混淆矩阵，形状为 (num_classes, num_classes)。
        nan_replacement (float, optional): 当并集为零时替换 NaN 的值。
            默认值为 0，以避免 mIoU 计算中的 NaN。可选值：1（表示完美预测）。

    返回:
        np.ndarray: 每个类别的 IoU，NaN 值被替换为 nan_replacement。

    注意:
        - IoU 计算公式为 交集 / 并集。
        - 如果并集为零（该类别无预测或无真实标签），IoU 设为 nan_replacement。
    """
    # 检查混淆矩阵形状
    if conf_matrix.shape[0] != conf_matrix.shape[1]:
        raise ValueError("混淆矩阵必须是方阵。")

    # 交集：对角线元素
    intersection = np.diag(conf_matrix)

    # 并集：行和 + 列和 - 交集
    union = conf_matrix.sum(axis=1) + conf_matrix.sum(axis=0) - intersection

    # 计算 IoU，处理除零情况
    iou = np.where(union > 0, intersection / union, nan_replacement)

    return iou

# 示例使用
if __name__ == "__main__":
    # 测试数据
    num_classes = 6
    preds = np.array([0, 1, 2, 3, 4, 5, 0, 1, 255])  # 包含一个无效标签 255
    labels = np.array([0, 1, 2, 2, 4, 5, 0, 0, 255])  # 包含一个无效标签 255

    # 计算混淆矩阵，忽略标签 255
    conf_matrix = compute_confusion_matrix(num_classes, preds, labels, ignore_index=255)
    print("混淆矩阵:")
    print(conf_matrix)

    # 计算 IoU
    iou = compute_iou(conf_matrix, nan_replacement=0)
    print("每类 IoU:", iou)
    print("mIoU:", np.mean(iou))

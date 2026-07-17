import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm
import logging
from torch.utils.tensorboard import SummaryWriter
import os
import matplotlib.pyplot as plt # 虽然 val 函数不直接用，但原始 train.py 导入了，这里保留

# 配置日志
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(message)s')

# --- 从 train.py 中提取并统一的 AverageMeter 类 ---
class AverageMeter:
    """计算并存储平均值和当前值"""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        if self.count > 0:
            self.avg = self.sum / self.count
        else:
            self.avg = 0

# --- 从 train.py 中提取并统一的 compute_confusion_matrix 函数 ---
def compute_confusion_matrix(num_classes, pred, target, ignore_index=255):
    """计算混淆矩阵"""
    # 确保 target 和 pred 都是 numpy 数组
    if isinstance(target, torch.Tensor):
        target = target.cpu().numpy()
    if isinstance(pred, torch.Tensor):
        pred = pred.cpu().numpy()

    mask = (target >= 0) & (target < num_classes) & (target != ignore_index)
    # 确保 target_masked 和 pred_masked 中的值在有效类别范围内
    target_masked = target[mask].astype(int)
    pred_masked = pred[mask].astype(int)

    # 对于 pred_masked，确保值不会超出 [0, num_classes-1] 的范围
    # 这在模型输出可能产生意外值时提供一层保护
    pred_masked = np.clip(pred_masked, 0, num_classes - 1)

    # 仅在 target_masked 和 pred_masked 都有元素时计算
    if target_masked.size == 0:  # 如果没有有效像素
        return np.zeros((num_classes, num_classes), dtype=np.int64)

    conf_matrix = np.bincount(
        num_classes * target_masked + pred_masked,
        minlength=num_classes ** 2
    ).reshape(num_classes, num_classes)
    return conf_matrix

# --- 从 train.py 中提取并统一的 compute_metrics 函数 ---
# 确保这个函数与 train.py 中的定义完全一致
def compute_metrics(conf_matrix, num_classes, epoch, foreground_classes=None):
    """根据混淆矩阵计算各项指标。
    mIoU 和 mF1 可以只针对前景类计算（如果提供了 foreground_classes）。
    Kappa 和 OA 总是基于所有类别计算。
    """
    if foreground_classes is None:  # 默认为所有类别都参与mIoU和mF1计算
        foreground_classes = list(range(num_classes))

    if conf_matrix.sum() == 0:
        logging.warning(f"Epoch {epoch}: 混淆矩阵为空或全为零，所有指标返回零值。")
        return {
            'mIoU': 0.0, 'Kappa': 0.0, 'mF1': 0.0, 'oa': 0.0,
            'iou_per_class': np.zeros(num_classes, dtype=float),
            'precision_per_class': np.zeros(num_classes, dtype=float),
            'recall_per_class': np.zeros(num_classes, dtype=float),
            'f1_per_class': np.zeros(num_classes, dtype=float),
            'conf_matrix': conf_matrix
        }

    class_totals = conf_matrix.sum(axis=1)  # GT中每个类别的像素总数 (TP + FN)
    pred_totals = conf_matrix.sum(axis=0)  # 预测中每个类别的像素总数 (TP + FP)
    correct = np.diag(conf_matrix)  # 每个类别正确预测的像素数 (TP)

    # IoU per class
    union = class_totals + pred_totals - correct
    iou_per_class = np.zeros(num_classes, dtype=float)
    valid_iou_mask = union > 0
    iou_per_class[valid_iou_mask] = correct[valid_iou_mask] / union[valid_iou_mask]

    # Precision per class
    precision_per_class = np.zeros(num_classes, dtype=float)
    valid_precision_mask = pred_totals > 0
    precision_per_class[valid_precision_mask] = correct[valid_precision_mask] / pred_totals[valid_precision_mask]

    # Recall per class
    recall_per_class = np.zeros(num_classes, dtype=float)
    valid_recall_mask = class_totals > 0
    recall_per_class[valid_recall_mask] = correct[valid_recall_mask] / class_totals[valid_recall_mask]

    # F1 Score per class
    f1_per_class = np.zeros(num_classes, dtype=float)
    valid_f1_mask = (precision_per_class + recall_per_class) > 0
    f1_per_class[valid_f1_mask] = 2 * (precision_per_class[valid_f1_mask] * recall_per_class[valid_f1_mask]) / \
                                  (precision_per_class[valid_f1_mask] + recall_per_class[valid_f1_mask])

    # mIoU: mean IoU over specified (foreground) classes
    foreground_iou_mask = np.isin(np.arange(num_classes), foreground_classes)
    relevant_foreground_classes_for_miou = foreground_iou_mask & (class_totals > 0)
    if np.any(relevant_foreground_classes_for_miou):
        mIoU = np.mean(iou_per_class[relevant_foreground_classes_for_miou])
    else:
        mIoU = 0.0
        # 如果所有指定的前景类在GT中都没有出现，则mIoU为0，这里可以打印调试信息
        if np.any(foreground_iou_mask):
            logging.debug(f"Epoch {epoch}: 指定的前景类 {foreground_classes} 在当前GT中均未出现，mIoU设为0。")

    # mF1: mean F1 Score over specified (foreground) classes
    foreground_f1_mask = np.isin(np.arange(num_classes), foreground_classes)
    relevant_foreground_classes_for_mf1 = foreground_f1_mask & (class_totals > 0)
    if np.any(relevant_foreground_classes_for_mf1):
        mF1 = np.mean(f1_per_class[relevant_foreground_classes_for_mf1])
    else:
        mF1 = 0.0
        # 如果所有指定的前景类在GT中都没有出现，则mF1为0
        if np.any(foreground_f1_mask):
            logging.debug(f"Epoch {epoch}: 指定的前景类 {foreground_classes} 在当前GT中均未出现，mF1设为0。")

    # OA: Overall Accuracy
    total_pixels = conf_matrix.sum()
    oa = correct.sum() / total_pixels if total_pixels > 0 else 0.0

    # Kappa Coefficient
    po = oa
    pe = (pred_totals * class_totals).sum() / (total_pixels ** 2) if total_pixels > 0 else 0.0
    Kappa = (po - pe) / (1 - pe) if (1 - pe) != 0 else (1.0 if po == pe else 0.0) # 避免除以零

    # 记录GT中未出现的类别（调试用）
    present_classes_in_gt_mask = class_totals > 0
    if not np.all(present_classes_in_gt_mask):
        missing_classes_in_gt = np.where(~present_classes_in_gt_mask)[0]
        logging.debug(f"Epoch {epoch}: GT中未出现的类别: {missing_classes_in_gt.tolist()}")

    return {
        'mIoU': mIoU, 'Kappa': Kappa, 'mF1': mF1, 'oa': oa,
        'iou_per_class': iou_per_class,
        'precision_per_class': precision_per_class,
        'recall_per_class': recall_per_class,
        'f1_per_class': f1_per_class,
        'conf_matrix': conf_matrix
    }

# --- 验证函数 (validate) ---
def validate(val_loader, model, criterion, epoch, device, writer: SummaryWriter, config):
    """验证函数 (仅分割任务)"""
    model.eval() # 设置模型为评估模式
    val_loss_meter = AverageMeter() # 用于记录验证集平均损失

    # 从配置中获取必要的参数
    num_classes = config["model"]["num_classes"]
    use_dsm_input = config["dataset"].get("use_dsm", False)
    ignore_index = config["dataset"].get("ignore_index", 255)
    class_names = config["dataset"].get("class_names", [f"Class_{i}" for i in range(num_classes)])

    # --- 修改这里：将默认前景类别从 `list(range(1, num_classes))` 改为 `list(range(num_classes))` ---
    # 这样，默认情况下，所有类别（包括类别0）都将被视为前景类别来计算mIoU和mF1。
    # 如果配置文件中明确设置了 `foreground_classes`，则以配置文件为准。
    foreground_classes = config["dataset"].get("foreground_classes", list(range(num_classes)))


    # 初始化混淆矩阵
    confusion_matrix = np.zeros((num_classes, num_classes), dtype=np.int64)

    logging.info(f"开始验证第 {epoch} 个 epoch")
    with torch.no_grad(): # 在验证阶段禁用梯度计算，节省内存和计算
        pbar = tqdm(total=len(val_loader), desc=f"验证 [Epoch {epoch}]", unit="batch", leave=True)
        for batch_idx, batch_data in enumerate(val_loader):
            images = batch_data[0].to(device, non_blocking=True)
            labels = batch_data[1].to(device, non_blocking=True)

            dsm_input_tensor = None
            if use_dsm_input:
                if len(batch_data) >= 3: # 检查是否存在第三个元素作为DSM
                    dsm_input_tensor = batch_data[2].to(device, non_blocking=True)
                elif batch_idx == 0: # 仅在第一个batch警告一次
                    logging.warning(
                        f"Epoch {epoch} 验证批次 {batch_idx}: 配置要求使用DSM输入 (use_dsm: true)，但当前批次数据未提供DSM。模型将不使用DSM。")

            # 模型前向传播
            # 假设模型总是返回分割输出，如果是元组则取第一个
            if use_dsm_input and dsm_input_tensor is not None:
                # 为未来使用DSM输入准备的分支
                outputs = model(images, dsm_input_tensor)
            else:
                # 当不使用DSM时，只传递一个参数给模型
                outputs = model(images)

            seg_out = outputs[0] if isinstance(outputs, (list, tuple)) else outputs

            # 计算损失
            # 注意：criterion.forward 方法可能需要 epoch 参数，这里传入当前的 epoch
            # 如果 CombinedLoss 实例在验证阶段不需要动态 alpha，criterion 内部会忽略 epoch 参数
            total_loss, _ = criterion(seg_out, labels, epoch)


            # 更新损失记录器
            val_loss_meter.update(total_loss.item(), images.size(0))

            # 计算预测并累积混淆矩阵
            # detach() 和 cpu() 确保在CPU上进行NumPy操作，避免显存占用
            preds = seg_out.argmax(dim=1).detach().cpu().numpy()
            labels_np = labels.detach().cpu().numpy()
            batch_conf_matrix = compute_confusion_matrix(num_classes, preds.flatten(),
                                                         labels_np.flatten(), ignore_index=ignore_index)
            confusion_matrix += batch_conf_matrix
            pbar.update(1)
        pbar.close()

    # Epoch 结束后的指标计算
    # 调用统一的 compute_metrics 函数
    val_metrics_results = compute_metrics(confusion_matrix, num_classes, epoch, foreground_classes)

    # TensorBoard 记录整个 Epoch 的验证指标
    if writer:
        writer.add_scalar("val_epoch/loss_avg", val_loss_meter.avg, epoch)
        writer.add_scalar("val_epoch/mIoU", val_metrics_results['mIoU'], epoch)
        writer.add_scalar("val_epoch/mF1", val_metrics_results['mF1'], epoch)
        writer.add_scalar("val_epoch/Kappa", val_metrics_results['Kappa'], epoch)
        writer.add_scalar("val_epoch/OA", val_metrics_results['oa'], epoch)

        # 记录每个类别的 IoU、Precision、Recall、F1
        for cls_idx, cls_name_str in enumerate(class_names):
            if cls_idx < num_classes:
                writer.add_scalar(f"val_iou_per_class/IoU_{cls_name_str}",
                                  val_metrics_results['iou_per_class'][cls_idx], epoch)
                writer.add_scalar(f"val_precision_per_class/Precision_{cls_name_str}",
                                  val_metrics_results['precision_per_class'][cls_idx], epoch)
                writer.add_scalar(f"val_recall_per_class/Recall_{cls_name_str}",
                                  val_metrics_results['recall_per_class'][cls_idx], epoch)
                writer.add_scalar(f"val_f1_per_class/F1_{cls_name_str}",
                                  val_metrics_results['f1_per_class'][cls_idx], epoch)

    # 日志记录验证结果
    log_msg_header = f"Epoch {epoch} 验证完成。"
    log_msg_loss = f"\t验证损失: {val_loss_meter.avg:.4f}"
    log_msg_metrics_header = "\t验证集指标 (Metrics on Validation Set):"

    # 根据 foreground_classes 的实际值调整日志输出
    fg_log_str = "所有类别 (0-" + str(num_classes-1) + ")" if foreground_classes == list(range(num_classes)) else str(foreground_classes)

    log_msg_miou = f"\t  mIoU (FG: {fg_log_str}): {val_metrics_results['mIoU']:.4f}"
    log_msg_mf1 = f"\t  mF1 (FG: {fg_log_str}):  {val_metrics_results['mF1']:.4f}"
    log_msg_oa = f"\t  OA (Overall Accuracy): {val_metrics_results['oa']:.4f}"
    log_msg_kappa = f"\t  Kappa Coefficient:   {val_metrics_results['Kappa']:.4f}"
    logging.info(
        f"{log_msg_header}\n{log_msg_loss}\n{log_msg_metrics_header}\n{log_msg_miou}\n{log_msg_mf1}\n{log_msg_oa}\n{log_msg_kappa}")

    # IoU per class 的详细日志
    iou_per_class_str_list = [f"{name}: {iou:.4f}" for name, iou in
                              zip(class_names, val_metrics_results['iou_per_class'])]
    logging.info(f"\t  IoU per class: [{', '.join(iou_per_class_str_list)}]")


    # 返回平均损失和计算得到的指标字典
    return val_loss_meter.avg, val_metrics_results


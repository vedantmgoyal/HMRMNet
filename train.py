import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm
import logging
from torch.utils.tensorboard import SummaryWriter
from torch.cuda.amp import autocast, GradScaler
import os
import matplotlib.pyplot as plt

# 配置日志
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(message)s')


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


def compute_confusion_matrix(num_classes, pred, target, ignore_index=255):
    """计算混淆矩阵"""
    # 确保 target 和 pred 都是 numpy 数组`
    if isinstance(target, torch.Tensor):
        target = target.cpu().numpy()
    if isinstance(pred, torch.Tensor):
        pred = pred.cpu().numpy()

    mask = (target >= 0) & (target < num_classes) & (target != ignore_index)
    target_masked = target[mask].astype(int)
    pred_masked = pred[mask].astype(int)

    # 确保预测值在有效类别范围内，防止越界
    pred_masked = np.clip(pred_masked, 0, num_classes - 1)

    if target_masked.size == 0:
        return np.zeros((num_classes, num_classes), dtype=np.int64)

    # 计算混淆矩阵
    # num_classes * target_masked + pred_masked 会将 (true, pred) 对映射到一个唯一的整数索引
    # 然后 bincount 计算每个索引的出现次数
    conf_matrix = np.bincount(
        num_classes * target_masked + pred_masked,
        minlength=num_classes ** 2
    ).reshape(num_classes, num_classes)
    return conf_matrix


def compute_metrics(conf_matrix, num_classes, epoch, foreground_classes=None):
    """根据混淆矩阵计算各项指标"""
    # 如果未指定前景类别，则默认所有类别都是前景
    if foreground_classes is None:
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

    # 各项计算
    class_totals = conf_matrix.sum(axis=1)  # 真实类别总数 (行和)
    pred_totals = conf_matrix.sum(axis=0)  # 预测类别总数 (列和)
    correct = np.diag(conf_matrix)  # 对角线元素，正确预测的数量

    # IoU (Intersection over Union)
    union = class_totals + pred_totals - correct
    iou_per_class = np.zeros(num_classes, dtype=float)
    valid_iou_mask = union > 0
    iou_per_class[valid_iou_mask] = correct[valid_iou_mask] / union[valid_iou_mask]

    # Precision
    precision_per_class = np.zeros(num_classes, dtype=float)
    valid_precision_mask = pred_totals > 0
    precision_per_class[valid_precision_mask] = correct[valid_precision_mask] / pred_totals[valid_precision_mask]

    # Recall
    recall_per_class = np.zeros(num_classes, dtype=float)
    valid_recall_mask = class_totals > 0
    recall_per_class[valid_recall_mask] = correct[valid_recall_mask] / class_totals[valid_recall_mask]

    # F1 Score
    f1_per_class = np.zeros(num_classes, dtype=float)
    valid_f1_mask = (precision_per_class + recall_per_class) > 0
    f1_per_class[valid_f1_mask] = 2 * (precision_per_class[valid_f1_mask] * recall_per_class[valid_f1_mask]) / \
                                  (precision_per_class[valid_f1_mask] + recall_per_class[valid_f1_mask])

    # Mean IoU (mIoU) for foreground classes
    foreground_iou_mask = np.isin(np.arange(num_classes), foreground_classes)
    # 只有当真实类别存在像素时才计算其对 mIoU 的贡献
    relevant_foreground_classes_for_miou = foreground_iou_mask & (class_totals > 0)
    if np.any(relevant_foreground_classes_for_miou):
        mIoU = np.mean(iou_per_class[relevant_foreground_classes_for_miou])
    else:
        mIoU = 0.0

    # Mean F1 Score (mF1) for foreground classes
    foreground_f1_mask = np.isin(np.arange(num_classes), foreground_classes)
    relevant_foreground_classes_for_mf1 = foreground_f1_mask & (class_totals > 0)
    if np.any(relevant_foreground_classes_for_mf1):
        mF1 = np.mean(f1_per_class[relevant_foreground_classes_for_mf1])
    else:
        mF1 = 0.0

    # Overall Accuracy (OA)
    total_pixels = conf_matrix.sum()
    oa = correct.sum() / total_pixels if total_pixels > 0 else 0.0

    # Kappa Coefficient
    po = oa
    pe = (pred_totals * class_totals).sum() / (total_pixels ** 2) if total_pixels > 0 else 0.0
    Kappa = (po - pe) / (1 - pe) if (1 - pe) != 0 else (1.0 if po == pe else 0.0)  # 避免除以零

    return {
        'mIoU': mIoU, 'Kappa': Kappa, 'mF1': mF1, 'oa': oa,
        'iou_per_class': iou_per_class, 'precision_per_class': precision_per_class,
        'recall_per_class': recall_per_class, 'f1_per_class': f1_per_class,
        'conf_matrix': conf_matrix
    }


def plot_and_save_confusion_matrix(conf_matrix, class_names, log_dir, prefix="train", normalize=True):
    """绘制并保存混淆矩阵图。"""
    if conf_matrix is None or conf_matrix.sum() == 0:
        logging.warning(f"{prefix} 混淆矩阵为空或全为零，跳过 '{prefix}' 混淆矩阵的绘图。")
        return
    num_classes = conf_matrix.shape[0]
    cm_plot_dir = os.path.join(log_dir, "confusion_matrices_plots")
    os.makedirs(cm_plot_dir, exist_ok=True)

    cm_to_plot = conf_matrix.copy()

    if normalize:
        row_sums = cm_to_plot.sum(axis=1, keepdims=True)
        # 使用 np.divide 避免除以零，并将零除结果设为零
        cm_normalized = np.divide(cm_to_plot.astype('float'), row_sums, out=np.zeros_like(cm_to_plot, dtype=float),
                                  where=row_sums != 0)
        cm_to_plot = cm_normalized
        title = f"{prefix.capitalize()} Normalized Confusion Matrix"
        fmt = ".3f"  # 格式化为浮点数
        filename_suffix = "_normalized"
    else:
        title = f"{prefix.capitalize()} Confusion Matrix"
        fmt = "d"  # 格式化为整数
        filename_suffix = ""

    # 动态调整图表大小以适应类别数量
    effective_len_for_plot_size = num_classes
    if class_names and len(class_names) == num_classes:
        effective_len_for_plot_size = len(class_names)  # 使用实际类别名称数量来决定大小
    fig_width = max(8, effective_len_for_plot_size * 1.2)  # 最小宽度8，随类别增多而增加
    fig_height = max(6, effective_len_for_plot_size)  # 最小高度6，随类别增多而增加

    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    im = ax.imshow(cm_to_plot, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)  # 调整色条大小和位置

    ax.set(xticks=np.arange(cm_to_plot.shape[1]), yticks=np.arange(cm_to_plot.shape[0]),
           title=title,
           ylabel='True label',
           xlabel='Predicted label')

    # 设置类别标签
    if class_names and len(class_names) == num_classes:
        ax.set_xticklabels(class_names, rotation=45, ha="right", rotation_mode="anchor")
        ax.set_yticklabels(class_names)
    else:
        # 如果class_names不匹配，发出警告并使用数字标签
        if class_names and len(class_names) != num_classes:
            logging.warning(
                f"提供的 class_names 长度 ({len(class_names)})与类别数 ({num_classes}) 不匹配。将使用数字标签。")
        ax.set_xticklabels(np.arange(num_classes))
        ax.set_yticklabels(np.arange(num_classes))

    # 在每个单元格中显示数值
    thresh = cm_to_plot.max() / 2. if cm_to_plot.max() > 0 else 0.5  # 确定文本颜色阈值
    for i in range(cm_to_plot.shape[0]):
        for j in range(cm_to_plot.shape[1]):
            ax.text(j, i, format(cm_to_plot[i, j], fmt),
                    ha="center", va="center",  # 水平垂直居中
                    color="white" if cm_to_plot[i, j] > thresh else "black",  # 根据背景色调整文本颜色
                    fontsize=8)

    fig.tight_layout()  # 自动调整子图参数，使之填充整个图像区域
    plot_filename = f"{prefix}_confusion_matrix{filename_suffix}.png"
    plot_path = os.path.join(cm_plot_dir, plot_filename)

    try:
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')  # 保存图片，dpi可调整分辨率
        logging.debug(f"{prefix.capitalize()} 混淆矩阵图已保存至 {plot_path}")
    except Exception as e:
        logging.error(f"保存 {prefix} 混淆矩阵图时出错: {e}")
    plt.close(fig)  # 关闭图表，释放内存


class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0, ignore_index=255, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.ignore_index = ignore_index
        self.reduction = reduction
        logging.info(
            f"FocalLoss 初始化: gamma={self.gamma}, ignore_index={self.ignore_index}, reduction='{self.reduction}'")
        if self.alpha is not None:
            if not isinstance(self.alpha, nn.Parameter):
                # 注册为 nn.Parameter，以便在模型移动到GPU时自动跟随
                self.alpha = nn.Parameter(self.alpha, requires_grad=False)
            logging.info(f"FocalLoss 使用类别权重 alpha: {self.alpha.data.tolist()}")

    def forward(self, inputs, targets):
        # 输入维度检查
        if inputs.dim() != 4: raise ValueError(f"FocalLoss inputs 维度应为 4 (BxCxHxW), 实际为: {inputs.shape}")
        if targets.dim() != 3: raise ValueError(f"FocalLoss targets 维度应为 3 (BxHxW), 实际为: {targets.shape}")
        if inputs.size(0) != targets.size(0) or inputs.size(2) != targets.size(1) or inputs.size(3) != targets.size(2):
            raise ValueError(f"输入和目标尺寸不匹配: inputs {inputs.shape}, targets {targets.shape}")

        num_classes = inputs.shape[1]  # C
        log_prob = F.log_softmax(inputs, dim=1)
        targets_long = targets.long()

        # 创建有效像素的掩码
        valid_mask = (targets_long != self.ignore_index)

        # 对 targets_long 中的 ignore_index 进行钳位，避免 gather 越界
        # 在计算 log_pt 之前，需要确保 targets 的值在 [0, num_classes - 1] 之间
        # 虽然 gather 会忽略 ignore_index，但如果 ignore_index 的值本身就超出范围，会报错
        clamped_targets_for_gather = targets_long.clone()
        clamped_targets_for_gather[~valid_mask] = 0  # 将ignore_index设置为0或其他有效类别，不影响后续valid_mask的过滤

        # gather 是根据 target 的值从 log_prob 中取出对应类别的概率
        # unsqueeze(1) 是为了与 log_prob 的维度匹配，方便 gather 操作
        log_pt = torch.gather(log_prob, 1, clamped_targets_for_gather.unsqueeze(1))
        log_pt = log_pt.squeeze(1)  # 移除多余的维度

        # 计算 pt (p_t = exp(log_p_t))
        pt = torch.exp(log_pt)

        # 计算 (1 - pt)^gamma
        focal_weight = torch.pow(1 - pt, self.gamma)

        # 应用类别权重 alpha
        if self.alpha is not None:
            # 确保 alpha 和 targets 在同一个设备上
            if self.alpha.device != targets_long.device:
                self.alpha = self.alpha.to(targets_long.device)
            # 使用 gather 从 alpha 中获取每个像素对应的类别权重
            # view(-1) 将 targets 展平，gather 适用于展平后的张量
            # clamp(0, num_classes - 1) 确保索引在有效范围内，防止 gather 越界
            alpha_t = self.alpha.gather(0, targets_long.view(-1).clamp(0, num_classes - 1)).view_as(targets_long)
            focal_loss = -alpha_t * focal_weight * log_pt
        else:
            focal_loss = -focal_weight * log_pt

        # 仅对有效像素计算损失
        focal_loss = focal_loss * valid_mask.float()  # valid_mask.float() 将 True/False 转换为 1.0/0.0

        # 根据 reduction 类型返回损失
        if self.reduction == 'mean':
            # clamp(min=1) 避免除以零，尤其是在所有像素都是 ignore_index 的情况下
            return focal_loss.sum() / valid_mask.sum().clamp(min=1)
        elif self.reduction == 'sum':
            return focal_loss.sum()
        elif self.reduction == 'none':
            return focal_loss
        else:
            raise ValueError(f"不支持的 reduction 类型: {self.reduction}")


class CombinedLoss(nn.Module):
    """
    结合了 (可选 Focal Loss 或 Weighted CE) 和 Dice Loss 的分割损失。
    【新增功能】: 支持动态调整Focal/CE和Dice Loss之间的权重。
    """

    def __init__(self, class_weights, alpha=0.7, ignore_index=255, use_focal_loss=True, focal_loss_gamma=2.0,
                 dynamic_weight_params=None):
        """
        初始化组合损失。
        Args:
            class_weights (torch.Tensor or None): 每个类别的权重。
            alpha (float): 当不使用动态权重时，用于混合基础损失和Dice损失的固定权重。
            ignore_index (int): 在计算损失时要忽略的目标标签值。
            use_focal_loss (bool): 是否使用 Focal Loss 作为基础损失，否则使用 CrossEntropyLoss。
            focal_loss_gamma (float): Focal Loss 的 gamma 参数。
            dynamic_weight_params (dict or None): 动态权重调度的参数。
                例: {'enabled': True, 'start': 0.9, 'end': 0.1, 'max_epoch': 100}
        """
        super().__init__()
        if class_weights is not None:
            if not isinstance(class_weights, nn.Parameter):
                self.class_weights = nn.Parameter(class_weights, requires_grad=False)
            logging.info(f"CombinedLoss: 使用类别权重: {self.class_weights.data.tolist()}")
        else:
            self.class_weights = None
            logging.warning("CombinedLoss: 未提供类别权重，CE/Dice Loss将使用均等权重。")

        self.loss_mix_alpha = alpha  # 固定的 alpha
        self.ignore_index = ignore_index
        self.use_focal_loss = use_focal_loss
        self.focal_loss_gamma = focal_loss_gamma
        # 【新增】存储动态权重参数
        self.dynamic_weight_params = dynamic_weight_params if dynamic_weight_params else {'enabled': False}

        base_loss_name = "Focal Loss" if self.use_focal_loss else "Weighted CE Loss"
        if self.dynamic_weight_params.get('enabled', False):
            # 如果启用动态权重，记录相关信息
            dw_p = self.dynamic_weight_params
            logging.info(f"CombinedLoss 初始化: 使用动态权重, {base_loss_name} + Dice Loss。")
            logging.info(
                f"  -> Alpha 将从 {dw_p['start']:.2f} 动态变化到 {dw_p['end']:.2f} (在 {dw_p['max_epoch']} 个 Epochs 内)。")
        else:
            # 使用固定权重
            logging.info(
                f"CombinedLoss 初始化: 使用固定权重, {base_loss_name} + Dice Loss. {base_loss_name} 权重 Alpha = {self.loss_mix_alpha}")

        if self.use_focal_loss:
            self.base_loss_fn = FocalLoss(alpha=self.class_weights, gamma=self.focal_loss_gamma,
                                          ignore_index=self.ignore_index, reduction='mean')
        else:
            self.base_loss_fn = nn.CrossEntropyLoss(weight=self.class_weights,
                                                    ignore_index=self.ignore_index, reduction='mean')
        logging.info(f"CombinedLoss: ignore_index={self.ignore_index}")

    def dice_loss(self, pred_softmax, target_one_hot, valid_mask_for_dice, smooth=1e-5):
        # pred_softmax: (B, C, H, W)
        # target_one_hot: (B, C, H, W)
        # valid_mask_for_dice: (B, 1, H, W)

        # 应用有效像素掩码
        pred_softmax_masked = pred_softmax * valid_mask_for_dice
        target_one_hot_masked = target_one_hot * valid_mask_for_dice

        # 计算交集和并集
        intersection = (pred_softmax_masked * target_one_hot_masked).sum(dim=(0, 2, 3))  # (C,)
        pred_sum = pred_softmax_masked.sum(dim=(0, 2, 3))  # (C,)
        target_sum = target_one_hot_masked.sum(dim=(0, 2, 3))  # (C,)

        # 计算每个类别的 Dice 系数
        dice_coeff_per_class = (2. * intersection + smooth) / (pred_sum + target_sum + smooth)

        # Dice Loss = 1 - Dice Coeff
        dice_loss_per_class = 1 - dice_coeff_per_class

        # 应用类别权重
        if self.class_weights is not None:
            # 确保权重在正确设备上
            current_weights = self.class_weights.to(dice_loss_per_class.device)
            # 只有当对应类别在图像中存在时才将其加入损失计算
            # 例如，如果某个类别在当前batch中完全没有真实像素（target_sum=0），其Dice Loss是无意义的
            # 可以在计算总和时，只考虑那些在当前batch中存在真实像素的类别
            # 但为了简化，这里保持原逻辑，即对所有类别都加权求和，除非权重为0
            weighted_dice_loss = (dice_loss_per_class * current_weights).sum() / current_weights.sum().clamp(min=1e-6)
        else:
            weighted_dice_loss = dice_loss_per_class.mean()  # 如果没有权重，则简单平均

        return weighted_dice_loss

    def forward(self, seg_out, target, epoch):
        # seg_out: (B, C, H, W) 模型输出的 logits
        # target: (B, H, W) 真实的类别标签

        # --- 计算动态 alpha ---
        if self.dynamic_weight_params.get('enabled', False):
            params = self.dynamic_weight_params
            # 线性插值计算当前 alpha
            # 进度 = (当前epoch - 1) / (总epoch - 1)
            # max(1, ...) 避免总 epoch 为 1 时除以 0
            progress = (epoch - 1) / max(1, params['max_epoch'] - 1)
            # 确保进度在 [0, 1] 范围内
            progress = min(progress, 1.0)

            start_alpha = params['start']
            end_alpha = params['end']

            # 计算当前 epoch 的 alpha 值
            current_alpha = start_alpha - (start_alpha - end_alpha) * progress
        else:
            current_alpha = self.loss_mix_alpha  # 使用固定的 alpha

        # --- 计算基础损失 (Focal or CE) ---
        if self.use_focal_loss:
            base_loss_val = self.base_loss_fn(seg_out, target)
        else:
            # CrossEntropyLoss 期望 target 为 long 类型
            base_loss_val = self.base_loss_fn(seg_out, target.long())

        # --- 计算 Dice Loss ---
        # 1. 对模型输出进行 softmax，得到概率
        pred_softmax_for_dice = torch.softmax(seg_out, dim=1)

        num_classes = seg_out.shape[1]
        target_long_for_dice = target.long()

        # 2. 创建有效像素掩码 (忽略 ignore_index 的像素)
        valid_pixels_for_dice_mask_bhw = (target_long_for_dice != self.ignore_index)  # (B, H, W)

        # 3. 将 target 转换为 one-hot 编码
        # 为了 one-hot 编码，需要将 ignore_index 替换为有效值 (例如 0)，不影响结果因为它会被 mask 掉
        target_clamped_for_onehot = target_long_for_dice.clone()
        target_clamped_for_onehot[~valid_pixels_for_dice_mask_bhw] = 0  # 将被忽略的像素的标签设置为 0

        # 进行 one-hot 编码： (B, H, W) -> (B, H, W, C) -> permute -> (B, C, H, W)
        target_one_hot_for_dice = F.one_hot(target_clamped_for_onehot, num_classes).permute(0, 3, 1, 2).float()

        # 4. 扩展 valid_mask_for_dice_mask_bhw 维度以匹配 pred_softmax 和 target_one_hot
        valid_pixels_for_dice_mask_b1hw = valid_pixels_for_dice_mask_bhw.unsqueeze(1)  # (B, 1, H, W)

        # 在计算交集和并集之前，可以通过乘以 valid_pixels_for_dice_mask_b1hw 来去除 ignore_index 的影响
        # 这一步也可以在 dice_loss 内部完成，如当前的实现
        # target_one_hot_for_dice = target_one_hot_for_dice * valid_pixels_for_dice_mask_b1hw

        dice_loss_val = self.dice_loss(pred_softmax_for_dice, target_one_hot_for_dice, valid_pixels_for_dice_mask_b1hw)

        # --- 组合损失 ---
        total_loss = current_alpha * base_loss_val + (1 - current_alpha) * dice_loss_val

        # 返回总损失和当前使用的 alpha
        return total_loss, current_alpha


def get_criterion(config, device, train_loader=None):
    """
    【修改】获取损失函数, 新增对动态权重配置的读取。
    """
    num_classes = config["model"]["num_classes"]
    training_config = config["training"]
    dataset_config = config["dataset"]

    # --- 读取动态权重配置 ---
    dynamic_weight_config = training_config.get("dynamic_loss_weighting", {})
    dynamic_weight_params = None
    if dynamic_weight_config.get("enabled", False):
        max_epoch = training_config.get("max_epoch")
        if not max_epoch:
            raise ValueError("要启用动态损失权重，必须在配置文件的 training 部分设置 'max_epoch'。")
        dynamic_weight_params = {
            "enabled": True,
            "start": dynamic_weight_config.get("start_alpha", 0.9),
            "end": dynamic_weight_config.get("end_alpha", 0.1),
            "max_epoch": max_epoch
        }

    # 读取固定的 alpha (当动态权重关闭时使用)
    loss_mix_alpha = training_config.get("loss_alpha", 0.7)
    use_focal_loss = training_config.get("use_focal_loss", False)
    focal_loss_gamma = training_config.get("focal_loss_gamma", 2.0)
    ignore_index = dataset_config.get("ignore_index", 255)

    # --- 获取类别权重 ---
    class_weights_list = None
    if "class_weights" in dataset_config and dataset_config["class_weights"] is not None:
        class_weights_list = dataset_config["class_weights"]
    elif train_loader and hasattr(train_loader.dataset, 'class_weights') and train_loader.dataset.class_weights:
        weights_source = train_loader.dataset.class_weights
        if isinstance(weights_source, dict):
            # 如果 class_weights 是字典，按 num_classes 顺序填充
            class_weights_list = [weights_source.get(cls, 1.0) for cls in range(num_classes)]
        elif isinstance(weights_source, (list, tuple, torch.Tensor)):
            class_weights_list = list(weights_source)
            if len(class_weights_list) != num_classes:
                logging.warning(
                    f"从 DataLoader 获取的类别权重长度 ({len(class_weights_list)}) 与 num_classes ({num_classes}) 不匹配。这可能导致问题。")

    if class_weights_list is None:
        logging.warning("未找到类别权重，损失函数将使用均等权重 (全1)。")
        class_weights_list = [1.0] * num_classes

    class_weights_tensor = torch.tensor(class_weights_list, dtype=torch.float32)

    manual_weight_scales = dataset_config.get('manual_weight_scales', {})
    if manual_weight_scales:
        logging.info(f"应用手动权重缩放: {manual_weight_scales}")
        for cls_idx_str, scale in manual_weight_scales.items():
            cls_idx = int(cls_idx_str)
            if 0 <= cls_idx < num_classes:
                class_weights_tensor[cls_idx] *= float(scale)
    final_class_weights = class_weights_tensor.to(device)

    # --- 创建 CombinedLoss 实例 ---
    return CombinedLoss(class_weights=final_class_weights,
                        alpha=loss_mix_alpha,
                        ignore_index=ignore_index,
                        use_focal_loss=use_focal_loss,
                        focal_loss_gamma=focal_loss_gamma,
                        dynamic_weight_params=dynamic_weight_params).to(device)


def train(train_loader, model, optimizer, epoch, device, writer: SummaryWriter, config, criterion: CombinedLoss):
    model.train()
    num_batches = len(train_loader)
    if num_batches == 0:
        logging.warning(f"Epoch {epoch}: 训练数据加载器为空，跳过训练。")
        return 0.0, {}, np.zeros((config["model"]["num_classes"], config["model"]["num_classes"]), dtype=np.int64)

    training_config = config["training"]
    dataset_config = config["dataset"]
    model_config = config["model"]
    initial_lr = training_config["learning_rate"]
    scheduler_config = training_config.get("scheduler", {})
    warmup_epochs = scheduler_config.get("warmup_epochs", 0)
    warmup_init_factor = scheduler_config.get("warmup_init_factor", 0.1)
    use_amp = training_config.get("use_amp", device.type == 'cuda')
    gradient_clip_norm = training_config.get("gradient_clip_norm", None)
    log_interval = training_config.get("log_interval", 10)
    num_classes = model_config["num_classes"]
    use_dsm_input = dataset_config.get("use_dsm", False)
    ignore_index = dataset_config.get("ignore_index", 255)

    # --- 修改这里：将默认前景类别从 `list(range(1, num_classes))` 改为 `list(range(num_classes))` ---
    # 这样，默认情况下，所有类别（包括类别0）都将被视为前景类别来计算mIoU和mF1。
    # 如果配置文件中明确设置了 `foreground_classes`，则以配置文件为准。
    class_names = dataset_config.get("class_names", [f"Class_{i}" for i in range(num_classes)])
    foreground_classes = dataset_config.get("foreground_classes", list(range(num_classes)))

    scaler = GradScaler(enabled=use_amp)
    if use_amp:
        logging.info(f"Epoch {epoch}: 启用自动混合精度 (AMP)。")
    else:
        logging.info(f"Epoch {epoch}: 未启用自动混合精度 (AMP)。")

    current_optimizer_lr = optimizer.param_groups[0]['lr']
    logging.info(
        f"Epoch {epoch}/{training_config['max_epoch']}: 开始训练。优化器 LR = {current_optimizer_lr:.2e}")

    loss_meter = AverageMeter()
    # 【新增】用于记录当前 alpha 的记录器
    alpha_meter = AverageMeter()
    confusion_matrix_epoch = np.zeros((num_classes, num_classes), dtype=np.int64)

    pbar = tqdm(total=num_batches, desc=f"训练 [Epoch {epoch}/{training_config['max_epoch']}]", unit="batch",
                leave=True)

    for batch_idx, batch_data in enumerate(train_loader):
        global_step = (epoch - 1) * num_batches + batch_idx

        # 学习率预热 (Warmup)
        if epoch <= warmup_epochs and warmup_epochs > 0:
            if num_batches * warmup_epochs > 0:  # 确保总预热步数大于0
                current_total_step = (epoch - 1) * num_batches + batch_idx + 1
                total_warmup_steps_for_all_epochs = warmup_epochs * num_batches
                # 线性递增因子
                scale_factor = min(1.0, current_total_step / total_warmup_steps_for_all_epochs)
                # 计算预热学习率
                lr_warmup = initial_lr * warmup_init_factor + (
                        initial_lr - initial_lr * warmup_init_factor) * scale_factor
                for param_group in optimizer.param_groups:
                    param_group['lr'] = lr_warmup

        labels = batch_data[1].to(device, non_blocking=True)
        images = batch_data[0].to(device, non_blocking=True)
        dsm_input_tensor = None
        if use_dsm_input:
            if len(batch_data) >= 3:  # 确保 batch_data 有足够元素
                dsm_input_tensor = batch_data[2].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)  # 更高效地清零梯度

        with autocast(enabled=use_amp):  # 自动混合精度
            # 根据 use_dsm_input 的值，决定如何调用模型
            if use_dsm_input and dsm_input_tensor is not None:
                # 注意：要让这行代码工作，你的模型 forward 方法需要修改为 def forward(self, x, dsm):
                outputs = model(images, dsm_input_tensor)
            else:
                # 当不使用DSM时，只传递一个参数给模型
                outputs = model(images)

            seg_out = outputs[0] if isinstance(outputs, (list, tuple)) else outputs

            # 【修改】调用损失函数，传入 epoch，并接收 loss 和 current_alpha
            loss, current_alpha = criterion(seg_out, labels, epoch=epoch)

        scaler.scale(loss).backward()  # 损失缩放并反向传播

        # 梯度裁剪
        if gradient_clip_norm is not None and gradient_clip_norm > 0:
            scaler.unscale_(optimizer)  # 在裁剪前解除缩放
            total_norm_clip = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=gradient_clip_norm)
        else:
            total_norm_clip = torch.tensor(0.0)  # 如果不裁剪，则 norm 为 0

        scaler.step(optimizer)  # 更新模型参数
        scaler.update()  # 更新梯度缩放器

        loss_meter.update(loss.item(), images.size(0))
        # 【新增】更新 alpha 记录器
        alpha_meter.update(current_alpha, images.size(0))

        # 计算混淆矩阵 (不需要梯度)
        with torch.no_grad():
            preds_for_cm = seg_out.argmax(dim=1).detach().cpu().numpy()
        labels_np_for_cm = labels.detach().cpu().numpy()
        batch_conf_matrix = compute_confusion_matrix(num_classes, preds_for_cm.flatten(), labels_np_for_cm.flatten(),
                                                     ignore_index=ignore_index)
        confusion_matrix_epoch += batch_conf_matrix  # 累加混淆矩阵

        # 日志输出和 TensorBoard 记录
        if batch_idx % log_interval == 0 or batch_idx == num_batches - 1:
            current_lr_for_pbar = optimizer.param_groups[0]['lr']
            # 【修改】在进度条中显示当前的 alpha 值
            postfix = {
                'Loss': f"{loss_meter.avg:.4f}",
                'Alpha': f"{alpha_meter.avg:.2f}",  # 显示 Epoch 平均 Alpha
                'LR': f"{current_lr_for_pbar:.1e}",
            }
            if gradient_clip_norm is not None and gradient_clip_norm > 0:
                postfix['Grad'] = f"{total_norm_clip:.2f}"
            pbar.set_postfix(postfix)  # 更新进度条后缀

            if writer:  # 如果有 TensorBoard 写入器
                writer.add_scalar("train_step/loss", loss.item(), global_step)
                writer.add_scalar("train_step/learning_rate", current_lr_for_pbar, global_step)
                # 【新增】记录每一步的 alpha
                writer.add_scalar("train_step/loss_alpha", current_alpha, global_step)

        pbar.update(1)  # 更新进度条
    pbar.close()

    # Epoch 结束后的指标计算和记录
    train_metrics_results = compute_metrics(confusion_matrix_epoch, num_classes, epoch, foreground_classes)
    if writer:
        writer.add_scalar("train_epoch/loss_avg", loss_meter.avg, epoch)
        # 【新增】记录整个 epoch 的平均 alpha
        writer.add_scalar("train_epoch/loss_alpha_avg", alpha_meter.avg, epoch)
        writer.add_scalar("train_epoch/mIoU", train_metrics_results['mIoU'], epoch)
        writer.add_scalar("train_epoch/mF1", train_metrics_results['mF1'], epoch)
        writer.add_scalar("train_epoch/Kappa", train_metrics_results['Kappa'], epoch)
        writer.add_scalar("train_epoch/OA", train_metrics_results['oa'], epoch)

        # 记录每个类别的 IoU, Precision, Recall, F1
        for cls_idx, cls_name_str in enumerate(class_names):
            if cls_idx < num_classes:  # 确保索引不越界
                writer.add_scalar(f"train_iou_per_class/IoU_{cls_name_str}",
                                  train_metrics_results['iou_per_class'][cls_idx], epoch)
                writer.add_scalar(f"train_precision_per_class/Precision_{cls_name_str}",
                                  train_metrics_results['precision_per_class'][cls_idx], epoch)
                writer.add_scalar(f"train_recall_per_class/Recall_{cls_name_str}",
                                  train_metrics_results['recall_per_class'][cls_idx], epoch)
                writer.add_scalar(f"train_f1_per_class/F1_{cls_name_str}",
                                  train_metrics_results['f1_per_class'][cls_idx], epoch)

    # 【修改】在日志中报告平均 Alpha
    log_msg_header = f"Epoch {epoch}/{training_config['max_epoch']} 训练完成。"
    log_msg_loss = f"\tAvg Loss: {loss_meter.avg:.4f} (Avg Alpha: {alpha_meter.avg:.3f})"
    log_msg_metrics_header = "\t训练集指标 (Metrics on Training Set):"

    # 根据 foreground_classes 的实际值调整日志输出
    fg_log_str = "所有类别 (0-" + str(num_classes - 1) + ")" if foreground_classes == list(range(num_classes)) else str(
        foreground_classes)

    log_msg_miou = f"\t  mIoU (FG: {fg_log_str}): {train_metrics_results['mIoU']:.4f}"
    log_msg_mf1 = f"\t  mF1 (FG: {fg_log_str}):  {train_metrics_results['mF1']:.4f}"
    logging.info(f"{log_msg_header}\n{log_msg_loss}\n{log_msg_metrics_header}\n{log_msg_miou}\n{log_msg_mf1}")

    return loss_meter.avg, train_metrics_results, confusion_matrix_epoch


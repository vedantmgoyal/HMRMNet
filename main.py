import os
import torch
import logging
import argparse
import yaml
import numpy as np
import pandas as pd
from torch.utils.tensorboard import SummaryWriter
# from md.FTransUNet.model.vitcross_seg_modeling import VisionTransformer
# from md.CMX.HDFNet_models.CMX import CMX
# from md.MFNet.UNetFormer_MMSAM import MFNet
# from models.AA2 import HDFNet
# from md.RS3Mamba.model.RS3Mamba import RS3Mamba
# from md.MS2Net import MS2Net  # 假设模型在此
# from md.Fusenet import FuseNet
# from HDFNet_models.HDF import HDFNet
# from models.HDF import HDFNet
# from md.PACSCNet.PACSCNet import FFNet
# from md.CGSANet.CGSANet import CGSANet
# from md.PSPNet import PSPNet
# from md.CMGFNet import CMGFNet
# from md.TransUNet.networks.vit_seg_modeling import VisionTransformer
# from HDFNet_models.baseline import HDFNet
from models.addpsf import HDFNet
# from models.addldf import HDFNet
from dataloader.train_loader import create_loader
from dataloader.valid_loader import create_val_loader
from train import train, get_criterion # 导入你的 train 函数和 get_criterion 函数
from validate import validate # 导入你的 validate 函数
import matplotlib.pyplot as plt
import json
import torch.optim.lr_scheduler as lr_scheduler

# 配置日志
def setup_logging(log_path):
    """设置日志目录和文件处理程序"""
    os.makedirs(log_path, exist_ok=True)
    for handler in logging.root.handlers[:]: # 移除现有的日志处理器
        logging.root.removeHandler(handler)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s",
                        datefmt='%Y-%m-%d %H:%M:%S')
    log_file = os.path.join(log_path, "train.log")
    file_handler = logging.FileHandler(log_file, mode='a')
    file_handler.setFormatter(
        logging.Formatter("%(asctime)s - %(levelname)s - %(message)s", datefmt='%Y-%m-%d %H:%M:%S'))
    logging.getLogger().addHandler(file_handler)
    logging.info(f"日志将记录到控制台和文件: {log_file}")

def set_seed(seed):
    """设置随机种子以确保实验可重复性"""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    logging.info(f"随机种子已设置为: {seed}")

def load_config(config_path):
    """加载配置文件并验证必要字段，显式转换数值类型"""
    with open(config_path, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    required_keys = ["dataset", "model", "training", "logging", "data_loader"]
    for key in required_keys:
        if key not in config:
            raise ValueError(f"缺少配置文件中的必要键 '{key}'。")

    try:
        # 类型转换和验证
        config["training"]["random_seed"] = int(config["training"].get("random_seed", 42))
        config["training"]["learning_rate"] = float(config["training"].get("learning_rate", 1e-4))
        if config["training"]["learning_rate"] <= 0:
            raise ValueError("学习率必须为正数。")

        img_size = config["training"].get("image_size")
        if not isinstance(img_size, (list, tuple)) or len(img_size) != 2:
            raise ValueError("配置文件 training.image_size 必须是长度为2的列表或元组。")
        config["training"]["image_size"] = [int(x) for x in img_size]

        config["training"]["batch_size"] = int(config["training"].get("batch_size", 8))
        config["training"]["batch_size_val"] = int(
            config["training"].get("batch_size_val", config["training"]["batch_size"]))

        config["training"]["max_epoch"] = int(config["training"].get("max_epoch", 100))
        config["training"]["weight_decay"] = float(config["training"].get("weight_decay", 1e-3))
        config["model"]["num_classes"] = int(config["model"].get("num_classes", 6))
        config["training"]["loss_alpha"] = float(config["training"].get("loss_alpha", 0.5))
        config["training"]["use_focal_loss"] = bool(config["training"].get("use_focal_loss", False))
        config["training"]["focal_loss_gamma"] = float(config["training"].get("focal_loss_gamma", 2.0))
        clip_norm = config["training"].get("gradient_clip_norm")
        config["training"]["gradient_clip_norm"] = float(clip_norm) if clip_norm is not None else None

        config["training"]["use_early_stopping"] = bool(config["training"].get("use_early_stopping", False))
        if config["training"]["use_early_stopping"]:
            config["training"]["early_stopping_patience"] = int(config["training"].get("early_stopping_patience", 10))
            if config["training"]["early_stopping_patience"] <= 0:
                raise ValueError("early_stopping_patience 必须为正整数。")
            config["training"]["early_stopping_metric"] = str(
                config["training"].get("early_stopping_metric", "val_mIoU"))
            # 根据统一的 compute_metrics 调整允许的早停指标
            allowed_metrics = ["val_mIoU", "val_mF1", "val_oa", "val_Kappa", "val_loss"]
            if config["training"]["early_stopping_metric"] not in allowed_metrics:
                raise ValueError(f"不支持的 early_stopping_metric: {config['training']['early_stopping_metric']}. "
                                 f"支持的指标为: {allowed_metrics}")
            config["training"]["early_stopping_min_delta"] = float(
                config["training"].get("early_stopping_min_delta", 0.0001))
            if config["training"]["early_stopping_min_delta"] < 0:
                logging.warning("early_stopping_min_delta 通常应为非负数。")

    except (ValueError, TypeError, KeyError) as e:
        logging.error(f"配置文件基本参数转换失败: {e}")
        raise ValueError(f"配置文件基本参数无效: {e}")

    # 调度器配置验证
    scheduler_config = config["training"].get("scheduler", {})
    if scheduler_config.get("name", "").lower() == "cosineannealingwarmup":
        try:
            scheduler_config["warmup_epochs"] = int(scheduler_config.get("warmup_epochs", 0))
            if scheduler_config["warmup_epochs"] < 0: raise ValueError("warmup_epochs 不能为负数。")
            scheduler_config["eta_min"] = float(scheduler_config.get("eta_min", 0.0))
            if scheduler_config["eta_min"] < 0: raise ValueError("eta_min 不能为负数。")
            scheduler_config["warmup_init_factor"] = float(scheduler_config.get("warmup_init_factor", 0.1))
            if not (0 < scheduler_config["warmup_init_factor"] <= 1):
                raise ValueError("warmup_init_factor 必须在 (0, 1] 范围内。")
        except (ValueError, TypeError) as e:
            raise ValueError(f"配置文件 training.scheduler 参数无效: {e}")
    elif scheduler_config.get("name", "").lower() == "reducelronplateau":
        try:
            scheduler_config["patience"] = int(scheduler_config.get("patience", 3))
            if scheduler_config["patience"] < 0: raise ValueError("patience 不能为负数。")
            scheduler_config["factor"] = float(scheduler_config.get("factor", 0.5))
            if not (0 < scheduler_config["factor"] < 1): raise ValueError("factor 必须在 (0, 1) 范围内。")
        except (ValueError, TypeError) as e:
            raise ValueError(f"配置文件 training.scheduler 参数无效: {e}")

    config["training"]["scheduler"] = scheduler_config
    return config

def get_device(config):
    """确定计算设备并支持多GPU"""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        num_gpus = torch.cuda.device_count()
        use_multi_gpu = num_gpus > 1
        if use_multi_gpu:
            logging.info(f"检测到 {num_gpus} 个 GPU，将使用 DataParallel。")
            return device, True
        else:
            gpu_name = torch.cuda.get_device_name(0)
            logging.info(f"使用单个 GPU: {gpu_name}")
            return device, False
    else:
        logging.info("未检测到 GPU，将使用 CPU。")
        return torch.device("cpu"), False

def setup_data_loaders(config):
    """创建训练和验证数据加载器，DSM数据为必需。"""
    dataset_config = config["dataset"]
    loader_config = config["data_loader"]
    training_config = config["training"]

    def check_path_and_ensure_files(path_val, name, is_mandatory=True):
        if not path_val:
            if is_mandatory:
                raise ValueError(f"{name} 路径 ('{name}_dir') 未在配置文件的 'dataset' 部分中指定，但此数据是必需的。")
            return None

        if not os.path.isdir(path_val):
            raise NotADirectoryError(f"{name} 路径不存在或不是一个目录: {path_val}")

        supported_extensions = ('.tif', '.tiff', '.png', '.jpg', '.jpeg', '.bmp')
        files = sorted([os.path.join(path_val, f) for f in os.listdir(path_val)
                        if os.path.splitext(f)[1].lower() in supported_extensions])
        if not files:
            log_message = f"{name} 路径 {path_val} 下没有找到支持的图像文件 ({supported_extensions})。"
            if is_mandatory:
                raise ValueError(log_message)
            logging.warning(log_message)
        return files

    train_img_files = check_path_and_ensure_files(dataset_config.get("train_img_dir"), "训练图像")
    train_lbl_files = check_path_and_ensure_files(dataset_config.get("train_label_dir"), "训练标签")
    train_dsm_files = check_path_and_ensure_files(dataset_config.get("train_dsm_dir"), "训练DSM")
    val_img_files = check_path_and_ensure_files(dataset_config.get("val_img_dir"), "验证图像")
    val_lbl_files = check_path_and_ensure_files(dataset_config.get("val_label_dir"), "验证标签")
    val_dsm_files = check_path_and_ensure_files(dataset_config.get("val_dsm_dir"), "验证DSM")

    if not all([train_img_files, train_lbl_files, train_dsm_files]):
        raise ValueError("训练图像、标签或DSM数据集为空或未正确加载，请检查路径和文件。")
    if not all([val_img_files, val_lbl_files, val_dsm_files]):
        raise ValueError("验证图像、标签或DSM数据集为空或未正确加载，请检查路径和文件。")

    logging.info(f"找到 {len(train_img_files)} 个训练样本 (RGB, 标签, DSM)。")
    logging.info(f"找到 {len(val_img_files)} 个验证样本 (RGB, 标签, DSM)。")

    train_loader = create_loader(
        image_paths=train_img_files,
        target_paths=train_lbl_files,
        dsm_paths=train_dsm_files,
        batch_size=training_config["batch_size"],
        config=config,
        num_workers=loader_config.get("num_workers", 4)
    )

    try:
        rgb_mean, rgb_std = train_loader.dataset.get_rgb_mean_std()
        dsm_raw_mean, dsm_raw_std = train_loader.dataset.get_dsm_mean_std()
        logging.info(f"从训练数据集计算得到的 RGB Mean: {rgb_mean}, RGB Std: {rgb_std}")
        logging.info(f"从训练数据集计算得到的 DSM (原始浮点值) Mean: {dsm_raw_mean}, Std: {dsm_raw_std}")
    except AttributeError as e:
        logging.error(f"Train dataset 对象缺少必要的均值/标准差获取方法: {e}。无法进行验证集标准化。")
        raise

    val_batch_size = training_config.get("batch_size_val", training_config["batch_size"])
    val_loader = create_val_loader(
        image_paths=val_img_files,
        target_paths=val_lbl_files,
        dsm_paths=val_dsm_files,
        batch_size=val_batch_size,
        rgb_mean=rgb_mean,
        rgb_std=rgb_std,
        dsm_raw_mean=dsm_raw_mean,
        dsm_raw_std=dsm_raw_std,
        input_size=tuple(training_config["image_size"]),
        num_workers=loader_config.get("num_workers", 4),
        ignore_index=dataset_config.get("ignore_index", 255)
    )
    return train_loader, val_loader


def setup_model_and_optimizer(config, device, train_loader):
    """初始化模型、优化器、损失函数和学习率调度器"""
    model_config = config["model"]
    train_config = config["training"]
    scheduler_config = train_config.get("scheduler", {})

    # 假设模型和损失函数的创建逻辑如下
    model = HDFNet(num_classes=model_config["num_classes"]).to(device)
    # model = CMX(num_labels=6, use_class=False, pretrained_path='/home/pc/桌面/YL/vew/md/CMX/mit_b2.pth').to(device)
    # model = PSPNet(num_labels=6, use_class=False).to(device)
    criterion = get_criterion(config, device, train_loader)

    # 根据配置文件设置优化器
    optimizer_name = train_config.get("optimization", "AdamW").lower()
    if optimizer_name == "adamw":
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=train_config["learning_rate"],
            weight_decay=train_config["weight_decay"]
        )
        logging.info(
            f"使用 AdamW 优化器 (LR={train_config['learning_rate']:.1e}, Weight Decay={train_config['weight_decay']})")
    elif optimizer_name == "adam":
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=train_config["learning_rate"],
            weight_decay=train_config["weight_decay"]
        )
        logging.info("使用 Adam 优化器")
    elif optimizer_name == "sgd":
        momentum = train_config.get("momentum", 0.9)
        nesterov = train_config.get("nesterov", False)
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=train_config["learning_rate"],
            momentum=momentum,
            weight_decay=train_config["weight_decay"],
            nesterov=nesterov
        )
        logging.info(f"使用 SGD 优化器: momentum={momentum}, nesterov={nesterov}")
    else:
        raise ValueError(f"不支持的优化器类型: {optimizer_name}")

    # 根据配置文件设置学习率调度器
    scheduler_name = scheduler_config.get("name", "").lower()
    scheduler = None

    # 新增：处理 WarmUp + MultiStepLR 策略
    if scheduler_name == "warmup_multistep":
        warmup_epochs = int(scheduler_config.get("warmup_epochs"))
        main_lr = float(train_config.get("learning_rate"))
        warmup_start_lr = float(scheduler_config.get("warmup_start_lr"))
        milestones = scheduler_config.get("multistep_milestones", [])
        gamma = float(scheduler_config.get("multistep_gamma", 0.1))

        if not all(isinstance(m, int) and m > warmup_epochs for m in milestones):
            raise ValueError("multistep_milestones 必须是整数列表, 且每个值都必须大于 warmup_epochs。")

        # 1. WarmUp 调度器 (线性增加)
        start_factor = warmup_start_lr / main_lr if main_lr > 0 else 0
        warmup_scheduler = lr_scheduler.LinearLR(
            optimizer, start_factor=start_factor, total_iters=warmup_epochs
        )

        # 2. 主阶段调度器 (阶梯下降)
        # 注意：MultiStepLR的milestones是相对于其自身的开始，所以需要减去warmup的epoch数
        adjusted_milestones = [m - warmup_epochs for m in milestones]
        main_scheduler = lr_scheduler.MultiStepLR(
            optimizer, milestones=adjusted_milestones, gamma=gamma
        )

        # 3. 将两个调度器链接起来
        scheduler = lr_scheduler.SequentialLR(
            optimizer, schedulers=[warmup_scheduler, main_scheduler], milestones=[warmup_epochs]
        )
        logging.info(
            f"使用 Warmup+MultiStepLR 调度器: Warmup Epochs={warmup_epochs}, "
            f"Start LR={warmup_start_lr:.1e}, Main LR={main_lr:.1e}, "
            f"Milestones={milestones}, Gamma={gamma}"
        )

    # 保留原有的 CosineAnnealingWarmup 逻辑
    elif scheduler_name == "cosineannealingwarmup":
        warmup_epochs = scheduler_config.get("warmup_epochs", 0)
        # Cosine Annealing 的 T_max 是指完成余弦周期所需的 epoch 数
        T_max = train_config["max_epoch"] - warmup_epochs
        if T_max <= 0:
            logging.warning(
                f"Warmup epochs ({warmup_epochs}) >= max_epoch ({train_config['max_epoch']}). Cosine Annealing 将无效。设置 T_max=1。")
            T_max = 1
        eta_min = scheduler_config.get("eta_min", 0.0)

        # 使用 PyTorch 官方的 Warmup + CosineAnnealing 实现
        warmup_factor = scheduler_config.get("warmup_init_factor", 0.1)
        warmup_scheduler = lr_scheduler.LinearLR(optimizer, start_factor=warmup_factor, total_iters=warmup_epochs)
        cosine_scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=T_max, eta_min=eta_min)

        scheduler = lr_scheduler.SequentialLR(
            optimizer, schedulers=[warmup_scheduler, cosine_scheduler], milestones=[warmup_epochs]
        )
        logging.info(
            f"使用 CosineAnnealingWarmup 调度器: Warmup Epochs={warmup_epochs}, T_max={T_max}, eta_min={eta_min:.1e}")

    # 保留原有的 ReduceLROnPlateau 逻辑
    elif scheduler_name == "reducelronplateau":
        patience = scheduler_config.get("patience", 3)
        factor = scheduler_config.get("factor", 0.5)
        scheduler = lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=factor, patience=patience)
        logging.info(f"使用 ReduceLROnPlateau 调度器: mode='min', factor={factor}, patience={patience}")

    elif scheduler_name:
        logging.warning(f"指定的调度器 '{scheduler_name}' 当前未实现，将不使用调度器。")
    else:
        logging.info("未使用学习率调度器")

    return model, optimizer, criterion, scheduler

def save_metrics_to_csv(metrics_summary, log_path):
    """将训练和验证指标保存为CSV文件"""
    if not metrics_summary:
        logging.warning("指标总结为空，无法保存 CSV 文件。")
        return
    try:
        metrics_df = pd.DataFrame(metrics_summary)
        metrics_csv_path = os.path.join(log_path, "metrics_summary.csv")
        metrics_df.to_csv(metrics_csv_path, index=False, float_format='%.6f')
        logging.info(f"指标已保存至 {metrics_csv_path}")
    except Exception as e:
        logging.error(f"保存指标到 CSV 时出错: {e}")

def plot_and_save_confusion_matrix(conf_matrix, class_names, log_dir, epoch, prefix="val", normalize=True, foreground_classes=None):
    """绘制并保存指定 epoch 的混淆矩阵。
    如果提供了 foreground_classes 且它不是所有类别的完整列表，则只绘制这些前景类的子矩阵。
    """
    if conf_matrix is None or conf_matrix.sum() == 0:
        logging.warning(f"Epoch {epoch}: {prefix} 混淆矩阵为空或全为零，跳过绘图。")
        return

    num_total_classes = conf_matrix.shape[0]

    # Determine which classes to plot
    # If foreground_classes is None or covers all classes, plot all.
    # Otherwise, plot only the specified foreground classes.
    # 确保 sorted(foreground_classes) == list(range(num_total_classes)) 的比较是正确的
    # Python 3.x range() 返回一个 range object, 需要转换成 list 或 tuple 才能直接比较
    if foreground_classes is None or (len(foreground_classes) == num_total_classes and sorted(foreground_classes) == list(range(num_total_classes))):
        plot_indices = list(range(num_total_classes))
        plot_class_names = class_names
        title_suffix = " (All Classes)"
    else:
        plot_indices = [cls for cls in foreground_classes if cls < num_total_classes]
        if not plot_indices:
            logging.warning(f"没有有效的前景类别索引 ({foreground_classes}) 用于绘制混淆矩阵。跳过绘图。")
            return
        plot_class_names = [class_names[i] for i in plot_indices]
        title_suffix = " (Foreground Classes)"

    # Extract the sub-matrix based on plot_indices
    conf_matrix_to_plot = conf_matrix[np.ix_(plot_indices, plot_indices)]

    cm_plot_dir = os.path.join(log_dir, "confusion_matrices_plots")
    os.makedirs(cm_plot_dir, exist_ok=True)

    title_base = f"{prefix.capitalize()} Confusion Matrix (Epoch {epoch})"
    fmt = ""
    filename_suffix = ""

    if normalize:
        row_sums = conf_matrix_to_plot.sum(axis=1, keepdims=True)
        # Avoid division by zero: set result to 0 where row_sums is 0
        cm_normalized = np.divide(conf_matrix_to_plot.astype('float'), row_sums,
                                  out=np.zeros_like(conf_matrix_to_plot, dtype=float),
                                  where=row_sums != 0)
        conf_matrix_to_plot = cm_normalized
        title = f"Normalized {title_base}"
        fmt = ".4f"
        filename_suffix = "_normalized"
    else:
        title = title_base
        fmt = "d"
        filename_suffix = ""

    title += title_suffix # Add the (All Classes) or (Foreground Classes) suffix

    fig_width = max(8, len(plot_class_names) * 1.2)
    fig_height = max(6, len(plot_class_names))
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))

    im = ax.imshow(conf_matrix_to_plot, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set(xticks=np.arange(conf_matrix_to_plot.shape[1]),
           yticks=np.arange(conf_matrix_to_plot.shape[0]),
           title=title, ylabel='True label', xlabel='Predicted label')

    if plot_class_names:
        ax.set_xticklabels(plot_class_names, rotation=45, ha="right", rotation_mode="anchor")
        ax.set_yticklabels(plot_class_names)
    else:
        # 如果没有有效的前景类别名称，则使用数字标签
        ax.set_xticklabels(np.arange(conf_matrix_to_plot.shape[1]))
        ax.set_yticklabels(np.arange(conf_matrix_to_plot.shape[0]))


    thresh = conf_matrix_to_plot.max() / 2. if conf_matrix_to_plot.max() > 0 else 0.5 # 避免 cm_to_plot 全为0时的问题
    for i in range(conf_matrix_to_plot.shape[0]):
        for j in range(conf_matrix_to_plot.shape[1]):
            value = conf_matrix_to_plot[i, j]
            # 只有当值显著时才显示，对于归一化矩阵，例如大于0.5%
            if (normalize and value > 0.005) or (not normalize and value > 0):
                ax.text(j, i, format(value, fmt),
                        ha="center", va="center",
                        color="white" if value > thresh else "black",
                        fontsize=8)
    fig.tight_layout()

    plot_filename = f"{prefix}_confusion_matrix_epoch_{epoch}{filename_suffix}.png"
    plot_path = os.path.join(cm_plot_dir, plot_filename)

    try:
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        logging.debug(f"{prefix.capitalize()} 混淆矩阵图 (Epoch {epoch}) 已保存至 {plot_path}")
    except Exception as e:
        logging.error(f"保存混淆矩阵图时出错: {e}")
    plt.close(fig)

def save_mean_std(log_path, rgb_mean, rgb_std, dsm_raw_mean, dsm_raw_std):
    """保存均值和标准差到 JSON 文件，明确DSM为原始统计量"""
    def to_list_if_tensor_or_array(data):
        if isinstance(data, torch.Tensor): return data.tolist()
        if isinstance(data, np.ndarray): return data.tolist()
        return data

    mean_std_dict = {
        "rgb_mean": to_list_if_tensor_or_array(rgb_mean),
        "rgb_std": to_list_if_tensor_or_array(rgb_std),
        "dsm_raw_mean": to_list_if_tensor_or_array(dsm_raw_mean),
        "dsm_raw_std": to_list_if_tensor_or_array(dsm_raw_std)
    }
    mean_std_path = os.path.join(log_path, "mean_std.json")
    try:
        with open(mean_std_path, "w", encoding='utf-8') as f:
            json.dump(mean_std_dict, f, indent=4)
        logging.info(f"均值和标准差已保存至 {mean_std_path}")
    except Exception as e:
        logging.error(f"保存均值和标准差到 JSON 时出错: {e}")

# 主函数
def main(config_path):
    """主函数，协调训练和验证流程，包含早停机制，DSM数据必需"""
    config = load_config(config_path)
    set_seed(config["training"]["random_seed"])

    device, use_multi_gpu = get_device(config)
    log_path = config["logging"]["log_dir"]
    setup_logging(log_path)
    logging.info(f"配置文件加载自: {config_path}")
    logging.info(f"使用设备: {device}{' (DataParallel)' if use_multi_gpu else ''}")
    logging.info(f"日志和模型将保存到: {log_path}")

    # 备份配置文件
    config_save_path = os.path.join(log_path, "config_used.yaml")
    try:
        with open(config_save_path, 'w', encoding='utf-8') as f:
            yaml.dump(config, f, allow_unicode=True, default_flow_style=False, sort_keys=False)
        logging.info(f"使用的配置文件已备份到: {config_save_path}")
    except Exception as e:
        logging.error(f"备份配置文件时出错: {e}")

    writer = SummaryWriter(log_dir=os.path.join(log_path, "tensorboard_logs"))

    try:
        train_loader, val_loader = setup_data_loaders(config)
        rgb_mean_init, rgb_std_init = train_loader.dataset.get_rgb_mean_std()
        dsm_raw_mean_init, dsm_raw_std_init = train_loader.dataset.get_dsm_mean_std()
        save_mean_std(log_path, rgb_mean_init, rgb_std_init, dsm_raw_mean_init, dsm_raw_std_init)
    except (FileNotFoundError, NotADirectoryError, ValueError, AttributeError) as e:
        logging.error(f"设置数据加载器时出错: {e}")
        if writer: writer.close()
        return

    try:
        model, optimizer, criterion, scheduler = setup_model_and_optimizer(config, device, train_loader)
    except ValueError as e:
        logging.error(f"设置模型或优化器时出错: {e}")
        if writer: writer.close()
        return

    if use_multi_gpu:
        model = torch.nn.DataParallel(model)
        logging.info("模型已封装在 DataParallel 中。")

    start_epoch = 1
    # 最佳模型保存基于验证 mIoU
    best_val_mIoU = -float('inf')
    best_val_conf_matrix = None
    best_epoch_for_save = 0
    metrics_summary = [] # 存储每个 epoch 的所有指标

    # 早停机制相关变量
    epochs_no_improve = 0
    early_stopping_enabled = config["training"].get("use_early_stopping", False)
    patience = config["training"].get("early_stopping_patience", 10)
    metric_to_monitor = config["training"].get("early_stopping_metric", "val_mIoU")
    min_delta = config["training"].get("early_stopping_min_delta", 0.0001)

    # 确定早停监控指标的模式（最大化或最小化）
    monitor_mode_max = True if metric_to_monitor not in ["val_loss"] else False
    best_metric_val_for_early_stopping = -float('inf') if monitor_mode_max else float('inf')

    if early_stopping_enabled:
        logging.info(
            f"启用早停机制: 监控指标='{metric_to_monitor}', 耐心={patience}, 最小改善={min_delta}, 模式={'max' if monitor_mode_max else 'min'}")
    else:
        logging.info("早停机制未启用。")

    class_names = config["dataset"].get("class_names", [f"Class_{i}" for i in range(config["model"]["num_classes"])])
    # 【核心修改】定义前景类别，与 train 和 val 函数中的一致
    # 默认值修改为包含所有类别 (0 到 num_classes-1)，除非配置文件中明确指定了其他前景类别
    foreground_classes_for_metrics = config["dataset"].get("foreground_classes", list(range(config["model"]["num_classes"])))

    logging.info("开始训练和验证循环...")
    final_epoch = config['training']['max_epoch'] # 用于记录实际运行到的最后一个 epoch
    try:
        for epoch in range(start_epoch, config["training"]["max_epoch"] + 1):
            final_epoch = epoch # 记录当前 epoch，以便中断时也能保存正确的最终 epoch 信息
            logging.info(f"--- 开始 Epoch {epoch}/{config['training']['max_epoch']} ---")

            # 训练阶段
            # train 函数返回 (avg_loss, metrics_dict, confusion_matrix)
            train_loss, train_metrics_results, train_conf_matrix_epoch = train(
                train_loader=train_loader, model=model, optimizer=optimizer,
                epoch=epoch, device=device, writer=writer, config=config, criterion=criterion
            )

            # 验证阶段
            # validate 函数返回 (avg_loss, metrics_dict)
            val_loss, val_metrics_results = validate(
                val_loader=val_loader, model=model, criterion=criterion,
                epoch=epoch, device=device, writer=writer, config=config
            )

            # 学习率调度器更新
            if scheduler is not None:
                scheduler_name = config["training"].get("scheduler", {}).get("name", "").lower()
                current_lr_before_step = optimizer.param_groups[0]['lr']
                if scheduler_name == "cosineannealingwarmup":
                    warmup_epochs = config["training"]["scheduler"].get("warmup_epochs", 0)
                    if epoch > warmup_epochs: # CosineAnnealingLR 在 warmup 结束后开始 step
                        scheduler.step()
                elif scheduler_name == "reducelronplateau":
                    scheduler.step(val_loss) # ReduceLROnPlateau 需要传入监控指标
                current_lr_after_step = optimizer.param_groups[0]['lr']
                writer.add_scalar("train_epoch/learning_rate", current_lr_after_step, epoch)
                if current_lr_after_step != current_lr_before_step:
                    logging.debug(
                        f"Epoch {epoch}: 学习率从 {current_lr_before_step:.2e} 调整为 {current_lr_after_step:.2e}")
                else:
                    logging.debug(f"Epoch {epoch}: 当前学习率 = {current_lr_after_step:.2e}")

            # 获取当前验证指标（用于最佳模型保存和早停）
            current_val_mIoU = val_metrics_results.get('mIoU', 0.0)
            current_val_conf_matrix = val_metrics_results.get('conf_matrix') # 从 validate 返回的 metrics_dict 中获取混淆矩阵

            # 记录当前 epoch 的所有指标
            epoch_metrics = {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_mIoU": train_metrics_results.get('mIoU', 0.0),
                "train_mF1": train_metrics_results.get('mF1', 0.0),
                "train_Kappa": train_metrics_results.get('Kappa', 0.0),
                "train_OA": train_metrics_results.get('oa', 0.0),
                "val_loss": val_loss,
                "val_mIoU": current_val_mIoU,
                "val_mF1": val_metrics_results.get('mF1', 0.0),
                "val_Kappa": val_metrics_results.get('Kappa', 0.0),
                "val_OA": val_metrics_results.get('oa', 0.0),
                "learning_rate": optimizer.param_groups[0]['lr'],
                **{f"train_IoU_{name}": iou for name, iou in
                   zip(class_names, train_metrics_results.get('iou_per_class', [0.0] * len(class_names)))},
                **{f"train_Precision_{name}": p for name, p in
                   zip(class_names, train_metrics_results.get('precision_per_class', [0.0] * len(class_names)))},
                **{f"train_Recall_{name}": r for name, r in
                   zip(class_names, train_metrics_results.get('recall_per_class', [0.0] * len(class_names)))},
                **{f"train_F1_{name}": f1 for name, f1 in
                   zip(class_names, train_metrics_results.get('f1_per_class', [0.0] * len(class_names)))},
                **{f"val_IoU_{name}": iou for name, iou in
                   zip(class_names, val_metrics_results.get('iou_per_class', [0.0] * len(class_names)))},
                **{f"val_Precision_{name}": p for name, p in
                   zip(class_names, val_metrics_results.get('precision_per_class', [0.0] * len(class_names)))},
                **{f"val_Recall_{name}": r for name, r in
                   zip(class_names, val_metrics_results.get('recall_per_class', [0.0] * len(class_names)))},
                **{f"val_F1_{name}": f1 for name, f1 in
                   zip(class_names, val_metrics_results.get('f1_per_class', [0.0] * len(class_names)))},
            }
            metrics_summary.append(epoch_metrics)

            # 打印当前 epoch 的主要指标
            # 【修改】日志输出，显示 mIoU 和 mF1 是针对哪些类别计算的
            fg_log_str = "所有类别 (0-" + str(config["model"]["num_classes"]-1) + ")" if foreground_classes_for_metrics == list(range(config["model"]["num_classes"])) else str(foreground_classes_for_metrics)

            log_msg = (f"Epoch {epoch} 完成: Train Loss={train_loss:.4f}, Val Loss={val_loss:.4f}, "
                       f"Val mIoU (FG: {fg_log_str})={current_val_mIoU:.4f}, Val mF1 (FG: {fg_log_str})={val_metrics_results.get('mF1', 0.0):.4f}, "
                       f"Val OA={val_metrics_results.get('oa', 0.0):.4f}, Val Kappa={val_metrics_results.get('Kappa', 0.0):.4f}")
            logging.info(log_msg)
            val_iou_per_class_str = ", ".join([f"{name}: {iou:.4f}" for name, iou in zip(class_names, val_metrics_results.get('iou_per_class', [0.0] * len(class_names)))])
            if val_iou_per_class_str: logging.info(f"\t  Val IoU per class: [{val_iou_per_class_str}]")


            # 最佳模型保存逻辑 (基于 Val mIoU)
            if current_val_mIoU > best_val_mIoU:
                best_val_mIoU = current_val_mIoU
                best_epoch_for_save = epoch
                best_val_conf_matrix = current_val_conf_matrix # 保存最佳混淆矩阵
                model_state_dict = model.module.state_dict() if use_multi_gpu else model.state_dict()
                best_model_path = os.path.join(log_path, "best_model.pth")
                torch.save(model_state_dict, best_model_path)
                logging.info(
                    f"*** 新的最佳模型已保存 (Epoch {epoch}, Val mIoU (FG: {fg_log_str}): {best_val_mIoU:.4f}) 至 {best_model_path} ***")

            # 早停机制检查
            if early_stopping_enabled:
                # 根据 metric_to_monitor 获取当前指标值
                if metric_to_monitor == "val_loss":
                    current_metric_val_es = val_loss
                else:
                    # 移除 "val_" 前缀以匹配 metrics_results 中的键
                    key_in_metrics = metric_to_monitor.replace("val_", "")
                    current_metric_val_es = val_metrics_results.get(key_in_metrics)

                if current_metric_val_es is None:
                    logging.warning(f"无法获取早停监控指标 '{metric_to_monitor}' 的值，跳过早停检查。")
                else:
                    # 确保是浮点数进行比较
                    current_metric_val_es = float(current_metric_val_es)
                    best_metric_val_for_early_stopping = float(best_metric_val_for_early_stopping)

                    improved = False
                    if monitor_mode_max: # 监控指标越大越好 (mIoU, mF1, OA, Kappa)
                        if current_metric_val_es > best_metric_val_for_early_stopping + min_delta:
                            improved = True
                    else: # 监控指标越小越好 (loss)
                        if current_metric_val_es < best_metric_val_for_early_stopping - min_delta:
                            improved = True

                    if improved:
                        logging.info(
                            f"早停检查: Epoch {epoch}, {metric_to_monitor} 改善 ({best_metric_val_for_early_stopping:.6f} -> {current_metric_val_es:.6f}). 重置耐心计数器。")
                        best_metric_val_for_early_stopping = current_metric_val_es
                        epochs_no_improve = 0
                    else:
                        epochs_no_improve += 1
                        logging.info(
                            f"早停检查: Epoch {epoch}, {metric_to_monitor} 未改善 ({current_metric_val_es:.6f} vs best {best_metric_val_for_early_stopping:.6f}). 连续未改善轮数: {epochs_no_improve}/{patience}")
                    if epochs_no_improve >= patience:
                        logging.warning(
                            f"--- 早停触发 ---: Epoch {epoch}, 监控指标 '{metric_to_monitor}' 已连续 {patience} 轮未改善。停止训练。")
                        break
        logging.info("训练循环完成或被早停中断。")

        # 保存最终模型
        last_model_state = model.module.state_dict() if use_multi_gpu else model.state_dict()
        last_model_path = os.path.join(log_path, "last_model.pth")
        torch.save(last_model_state, last_model_path)
        logging.info(f"最终模型 (Epoch {final_epoch}) 已保存至 {last_model_path}")

        # 保存所有 epoch 的指标到 CSV
        save_metrics_to_csv(metrics_summary, log_path)

        # 保存最佳 epoch 的详细信息和混淆矩阵
        if best_epoch_for_save > 0:
            logging.info(
                f"*** 最佳验证模型出现在 Epoch {best_epoch_for_save}，Val mIoU: {best_val_mIoU:.4f} ***")
            best_metrics_dict = next((item for item in metrics_summary if item['epoch'] == best_epoch_for_save), None)
            if best_metrics_dict:
                best_metrics_path = os.path.join(log_path, "best_metrics_summary.txt")
                with open(best_metrics_path, 'w', encoding='utf-8') as f:
                    f.write(f"Best Model saved at Epoch: {best_epoch_for_save}\n")
                    f.write(f"Best Validation mIoU: {best_val_mIoU:.6f}\n\n")
                    f.write("Hyperparameters Used:\n")
                    f.write(f"  Config File: {os.path.abspath(config_path)}\n")
                    f.write(f"  Batch Size (Train): {config['training'].get('batch_size', 'N/A')}\n")
                    f.write(f"  Batch Size (Val): {config['training'].get('batch_size_val', 'N/A')}\n")
                    f.write(f"  Initial Learning Rate: {config['training'].get('learning_rate', 'N/A'):.1e}\n")
                    f.write(f"  Weight Decay: {config['training'].get('weight_decay', 'N/A'):.1e}\n")
                    f.write(f"  Optimization: {config['training'].get('optimization', 'N/A')}\n")
                    scheduler_config = config['training'].get('scheduler', {})
                    scheduler_name = scheduler_config.get('name', 'None')
                    f.write(f"  Scheduler: {scheduler_name}\n")
                    if scheduler_name == "cosineannealingwarmup":
                        f.write(f"    Warmup Epochs: {scheduler_config.get('warmup_epochs', 'N/A')}\n")
                        f.write(f"    Eta Min: {scheduler_config.get('eta_min', 'N/A'):.1e}\n")
                        f.write(f"    Warmup Init Factor: {scheduler_config.get('warmup_init_factor', 'N/A')}\n")
                    elif scheduler_name == "reducelronplateau":
                        f.write(f"    Factor: {scheduler_config.get('factor', 0.5)}\n")
                        f.write(f"    Patience: {scheduler_config.get('patience', 3)}\n")
                    f.write(f"  Use Focal Loss: {config['training'].get('use_focal_loss', False)}\n")
                    if config['training'].get('use_focal_loss', False):
                        f.write(f"    Focal Loss Gamma: {config['training'].get('focal_loss_gamma', 2.0)}\n")
                    f.write(f"  Loss Alpha (Base Loss Weight): {config['training'].get('loss_alpha', 'N/A')}\n")
                    f.write(f"  Gradient Clip Norm: {config['training'].get('gradient_clip_norm', 'None')}\n")
                    f.write(f"  Use DSM: {config['dataset'].get('use_dsm', False)}\n") # 确保这里反映 config 真实值
                    f.write(f"  Manual Weight Scales: {config['dataset'].get('manual_weight_scales', 'None')}\n")
                    # 【新增】记录用于mIoU/mF1计算的前景类别
                    f.write(f"  Foreground Classes for mIoU/mF1: {str(foreground_classes_for_metrics)}\n")
                    f.write(f"  Use Early Stopping: {early_stopping_enabled}\n")
                    if early_stopping_enabled:
                        f.write(f"    Early Stopping Metric: {metric_to_monitor}\n")
                        f.write(f"    Early Stopping Patience: {patience}\n")
                        f.write(f"    Early Stopping Min Delta: {min_delta}\n")
                    f.write("\n")
                    f.write(f"Metrics at Best Model Epoch ({best_epoch_for_save}):\n")
                    for key, value in best_metrics_dict.items():
                        f.write(f"  {key}: {value:.6f}\n" if isinstance(value, float) else f"  {key}: {value}\n")
                    if best_val_conf_matrix is not None:
                        f.write("\nBest Validation Confusion Matrix (Normalized, ")
                        # 【修改】根据实际使用的前景类别确定文本
                        if sorted(foreground_classes_for_metrics) == list(range(config["model"]["num_classes"])):
                            f.write("All Classes):\n")
                            fg_indices_for_txt = list(range(config["model"]["num_classes"]))
                        else:
                            f.write("Foreground Classes):\n")
                            fg_indices_for_txt = [cls for cls in foreground_classes_for_metrics if cls < best_val_conf_matrix.shape[0]]

                        if fg_indices_for_txt:
                            conf_matrix_fg_for_txt = best_val_conf_matrix[np.ix_(fg_indices_for_txt, fg_indices_for_txt)]
                            row_sums = conf_matrix_fg_for_txt.sum(axis=1, keepdims=True)
                            cm_normalized = np.divide(conf_matrix_fg_for_txt.astype('float'), row_sums,
                                                      out=np.zeros_like(conf_matrix_fg_for_txt, dtype=float),
                                                      where=row_sums != 0)
                            # 使用 pandas DataFrame 更好的格式化输出到文件
                            cm_df = pd.DataFrame(cm_normalized, index=[class_names[i] for i in fg_indices_for_txt],
                                                 columns=[class_names[i] for i in fg_indices_for_txt])
                            f.write(cm_df.to_string(float_format='%.4f') + '\n')
                        else:
                            f.write("没有有效的前景类别数据用于在文件中显示混淆矩阵。\n")

                logging.info(f"最佳 epoch 的详细指标和超参数已保存至 {best_metrics_path}")
                # 绘制最佳混淆矩阵图
                if best_val_conf_matrix is not None:
                    # 【修改】将正确的前景类别列表传递给绘图函数
                    plot_and_save_confusion_matrix(best_val_conf_matrix, class_names, log_path,
                                                   best_epoch_for_save, prefix="val_best", normalize=True,
                                                   foreground_classes=foreground_classes_for_metrics)
                    plot_and_save_confusion_matrix(best_val_conf_matrix, class_names, log_path,
                                                   best_epoch_for_save, prefix="val_best", normalize=False,
                                                   foreground_classes=foreground_classes_for_metrics)
            else:
                logging.warning(f"无法在 metrics_summary 中找到最佳 epoch {best_epoch_for_save} 的记录。")
        else:
            logging.warning("在训练过程中没有找到比初始值更好的模型 (基于 val_mIoU)。")

    except KeyboardInterrupt:
        logging.warning("训练被用户中断。将尝试保存当前状态。")
        if 'model' in locals(): # 确保 model 变量存在
            try:
                interrupt_model_state = model.module.state_dict() if use_multi_gpu else model.state_dict()
                interrupt_model_path = os.path.join(log_path, "interrupted_model.pth")
                torch.save(interrupt_model_state, interrupt_model_path)
                logging.info(f"中断时的模型已保存至 {interrupt_model_path}")
            except Exception as save_err:
                logging.error(f"尝试保存中断模型时失败: {save_err}")
        if metrics_summary: save_metrics_to_csv(metrics_summary, log_path)

    except Exception as e:
        logging.exception(f"训练过程中发生未处理的严重错误: {e}")
        if 'model' in locals(): # 确保 model 变量存在
            try:
                error_model_state = model.module.state_dict() if use_multi_gpu else model.state_dict()
                error_model_path = os.path.join(log_path, "error_model.pth")
                torch.save(error_model_state, error_model_path)
                logging.info(f"发生错误时的模型已保存至 {error_model_path}")
            except Exception as save_err:
                logging.error(f"尝试保存错误模型时失败: {save_err}")

    finally:
        if writer:
            writer.close()
            logging.info("TensorBoard writer 已关闭。")
        logging.info("训练脚本执行完毕。")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="语义分割训练脚本 (含早停, DSM数据必需)")
    parser.add_argument("--config", type=str, default="config.yaml",
                        help="指向 YAML 配置文件的路径 (默认: config.yaml)")
    args = parser.parse_args()

    if not os.path.exists(args.config):
        print(f"错误：配置文件 '{args.config}' 未找到。请确保路径正确。")
        exit(1)

    main(args.config)

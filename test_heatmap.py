import os
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import argparse
import time
import yaml
import glob
import logging
import json
import cv2

from HDFNet_models.addldf import HDFNet
from dataloader.test_loader import create_test_loader
from src.metrics import compute_confusion_matrix

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


def load_config(config_path):
    """Loads the configuration file and validates parameters."""
    with open(config_path, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    required_keys = ["dataset", "model", "training", "test", "logging", "data_loader"]
    for key in required_keys:
        if key not in config:
            raise ValueError(f"Required key '{key}' is missing from the configuration file.")
    # Ensure num_classes is correctly loaded as an integer, as it will be used for default foreground class list generation.
    config["model"]["num_classes"] = int(config["model"].get("num_classes", 7)) # Changed default to 7
    return config


def set_seed(seed):
    """Sets random seeds for reproducibility."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    logging.info(f"Random seed set to: {seed}")


def setup_test_loader(config):
    """Initializes the test data loader. DSM data is optional."""
    dataset_config = config["dataset"]
    use_dsm = dataset_config.get("use_dsm", False)

    image_paths = sorted(glob.glob(os.path.join(dataset_config["test_img_dir"], "*.tif")))
    label_paths = sorted(glob.glob(os.path.join(dataset_config["test_label_dir"], "*.tif")))

    # Ensure dsm_paths are handled correctly. If use_dsm is False or test_dsm_dir is not specified.
    dsm_paths = []
    if use_dsm and dataset_config.get("test_dsm_dir"):
        dsm_paths = sorted(glob.glob(os.path.join(dataset_config["test_dsm_dir"], "*.tif")))
    elif use_dsm and not dataset_config.get("test_dsm_dir"):
        logging.warning("Configuration 'use_dsm' is True but 'test_dsm_dir' is not specified. DSM will not be used for testing.")
        use_dsm = False  # Force disable DSM usage

    # If DSM is not used, or DSM paths are empty, fill with None to match image count.
    if not use_dsm or not dsm_paths:
        dsm_paths = [None] * len(image_paths)

    if not image_paths or not label_paths:
        raise ValueError("Test image or label paths are empty. Please check 'test_img_dir' and 'test_label_dir' configurations.")
    if len(image_paths) != len(label_paths):
        raise ValueError(f"Number of images ({len(image_paths)}) does not match number of labels ({len(label_paths)}).")
    if use_dsm and (not dsm_paths or len(image_paths) != len(dsm_paths)):
        raise ValueError(f"Number of DSM files ({len(dsm_paths)}) does not match number of images ({len(image_paths)}).")

    mean_std_path = os.path.join(config["logging"]["log_dir"], "mean_std.json")
    rgb_mean = [0.485, 0.456, 0.406]  # Default ImageNet mean
    rgb_std = [0.229, 0.224, 0.225]  # Default ImageNet standard deviation
    dsm_raw_mean = [0]
    dsm_raw_std = [1]

    if os.path.exists(mean_std_path):
        try:
            with open(mean_std_path, "r") as f:
                mean_std = json.load(f)
            rgb_mean = mean_std["rgb_mean"]
            rgb_std = mean_std["rgb_std"]
            dsm_raw_mean = mean_std.get("dsm_raw_mean", [0])
            dsm_raw_std = mean_std.get("dsm_raw_std", [1])
            logging.info(f"Loaded mean/std from '{mean_std_path}'.")
        except Exception as e:
            logging.warning(f"Failed to load '{mean_std_path}': {e}. Default mean/std will be used.")
    else:
        logging.warning(f"'{mean_std_path}' not found. Default mean/std will be used for data normalization.")

    logging.info(f"Using RGB mean: {rgb_mean}, RGB std: {rgb_std}")
    if use_dsm:
        logging.info(f"Using DSM raw mean: {dsm_raw_mean}, DSM raw std: {dsm_raw_std}")

    test_loader = create_test_loader(
        image_paths=image_paths,
        target_paths=label_paths,
        dsm_paths=dsm_paths,
        batch_size=config["training"]["batch_size"],  # Use training batch size for testing
        rgb_mean=rgb_mean,
        rgb_std=rgb_std,
        dsm_raw_mean=dsm_raw_mean,
        dsm_raw_std=dsm_raw_std,
        input_size=tuple(config["training"]["image_size"]),
        num_workers=config["data_loader"]["num_workers"],
        ignore_index=dataset_config.get("ignore_index", 255),
        use_dsm=use_dsm
    )
    logging.info(
        f"Test data loader initialized with {len(test_loader.dataset)} samples, batch size: {config['training']['batch_size']}."
    )
    return test_loader


def load_model(config, device):
    """Loads the model and weights."""
    model_name = config["model"]["name"]
    num_classes = config["model"]["num_classes"]

    # Instantiate model based on name in config
    if model_name == "HDFNet":
        model = HDFNet(num_classes=num_classes).to(device)
    else:
        raise ValueError(f"Unsupported model type: {model_name}. Please define its instantiation method in the load_model function.")

    default_checkpoint_path = os.path.join(config["logging"]["log_dir"], "best_model.pth")
    specified_checkpoint_path = config["test"].get("checkpoint_path")

    # Determine the final model weight path to use
    checkpoint_to_load = None
    if config["test"].get("use_best_model", True):
        # Defaulting to best_model.pth saved by train.py
        if os.path.exists(default_checkpoint_path):
            checkpoint_to_load = default_checkpoint_path
        elif specified_checkpoint_path and os.path.exists(specified_checkpoint_path):
            logging.warning(
                f"Default best model path '{default_checkpoint_path}' does not exist. Attempting to use path specified in config: '{specified_checkpoint_path}'."
            )
            checkpoint_to_load = specified_checkpoint_path
    else:
        # If not using the best model, strictly use the path specified in the config
        if specified_checkpoint_path and os.path.exists(specified_checkpoint_path):
            checkpoint_to_load = specified_checkpoint_path
        else:
            raise FileNotFoundError(
                f"Config 'test.use_best_model' is False, but 'test.checkpoint_path' is not specified or file does not exist: '{specified_checkpoint_path}'."
            )

    if not checkpoint_to_load:
        raise FileNotFoundError(
            f"No loadable model weights found. Please ensure '{default_checkpoint_path}' exists, or correctly specify 'test.checkpoint_path' in the config."
        )

    logging.info(f"Loading model weights from '{checkpoint_to_load}'...")
    checkpoint = torch.load(checkpoint_to_load, map_location=device)

    try:
        model.load_state_dict(checkpoint)
    except RuntimeError as e:
        # Handling cases for DataParallel trained HDFNet_models and non-DataParallel loading, and vice-versa.
        new_state_dict = {}
        for k, v in checkpoint.items():
            if k.startswith('module.') and not isinstance(model, torch.nn.DataParallel):
                new_state_dict[k[7:]] = v
            elif not k.startswith('module.') and isinstance(model, torch.nn.DataParallel):
                new_state_dict['module.' + k] = v
            else:
                new_state_dict[k] = v
        try:
            model.load_state_dict(new_state_dict)
            logging.warning("Adjusted state_dict keys to match model structure (added/removed 'module.' prefix).")
        except Exception as inner_e:
            raise RuntimeError(f"Model loading failed even after attempting to adjust state_dict keys. Original error: {e}. Adjusted attempt error: {inner_e}")

    model.eval()  # Set the model to evaluation mode
    logging.info(f"Model '{model_name}' loaded from '{checkpoint_to_load}' and set to evaluation mode.")
    return model


def compute_metrics(conf_matrix, num_classes, class_names, foreground_classes=None):
    """
    Computes various metrics, including per-class IoU, Precision, Recall, F1, and overall mIoU, mF1, OA, Kappa.
    mIoU and mF1 calculations are based on the `foreground_classes` parameter.
    If `foreground_classes` is None or empty, it defaults to all classes (0 to num_classes-1).
    """
    conf_matrix = np.array(conf_matrix, dtype=np.float64)  # Ensure float type to avoid precision issues
    epsilon = 1e-6  # Used to avoid division by zero

    # Determine foreground classes for mIoU and mF1 calculation
    if foreground_classes is None or not foreground_classes:
        foreground_classes = list(range(num_classes))
        logging.info(f"Foreground classes not specified, mIoU and mF1 will be calculated based on all {num_classes} classes (0 to {num_classes - 1}).")
    else:
        # Filter out-of-range classes, remove duplicates, and ensure sorted order
        foreground_classes = sorted(list(set([cls for cls in foreground_classes if 0 <= cls < num_classes])))
        logging.info(f"mIoU and mF1 will be calculated based on the specified foreground classes {foreground_classes}.")

    # Calculate per-class metrics
    intersection = np.diag(conf_matrix)
    union = conf_matrix.sum(axis=1) + conf_matrix.sum(axis=0) - intersection
    iou_per_class = intersection / (union + epsilon)
    iou_per_class = np.nan_to_num(iou_per_class, nan=0.0)  # Converts NaN to 0.0

    precision_per_class = np.diag(conf_matrix) / (conf_matrix.sum(axis=0) + epsilon)
    precision_per_class = np.nan_to_num(precision_per_class, nan=0.0)

    recall_per_class = np.diag(conf_matrix) / (conf_matrix.sum(axis=1) + epsilon)
    recall_per_class = np.nan_to_num(recall_per_class, nan=0.0)

    f1_per_class = 2 * (precision_per_class * recall_per_class) / (precision_per_class + recall_per_class + epsilon)
    f1_per_class = np.nan_to_num(f1_per_class, nan=0.0)

    # Calculate overall metrics
    # Filter for relevant IoU and F1 values based on valid foreground classes
    valid_fg_classes_mask = np.zeros(num_classes, dtype=bool)
    for cls_idx in foreground_classes:
        valid_fg_classes_mask[cls_idx] = True

    relevant_iou = iou_per_class[valid_fg_classes_mask]
    relevant_f1 = f1_per_class[valid_fg_classes_mask]

    mIoU = np.mean(relevant_iou) if relevant_iou.size > 0 else 0.0
    mF1 = np.mean(relevant_f1) if relevant_f1.size > 0 else 0.0

    OA = intersection.sum() / (conf_matrix.sum() + epsilon)

    # Kappa
    expected_agreement_sum = (conf_matrix.sum(axis=0) * conf_matrix.sum(axis=1)).sum()
    total_elements_squared = (conf_matrix.sum() ** 2)
    pe = expected_agreement_sum / (total_elements_squared + epsilon)
    Kappa = (OA - pe) / (1 - pe + epsilon)
    Kappa = np.nan_to_num(Kappa, nan=0.0)

    per_class_metrics = []
    for cls in range(num_classes):
        per_class_metrics.append({
            "class_id": cls,
            "class_name": class_names[cls] if cls < len(class_names) else f"Class {cls}",
            "IoU": iou_per_class[cls],
            "Precision": precision_per_class[cls],
            "Recall": recall_per_class[cls],
            "F1": f1_per_class[cls]
        })
    overall_metrics = {
        "mIoU": mIoU,
        "mF1": mF1,
        "OA": OA,
        "Kappa": Kappa,
        "foreground_classes_used": foreground_classes  # Records the actual foreground classes used for calculation
    }
    return per_class_metrics, overall_metrics


def compute_and_save_metrics(per_class_metrics, overall_metrics, metrics_dir, class_names):
    """Saves per-class and overall metrics, and plots bar charts."""
    os.makedirs(metrics_dir, exist_ok=True)

    # Saving as CSV
    pd.DataFrame(per_class_metrics).to_csv(os.path.join(metrics_dir, "per_class_metrics.csv"), index=False,
                                           float_format='%.6f')
    pd.DataFrame([overall_metrics]).to_csv(os.path.join(metrics_dir, "overall_metrics.csv"), index=False,
                                           float_format='%.6f')
    logging.info(f"Metrics saved to {metrics_dir}.")

    # Plotting per-class metrics bar charts
    metrics_df = pd.DataFrame(per_class_metrics)
    for metric in ["IoU", "Precision", "Recall", "F1"]:
        if metric in metrics_df.columns:
            plt.figure(figsize=(12, 7))
            plt.bar(metrics_df["class_name"], metrics_df[metric], color='skyblue')
            plt.xlabel("Class")
            plt.ylabel(metric)
            plt.title(f"{metric} per Class")
            plt.xticks(rotation=45, ha='right')
            plt.grid(axis='y', linestyle='--', alpha=0.7)
            plt.tight_layout()
            plt.savefig(os.path.join(metrics_dir, f"{metric}_bar_chart.png"))
            plt.close()


def plot_and_save_confusion_matrix(conf_matrix, class_names, log_dir, normalize=True, foreground_classes=None):
    """
    Plots and saves the specified confusion matrix.
    If `foreground_classes` is provided and it's not a complete list of all classes, only a sub-matrix for these foreground classes will be plotted.
    """
    if conf_matrix is None or conf_matrix.sum() == 0:
        logging.warning("Confusion matrix is empty or all zeros, skipping confusion matrix plotting.")
        return

    num_total_classes = conf_matrix.shape[0]

    # Determine class indices and names to plot
    if foreground_classes is None or (
            len(foreground_classes) == num_total_classes and sorted(foreground_classes) == list(
        range(num_total_classes))):
        plot_indices = list(range(num_total_classes))
        plot_class_names = class_names
        title_suffix = " (All Classes)"
    else:
        plot_indices = sorted(list(set([cls for cls in foreground_classes if 0 <= cls < num_total_classes])))
        if not plot_indices:
            logging.warning(f"No valid foreground class indices ({foreground_classes}) for plotting confusion matrix. Skipping plot.")
            return
        plot_class_names = [class_names[i] for i in plot_indices]
        title_suffix = " (Foreground Classes)"

    # Extract sub-matrix based on selected indices
    conf_matrix_to_plot = conf_matrix[np.ix_(plot_indices, plot_indices)]

    os.makedirs(log_dir, exist_ok=True)

    title_base = "Confusion Matrix"
    fmt = ""
    filename_suffix = ""

    if normalize:
        row_sums = conf_matrix_to_plot.sum(axis=1, keepdims=True)
        # Avoid division by zero, set result to zero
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

    title += title_suffix  # Add "All Classes" or "Foreground Classes" suffix

    # Adjust image size based on number of classes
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
        # If no valid foreground class names, use numeric labels
        ax.set_xticklabels(np.arange(conf_matrix_to_plot.shape[1]))
        ax.set_yticklabels(np.arange(conf_matrix_to_plot.shape[0]))

    # Calculates text color threshold, avoids cases where conf_matrix_to_plot.max() is 0.
    thresh = conf_matrix_to_plot.max() / 2. if conf_matrix_to_plot.max() > 0 else 0.5
    for i in range(conf_matrix_to_plot.shape[0]):
        for j in range(conf_matrix_to_plot.shape[1]):
            value = conf_matrix_to_plot[i, j]
            # Only displays value if significant, e.g., > 0.5% for normalized matrix.
            if (normalize and value > 0.005) or (not normalize and value > 0):
                ax.text(j, i, format(value, fmt),
                        ha="center", va="center",
                        color="white" if value > thresh else "black",
                        fontsize=8)
    fig.tight_layout()

    plot_filename = f"confusion_matrix{filename_suffix}.png"
    plot_path = os.path.join(log_dir, plot_filename)

    try:
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        logging.debug(f"Confusion matrix plot saved to {plot_path}.")
    except Exception as e:
        logging.error(f"Error saving confusion matrix plot: {e}.")
    plt.close(fig)


def generate_probability_colorbar(save_dir):
    """
    Generates a separate image displaying a probability color bar legend for heatmaps.
    This legend reflects a probability range from 0.0 to 1.0, using a colormap similar to cv2.COLORMAP_JET.
    """
    fig, ax = plt.subplots(figsize=(1.5, 8))  # Adjust size to fit color bar display

    # Creates a dummy image data to attach the color bar to.
    # It represents a probability range from 0 to 1, consistent with the `probs` range when generating heatmaps.
    gradient = np.linspace(0, 1, 256).reshape(1, -1)
    # Uses 'jet' colormap, which is visually very close to cv2.COLORMAP_JET.
    img = ax.imshow(gradient, cmap='jet', aspect='auto', extent=[0, 1, 0, 1])
    ax.set_visible(False)  # Hides the dummy image axes, only showing the color bar.

    # Adding color bar.
    cbar = fig.colorbar(img, ax=ax, orientation='vertical', fraction=0.8, pad=0.04)
    cbar.set_label('Probability', rotation=270, labelpad=15)  # Sets label and rotation angle.
    # Sets color bar ticks from 0.0 to 1.0, with a tick every 0.2.
    cbar.set_ticks(np.linspace(0, 1, 6))
    cbar.set_ticklabels([f'{x:.1f}' for x in np.linspace(0, 1, 6)])  # Sets tick label format.

    plt.tight_layout()  # Adjusts layout to prevent label overlap.
    colorbar_path = os.path.join(save_dir, "heatmap_probability_colorbar.png")
    plt.savefig(colorbar_path)
    plt.close(fig)  # Closes the figure to free memory.
    logging.info(f"Heatmap probability color bar legend saved to {colorbar_path}.")


def test_model(test_loader, model, device, config):
    """Tests the model and generates prediction maps + heatmaps."""
    num_classes = config["model"]["num_classes"]
    use_dsm = config["dataset"].get("use_dsm", False)

    # Define class names (English) - updated for the 7 classes
    class_names = ["Cropland", "Forest", "Grassland", "Wetland", "Water", "Unused Land", "Built-up Area"]

    # Check if num_classes in config matches the number of defined class names.
    if num_classes != len(class_names):
        logging.warning(
            f"num_classes in config ({num_classes}) does not match the number of defined class names ({len(class_names)})."
            " Please check your config or class definitions. num_classes from config will be used, and the class name list will be adjusted accordingly."
        )
        # Adjust class_names list to match num_classes
        if num_classes < len(class_names):
            class_names = class_names[:num_classes]
        else:  # If num_classes is greater than the number of defined classes, supplementary generic names will be added.
            class_names.extend([f"Class {i}" for i in range(len(class_names), num_classes)])

    # Define new color palette (RGB color mapping to class ID) - updated for new colors
    palette_rgb = {
        0: (255, 255, 0),  # Cropland - Yellow
        1: (0, 255, 0),  # Forest - Green
        2: (0, 255, 255),  # Grassland - Cyan
        3: (128, 0, 128),  # Wetland - Purple
        4: (0, 0, 255),  # Water - Blue
        5: (165, 42, 42),  # Unused Land - Brown
        6: (255, 255, 255)  # Built-up Area - White
    }

    # Get foreground classes for mIoU/mF1 calculation; defaults to all classes if not specified.
    foreground_classes = config["dataset"].get("foreground_classes", list(range(num_classes)))
    foreground_classes = sorted(list(set([cls for cls in foreground_classes if 0 <= cls < num_classes])))  # Ensure valid and sorted

    pil_palette = []
    # Construct PIL palette, ensuring it covers num_classes and padding to 768 length.
    for i in range(num_classes):
        pil_palette.extend(palette_rgb.get(i, (0, 0, 0)))  # Undefined classes default to black
    while len(pil_palette) < 768:  # PIL palette needs 768 values (256 * 3)
        pil_palette.extend((0, 0, 0))

    log_dir = os.path.join(config["test"]["log_dir"], "test_predictions")
    metrics_dir = os.path.join(log_dir, "metrics_outputs")
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(metrics_dir, exist_ok=True)

    total_inference_time = 0
    conf_matrix_sum = np.zeros((num_classes, num_classes), dtype=np.int64)
    ignore_index = config["dataset"].get("ignore_index", 255)

    with torch.no_grad():
        with tqdm(total=len(test_loader), desc="Testing", unit="batch") as pbar:
            for batch_idx, (images, labels, dsm_placeholder, file_names) in enumerate(test_loader):
                try:
                    images, labels = images.to(device), labels.to(device)

                    dsm_input = None
                    if use_dsm:
                        if dsm_placeholder is not None and torch.is_tensor(dsm_placeholder):
                            dsm_input = dsm_placeholder.to(device)
                        else:
                            # Warning: if use_dsm is True but no DSM data for this batch
                            logging.warning(f"Batch {batch_idx} (file: {file_names[0]} etc.): "
                                            f"Config 'use_dsm' is True, but DSM data for this batch is None or invalid. Skipping DSM input.")

                    start_time = time.time()
                    if use_dsm and dsm_input is not None:
                        outputs = model(images, dsm_input)
                    else:
                        outputs = model(images)  # If DSM is not used or DSM input is invalid, only RGB will be passed

                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    end_time = time.time()
                    total_inference_time += (end_time - start_time)

                    preds = outputs.argmax(dim=1).cpu().numpy()
                    labels_np = labels.cpu().numpy()

                    # Processing each sample in the batch image by image.
                    probs = torch.softmax(outputs, dim=1).cpu().numpy()
                    for i in range(preds.shape[0]):
                        # Filtering out pixels corresponding to ignore_index before calculating confusion matrix.
                        valid_pixels = (labels_np[i] != ignore_index)
                        conf_matrix_sum += compute_confusion_matrix(
                            num_classes,
                            preds[i][valid_pixels].flatten(),
                            labels_np[i][valid_pixels].flatten()
                        )

                        # Save prediction result image
                        pred_image = Image.fromarray(preds[i].astype(np.uint8), mode="P")
                        pred_image.putpalette(pil_palette)
                        save_path = os.path.join(log_dir, f"{Path(file_names[i]).stem}_pred.png")
                        pred_image.save(save_path)

                        # Generating and saving heatmap (e.g., using max probability).
                        # Shape of probs[i] is (C, H, W), we need (H, W) heatmap data.
                        heatmap_data = np.max(probs[i], axis=0)  # Get highest class confidence for each pixel.
                        heatmap_norm = (heatmap_data * 255).astype(np.uint8)  # Normalize to 0-255.
                        heatmap_color = cv2.applyColorMap(heatmap_norm, cv2.COLORMAP_JET)  # Apply Jet color map.
                        heatmap_path = os.path.join(log_dir, f"{Path(file_names[i]).stem}_heatmap.png")
                        cv2.imwrite(heatmap_path, heatmap_color)

                    pbar.update()

                except Exception as e:
                    logging.error(f"Failed to process batch {batch_idx} (file: {file_names[0]} etc.): {e}", exc_info=True)
                    continue

    # After all batches are processed, compute final metrics.
    per_class_metrics, overall_metrics = compute_metrics(conf_matrix_sum, num_classes, class_names, foreground_classes)

    # Format foreground class string for logging.
    fg_log_str = "All Classes (0-" + str(num_classes - 1) + ")" if sorted(foreground_classes) == list(
        range(num_classes)) else str(foreground_classes)

    num_images = len(test_loader.dataset)
    avg_time_per_image = total_inference_time / num_images if num_images > 0 else 0
    fps = num_images / total_inference_time if total_inference_time > 0 else 0

    logging.info(f"\n--- Overall Test Metrics (based on foreground classes: {fg_log_str}) ---")
    logging.info(f"  mIoU: {overall_metrics['mIoU']:.4f}")
    logging.info(f"  mF1: {overall_metrics['mF1']:.4f}")
    logging.info(f"  OA: {overall_metrics['OA']:.4f}")
    logging.info(f"  Kappa: {overall_metrics['Kappa']:.4f}")
    logging.info(f"Average inference time per image: {avg_time_per_image:.4f} seconds")
    logging.info(f"Inference speed (FPS): {fps:.2f}")
    logging.info("----------------------------------")

    # Saving metrics and plotting charts.
    compute_and_save_metrics(per_class_metrics, overall_metrics, metrics_dir, class_names)
    plot_and_save_confusion_matrix(conf_matrix_sum, class_names, metrics_dir, normalize=True,
                                   foreground_classes=foreground_classes)
    plot_and_save_confusion_matrix(conf_matrix_sum, class_names, metrics_dir, normalize=False,
                                   foreground_classes=foreground_classes)

    # Generating heatmap probability color bar legend.
    generate_probability_colorbar(metrics_dir)


def main(config_path):
    try:
        config = load_config(config_path)
        set_seed(config["training"]["random_seed"])
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logging.info(f"Using device: {device}")

        test_loader = setup_test_loader(config)
        model = load_model(config, device)
        test_model(test_loader, model, device, config)
        logging.info("Test script execution completed.")
    except Exception as e:
        logging.critical(f"Test script execution failed: {e}", exc_info=True)  # Log critical error with stack trace
        exit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Semantic Segmentation Model Test Script")
    parser.add_argument("--config", type=str, default="config.yaml",
                        help="Path to the YAML configuration file (default: config.yaml)")
    args = parser.parse_args()

    if not os.path.exists(args.config):
        print(f"Error: Configuration file '{args.config}' not found. Please ensure the path is correct.")
        exit(1)

    main(args.config)

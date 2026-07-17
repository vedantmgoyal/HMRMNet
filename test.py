import os
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
import argparse
import time
import yaml
import glob
import logging
import json
import cv2
# from md.FTransUNet.model.vitcross_seg_modeling import VisionTransformer
# from md.CMX.HDFNet_models.CMX import CMX
# from HDFNet_models.addpsf import HDFNet
from models.HDF import HDFNet
# from md.MFNet.UNetFormer_MMSAM import MFNet
# from md.Fusenet import FuseNet
# from md.PACSCNet.PACSCNet import FFNet
# from HDFNet_models.addldf import HDFNet
# from md.CGSANet.CGSANet import CGSANet
# from HDFNet_models.addldf import HDFNet # Ensure this import path and model definition are correct
# Import data loader and metric calculation functions
from dataloader.test_loader import create_test_loader
from src.metrics import compute_confusion_matrix

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# --- Matplotlib Chinese Font Configuration ---
# This block was removed as per user request to use standard English fonts.
# No font configuration is needed for standard English characters.

def load_config(config_path):
    """Loads the configuration file and validates parameters."""
    with open(config_path, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    required_keys = ["dataset", "model", "training", "test", "logging", "data_loader"]
    for key in required_keys:
        if key not in config:
            raise ValueError(f"Required key '{key}' is missing from the configuration file.")
    # Ensure num_classes is loaded as an integer
    config["model"]["num_classes"] = int(config["model"].get("num_classes", 7))  # Assume num_classes defaults to 7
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

    image_files_pattern = os.path.join(dataset_config["test_img_dir"], "*.tif")
    label_files_pattern = os.path.join(dataset_config["test_label_dir"], "*.tif")

    image_paths = sorted(glob.glob(image_files_pattern))
    target_paths = sorted(glob.glob(label_files_pattern))

    dsm_paths = []
    if use_dsm:
        dsm_files_pattern = os.path.join(dataset_config.get("test_dsm_dir", ""), "*.tif")
        dsm_paths = sorted(glob.glob(dsm_files_pattern))
        if not dsm_paths:
            logging.warning(
                f"Configuration 'use_dsm' is True but no DSM files found in '{dataset_config.get('test_dsm_dir')}'. DSM input will be skipped."
            )
            use_dsm = False  # Force disable DSM usage

    # If DSM is not used, or DSM paths are empty, fill with None to match image count
    if not use_dsm or not dsm_paths:
        dsm_paths = [None] * len(image_paths)

    if not image_paths:
        raise ValueError(
            f"Test image paths are empty or no matching files found: {image_files_pattern}. Please check `dataset.test_img_dir` in the config file."
        )
    if not target_paths:
        raise ValueError(
            f"Test label paths are empty or no matching files found: {label_files_pattern}. Please check `dataset.test_label_dir` in the config file."
        )

    if len(image_paths) != len(target_paths):
        raise ValueError(f"Number of images ({len(image_paths)}) does not match number of labels ({len(target_paths)}). Please check the dataset.")
    if use_dsm and (not dsm_paths or len(image_paths) != len(dsm_paths)):
        raise ValueError(
            f"Number of DSM files ({len(dsm_paths)}) does not match number of images ({len(image_paths)}), or DSM files not found. Please check the DSM dataset."
        )

    mean_std_path = os.path.join(config["logging"]["log_dir"], "mean_std.json")
    if not os.path.exists(mean_std_path):
        raise FileNotFoundError(
            f"Mean and standard deviation file 'mean_std.json' not found: {mean_std_path}. This file is usually generated during training and is required for testing."
        )
    with open(mean_std_path, "r") as f:
        mean_std = json.load(f)
    rgb_mean = mean_std["rgb_mean"]
    rgb_std = mean_std["rgb_std"]
    # Provide default values for DSM mean/std if not present in older mean_std.json files
    dsm_raw_mean = mean_std.get("dsm_raw_mean", [0.0])
    dsm_raw_std = mean_std.get("dsm_raw_std", [1.0])

    logging.info(f"Loaded RGB mean: {rgb_mean}, RGB standard deviation: {rgb_std}")
    if use_dsm:
        logging.info(f"Loaded raw DSM mean: {dsm_raw_mean}, raw DSM standard deviation: {dsm_raw_std}")

    test_loader = create_test_loader(
        image_paths=image_paths,
        target_paths=target_paths,
        dsm_paths=dsm_paths,
        batch_size=config["training"]["batch_size"],  # Use batch size from training config for testing
        rgb_mean=rgb_mean,
        rgb_std=rgb_std,
        dsm_raw_mean=dsm_raw_mean,
        dsm_raw_std=dsm_raw_std,
        input_size=tuple(config["training"]["image_size"]),
        num_workers=config["data_loader"].get("num_workers", 4),  # Get num_workers from data_loader config
        ignore_index=config["dataset"].get("ignore_index", 255),  # Get ignore_index from dataset config
        use_dsm=use_dsm
    )
    logging.info(
        f"Test data loader initialized with {len(test_loader.dataset)} samples, batch size: {config['training']['batch_size']}."
    )
    return test_loader


def load_model(config, device):
    """Loads the model and weights."""
    model_type = config["model"]["name"]
    # Ensure the imported model here matches the actual model class you are using
    if model_type == "HDFNet": # Adjusted based on import: from md.CMX.HDFNet_models.CMX import CMX
        model = HDFNet(num_classes=config["model"]["num_classes"]).to(device)
    else:
        raise ValueError(f"Unsupported model type: {model_type}. Please add support for this model in `load_model` function.")

    default_checkpoint_path = os.path.join(config["logging"]["log_dir"], "best_model.pth")

    checkpoint_path = config["test"].get("checkpoint_path", default_checkpoint_path)

    use_best_model = config["test"].get("use_best_model", True)

    if use_best_model:
        if os.path.exists(default_checkpoint_path):
            logging.info(f"Config specified using best model (use_best_model=True), loading from default path: '{default_checkpoint_path}'.")
            checkpoint_path = default_checkpoint_path
        else:
            # If default best model does not exist, try to load the path specified in config (if it exists)
            if not os.path.exists(checkpoint_path):
                raise FileNotFoundError(
                    f"Best model weights not found. Default path '{default_checkpoint_path}' does not exist, and specified path '{checkpoint_path}' also does not exist."
                )
            logging.info(
                f"Config specified using best model (use_best_model=True), but default best model not found. Attempting to load from specified path: '{checkpoint_path}'."
            )
    else:  # If use_best_model is False, directly load from the path specified by `checkpoint_path`
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(
                f"Config specified using specific model weights (use_best_model=False), but path '{checkpoint_path}' does not exist."
            )
        logging.info(f"Config specified using specific model weights (use_best_model=False), loading from path: '{checkpoint_path}'.")

    logging.info("Loading model weights...")
    # To be compatible with PyTorch 2.0+ weights_only warning
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)  # Keep False for now to ensure compatibility with older HDFNet_models

    try:
        model.load_state_dict(checkpoint)
    except RuntimeError as e:
        # Handle errors caused by 'module.' prefix in state_dict saved by DataParallel
        new_state_dict = {}
        for k, v in checkpoint.items():
            if k.startswith('module.'):
                new_state_dict[k[7:]] = v
            else:
                new_state_dict[k] = v
        try:
            model.load_state_dict(new_state_dict)
            logging.warning(f"RuntimeError encountered while loading model weights: {e}. Attempted to remove 'module.' prefix and reload.")
        except Exception as inner_e:
            raise RuntimeError(f"Model loading failed even after attempting to adjust state_dict keys. Original error: {e}. Adjusted attempt error: {inner_e}")
    except Exception as e:
        raise Exception(f"An unknown error occurred while loading model weights: {e}")

    model.eval()  # Set the model to evaluation mode
    logging.info(f"Model loaded from '{checkpoint_path}' and set to evaluation mode.")
    return model


def compute_metrics(conf_matrix, num_classes, class_names):
    """Computes various metrics, including mIoU and mF1 for all classes."""
    # Ensure conf_matrix is float type for calculations to avoid integer division issues
    conf_matrix = np.array(conf_matrix, dtype=np.float64)

    if conf_matrix.sum() == 0:
        logging.warning("Confusion matrix is empty or all zeros, cannot compute metrics. Returning zero values.")
        overall_metrics = {"mIoU": 0.0, "mF1": 0.0, "OA": 0.0, "Kappa": 0.0}
        per_class_metrics = []
        for cls in range(num_classes):
            per_class_metrics.append({
                "class_id": cls,
                "class_name": class_names[cls] if cls < len(class_names) else f"Class {cls}",
                "IoU": 0.0, "Precision": 0.0, "Recall": 0.0, "F1": 0.0
            })
        return per_class_metrics, overall_metrics

    epsilon = 1e-6  # Used to avoid division by zero

    tp = np.diag(conf_matrix)  # True Positives
    fp = conf_matrix.sum(axis=0) - tp  # False Positives (model predicted this class, but it's not)
    fn = conf_matrix.sum(axis=1) - tp  # False Negatives (actual is this class, but model predicted another)

    iou_per_class = tp / (tp + fp + fn + epsilon)
    precision_per_class = tp / (tp + fp + epsilon)
    recall_per_class = tp / (tp + fn + epsilon)
    f1_per_class = (2 * precision_per_class * recall_per_class) / (precision_per_class + recall_per_class + epsilon)

    # Handle NaN values (e.g., if a class never appeared in true labels or predictions)
    iou_per_class = np.nan_to_num(iou_per_class, nan=0.0)
    precision_per_class = np.nan_to_num(precision_per_class, nan=0.0)
    recall_per_class = np.nan_to_num(recall_per_class, nan=0.0)
    f1_per_class = np.nan_to_num(f1_per_class, nan=0.0)

    # Calculate mIoU and mF1 for all classes
    mIoU = np.mean(iou_per_class)
    mF1 = np.mean(f1_per_class)

    # Calculate Overall Accuracy (OA)
    OA = tp.sum() / (conf_matrix.sum() + epsilon)
    OA = np.nan_to_num(OA, nan=0.0)

    # Calculate Kappa coefficient
    po = tp.sum() / (conf_matrix.sum() + epsilon)  # Observed agreement (same as OA)

    row_sums = conf_matrix.sum(axis=1)
    col_sums = conf_matrix.sum(axis=0)
    total_sum = conf_matrix.sum()
    pe = (row_sums * col_sums).sum() / ((total_sum ** 2) + epsilon)  # Expected agreement
    pe = np.nan_to_num(pe, nan=0.0)

    Kappa = (po - pe) / (1 - pe + epsilon)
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
        "Kappa": Kappa
    }
    return per_class_metrics, overall_metrics


def compute_and_save_metrics(per_class_metrics, overall_metrics, metrics_dir):
    """Saves per-class and overall metrics, and generates bar charts."""
    os.makedirs(metrics_dir, exist_ok=True)
    pd.DataFrame(per_class_metrics).to_csv(os.path.join(metrics_dir, "per_class_metrics.csv"), index=False,
                                           float_format='%.6f')
    pd.DataFrame([overall_metrics]).to_csv(os.path.join(metrics_dir, "overall_metrics.csv"), index=False,
                                           float_format='%.6f')
    logging.info(f"Metrics saved to '{metrics_dir}'.")

    metrics_df = pd.DataFrame(per_class_metrics)
    if metrics_df.empty:
        logging.warning("Per-class metrics data is empty, skipping bar chart generation.")
        return
    if 'class_name' not in metrics_df.columns:
        logging.warning("Missing 'class_name' column in per-class metrics data, skipping bar chart generation.")
        return

    for metric in ["IoU", "Precision", "Recall", "F1"]:
        if metric in metrics_df.columns:
            plt.figure(figsize=(12, 7))
            plt.bar(metrics_df["class_name"], metrics_df[metric], color='skyblue')
            plt.xlabel("Class")
            plt.ylabel(metric)
            plt.title(f"{metric} Value per Class")
            plt.xticks(rotation=45, ha='right')
            plt.grid(axis='y', linestyle='--', alpha=0.7)
            plt.tight_layout()
            plt.savefig(os.path.join(metrics_dir, f"{metric}_bar_chart.png"))
            plt.close()
        else:
            logging.warning(f"Missing '{metric}' column in per-class metrics data, skipping its bar chart generation.")


def plot_and_save_confusion_matrix(conf_matrix, class_names, log_dir, normalize=True):
    """Plots and saves the confusion matrix."""
    os.makedirs(log_dir, exist_ok=True)

    if conf_matrix.sum() == 0:
        logging.warning("Confusion matrix is empty or all zeros, skipping confusion matrix plotting.")
        return

    # Determine matrix type and format based on normalization
    if normalize:
        display_conf_matrix = conf_matrix.astype(np.float64)  # Convert to float for normalization
        row_sums = display_conf_matrix.sum(axis=1, keepdims=True)
        display_conf_matrix = np.divide(display_conf_matrix, row_sums,
                                        out=np.zeros_like(display_conf_matrix),
                                        where=row_sums != 0)
        fmt = ".2f"
        title_suffix = " (Normalized)"
        filename_suffix = "_normalized"
    else:
        display_conf_matrix = conf_matrix.astype(np.int64)  # Ensure integer type for "d" formatting
        fmt = "d"
        title_suffix = ""
        filename_suffix = ""

    plt.figure(figsize=(max(8, len(class_names) * 1.2), max(6, len(class_names))))
    plt.imshow(display_conf_matrix, cmap="Blues", interpolation='nearest')
    plt.title(f"Confusion Matrix{title_suffix}")
    plt.colorbar()
    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=45, ha='right')
    plt.yticks(tick_marks, class_names)

    thresh = display_conf_matrix.max() / 2. if display_conf_matrix.max() > 0 else 0.5
    for i in range(display_conf_matrix.shape[0]):
        for j in range(display_conf_matrix.shape[1]):
            value = display_conf_matrix[i, j]
            # Only display value if significant, e.g., > 0.5% for normalized matrix
            if (normalize and value > 0.005) or (not normalize and value > 0):
                text_to_display = format(value, fmt)
                plt.text(j, i, text_to_display,
                         ha="center", va="center",
                         color="white" if value > thresh else "black", fontsize=8)

    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    filename = f"confusion_matrix{filename_suffix}.png"
    plt.savefig(os.path.join(log_dir, filename))
    plt.close()
    logging.info(f"Confusion matrix plot saved to '{os.path.join(log_dir, filename)}'.")


def generate_probability_colorbar(save_dir):
    """
    Generates a separate image displaying a probability color bar legend for heatmaps.
    This legend reflects a probability range from 0.0 to 1.0, using a colormap similar to cv2.COLORMAP_JET.
    """
    fig, ax = plt.subplots(figsize=(1.5, 8))

    gradient = np.linspace(0, 1, 256).reshape(1, -1)
    img = ax.imshow(gradient, cmap='jet', aspect='auto', extent=[0, 1, 0, 1])
    ax.set_visible(False)

    cbar = fig.colorbar(img, ax=ax, orientation='vertical', fraction=0.8, pad=0.04)
    cbar.set_label('Probability', rotation=270, labelpad=15)
    cbar.set_ticks(np.linspace(0, 1, 6))
    cbar.set_ticklabels([f'{x:.1f}' for x in np.linspace(0, 1, 6)])

    plt.tight_layout()
    colorbar_path = os.path.join(save_dir, "heatmap_probability_colorbar.png")
    plt.savefig(colorbar_path)
    plt.close(fig)
    logging.info(f"Heatmap probability color bar legend saved to '{colorbar_path}'.")


def test_model(test_loader, model, device, config):
    """Tests the model and generates prediction maps and heatmaps."""
    num_classes = config["model"]["num_classes"]
    use_dsm = config["dataset"].get("use_dsm", False)

    # Define class names (English) - updated for the 7 classes
    class_names = ["Farmland", "Forest", "Grassland", "Wetland", "Water", "Unused Land", "Built-up Area"]

    # Check if num_classes in config matches the number of defined classes
    if num_classes != len(class_names):
        logging.warning(
            f"num_classes in config ({num_classes}) does not match the number of defined class names ({len(class_names)})."
            " Will use num_classes from config and adjust the class name list accordingly."
        )
        if num_classes < len(class_names):
            class_names = class_names[:num_classes]
        else:
            class_names.extend([f"Class {i}" for i in range(len(class_names), num_classes)])

    # Define new color palette (RGB color mapping to class ID) - updated for new colors
    palette_rgb = {
        0: (255, 255, 0),  # Farmland - Yellow
        1: (0, 255, 0),  # Forest - Green
        2: (0, 255, 255),  # Grassland - Cyan
        3: (128, 0, 128),  # Wetland - Purple
        4: (0, 0, 255),  # Water - Blue
        5: (165, 42, 42),  # Unused Land - Brown
        6: (255, 255, 255)  # Built-up Area - White
    }

    # Generate PIL palette (list of R, G, B values, 256 * 3 = 768 elements)
    pil_palette = []
    for i in range(256):
        # If a class color is not defined, default to black (0,0,0)
        color = palette_rgb.get(i, (0, 0, 0))
        pil_palette.extend(color)

    # Create output directories
    log_dir_pred = os.path.join(config["test"]["log_dir"], "test_predictions")
    metrics_dir = os.path.join(config["test"]["log_dir"], "metrics_outputs")
    os.makedirs(log_dir_pred, exist_ok=True)
    os.makedirs(metrics_dir, exist_ok=True)

    total_inference_time = 0
    conf_matrix_sum = np.zeros((num_classes, num_classes), dtype=np.int64)  # Ensure initialized as int64
    ignore_index = config["dataset"].get("ignore_index", 255)

    with torch.no_grad():
        with tqdm(total=len(test_loader), desc="Testing", unit="batch") as pbar:
            for batch_idx, (images, labels, dsm_placeholder, file_names) in enumerate(test_loader):
                try:
                    images, labels = images.to(device), labels.to(device)
                    start_time = time.time()

                    if use_dsm:
                        # Only pass DSM to model if dsm_placeholder is not None and is a tensor
                        if dsm_placeholder is not None and torch.is_tensor(dsm_placeholder):
                            dsm = dsm_placeholder.to(device)
                            outputs = model(images, dsm)
                        else:
                            logging.warning(f"DSM input is None or not a tensor, batch {batch_idx} will proceed with RGB images only.")
                            outputs = model(images)
                    else:
                        outputs = model(images)

                    if torch.cuda.is_available():
                        torch.cuda.synchronize()  # Ensure CUDA operations complete for accurate timing
                    end_time = time.time()
                    total_inference_time += (end_time - start_time)

                    preds = outputs.argmax(dim=1).cpu().numpy()
                    labels_np = labels.cpu().numpy()

                    # Calculate probability for each pixel belonging to each class
                    probs = torch.softmax(outputs, dim=1).cpu().numpy()

                    for i in range(preds.shape[0]):  # Iterate through each sample in the batch
                        # Accumulate confusion matrix
                        current_conf_matrix = compute_confusion_matrix(
                            num_classes, preds[i].flatten(), labels_np[i].flatten(), ignore_index=ignore_index
                        )
                        # Key fix: Force cast to int64 before accumulation to keep conf_matrix_sum as integer type
                        conf_matrix_sum += current_conf_matrix.astype(np.int64)

                        # Save prediction result image
                        # Ensure predicted values are within valid class ID range
                        pred_image_data = np.clip(preds[i], 0, num_classes - 1).astype(np.uint8)
                        pred_image = Image.fromarray(pred_image_data, mode="P")
                        pred_image.putpalette(pil_palette)
                        save_path_pred = os.path.join(log_dir_pred, f"{Path(file_names[i]).stem}_pred.png")
                        pred_image.save(save_path_pred)

                        # Generate and save heatmap (using max probability as an example)
                        heatmap_data = np.max(probs[i], axis=0)  # Highest class confidence for each pixel
                        heatmap_norm = (heatmap_data * 255).astype(np.uint8)  # Normalize to 0-255
                        heatmap_color = cv2.applyColorMap(heatmap_norm, cv2.COLORMAP_JET)  # Apply Jet color map
                        heatmap_path = os.path.join(log_dir_pred, f"{Path(file_names[i]).stem}_heatmap.png")
                        cv2.imwrite(heatmap_path, heatmap_color)

                    pbar.update()

                except Exception as e:
                    logging.error(f"Error processing batch {batch_idx}: {e}", exc_info=True)  # Print detailed error info
                    continue  # Continue to the next batch

    per_class_metrics, overall_metrics = compute_metrics(conf_matrix_sum, num_classes, class_names)
    num_images = len(test_loader.dataset)
    avg_time_per_image = total_inference_time / num_images if num_images > 0 else 0
    fps = num_images / total_inference_time if total_inference_time > 0 else 0

    logging.info(f"\n--- Overall Test Metrics ---")
    logging.info(f"  mIoU: {overall_metrics['mIoU']:.4f}")
    logging.info(f"  mF1: {overall_metrics['mF1']:.4f}")
    logging.info(f"  OA: {overall_metrics['OA']:.4f}")
    logging.info(f"  Kappa: {overall_metrics['Kappa']:.4f}")
    logging.info(f"Average inference time per image: {avg_time_per_image:.4f} seconds")
    logging.info(f"Inference speed (FPS): {fps:.2f}")
    logging.info("--------------------")

    compute_and_save_metrics(per_class_metrics, overall_metrics, metrics_dir)
    # Call twice to generate both normalized and unnormalized confusion matrices
    plot_and_save_confusion_matrix(conf_matrix_sum, class_names, metrics_dir, normalize=True)
    plot_and_save_confusion_matrix(conf_matrix_sum, class_names, metrics_dir, normalize=False)

    generate_probability_colorbar(metrics_dir)  # Generate heatmap probability color bar legend


def main(config_path):
    try:
        config = load_config(config_path)
        # Use random seed from training config, default to 42 if not present
        seed = config["training"].get("random_seed", 42)
        set_seed(seed)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logging.info(f"Using device: {device}")

        test_loader = setup_test_loader(config)
        model = load_model(config, device)
        test_model(test_loader, model, device, config)
        logging.info("Test script execution completed.")
    except Exception as e:
        logging.critical(f"Test script execution failed: {e}", exc_info=True)  # Log critical error with stack trace
        exit(1)  # Exit with error code


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Semantic segmentation model test script")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to the configuration file")
    args = parser.parse_args()

    if not os.path.exists(args.config):
        print(f"Error: Configuration file '{args.config}' not found. Please ensure the path is correct.")
        exit(1)

    main(args.config)

"""
Utilities and Analytics Module for FundusAI.
Handles GPU benchmarking, throughput calculation (img/sec, ETA), metric visualizations,
and multi-format report exports (CSV, JSON, PNG).
"""

import json
import time
import logging
from pathlib import Path
from typing import Dict, List, Any, Optional
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
from sklearn.preprocessing import label_binarize

from src.config import config

logger = logging.getLogger(__name__)


def display_gpu_info() -> torch.device:
    """Displays hardware specs (PyTorch version, CUDA version, cuDNN status, GPU device name and VRAM).

    Returns:
        torch.device (cuda or cpu).
    """
    logger.info(f"PyTorch Version: {torch.__version__}")
    logger.info(f"CUDA Available: {torch.cuda.is_available()}")

    if torch.cuda.is_available():
        device_name = torch.cuda.get_device_name(0)
        cuda_version = torch.version.cuda
        cudnn_version = torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else "N/A"
        total_memory_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        logger.info(f"GPU Device: {device_name}")
        logger.info(f"GPU Memory: {total_memory_gb:.2f} GB")
        logger.info(f"CUDA Version: {cuda_version} | cuDNN: {cudnn_version}")
        return torch.device("cuda")
    else:
        logger.info("Using CPU for training/inference.")
        return torch.device("cpu")


class Timer:
    """Timer helper to compute throughput (images/sec) and estimated remaining time (ETA)."""

    def __init__(self, total_epochs: int):
        self.total_epochs = total_epochs
        self.start_time = time.time()
        self.epoch_start_time = time.time()

    def start_epoch(self) -> None:
        self.epoch_start_time = time.time()

    def end_epoch(self, epoch: int, total_images: int) -> Dict[str, float]:
        elapsed = time.time() - self.epoch_start_time
        fps = total_images / elapsed if elapsed > 0 else 0.0

        total_elapsed = time.time() - self.start_time
        avg_epoch_time = total_elapsed / epoch
        remaining_epochs = self.total_epochs - epoch
        eta_seconds = remaining_epochs * avg_epoch_time

        return {
            "epoch_time_sec": elapsed,
            "images_per_sec": fps,
            "eta_sec": eta_seconds,
        }


def save_training_history(history: Dict[str, List[float]], output_dir: Path = config.logs_dir) -> None:
    """Saves training history metrics into CSV and JSON formats.

    Args:
        history: Dictionary containing lists for train_loss, val_loss, train_acc, val_acc, etc.
        output_dir: Output log directory.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Save CSV
    df = pd.DataFrame(history)
    csv_path = output_dir / "history.csv"
    df.to_csv(csv_path, index_label="epoch")
    logger.info(f"Saved training history CSV to '{csv_path}'")

    # 2. Save JSON
    json_path = output_dir / "history.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=4)
    logger.info(f"Saved training history JSON to '{json_path}'")


def plot_training_curves(history: Dict[str, List[float]], save_dir: Path = config.plots_dir) -> Path:
    """Generates Loss and Accuracy performance plots over training epochs.

    Args:
        history: Dictionary with train_loss, val_loss, train_acc, val_acc keys.
        save_dir: Destination directory.

    Returns:
        Saved plot Path.
    """
    save_dir.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Loss Plot
    ax1.plot(epochs, history["train_loss"], "b-o", label="Train Loss", linewidth=2)
    ax1.plot(epochs, history["val_loss"], "r-s", label="Val Loss", linewidth=2)
    ax1.set_title("Training & Validation Loss", fontsize=14, fontweight="bold")
    ax1.set_xlabel("Epoch", fontsize=12)
    ax1.set_ylabel("CrossEntropy Loss", fontsize=12)
    ax1.grid(True, linestyle="--", alpha=0.6)
    ax1.legend(fontsize=11)

    # Accuracy Plot
    ax2.plot(epochs, history["train_acc"], "b-o", label="Train Accuracy", linewidth=2)
    ax2.plot(epochs, history["val_acc"], "r-s", label="Val Accuracy", linewidth=2)
    ax2.set_title("Training & Validation Accuracy", fontsize=14, fontweight="bold")
    ax2.set_xlabel("Epoch", fontsize=12)
    ax2.set_ylabel("Accuracy (%)", fontsize=12)
    ax2.grid(True, linestyle="--", alpha=0.6)
    ax2.legend(fontsize=11)

    plt.tight_layout()
    plot_path = save_dir / "training_curves.png"
    plt.savefig(plot_path, dpi=300)
    plt.close()
    logger.info(f"Saved training curves plot to '{plot_path}'")
    return plot_path


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
    save_dir: Path = config.confusion_matrix_dir,
) -> Path:
    """Generates seaborn confusion matrix heatmap.

    Args:
        y_true: True label indices.
        y_pred: Predicted label indices.
        class_names: Ordered list of class label strings.
        save_dir: Output directory.

    Returns:
        Path to saved image.
    """
    save_dir.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(16, 14))
    sns.heatmap(
        cm,
        annot=len(class_names) <= 15,  # Annotate values if class count is manageable
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.title("Retinal Disease Classification Confusion Matrix", fontsize=16, fontweight="bold")
    plt.xlabel("Predicted Class", fontsize=12)
    plt.ylabel("True Class", fontsize=12)
    plt.xticks(rotation=90, fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()

    cm_path = save_dir / "confusion_matrix.png"
    plt.savefig(cm_path, dpi=300)
    plt.close()
    logger.info(f"Saved confusion matrix PNG to '{cm_path}'")
    return cm_path


def plot_roc_curves(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    num_classes: int,
    save_dir: Path = config.plots_dir,
) -> Path:
    """Generates One-vs-Rest Receiver Operating Characteristic (ROC) curves.

    Args:
        y_true: Ground truth indices.
        y_probs: Probability matrix (N, num_classes).
        num_classes: Number of classes.
        save_dir: Output directory.

    Returns:
        Path to saved ROC image.
    """
    save_dir.mkdir(parents=True, exist_ok=True)

    # Binarize labels
    y_true_bin = label_binarize(y_true, classes=list(range(num_classes)))

    fpr = dict()
    tpr = dict()
    roc_auc = dict()

    for i in range(num_classes):
        if y_true_bin.shape[1] > i:
            fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], y_probs[:, i])
            roc_auc[i] = auc(fpr[i], tpr[i])

    plt.figure(figsize=(10, 8))

    # Compute micro-average ROC curve
    if y_true_bin.shape[1] > 1:
        fpr["micro"], tpr["micro"], _ = roc_curve(y_true_bin.ravel(), y_probs.ravel())
        roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])
        plt.plot(
            fpr["micro"],
            tpr["micro"],
            label=f"Micro-average ROC curve (AUC = {roc_auc['micro']:.2f})",
            color="deeppink",
            linestyle=":",
            linewidth=3,
        )

    plt.plot([0, 1], [0, 1], "k--", lw=2)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate", fontsize=12)
    plt.ylabel("True Positive Rate", fontsize=12)
    plt.title("Multi-Class One-vs-Rest ROC Curves", fontsize=14, fontweight="bold")
    plt.legend(loc="lower right", fontsize=10)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()

    roc_path = save_dir / "roc_curves.png"
    plt.savefig(roc_path, dpi=300)
    plt.close()
    logger.info(f"Saved ROC curves plot to '{roc_path}'")
    return roc_path

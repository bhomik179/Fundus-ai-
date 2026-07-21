"""
Evaluation Module for FundusAI.
Evaluates model on the test split, computes classification metrics (Precision, Recall, F1, Per-Class Accuracy),
and outputs PNG figures (Confusion Matrix, ROC curves) and JSON reports.
"""

import json
import logging
from pathlib import Path
from typing import Dict, Any, Tuple
import torch
import numpy as np
from sklearn.metrics import classification_report, accuracy_score, precision_recall_fscore_support

from src.config import config, Config
from src.dataset import get_dataloaders
from src.model import create_model
from src.utils import display_gpu_info, plot_confusion_matrix, plot_roc_curves

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def evaluate_model(
    cfg: Config = config,
    model_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Runs evaluation on the test set and generates reports and plots.

    Args:
        cfg: Config instance.
        model_path: Path to model weights (.pth). Defaults to models/best_model.pth.

    Returns:
        Dictionary containing metric evaluation results.
    """
    device = display_gpu_info()
    if model_path is None:
        model_path = cfg.models_dir / "best_model.pth"

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model weights file '{model_path}' not found. "
            "Please train the model first before running evaluation."
        )

    # 1. Load Data
    _, _, test_loader, class_to_idx = get_dataloaders(
        dataset_path=cfg.dataset_dir, batch_size=cfg.batch_size
    )
    idx_to_class = {v: k for k, v in class_to_idx.items()}
    class_names = [idx_to_class[i] for i in range(len(class_to_idx))]

    # 2. Load Model
    model = create_model(model_name=cfg.model_name, num_classes=len(class_to_idx)).to(device)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    logger.info(f"Evaluating model '{cfg.model_name}' on {len(test_loader.dataset)} test samples...")

    y_true = []
    y_pred = []
    y_probs = []

    softmax = torch.nn.Softmax(dim=1)

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            probs = softmax(outputs)

            _, preds = torch.max(outputs, 1)

            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())
            y_probs.extend(probs.cpu().numpy())

    y_true_np = np.array(y_true)
    y_pred_np = np.array(y_pred)
    y_probs_np = np.array(y_probs)

    # 3. Metrics Calculation
    overall_acc = float(accuracy_score(y_true_np, y_pred_np)) * 100.0
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true_np, y_pred_np, average="macro", zero_division=0
    )

    # Per-Class Accuracy
    per_class_acc = {}
    for i, class_name in enumerate(class_names):
        cls_mask = y_true_np == i
        if np.sum(cls_mask) > 0:
            cls_acc = float(np.sum((y_pred_np == i) & cls_mask) / np.sum(cls_mask)) * 100.0
            per_class_acc[class_name] = round(cls_acc, 2)

    metrics_results = {
        "overall_accuracy": round(overall_acc, 2),
        "macro_precision": round(float(precision), 4),
        "macro_recall": round(float(recall), 4),
        "macro_f1_score": round(float(f1), 4),
        "per_class_accuracy": per_class_acc,
    }

    # Save metrics JSON
    metrics_json_path = cfg.logs_dir / "metrics.json"
    with open(metrics_json_path, "w", encoding="utf-8") as f:
        json.dump(metrics_results, f, indent=4)
    logger.info(f"Saved evaluation metrics to '{metrics_json_path}'")

    # Classification Report Text File
    cls_report_str = classification_report(
        y_true_np, y_pred_np, target_names=class_names, zero_division=0
    )
    report_txt_path = cfg.logs_dir / "classification_report.txt"
    with open(report_txt_path, "w", encoding="utf-8") as f:
        f.write(cls_report_str)
    logger.info(f"Saved text classification report to '{report_txt_path}'")

    # 4. Generate Visualizations
    plot_confusion_matrix(y_true_np, y_pred_np, class_names, cfg.confusion_matrix_dir)
    plot_roc_curves(y_true_np, y_probs_np, len(class_names), cfg.plots_dir)

    logger.info("\n--- EVALUATION SUMMARY ---")
    logger.info(f"Overall Test Accuracy : {overall_acc:.2f}%")
    logger.info(f"Macro Precision       : {precision:.4f}")
    logger.info(f"Macro Recall          : {recall:.4f}")
    logger.info(f"Macro F1 Score        : {f1:.4f}")

    return metrics_results


if __name__ == "__main__":
    evaluate_model()

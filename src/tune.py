"""
Hyperparameter Optimization Module using Optuna.
Tunes Learning Rate, Weight Decay, Batch Size, and Dropout to find optimal hyperparameters.
"""

import json
import logging
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
import optuna

from src.config import config, Config
from src.dataset import get_dataloaders
from src.model import create_model

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def objective(trial: optuna.Trial, cfg: Config = config) -> float:
    """Optuna objective function for hyperparameter search over mini-epochs.

    Args:
        trial: Optuna trial object.
        cfg: Config instance.

    Returns:
        Validation accuracy score (to maximize).
    """
    # 1. Suggest Hyperparameters
    lr = trial.suggest_float("lr", 1e-5, 1e-3, log=True)
    weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True)
    batch_size = trial.suggest_categorical("batch_size", [8, 16, 32])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 2. Get DataLoaders
    train_loader, val_loader, _, class_to_idx = get_dataloaders(
        dataset_path=cfg.dataset_dir, batch_size=batch_size, num_workers=2
    )

    # 3. Create Model
    model = create_model(model_name=cfg.model_name, num_classes=len(class_to_idx)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    # Short 3-epoch trial evaluation
    for epoch in range(1, 4):
        model.train()
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

        # Validation pass
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, preds = torch.max(outputs, 1)
                correct += torch.sum(preds == labels.data).item()
                total += labels.size(0)

        val_acc = (correct / total) * 100.0
        trial.report(val_acc, epoch)

        if trial.should_prune():
            raise optuna.exceptions.TrialPruned()

    return val_acc


def run_optuna_study(n_trials: int = 10, save_dir: Path = config.logs_dir) -> None:
    """Executes Optuna study and logs optimal hyperparameters.

    Args:
        n_trials: Number of optimization trials.
        save_dir: Destination path for study results.
    """
    logger.info(f"Starting Optuna hyperparameter search ({n_trials} trials)...")
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials)

    best_params = study.best_params
    best_value = study.best_value

    logger.info("\n--- OPTUNA OPTIMIZATION COMPLETE ---")
    logger.info(f"Best Validation Accuracy: {best_value:.2f}%")
    logger.info(f"Optimal Parameters: {best_params}")

    save_dir.mkdir(parents=True, exist_ok=True)
    study_summary_path = save_dir / "optuna_study.json"
    with open(study_summary_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "best_val_accuracy": best_value,
                "best_parameters": best_params,
            },
            f,
            indent=4,
        )
    logger.info(f"Saved Optuna study results to '{study_summary_path}'")


if __name__ == "__main__":
    run_optuna_study()

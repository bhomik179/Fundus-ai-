"""
Production Training Engine for FundusAI.
Executes training loop with AMP (Mixed Precision), Early Stopping, LR Scheduler,
TensorBoard image/metric logging, resume training support, and checkpoint management.
"""

import json
import logging
from pathlib import Path
from typing import Dict, Any, Optional
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from src.config import config, Config
from src.dataset import get_dataloaders, get_kfold_dataloaders
from src.model import create_model, print_model_summary
from src.utils import display_gpu_info, Timer, save_training_history, plot_training_curves

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


class EarlyStopping:
    """Early Stopping monitor to halt training when validation loss stops improving."""

    def __init__(self, patience: int = 7, min_delta: float = 1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float("inf")
        self.early_stop = False

    def __call__(self, val_loss: float) -> bool:
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            return True  # Improved
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
            return False  # No improvement


def train_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    scaler: torch.cuda.amp.GradScaler,
    device: torch.device,
    use_amp: bool,
) -> tuple[float, float]:
    """Runs a single training epoch with AMP support.

    Returns:
        Tuple of (epoch_loss, epoch_accuracy_percentage).
    """
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(loader, desc="Training", leave=False)
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()

        if use_amp and device.type == "cuda":
            with torch.cuda.amp.autocast():
                outputs = model(images)
                loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, 1)
        correct += torch.sum(preds == labels.data).item()
        total += labels.size(0)

        pbar.set_postfix({"loss": f"{loss.item():.4f}"})

    epoch_loss = running_loss / total
    epoch_acc = (correct / total) * 100.0
    return epoch_loss, epoch_acc


def validate_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """Runs validation pass over validation dataset.

    Returns:
        Tuple of (val_loss, val_accuracy_percentage).
    """
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            _, preds = torch.max(outputs, 1)
            correct += torch.sum(preds == labels.data).item()
            total += labels.size(0)

    val_loss = running_loss / total
    val_acc = (correct / total) * 100.0
    return val_loss, val_acc


def train_model(
    cfg: Config = config,
    resume_checkpoint: Optional[Path] = None,
    kfold: Optional[int] = None,
) -> None:
    """Executes main training pipeline.

    Args:
        cfg: Configuration instance.
        resume_checkpoint: Path to existing .pth checkpoint to resume from.
        kfold: Optional number of folds for cross validation.
    """
    device = display_gpu_info()

    # Save training configuration JSON
    config_save_path = cfg.logs_dir / "training_config.json"
    with open(config_save_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "model_name": cfg.model_name,
                "epochs": cfg.epochs,
                "batch_size": cfg.batch_size,
                "learning_rate": cfg.learning_rate,
                "image_size": cfg.image_size,
                "device": str(device),
                "use_amp": cfg.use_amp,
                "use_weighted_sampler": cfg.use_weighted_sampler,
            },
            f,
            indent=4,
        )

    if kfold:
        logger.info(f"Starting {kfold}-Fold Cross Validation Training...")
        for fold, train_loader, val_loader, class_to_idx in get_kfold_dataloaders(
            n_splits=kfold, dataset_path=cfg.dataset_dir, batch_size=cfg.batch_size
        ):
            logger.info(f"\n--- FOLD {fold} / {kfold} ---")
            _run_single_training(
                cfg, train_loader, val_loader, len(class_to_idx), device, fold=fold
            )
    else:
        train_loader, val_loader, _, class_to_idx = get_dataloaders(
            dataset_path=cfg.dataset_dir,
            batch_size=cfg.batch_size,
            use_weighted_sampler=cfg.use_weighted_sampler,
        )
        _run_single_training(
            cfg, train_loader, val_loader, len(class_to_idx), device, resume_checkpoint=resume_checkpoint
        )


def _run_single_training(
    cfg: Config,
    train_loader: torch.utils.data.DataLoader,
    val_loader: torch.utils.data.DataLoader,
    num_classes: int,
    device: torch.device,
    resume_checkpoint: Optional[Path] = None,
    fold: Optional[int] = None,
) -> None:

    # 1. Initialize Model
    model = create_model(
        model_name=cfg.model_name,
        num_classes=num_classes,
        freeze_backbone=True,
        use_compile=cfg.use_torch_compile,
    ).to(device)

    print_model_summary(model)


 # 2. Loss & Optimizer
    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        model.parameters(),
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
    )

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer=optimizer,
        mode="min",
        factor=0.5,
        patience=3,
    )

    scaler = torch.cuda.amp.GradScaler(
        enabled=cfg.use_amp and device.type == "cuda"
    )

    early_stopping = EarlyStopping(
        patience=cfg.early_stopping_patience
    )

    # Tensorboard writer
    log_subfolder = f"fold_{fold}" if fold else "standard"
    writer = SummaryWriter(log_dir=str(cfg.logs_dir / "tensorboard" / log_subfolder))

    # Log sample batch to TensorBoard
    sample_images, _ = next(iter(train_loader))
    writer.add_images("Train_Sample_Images", sample_images[:8], 0)

    # Resume Checkpoint
    start_epoch = 1
    best_val_loss = float("inf")
    if resume_checkpoint and resume_checkpoint.exists():
        logger.info(f"Resuming training from checkpoint: '{resume_checkpoint}'")
        checkpoint = torch.load(resume_checkpoint, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = checkpoint["epoch"] + 1
        best_val_loss = checkpoint.get("best_val_loss", float("inf"))

    history: Dict[str, list] = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
        "lr": [],
    }

    timer = Timer(total_epochs=cfg.epochs)

    logger.info("Starting model training loop...")

    for epoch in range(start_epoch, cfg.epochs + 1):
        timer.start_epoch()

        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, scaler, device, cfg.use_amp
        )
        val_loss, val_acc = validate_epoch(model, val_loader, criterion, device)

        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]["lr"]

        timing_stats = timer.end_epoch(epoch, len(train_loader.dataset))

        # Log history
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        history["lr"].append(current_lr)

        # TensorBoard metrics logging
        writer.add_scalar("Loss/Train", train_loss, epoch)
        writer.add_scalar("Loss/Val", val_loss, epoch)
        writer.add_scalar("Accuracy/Train", train_acc, epoch)
        writer.add_scalar("Accuracy/Val", val_acc, epoch)
        writer.add_scalar("LearningRate", current_lr, epoch)

        logger.info(
            f"Epoch [{epoch:02d}/{cfg.epochs:02d}] - "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}% | "
            f"Throughput: {timing_stats['images_per_sec']:.1f} img/s | "
            f"ETA: {timing_stats['eta_sec']/60:.1f} min"
        )

        # Checkpoint Best Model
        is_best = early_stopping(val_loss)
        raw_model = getattr(model, "_orig_mod", model)

        checkpoint_state = {
            "epoch": epoch,
            "model_state_dict": raw_model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_loss": val_loss,
            "val_acc": val_acc,
            "best_val_loss": early_stopping.best_loss,
        }

        # Save Last Model
        torch.save(checkpoint_state, cfg.models_dir / "last_model.pth")

        if is_best:
            best_model_path = cfg.models_dir / "best_model.pth"
            torch.save(checkpoint_state, best_model_path)
            logger.info(f"--> Saved new BEST model checkpoint to '{best_model_path}' (Val Loss: {val_loss:.4f})")

        if early_stopping.early_stop:
            logger.info(f"Early stopping triggered after {epoch} epochs.")
            break

    writer.close()

    # Save artifacts
    save_training_history(history, cfg.logs_dir)
    plot_training_curves(history, cfg.plots_dir)
    logger.info("Training complete!")


if __name__ == "__main__":
    train_model()

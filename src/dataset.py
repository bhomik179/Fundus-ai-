"""
Dataset Management Module for FundusAI.
Handles corrupted image verification, class mapping export, dataset splitting,
WeightedRandomSampler creation for class imbalance, and StratifiedKFold integration.
"""

import json
import logging
from pathlib import Path
from typing import Tuple, List, Dict, Any, Optional
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler, Subset
from torchvision.datasets import ImageFolder
from PIL import Image
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold

from src.config import config, Config
from src.augmentations import get_train_transforms, get_val_transforms

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def verify_and_clean_dataset(dataset_path: Path) -> Tuple[int, int]:
    """Scans dataset directory for corrupted or unreadable image files.

    Args:
        dataset_path: Root folder containing subdirectories of images.

    Returns:
        Tuple of (valid_image_count, corrupted_image_count).
    """
    valid_count = 0
    corrupted_count = 0
    valid_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

    if not dataset_path.exists():
        logger.warning(f"Dataset directory '{dataset_path}' does not exist yet.")
        return 0, 0

    image_files = [p for p in dataset_path.glob("**/*") if p.suffix.lower() in valid_extensions]
    logger.info(f"Verifying {len(image_files)} image files in '{dataset_path}'...")

    for img_path in image_files:
        try:
            with Image.open(img_path) as img:
                img.verify()
            valid_count += 1
        except Exception as e:
            logger.error(f"Corrupted image detected and skipped: {img_path} ({e})")
            corrupted_count += 1

    logger.info(f"Dataset Verification Complete: {valid_count} Valid, {corrupted_count} Corrupted.")
    return valid_count, corrupted_count


class TransformedSubset(Dataset):
    """Wrapper class to apply custom transforms to a subset of PyTorch Dataset."""

    def __init__(self, subset: Subset, transform=None):
        self.subset = subset
        self.transform = transform

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        x, y = self.subset[index]
        if self.transform is not None:
            x = self.transform(x)
        return x, y

    def __len__(self) -> int:
        return len(self.subset)


def save_dataset_metadata(
    class_to_idx: Dict[str, int],
    models_dir: Path = config.models_dir,
    cfg: Config = config,
) -> None:
    """Saves class_names.json and preprocessing.json to the models output directory.

    Args:
        class_to_idx: Dictionary mapping class folder name to index.
        models_dir: Destination path for metadata JSONs.
        cfg: Configuration instance.
    """
    models_dir.mkdir(parents=True, exist_ok=True)

    # 1. Save Class Names Mapping
    idx_to_class = {str(idx): cls_name for cls_name, idx in class_to_idx.items()}
    class_names_path = models_dir / "class_names.json"
    with open(class_names_path, "w", encoding="utf-8") as f:
        json.dump(idx_to_class, f, indent=4)
    logger.info(f"Saved class mapping to '{class_names_path}' ({len(idx_to_class)} classes)")

    # 2. Save Preprocessing Metadata
    preprocessing_meta = {
        "model_name": cfg.model_name,
        "image_size": cfg.image_size,
        "imagenet_mean": cfg.imagenet_mean,
        "imagenet_std": cfg.imagenet_std,
        "num_classes": len(class_to_idx),
    }
    preprocessing_path = models_dir / "preprocessing.json"
    with open(preprocessing_path, "w", encoding="utf-8") as f:
        json.dump(preprocessing_meta, f, indent=4)
    logger.info(f"Saved preprocessing metadata to '{preprocessing_path}'")


def create_weighted_sampler(targets: List[int]) -> WeightedRandomSampler:
    """Creates a WeightedRandomSampler based on inverse class frequencies to handle imbalanced datasets.

    Args:
        targets: List of integer class targets for each sample.

    Returns:
        WeightedRandomSampler instance.
    """
    class_counts = np.bincount(targets)
    class_weights = 1.0 / np.maximum(class_counts, 1)
    sample_weights = [class_weights[t] for t in targets]
    sampler = WeightedRandomSampler(
        weights=torch.tensor(sample_weights, dtype=torch.float),
        num_samples=len(sample_weights),
        replacement=True,
    )
    return sampler


def get_dataloaders(
    dataset_path: Path = config.dataset_dir,
    batch_size: int = config.batch_size,
    num_workers: int = config.num_workers,
    seed: int = config.seed,
    use_weighted_sampler: bool = config.use_weighted_sampler,
) -> Tuple[DataLoader, DataLoader, DataLoader, Dict[str, int]]:
    """Loads dataset from folder, splits into Train/Val/Test (70/15/15), and creates DataLoaders.

    Args:
        dataset_path: Path to dataset folder containing subdirectories per class.
        batch_size: DataLoader mini-batch size.
        num_workers: Number of subprocess workers.
        seed: Random seed for reproducible splits.
        use_weighted_sampler: Whether to use WeightedRandomSampler for training.

    Returns:
        Tuple of (train_loader, val_loader, test_loader, class_to_idx).
    """
    if not dataset_path.exists() or not any(dataset_path.iterdir()):
        raise FileNotFoundError(
            f"Dataset folder '{dataset_path}' is empty or missing. "
            "Please place class subfolders inside dataset/ before training."
        )

    # 1. Clean dataset check
    verify_and_clean_dataset(dataset_path)

    # 2. Load Base ImageFolder without transforms initially
    base_dataset = ImageFolder(root=str(dataset_path))
    class_to_idx = base_dataset.class_to_idx
    targets = base_dataset.targets

    # Save class names & preprocessing metadata immediately
    save_dataset_metadata(class_to_idx)

    # 3. Stratified Split (70% Train, 15% Val, 15% Test)
    indices = list(range(len(base_dataset)))
    train_idx, test_val_idx, train_targets, test_val_targets = train_test_split(
        indices, targets, test_size=0.30, random_state=seed, stratify=targets
    )
    val_idx, test_idx, _, _ = train_test_split(
        test_val_idx, test_val_targets, test_size=0.50, random_state=seed, stratify=test_val_targets
    )

    logger.info(
        f"Dataset Split Summary: Total={len(base_dataset)} | "
        f"Train={len(train_idx)} (70%), Val={len(val_idx)} (15%), Test={len(test_idx)} (15%)"
    )

    # 4. Wrap with transforms
    train_subset = TransformedSubset(Subset(base_dataset, train_idx), transform=get_train_transforms())
    val_subset = TransformedSubset(Subset(base_dataset, val_idx), transform=get_val_transforms())
    test_subset = TransformedSubset(Subset(base_dataset, test_idx), transform=get_val_transforms())

    # 5. Sampler selection for training
    if use_weighted_sampler:
        sampler = create_weighted_sampler(train_targets)
        train_loader = DataLoader(
            train_subset, batch_size=batch_size, sampler=sampler, num_workers=num_workers, pin_memory=True
        )
        logger.info("Using WeightedRandomSampler for training data loader.")
    else:
        train_loader = DataLoader(
            train_subset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True
        )

    val_loader = DataLoader(
        val_subset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True
    )
    test_loader = DataLoader(
        test_subset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True
    )

    return train_loader, val_loader, test_loader, class_to_idx


def get_kfold_dataloaders(
    n_splits: int = 5,
    dataset_path: Path = config.dataset_dir,
    batch_size: int = config.batch_size,
    num_workers: int = config.num_workers,
    seed: int = config.seed,
):
    """Generator yielding (fold, train_loader, val_loader, class_to_idx) for K-Fold Cross Validation.

    Args:
        n_splits: Number of folds (default: 5).
        dataset_path: Path to dataset folder.
        batch_size: Batch size.
        num_workers: Workers count.
        seed: Random seed.
    """
    base_dataset = ImageFolder(root=str(dataset_path))
    class_to_idx = base_dataset.class_to_idx
    targets = np.array(base_dataset.targets)

    save_dataset_metadata(class_to_idx)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    for fold, (train_idx, val_idx) in enumerate(skf.split(np.zeros(len(targets)), targets)):
        train_targets = targets[train_idx]
        train_subset = TransformedSubset(Subset(base_dataset, train_idx), transform=get_train_transforms())
        val_subset = TransformedSubset(Subset(base_dataset, val_idx), transform=get_val_transforms())

        sampler = create_weighted_sampler(train_targets)
        train_loader = DataLoader(
            train_subset, batch_size=batch_size, sampler=sampler, num_workers=num_workers, pin_memory=True
        )
        val_loader = DataLoader(
            val_subset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True
        )

        yield fold + 1, train_loader, val_loader, class_to_idx

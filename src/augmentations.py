"""
Data Augmentations Module for Retinal Image Classification.
Constructs PyTorch torchvision transformation pipelines for training and validation/testing.
"""

from typing import Tuple, List
import torchvision.transforms as T
from src.config import config


def get_train_transforms(
    image_size: Tuple[int, int] = config.image_size,
    mean: List[float] = config.imagenet_mean,
    std: List[float] = config.imagenet_std,
) -> T.Compose:
    """Returns data augmentation pipeline for model training.

    Args:
        image_size: Target (height, width) for image resize.
        mean: Normalization mean values per channel.
        std: Normalization std values per channel.

    Returns:
        torchvision Compose transform.
    """
    return T.Compose(
        [
            T.Resize(image_size),
            T.RandomHorizontalFlip(p=0.5),
            T.RandomRotation(degrees=15),
            T.RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.95, 1.05)),
            T.RandomResizedCrop(image_size, scale=(0.85, 1.0)),
            T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
            T.RandomPerspective(distortion_scale=0.2, p=0.3),
            T.ToTensor(),
            T.Normalize(mean=mean, std=std),
        ]
    )


def get_val_transforms(
    image_size: Tuple[int, int] = config.image_size,
    mean: List[float] = config.imagenet_mean,
    std: List[float] = config.imagenet_std,
) -> T.Compose:
    """Returns evaluation pipeline (Resize and Normalization only).

    Args:
        image_size: Target (height, width) for image resize.
        mean: Normalization mean values per channel.
        std: Normalization std values per channel.

    Returns:
        torchvision Compose transform.
    """
    return T.Compose(
        [
            T.Resize(image_size),
            T.ToTensor(),
            T.Normalize(mean=mean, std=std),
        ]
    )

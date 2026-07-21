"""
Unit tests for Dataset loading, augmentations, and metadata generation.
"""

import tempfile
from pathlib import Path
from PIL import Image
import pytest
import torch

from src.augmentations import get_train_transforms, get_val_transforms
from src.dataset import verify_and_clean_dataset, save_dataset_metadata


def test_augmentation_shapes():
    """Verify transforms resize images to target (3, 224, 224)."""
    img = Image.new("RGB", (500, 400), color="red")
    train_tf = get_train_transforms((224, 224))
    val_tf = get_val_transforms((224, 224))

    train_tensor = train_tf(img)
    val_tensor = val_tf(img)

    assert train_tensor.shape == (3, 224, 224)
    assert val_tensor.shape == (3, 224, 224)


def test_corruption_detector():
    """Verify corrupt images are detected and flagged."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        cls_dir = tmp_path / "Normal"
        cls_dir.mkdir()

        # Valid image
        valid_img = Image.new("RGB", (100, 100))
        valid_img.save(cls_dir / "valid.jpg")

        # Corrupt file
        corrupt_file = cls_dir / "corrupt.jpg"
        with open(corrupt_file, "w") as f:
            f.write("NOT_AN_IMAGE_DATA")

        valid_cnt, corrupt_cnt = verify_and_clean_dataset(tmp_path)
        assert valid_cnt == 1
        assert corrupt_cnt == 1


def test_metadata_saving():
    """Verify class_names.json and preprocessing.json generation."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_models_dir = Path(tmpdir)
        class_to_idx = {"Normal": 0, "DR2": 1, "Glaucoma": 2}

        save_dataset_metadata(class_to_idx, models_dir=tmp_models_dir)

        assert (tmp_models_dir / "class_names.json").exists()
        assert (tmp_models_dir / "preprocessing.json").exists()

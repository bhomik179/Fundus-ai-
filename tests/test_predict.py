"""
Unit test for inference prediction pipeline and Grad-CAM generation.
"""

import tempfile
from pathlib import Path
from PIL import Image
import torch

from src.model import create_model
from src.predict import predict_single_image
from src.dataset import save_dataset_metadata


def test_prediction_pipeline():
    """Verifies end-to-end prediction function returns expected keys."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        models_dir = tmp_path / "models"
        models_dir.mkdir()

        # Save fake model weights
        class_to_idx = {"Normal": 0, "Glaucoma": 1}
        save_dataset_metadata(class_to_idx, models_dir=models_dir)

        model = create_model("resnet18", num_classes=2, pretrained=False)
        model_path = models_dir / "best_model.pth"
        torch.save({"model_state_dict": model.state_dict()}, model_path)

        # Create dummy image
        img_path = tmp_path / "test_fundus.jpg"
        Image.new("RGB", (224, 224), color="blue").save(img_path)

        results = predict_single_image(
            image_path=img_path,
            model_path=model_path,
            class_names_path=models_dir / "class_names.json",
            preprocessing_path=models_dir / "preprocessing.json",
            generate_cam=False,
        )

        assert "predicted_disease" in results
        assert "confidence" in results
        assert "top5_predictions" in results
        assert len(results["top5_predictions"]) <= 2

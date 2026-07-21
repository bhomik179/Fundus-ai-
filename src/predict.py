"""
Inference CLI Engine for FundusAI.
Predicts retinal disease from a single image file, outputs Top-5 confidence scores,
and saves visual output figure.
"""

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple
import torch
import torch.nn.functional as F
from PIL import Image
import matplotlib.pyplot as plt

from src.config import config, Config
from src.augmentations import get_val_transforms
from src.model import create_model
from src.gradcam import generate_and_save_gradcam

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def predict_single_image(
    image_path: Path,
    model_path: Path = config.models_dir / "best_model.pth",
    class_names_path: Path = config.models_dir / "class_names.json",
    preprocessing_path: Path = config.models_dir / "preprocessing.json",
    generate_cam: bool = True,
) -> Dict[str, Any]:
    """Runs inference on a single retinal fundus image.

    Args:
        image_path: Path to target image file.
        model_path: Path to trained PyTorch weights (.pth).
        class_names_path: Path to class_names.json.
        preprocessing_path: Path to preprocessing.json.
        generate_cam: Whether to generate Grad-CAM visualization.

    Returns:
        Dictionary with predicted class, confidence, top 5 predictions, and output plot path.
    """
    if not image_path.exists():
        raise FileNotFoundError(f"Target image file '{image_path}' not found.")

    if not model_path.exists():
        raise FileNotFoundError(f"Model file '{model_path}' not found.")

    # 1. Load Class Names Mapping
    if class_names_path.exists():
        with open(class_names_path, "r", encoding="utf-8") as f:
            class_names: Dict[str, str] = json.load(f)
    else:
        logger.warning(f"'{class_names_path}' missing. Using numeric class indices.")
        class_names = {str(i): f"Class_{i}" for i in range(39)}

    num_classes = len(class_names)

    # 2. Load Preprocessing Config
    if preprocessing_path.exists():
        with open(preprocessing_path, "r", encoding="utf-8") as f:
            prep_meta = json.load(f)
            model_name = prep_meta.get("model_name", config.model_name)
    else:
        model_name = config.model_name

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 3. Load Model
    model = create_model(model_name=model_name, num_classes=num_classes).to(device)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # 4. Image Preprocessing
    raw_img = Image.open(image_path).convert("RGB")
    transform = get_val_transforms(image_size=config.image_size)
    input_tensor = transform(raw_img).unsqueeze(0).to(device)

    # 5. Prediction Pass
    with torch.no_grad():
        logits = model(input_tensor)
        probabilities = F.softmax(logits, dim=1)[0]

    top5_probs, top5_indices = torch.topk(probabilities, k=min(5, num_classes))

    top_class_idx = int(top5_indices[0].item())
    top_confidence = float(top5_probs[0].item()) * 100.0
    top_disease = class_names.get(str(top_class_idx), f"Class {top_class_idx}")

    top5_results = []
    for prob, idx in zip(top5_probs, top5_indices):
        c_idx = int(idx.item())
        top5_results.append(
            {
                "class_index": c_idx,
                "disease": class_names.get(str(c_idx), f"Class {c_idx}"),
                "confidence": round(float(prob.item()) * 100.0, 2),
            }
        )

    logger.info(f"\n--- PREDICTION RESULT ---")
    logger.info(f"Target Image      : {image_path.name}")
    logger.info(f"Predicted Disease : {top_disease}")
    logger.info(f"Confidence        : {top_confidence:.2f}%")
    logger.info("Top-5 Predictions:")
    for item in top5_results:
        logger.info(f"  - {item['disease']}: {item['confidence']}%")

    # 6. Grad-CAM Visualization
    gradcam_output_path = None
    if generate_cam:
        cam_save_path = config.plots_dir / f"gradcam_{image_path.stem}.png"
        generate_and_save_gradcam(
            model=model,
            model_name=model_name,
            input_tensor=input_tensor,
            original_pil_image=raw_img,
            class_names=class_names,
            save_path=cam_save_path,
        )
        gradcam_output_path = cam_save_path

    return {
        "predicted_disease": top_disease,
        "confidence": round(top_confidence, 2),
        "top5_predictions": top5_results,
        "gradcam_plot": str(gradcam_output_path) if gradcam_output_path else None,
    }


def main():
    parser = argparse.ArgumentParser(description="FundusAI Retinal Disease Predictor CLI")
    parser.add_argument("--image", type=str, required=True, help="Path to input fundus image")
    parser.add_argument("--model", type=str, default="models/best_model.pth", help="Path to trained model weights")
    args = parser.parse_args()

    predict_single_image(
    image_path=Path(args.image),
    model_path=Path(args.model),
    generate_cam=False,
)


if __name__ == "__main__":
    main()

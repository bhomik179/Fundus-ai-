"""
Cached Inference & Image Quality Verification Service.
Handles model loading via @st.cache_resource, quality checks, latency timers, and graceful Grad-CAM execution.
"""

import json
import time
import logging
from pathlib import Path
from typing import Dict, Any, Tuple, Optional, List
import torch
import torch.nn.functional as F
from PIL import Image
import numpy as np
import cv2
import streamlit as st

from src.config import config
from src.augmentations import get_val_transforms
from src.model import create_model, get_target_layer
from src.gradcam import GradCAM, overlay_heatmap_on_image

logger = logging.getLogger(__name__)


@st.cache_resource
def load_cached_model() -> Tuple[Optional[torch.nn.Module], Dict[str, str], Dict[str, Any], torch.device]:
    """Loads trained model weights and class mappings once into Streamlit resource cache.

    Returns:
        Tuple of (model, class_names, prep_meta, device).
    """
    models_dir = config.models_dir
    model_path = models_dir / "best_model.pth"
    class_names_path = models_dir / "class_names.json"
    preprocessing_path = models_dir / "preprocessing.json"

    # 1. Load Class Names Mapping
    if class_names_path.exists():
        with open(class_names_path, "r", encoding="utf-8") as f:
            class_names: Dict[str, str] = json.load(f)
    else:
        class_names = {str(i): f"Class_{i}" for i in range(39)}

    # 2. Load Preprocessing Config
    if preprocessing_path.exists():
        with open(preprocessing_path, "r", encoding="utf-8") as f:
            prep_meta = json.load(f)
    else:
        prep_meta = {"model_name": config.model_name, "image_size": [224, 224]}

    model_name = prep_meta.get("model_name", config.model_name)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not model_path.exists():
        logger.warning(f"Model file '{model_path}' missing. Cannot load cached model.")
        return None, class_names, prep_meta, device

    logger.info(f"Loading cached model '{model_name}' on device '{device}'...")
    model = create_model(model_name=model_name, num_classes=len(class_names)).to(device)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model, class_names, prep_meta, device


def check_image_quality(pil_img: Image.Image) -> List[str]:
    """Inspects image dimensions, contrast, and blurriness for diagnostic quality.

    Args:
        pil_img: PIL Image object.

    Returns:
        List of warning text messages. Empty if image quality is fine.
    """
    warnings = []
    w, h = pil_img.size

    # 1. Resolution Check
    if w < 224 or h < 224:
        warnings.append(f"Low image resolution ({w}x{h}). Recommended minimum is 224x224 pixels.")

    # 2. Blur / Contrast Check
    img_np = np.array(pil_img.convert("L"))
    laplacian_var = cv2.Laplacian(img_np, cv2.CV_64F).var()
    if laplacian_var < 50.0:
        warnings.append(f"Image may be blurry (Laplacian variance: {laplacian_var:.1f}). Focus quality is low.")

    # 3. Dynamic Range Check
    if img_np.std() < 15.0:
        warnings.append("Low contrast image detected. Retinal features may be washed out.")

    return warnings


def run_inference(
    pil_img: Image.Image,
    method: str = "gradcam",
    blend_alpha: float = 0.5,
) -> Dict[str, Any]:
    """Executes single-image inference using the cached PyTorch model.

    Args:
        pil_img: Input PIL Image.
        method: Grad-CAM algorithm ('gradcam' or 'gradcam++').
        blend_alpha: Overlay blending ratio.

    Returns:
        Dictionary containing prediction results, latency (ms), top 5 breakdown, and Grad-CAM overlay.
    """
    model, class_names, prep_meta, device = load_cached_model()

    if model is None:
        return {
            "error": "Model weights file (models/best_model.pth) is missing. Please train the model first.",
            "predicted_disease": "Error: Model Weights Missing",
            "confidence": 0.0,
            "latency_ms": 0.0,
            "top5_predictions": [],
            "gradcam_overlay": None,
            "gradcam_available": False,
        }

    quality_warnings = check_image_quality(pil_img)

    # Transform
    transform = get_val_transforms(image_size=config.image_size)
    input_tensor = transform(pil_img).unsqueeze(0).to(device)

    # Measure inference latency
    start_time = time.perf_counter()

    with torch.no_grad():
        logits = model(input_tensor)
        probs = F.softmax(logits, dim=1)[0]

    if device.type == "cuda":
        torch.cuda.synchronize()

    latency_ms = (time.perf_counter() - start_time) * 1000.0

    # Top-5 Predictions
    top5_probs, top5_indices = torch.topk(probs, k=min(5, len(class_names)))
    top_idx = int(top5_indices[0].item())
    top_confidence = float(top5_probs[0].item()) * 100.0
    top_disease = class_names.get(str(top_idx), f"Class {top_idx}")

    top5_list = []
    for p, idx in zip(top5_probs, top5_indices):
        c_idx = int(idx.item())
        top5_list.append(
            {
                "class_index": c_idx,
                "disease": class_names.get(str(c_idx), f"Class {c_idx}"),
                "confidence": round(float(p.item()) * 100.0, 2),
            }
        )

    # Grad-CAM Execution with non-fatal Fallback
    gradcam_overlay = None
    gradcam_heatmap = None
    gradcam_available = False

    try:
        model_name = prep_meta.get("model_name", config.model_name)
        target_layer = get_target_layer(model, model_name)
        cam = GradCAM(model, target_layer)
        heatmap, _, _ = cam.generate_heatmap(input_tensor, class_idx=top_idx, method=method)
        gradcam_overlay = overlay_heatmap_on_image(pil_img, heatmap, alpha=blend_alpha)
        gradcam_heatmap = heatmap
        gradcam_available = True
    except Exception as e:
        logger.warning(f"Grad-CAM generation failed gracefully: {e}")
        gradcam_available = False

    return {
        "predicted_disease": top_disease,
        "confidence": round(top_confidence, 2),
        "latency_ms": round(latency_ms, 1),
        "top5_predictions": top5_list,
        "gradcam_overlay": gradcam_overlay,
        "gradcam_heatmap": gradcam_heatmap,
        "gradcam_available": gradcam_available,
        "quality_warnings": quality_warnings,
        "error": None,
    }

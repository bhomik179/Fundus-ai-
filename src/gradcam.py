"""
Grad-CAM and Grad-CAM++ Visual Explainability Module for Medical Images.
Generates gradient-weighted class activation heatmaps overlaying retinal fundus images.
"""

import logging
from pathlib import Path
from typing import Tuple, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
from PIL import Image
import matplotlib.pyplot as plt

from src.model import get_target_layer
from src.config import config

logger = logging.getLogger(__name__)


class GradCAM:
    """Grad-CAM visual explanation generator for PyTorch convolutional models."""

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        """
        Args:
            model: PyTorch model.
            target_layer: Convolutional target layer.
        """
        self.model = model.eval()
        self.target_layer = target_layer

        self.gradients = None
        self.activations = None

        # Register forward and backward hooks
        self.target_layer.register_forward_hook(self._forward_hook)
        self.target_layer.register_full_backward_hook(self._backward_hook)

    def _forward_hook(self, module, input, output):
        self.activations = output

    def _backward_hook(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def generate_heatmap(
        self, input_tensor: torch.Tensor, class_idx: Optional[int] = None, method: str = "gradcam"
    ) -> Tuple[np.ndarray, int, float]:
        """Computes activation heatmap for a target class.

        Args:
            input_tensor: Single preprocessed image tensor (1, 3, H, W).
            class_idx: Target class index. If None, uses top predicted class.
            method: 'gradcam' or 'gradcam++'.

        Returns:
            Tuple of (heatmap_np, predicted_class_idx, confidence_score).
        """
        self.model.zero_grad()
        output = self.model(input_tensor)
        probs = F.softmax(output, dim=1)

        if class_idx is None:
            class_idx = int(torch.argmax(probs, dim=1).item())

        score = output[0, class_idx]
        confidence = float(probs[0, class_idx].item()) * 100.0

        # Backward pass to get gradients
        score.backward(retain_graph=True)

        gradients = self.gradients[0].cpu().data.numpy()  # (C, H, W)
        activations = self.activations[0].cpu().data.numpy()  # (C, H, W)

        if method == "gradcam++":
            # Grad-CAM++ weighting calculation
            g2 = gradients ** 2
            g3 = gradients ** 3
            spatial_sum = np.sum(activations, axis=(1, 2), keepdims=True)
            alpha_num = g2
            alpha_denom = 2 * g2 + spatial_sum * g3
            alpha_denom = np.where(alpha_denom != 0.0, alpha_denom, 1e-10)
            alpha = alpha_num / alpha_denom
            weights = np.maximum(gradients, 0)
            weights = np.sum(alpha * weights, axis=(1, 2))
        else:
            # Standard Grad-CAM weighting (Global Average Pooling of gradients)
            weights = np.mean(gradients, axis=(1, 2))

        # Weighted combination of activation maps
        cam = np.zeros(activations.shape[1:], dtype=np.float32)
        for i, w in enumerate(weights):
            cam += w * activations[i]

        # Apply ReLU to retain positive influence
        cam = np.maximum(cam, 0)

        # Normalize between 0 and 1
        if np.max(cam) > 0:
            cam = cam / np.max(cam)

        return cam, class_idx, confidence


def overlay_heatmap_on_image(
    original_pil_image: Image.Image,
    heatmap: np.ndarray,
    alpha: float = 0.5,
    colormap: int = cv2.COLORMAP_JET,
) -> np.ndarray:
    """Overlays Grad-CAM heatmap onto the original RGB image.

    Args:
        original_pil_image: PIL RGB image.
        heatmap: 2D numpy array heatmap normalized [0, 1].
        alpha: Heatmap blend ratio.
        colormap: OpenCV colormap constant.

    Returns:
        RGB numpy image with overlay.
    """
    img_rgb = np.array(original_pil_image.convert("RGB"))
    h, w, _ = img_rgb.shape

    # Resize heatmap to match image dimensions
    heatmap_resized = cv2.resize(heatmap, (w, h))

    # Convert to 8-bit unsigned integer
    heatmap_uint8 = np.uint8(255 * heatmap_resized)

    # Apply colormap
    heatmap_color = cv2.applyColorMap(heatmap_uint8, colormap)
    heatmap_color_rgb = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

    # Blend original image and heatmap overlay
    overlay = cv2.addWeighted(img_rgb, 1.0 - alpha, heatmap_color_rgb, alpha, 0)
    return overlay


def generate_and_save_gradcam(
    model: nn.Module,
    model_name: str,
    input_tensor: torch.Tensor,
    original_pil_image: Image.Image,
    class_names: Dict[str, str],
    save_path: Optional[Path] = None,
    method: str = "gradcam",
) -> np.ndarray:
    """End-to-end wrapper to generate and optionally save Grad-CAM visualization figure.

    Args:
        model: PyTorch model.
        model_name: Architecture name.
        input_tensor: Preprocessed tensor (1, 3, H, W).
        original_pil_image: PIL image.
        class_names: Class index mapping.
        save_path: Output file path.
        method: 'gradcam' or 'gradcam++'.

    Returns:
        Overlay RGB numpy array.
    """
    target_layer = get_target_layer(model, model_name)
    cam = GradCAM(model, target_layer)

    heatmap, pred_idx, confidence = cam.generate_heatmap(input_tensor, method=method)
    pred_label = class_names.get(str(pred_idx), f"Class {pred_idx}")

    overlay = overlay_heatmap_on_image(original_pil_image, heatmap)

    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        axes[0].imshow(original_pil_image)
        axes[0].set_title("Original Fundus Image", fontsize=12)
        axes[0].axis("off")

        axes[1].imshow(heatmap, cmap="jet")
        axes[1].set_title(f"Grad-CAM Heatmap ({method.upper()})", fontsize=12)
        axes[1].axis("off")

        axes[2].imshow(overlay)
        axes[2].set_title(f"Pred: {pred_label}\n({confidence:.1f}% Conf)", fontsize=12, fontweight="bold")
        axes[2].axis("off")

        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        plt.close()
        logger.info(f"Saved Grad-CAM visualization to '{save_path}'")

    return overlay

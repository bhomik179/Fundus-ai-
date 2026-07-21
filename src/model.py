"""
Model Architecture Factory for FundusAI.
Supports EfficientNet-B0, ResNet18, ResNet50, DenseNet121, and MobileNetV3.
Includes head replacement, backbone freezing, PyTorch 2.x compilation, and model summary printing.
"""

import logging
from typing import Tuple, Optional
import torch
import torch.nn as nn
import torchvision.models as models

try:
    from torchinfo import summary
    HAS_TORCHINFO = True
except ImportError:
    HAS_TORCHINFO = False

from src.config import config

logger = logging.getLogger(__name__)


def create_model(
    model_name: str = config.model_name,
    num_classes: int = 39,
    freeze_backbone: bool = True,
    pretrained: bool = True,
    use_compile: bool = config.use_torch_compile,
) -> nn.Module:
    """Factory function to build neural network architecture with transfer learning.

    Args:
        model_name: Backbone architecture name.
        num_classes: Output class count.
        freeze_backbone: If True, freezes feature extraction layers initially.
        pretrained: If True, loads ImageNet pretrained weights.
        use_compile: If True and PyTorch 2.0+, wraps model in torch.compile().

    Returns:
        torch.nn.Module instance.
    """
    model_name_lower = model_name.lower().replace("-", "_")

    weights = "DEFAULT" if pretrained else None

    logger.info(f"Initializing architecture: '{model_name}' (Pretrained={pretrained}, Classes={num_classes})")

    if model_name_lower == "efficientnet_b0":
        model = models.efficientnet_b0(weights=weights)
        in_features = model.classifier[1].in_features
        if freeze_backbone:
            for param in model.features.parameters():
                param.requires_grad = False
        model.classifier[1] = nn.Sequential(
            nn.Dropout(p=0.3, inplace=True),
            nn.Linear(in_features, num_classes)
        )

    elif model_name_lower == "resnet18":
        model = models.resnet18(weights=weights)
        in_features = model.fc.in_features
        if freeze_backbone:
            for param in model.parameters():
                param.requires_grad = False
        model.fc = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, num_classes)
        )

    elif model_name_lower == "resnet50":
        model = models.resnet50(weights=weights)
        in_features = model.fc.in_features
        if freeze_backbone:
            for param in model.parameters():
                param.requires_grad = False
        model.fc = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, num_classes)
        )

    elif model_name_lower == "densenet121":
        model = models.densenet121(weights=weights)
        in_features = model.classifier.in_features
        if freeze_backbone:
            for param in model.features.parameters():
                param.requires_grad = False
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, num_classes)
        )

    elif model_name_lower in ["mobilenetv3", "mobilenet_v3", "mobilenet_v3_small"]:
        model = models.mobilenet_v3_small(weights=weights)
        in_features = model.classifier[3].in_features
        if freeze_backbone:
            for param in model.features.parameters():
                param.requires_grad = False
        model.classifier[3] = nn.Linear(in_features, num_classes)

    else:
        raise ValueError(
            f"Unsupported model architecture '{model_name}'. "
            "Supported models: efficientnet_b0, resnet18, resnet50, densenet121, mobilenetv3."
        )

    # PyTorch 2.x torch.compile Support
    if use_compile and hasattr(torch, "compile"):
        logger.info("Enabling PyTorch 2.x torch.compile(model) acceleration...")
        try:
            model = torch.compile(model)
        except Exception as e:
            logger.warning(f"Could not apply torch.compile(): {e}. Continuing with standard model.")

    return model


def get_target_layer(model: nn.Module, model_name: str) -> nn.Module:
    """Finds the last convolutional layer of a given model for Grad-CAM.

    Args:
        model: PyTorch model.
        model_name: Backbone architecture name.

    Returns:
        Target convolutional nn.Module layer.
    """
    # Handle compiled models
    raw_model = getattr(model, "_orig_mod", model)
    name = model_name.lower().replace("-", "_")

    if "efficientnet" in name:
        return raw_model.features[-1]
    elif "resnet" in name:
        return raw_model.layer4[-1]
    elif "densenet" in name:
        return raw_model.features.denseblock4
    elif "mobilenet" in name:
        return raw_model.features[-1]
    else:
        # Fallback to last Conv2d layer
        conv_layers = [m for m in raw_model.modules() if isinstance(m, nn.Conv2d)]
        if conv_layers:
            return conv_layers[-1]
        raise ValueError(f"Could not find target conv layer for Grad-CAM in model '{model_name}'.")


def print_model_summary(model: nn.Module, input_size: Tuple[int, int, int, int] = (1, 3, 224, 224)) -> None:
    """Prints network architecture summary and parameter count.

    Args:
        model: PyTorch module.
        input_size: Input shape tensor tuple (B, C, H, W).
    """
    raw_model = getattr(model, "_orig_mod", model)
    total_params = sum(p.numel() for p in raw_model.parameters())
    trainable_params = sum(p.numel() for p in raw_model.parameters() if p.requires_grad)

    logger.info(f"Model Parameters: Total={total_params:,} | Trainable={trainable_params:,}")

    if HAS_TORCHINFO:
        try:
            summary(raw_model, input_size=input_size)
        except Exception:
            pass

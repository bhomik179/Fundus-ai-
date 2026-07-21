"""
Unit tests for model architecture creation and forward pass tensor shapes.
"""

import pytest
import torch
from src.model import create_model, get_target_layer


@pytest.mark.parametrize("model_name", [
    "efficientnet_b0",
    "resnet18",
    "resnet50",
    "densenet121",
    "mobilenetv3"
])
def test_model_forward_pass(model_name: str):
    """Verifies all supported models accept (1, 3, 224, 224) and output (1, 39)."""
    num_classes = 39
    model = create_model(model_name=model_name, num_classes=num_classes, pretrained=False)
    model.eval()

    dummy_input = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        output = model(dummy_input)

    assert output.shape == (1, num_classes)


@pytest.mark.parametrize("model_name", [
    "efficientnet_b0",
    "resnet18",
    "resnet50",
    "densenet121",
    "mobilenetv3"
])
def test_target_layer_extraction(model_name: str):
    """Verifies target conv layer for Grad-CAM can be identified for all models."""
    model = create_model(model_name=model_name, num_classes=10, pretrained=False)
    layer = get_target_layer(model, model_name)
    assert layer is not None

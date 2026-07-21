"""
ONNX Export Module for FundusAI.
Exports trained PyTorch model weights to ONNX format for cross-platform deployment.
"""

import json
import logging
from pathlib import Path
import torch

from src.config import config, Config
from src.model import create_model

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def export_to_onnx(
    model_path: Path = config.models_dir / "best_model.pth",
    onnx_path: Path = config.models_dir / "model.onnx",
    cfg: Config = config,
) -> Path:
    """Exports PyTorch model checkpoint to ONNX format.

    Args:
        model_path: Input PyTorch weights (.pth).
        onnx_path: Destination ONNX path (.onnx).
        cfg: Config instance.

    Returns:
        Path to exported ONNX file.
    """
    if not model_path.exists():
        raise FileNotFoundError(f"Weights file '{model_path}' missing. Cannot export.")

    # Load metadata
    class_names_path = cfg.models_dir / "class_names.json"
    if class_names_path.exists():
        with open(class_names_path, "r", encoding="utf-8") as f:
            class_names = json.load(f)
        num_classes = len(class_names)
    else:
        num_classes = 39

    device = torch.device("cpu")  # Export on CPU for maximum compatibility
    model = create_model(model_name=cfg.model_name, num_classes=num_classes).to(device)

    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    dummy_input = torch.randn(1, 3, cfg.image_size[0], cfg.image_size[1], device=device)

    onnx_path.parent.mkdir(parents=True, exist_ok=True)

    logger.info(f"Exporting '{cfg.model_name}' to ONNX format at '{onnx_path}'...")
    torch.onnx.export(
        model,
        dummy_input,
        str(onnx_path),
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=["input_image"],
        output_names=["class_probabilities"],
        dynamic_axes={"input_image": {0: "batch_size"}, "class_probabilities": {0: "batch_size"}},
    )

    logger.info(f"Successfully exported model to ONNX: '{onnx_path}'")
    return onnx_path


if __name__ == "__main__":
    export_to_onnx()

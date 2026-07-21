"""
TorchScript Export Module for FundusAI.
Exports trained PyTorch model to TorchScript JIT format.
"""

import json
import logging
from pathlib import Path
import torch

from src.config import config, Config
from src.model import create_model

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def export_to_torchscript(
    model_path: Path = config.models_dir / "best_model.pth",
    ts_path: Path = config.models_dir / "model.pt",
    cfg: Config = config,
) -> Path:
    """Traces and saves model as TorchScript JIT format.

    Args:
        model_path: Input PyTorch weights (.pth).
        ts_path: Output TorchScript path (.pt).
        cfg: Config instance.

    Returns:
        Path to exported file.
    """
    if not model_path.exists():
        raise FileNotFoundError(f"Weights file '{model_path}' missing. Cannot export.")

    class_names_path = cfg.models_dir / "class_names.json"
    if class_names_path.exists():
        with open(class_names_path, "r", encoding="utf-8") as f:
            class_names = json.load(f)
        num_classes = len(class_names)
    else:
        num_classes = 39

    device = torch.device("cpu")
    model = create_model(model_name=cfg.model_name, num_classes=num_classes).to(device)

    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    dummy_input = torch.randn(1, 3, cfg.image_size[0], cfg.image_size[1], device=device)

    logger.info(f"Tracing model for TorchScript JIT compilation...")
    traced_script_module = torch.jit.trace(model, dummy_input)

    ts_path.parent.mkdir(parents=True, exist_ok=True)
    traced_script_module.save(str(ts_path))

    logger.info(f"Successfully saved TorchScript model to '{ts_path}'")
    return ts_path


if __name__ == "__main__":
    export_to_torchscript()

"""
Centralized Configuration Module for FundusAI.
Loads settings from .env file and provides structured Path objects and hyperparameters.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple
from dotenv import load_dotenv

# Load environment variables from .env if present
load_dotenv()

# Root directory of the project
PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class Config:
    """Configuration class containing all workspace paths and hyperparameters."""

    # Project Directories
    root_dir: Path = PROJECT_ROOT
    dataset_dir: Path = field(
        default_factory=lambda: PROJECT_ROOT / os.getenv("DATASET_PATH", "dataset")
    )
    models_dir: Path = field(
        default_factory=lambda: PROJECT_ROOT / os.getenv("MODELS_PATH", "models")
    )
    outputs_dir: Path = field(
        default_factory=lambda: PROJECT_ROOT / os.getenv("OUTPUTS_PATH", "outputs")
    )

    # Subdirectories
    confusion_matrix_dir: Path = field(init=False)
    checkpoints_dir: Path = field(init=False)
    plots_dir: Path = field(init=False)
    logs_dir: Path = field(init=False)

    # Model Hyperparameters
    model_name: str = field(
        default_factory=lambda: os.getenv("MODEL_NAME", "efficientnet_b0").lower()
    )
    image_size: Tuple[int, int] = field(
        default_factory=lambda: (
            int(os.getenv("IMAGE_SIZE", 224)),
            int(os.getenv("IMAGE_SIZE", 224)),
        )
    )
    batch_size: int = field(
        default_factory=lambda: int(os.getenv("BATCH_SIZE", 16))
    )
    epochs: int = field(
        default_factory=lambda: int(os.getenv("EPOCHS", 25))
    )
    learning_rate: float = field(
        default_factory=lambda: float(os.getenv("LEARNING_RATE", 0.0001))
    )
    weight_decay: float = 1e-4
    num_workers: int = field(
        default_factory=lambda: int(os.getenv("NUM_WORKERS", 4))
    )
    seed: int = field(
        default_factory=lambda: int(os.getenv("SEED", 42))
    )

    # Dataset Split Ratios
    train_split: float = 0.70
    val_split: float = 0.15
    test_split: float = 0.15

    # Advanced Training Options
    use_weighted_sampler: bool = field(
        default_factory=lambda: os.getenv("USE_WEIGHTED_SAMPLER", "true").lower() == "true"
    )
    use_torch_compile: bool = field(
        default_factory=lambda: os.getenv("USE_TORCH_COMPILE", "false").lower() == "true"
    )
    use_amp: bool = field(
        default_factory=lambda: os.getenv("USE_AMP", "true").lower() == "true"
    )
    early_stopping_patience: int = field(
        default_factory=lambda: int(os.getenv("EARLY_STOPPING_PATIENCE", 7))
    )

    # ImageNet Normalization Parameters
    imagenet_mean: List[float] = field(
        default_factory=lambda: [0.485, 0.456, 0.406]
    )
    imagenet_std: List[float] = field(
        default_factory=lambda: [0.229, 0.224, 0.225]
    )

    # Experiment Tracker
    tracker: str = field(
        default_factory=lambda: os.getenv("TRACKER", "tensorboard").lower()
    )

    def __post_init__(self) -> None:
        """Initialize and create output directory structure."""
        self.confusion_matrix_dir = self.outputs_dir / "confusion_matrix"
        self.checkpoints_dir = self.outputs_dir / "checkpoints"
        self.plots_dir = self.outputs_dir / "plots"
        self.logs_dir = self.outputs_dir / "logs"

        # Ensure all required folders exist
        for directory in [
            self.dataset_dir,
            self.models_dir,
            self.outputs_dir,
            self.confusion_matrix_dir,
            self.checkpoints_dir,
            self.plots_dir,
            self.logs_dir,
        ]:
            directory.mkdir(parents=True, exist_ok=True)


# Global default configuration instance
config = Config()

"""
Unified CLI Entry Point for FundusAI Framework.
Supports commands: train, evaluate, predict, tune, export.
"""

import argparse
import logging
from pathlib import Path

from src.config import config
from src.train import train_model
from src.evaluate import evaluate_model
from src.predict import predict_single_image
from src.tune import run_optuna_study
from src.export_onnx import export_to_onnx
from src.export_torchscript import export_to_torchscript

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="FundusAI Master CLI Engine")
    parser.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=["train", "evaluate", "predict", "tune", "export"],
        help="Pipeline execution mode",
    )
    parser.add_argument("--image", type=str, help="Path to fundus image file for prediction")
    parser.add_argument("--model", type=str, help="Custom path to model weights .pth")
    parser.add_argument("--kfold", type=int, help="Optional number of folds for Stratified K-Fold training")
    parser.add_argument("--trials", type=int, default=10, help="Number of trials for Optuna tuning")

    args = parser.parse_args()

    if args.mode == "train":
        logger.info("Executing Mode: TRAIN")
        train_model(config, kfold=args.kfold)

    elif args.mode == "evaluate":
        logger.info("Executing Mode: EVALUATE")
        model_p = Path(args.model) if args.model else None
        evaluate_model(config, model_path=model_p)

    elif args.mode == "predict":
        if not args.image:
            logger.error("Error: --image argument required for prediction mode.")
            return
        logger.info(f"Executing Mode: PREDICT on '{args.image}'")
        model_p = Path(args.model) if args.model else config.models_dir / "best_model.pth"
        predict_single_image(image_path=Path(args.image), model_path=model_p)

    elif args.mode == "tune":
        logger.info(f"Executing Mode: HYPERPARAMETER TUNE ({args.trials} trials)")
        run_optuna_study(n_trials=args.trials)

    elif args.mode == "export":
        logger.info("Executing Mode: EXPORT (ONNX & TorchScript)")
        model_p = Path(args.model) if args.model else config.models_dir / "best_model.pth"
        export_to_onnx(model_path=model_p)
        export_to_torchscript(model_path=model_p)


if __name__ == "__main__":
    main()

"""Module containing CLI commands for weather classification."""

from pathlib import Path

import hydra
from omegaconf import DictConfig
from pytorch_lightning.callbacks import ModelCheckpoint

from weather_classification.inference.export import export_to_onnx
from weather_classification.inference.predictor import (
    ONNXPredictor,
    PyTorchPredictor,
    print_predictions,
    save_predictions,
)
from weather_classification.training.trainer import train_model

_CONFIG_DIR = str(Path(__file__).parent.parent / "configs")


@hydra.main(version_base=None, config_path=_CONFIG_DIR, config_name="config")
def train(cfg: DictConfig) -> None:
    """
    Train the weather classification model.

    Args:
        cfg: Hydra configuration
    """
    print("Starting training...")
    print(f"Configuration:\n{cfg}")

    trainer, _model = train_model(cfg)

    print("\nTraining completed!")

    best_model_path = None
    for callback in trainer.callbacks:  # type: ignore[attr-defined]
        if isinstance(callback, ModelCheckpoint):
            best_model_path = callback.best_model_path
            break

    if best_model_path:
        print(f"Best model checkpoint: {best_model_path}")
    else:
        print("No checkpoint callback found")


@hydra.main(version_base=None, config_path=_CONFIG_DIR, config_name="config")
def infer(_cfg: DictConfig) -> None:
    """
    Run inference on images.

    Args:
        _cfg: Hydra configuration (unused, kept for compatibility)
    """
    import sys

    image_path = None
    image_dir = None
    checkpoint = None
    onnx_model = None
    output_json = None

    args = sys.argv[1:]
    i = 0
    while i < len(args):
        if args[i].startswith("--image="):
            image_path = Path(args[i].split("=", 1)[1])
        elif args[i].startswith("--image-dir="):
            image_dir = Path(args[i].split("=", 1)[1])
        elif args[i].startswith("--checkpoint="):
            checkpoint = Path(args[i].split("=", 1)[1])
        elif args[i].startswith("--onnx-model="):
            onnx_model = Path(args[i].split("=", 1)[1])
        elif args[i].startswith("--output="):
            output_json = Path(args[i].split("=", 1)[1])
        i += 1

    if not image_path and not image_dir:
        print("Error: Please provide either --image=path or --image-dir=path")
        sys.exit(1)

    if not checkpoint and not onnx_model:
        print("Error: Please provide either --checkpoint=path or --onnx-model=path")
        sys.exit(1)

    image_paths = []
    if image_path:
        image_paths = [image_path]
    elif image_dir:
        for ext in ["*.jpg", "*.jpeg", "*.png"]:
            image_paths.extend(image_dir.glob(ext))
            image_paths.extend(image_dir.glob(ext.upper()))

    if not image_paths:
        print(f"Error: No images found in {image_dir}")
        sys.exit(1)

    if onnx_model:
        print(f"Using ONNX model: {onnx_model}")
        predictor = ONNXPredictor(onnx_model)
    elif checkpoint:
        print(f"Using PyTorch checkpoint: {checkpoint}")
        predictor = PyTorchPredictor(checkpoint)
    else:
        print("Error: No valid model path provided")
        sys.exit(1)

    print(f"Running inference on {len(image_paths)} images...")
    predictions = predictor.predict_batch(image_paths)

    print_predictions(predictions)

    if output_json:
        save_predictions(predictions, output_json)


@hydra.main(version_base=None, config_path=_CONFIG_DIR, config_name="config")
def prepare_production(cfg: DictConfig) -> None:
    """
    Prepare model for production deployment.

    Args:
        cfg: Hydra configuration
    """
    import sys

    checkpoint = None
    output_dir = None

    args = sys.argv[1:]
    i = 0
    while i < len(args):
        if args[i].startswith("--checkpoint="):
            checkpoint = Path(args[i].split("=", 1)[1])
        elif args[i].startswith("--output-dir="):
            output_dir = Path(args[i].split("=", 1)[1])
        i += 1

    if not checkpoint:
        # Try to find latest checkpoint
        checkpoint_dir = Path(cfg.paths.models_dir) / "checkpoints"
        if checkpoint_dir.exists():
            checkpoints = list(checkpoint_dir.glob("*.ckpt"))
            if checkpoints:
                checkpoint = max(checkpoints, key=lambda p: p.stat().st_mtime)
                print(f"Using latest checkpoint: {checkpoint}")

    if not checkpoint:
        print("Error: Please provide --checkpoint=path or train a model first")
        sys.exit(1)

    if not output_dir:
        output_dir = Path(cfg.paths.models_dir)

    onnx_path = output_dir / "weather_classifier.onnx"
    print(f"Exporting model to ONNX: {onnx_path}")
    export_to_onnx(checkpoint, onnx_path)

    print("\nProduction preparation complete!")
    print(f"ONNX model saved to: {onnx_path}")
    print("\nTo use the ONNX model for inference:")
    print(f"  weather-infer --image=path/to/image.jpg --onnx-model={onnx_path}")


if __name__ == "__main__":
    print("Please use the CLI commands: weather-train, weather-infer, weather-prepare")
    print("Run with: python -m weather_classification.commands [args]")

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
def infer(cfg: DictConfig) -> None:
    """
    Run inference on images.

    Args:
        cfg: Hydra configuration
    """
    # Support short-hand syntax (image=, checkpoint=) alongside full paths
    # Get image path
    image_path = cfg.inference.input.image or (
        cfg.get("image") if hasattr(cfg, "get") else getattr(cfg, "image", None)
    )
    image_dir_path = cfg.inference.input.image_dir or (
        cfg.get("image_dir") if hasattr(cfg, "get") else getattr(cfg, "image_dir", None)
    )

    # Get model path
    checkpoint_path = cfg.inference.model.checkpoint or (
        cfg.get("checkpoint")
        if hasattr(cfg, "get")
        else getattr(cfg, "checkpoint", None)
    )
    onnx_model_path = cfg.inference.model.onnx_model or (
        cfg.get("onnx_model")
        if hasattr(cfg, "get")
        else getattr(cfg, "onnx_model", None)
    )

    # Get output path
    output_json_path = cfg.inference.output.json_path or (
        cfg.get("output") if hasattr(cfg, "get") else getattr(cfg, "output", None)
    )

    # Validate input
    if not image_path and not image_dir_path:
        raise ValueError(
            "Please provide either image= or image_dir=\n"
            "Example: weather-infer image=path/to/image.jpg checkpoint=path/to/checkpoint.ckpt"
        )

    if not checkpoint_path and not onnx_model_path:
        raise ValueError(
            "Please provide either checkpoint= or onnx_model=\n"
            "Example: weather-infer image=path/to/image.jpg checkpoint=models/checkpoints/best.ckpt"
        )

    # Collect image paths
    image_paths = []
    if image_path:
        image_paths = [Path(image_path)]
    elif image_dir_path:
        image_dir = Path(image_dir_path)
        for ext in ["*.jpg", "*.jpeg", "*.png"]:
            image_paths.extend(image_dir.glob(ext))
            image_paths.extend(image_dir.glob(ext.upper()))

    if not image_paths:
        raise ValueError(f"No images found in {image_dir_path}")

    # Create predictor
    if onnx_model_path:
        print(f"Using ONNX model: {onnx_model_path}")
        predictor = ONNXPredictor(
            onnx_path=Path(onnx_model_path),
            image_size=cfg.inference.preprocessing.image_size,
            mean=cfg.inference.preprocessing.mean,
            std=cfg.inference.preprocessing.std,
            class_names=cfg.data.dataset.classes,
        )
    elif checkpoint_path:
        print(f"Using PyTorch checkpoint: {checkpoint_path}")
        predictor = PyTorchPredictor(
            checkpoint_path=Path(checkpoint_path),
            image_size=cfg.inference.preprocessing.image_size,
            mean=cfg.inference.preprocessing.mean,
            std=cfg.inference.preprocessing.std,
            class_names=cfg.data.dataset.classes,
        )
    else:
        raise ValueError("No valid model path provided")

    # Run inference
    print(f"Running inference on {len(image_paths)} images...")
    predictions = predictor.predict_batch(image_paths)

    # Print results
    if cfg.inference.output.print_results:
        print_predictions(predictions)

    # Save results
    if output_json_path:
        save_predictions(predictions, Path(output_json_path))


@hydra.main(version_base=None, config_path=_CONFIG_DIR, config_name="config")
def prepare_production(cfg: DictConfig) -> None:
    """
    Prepare model for production deployment by exporting to ONNX.

    Args:
        cfg: Hydra configuration
    """
    # Determine checkpoint path
    # Support both 'checkpoint=' and 'export.checkpoint=' syntax
    checkpoint = None
    if cfg.export.checkpoint:
        checkpoint = Path(cfg.export.checkpoint)
    elif hasattr(cfg, "checkpoint") and cfg.checkpoint:
        checkpoint = Path(cfg.checkpoint)
    else:
        # Try to find latest checkpoint
        checkpoint_dir = Path(cfg.paths.models_dir) / "checkpoints"
        if checkpoint_dir.exists():
            checkpoints = list(checkpoint_dir.glob("*.ckpt"))
            if checkpoints:
                checkpoint = max(checkpoints, key=lambda p: p.stat().st_mtime)
                print(f"Using latest checkpoint: {checkpoint}")

    if not checkpoint:
        raise ValueError(
            "Please provide checkpoint= or train a model first\n"
            "Example: weather-prepare checkpoint=models/checkpoints/best.ckpt"
        )

    # Determine output directory
    if cfg.export.output_dir:
        output_dir = Path(cfg.export.output_dir)
    else:
        output_dir = Path(cfg.paths.models_dir)

    # Export to ONNX
    onnx_path = output_dir / cfg.export.model_name
    print(f"Exporting model to ONNX: {onnx_path}")

    from omegaconf import OmegaConf

    # Convert OmegaConf to native Python types
    dynamic_axes = OmegaConf.to_container(cfg.export.onnx.dynamic_axes, resolve=True)

    export_to_onnx(
        checkpoint_path=checkpoint,
        onnx_path=onnx_path,
        input_shape=tuple(cfg.export.onnx.input_shape),
        opset_version=cfg.export.onnx.opset_version,
        do_constant_folding=cfg.export.onnx.do_constant_folding,
        input_names=list(cfg.export.input_names),
        output_names=list(cfg.export.output_names),
        dynamic_axes=dynamic_axes,
        verify=cfg.export.verify_onnx,
    )

    print("\nProduction preparation complete!")
    print(f"ONNX model saved to: {onnx_path}")
    print("\nTo use the ONNX model for inference:")
    print(f"  weather-infer image=path/to/image.jpg onnx_model={onnx_path}")


if __name__ == "__main__":
    print("Please use the CLI commands: weather-train, weather-infer, weather-prepare")
    print("Run with: python -m weather_classification.commands [args]")

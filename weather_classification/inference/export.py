"""Model export utilities."""

from pathlib import Path

from omegaconf import OmegaConf
import torch

from weather_classification.models.classifier import WeatherClassifier


def export_to_onnx(
    checkpoint_path: Path,
    onnx_path: Path,
    input_shape: tuple[int, int, int, int] = (1, 3, 224, 224),
    opset_version: int = 14,
    do_constant_folding: bool = True,
    input_names: list[str] | None = None,
    output_names: list[str] | None = None,
    dynamic_axes: dict | None = None,
    verify: bool = True,
) -> None:
    """
    Export PyTorch model to ONNX format.

    Args:
        checkpoint_path: Path to PyTorch checkpoint
        onnx_path: Path to save ONNX model
        input_shape: Input tensor shape (batch_size, channels, height, width)
        opset_version: ONNX opset version
        do_constant_folding: Enable constant folding optimization
        input_names: Names for input tensors
        output_names: Names for output tensors
        dynamic_axes: Dynamic axes configuration
        verify: Whether to verify the exported model
    """
    if input_names is None:
        input_names = ["input"]
    if output_names is None:
        output_names = ["output"]
    if dynamic_axes is None:
        dynamic_axes = {
            "input": {0: "batch_size"},
            "output": {0: "batch_size"},
        }
    checkpoint_path = Path(checkpoint_path)
    onnx_path = Path(onnx_path)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)

    # Load model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load checkpoint and extract hyperparameters
    checkpoint = torch.load(checkpoint_path, map_location=device)
    hparams = checkpoint.get("hyper_parameters", {})

    # Create minimal config from saved hyperparameters
    cfg = OmegaConf.create(
        {
            "model": {
                "backbone": hparams.get("backbone", "resnet18"),
                "num_classes": hparams.get("num_classes", 4),
                "pretrained": hparams.get("pretrained", True),
                "optimizer": {
                    "name": hparams.get("optimizer", "adam"),
                    "learning_rate": hparams.get("learning_rate", 0.001),
                    "weight_decay": hparams.get("weight_decay", 0.0001),
                },
                "scheduler": {
                    "name": hparams.get("scheduler", "step"),
                },
                "checkpoint": {},
            }
        }
    )

    # Load model from checkpoint with config
    model = WeatherClassifier.load_from_checkpoint(
        checkpoint_path,
        cfg=cfg,
        map_location=device,
    )
    model.eval()

    # Create dummy input
    dummy_input = torch.randn(*input_shape).to(device)

    # Export to ONNX
    torch.onnx.export(
        model,
        dummy_input,
        str(onnx_path),
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=do_constant_folding,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
    )

    print(f"Model exported to ONNX: {onnx_path}")

    # Verify ONNX model
    if verify:
        try:
            import onnx

            onnx_model = onnx.load(str(onnx_path))
            onnx.checker.check_model(onnx_model)
            print("ONNX model verified successfully!")
        except ImportError:
            print("Warning: onnx package not available, skipping verification")
        except Exception as e:
            print(f"Warning: ONNX model verification failed: {e}")

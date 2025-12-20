"""Inference utilities for weather classification."""

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image
import torch

from weather_classification.models.classifier import WeatherClassifier
from weather_classification.preprocessing.transforms import get_inference_transforms


class PyTorchPredictor:
    """Predictor using PyTorch checkpoint."""

    def __init__(
        self,
        checkpoint_path: Path,
        image_size: int = 224,
        mean: list[float] | None = None,
        std: list[float] | None = None,
        class_names: list[str] | None = None,
    ) -> None:
        """
        Initialize PyTorch predictor.

        Args:
            checkpoint_path: Path to model checkpoint
            image_size: Image size for preprocessing
            mean: Normalization mean values
            std: Normalization std values
            class_names: List of class names
        """
        self.checkpoint_path = Path(checkpoint_path)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.class_names = class_names or ["cloudy", "rain", "shine", "sunrise"]

        # Load model
        self.model = WeatherClassifier.load_from_checkpoint(
            self.checkpoint_path, map_location=self.device
        )
        self.model.eval()
        self.model.to(self.device)

        # Setup transforms
        self.transform = get_inference_transforms(
            image_size=image_size,
            mean=mean,
            std=std,
        )

    def predict(self, image_path: Path) -> dict:
        """
        Predict weather class for a single image.

        Args:
            image_path: Path to image

        Returns:
            Dictionary with prediction results
        """
        # Load and preprocess image
        image = Image.open(image_path).convert("RGB")
        image_tensor = self.transform(image).unsqueeze(0).to(self.device)

        # Predict
        with torch.no_grad():
            outputs = self.model(image_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)

        # Format results
        predicted_class = self.class_names[predicted.item()]
        all_probabilities = {
            class_name: float(prob)
            for class_name, prob in zip(
                self.class_names, probabilities[0].cpu().numpy()
            )
        }

        return {
            "image": str(image_path),
            "predicted_class": predicted_class,
            "confidence": float(confidence.item()),
            "all_probabilities": all_probabilities,
        }

    def predict_batch(self, image_paths: list[Path]) -> list[dict]:
        """
        Predict weather classes for multiple images.

        Args:
            image_paths: List of image paths

        Returns:
            List of prediction dictionaries
        """
        return [self.predict(img_path) for img_path in image_paths]


class ONNXPredictor:
    """Predictor using ONNX model."""

    def __init__(
        self,
        onnx_path: Path,
        image_size: int = 224,
        mean: list[float] | None = None,
        std: list[float] | None = None,
        class_names: list[str] | None = None,
    ) -> None:
        """
        Initialize ONNX predictor.

        Args:
            onnx_path: Path to ONNX model
            image_size: Image size for preprocessing
            mean: Normalization mean values
            std: Normalization std values
            class_names: List of class names
        """
        self.onnx_path = Path(onnx_path)
        self.class_names = class_names or ["cloudy", "rain", "shine", "sunrise"]

        # Create ONNX runtime session
        self.session = ort.InferenceSession(
            str(self.onnx_path), providers=["CPUExecutionProvider"]
        )

        # Get input name
        self.input_name = self.session.get_inputs()[0].name

        # Setup transforms
        self.transform = get_inference_transforms(
            image_size=image_size,
            mean=mean,
            std=std,
        )

    def predict(self, image_path: Path) -> dict:
        """
        Predict weather class for a single image.

        Args:
            image_path: Path to image

        Returns:
            Dictionary with prediction results
        """
        # Load and preprocess image
        image = Image.open(image_path).convert("RGB")
        image_tensor = self.transform(image).unsqueeze(0)

        # Convert to numpy
        image_numpy = image_tensor.cpu().numpy()

        # Run inference
        outputs = self.session.run(None, {self.input_name: image_numpy})[0]

        # Apply softmax
        exp_outputs = np.exp(outputs - np.max(outputs))
        probabilities = exp_outputs / exp_outputs.sum(axis=1, keepdims=True)

        # Get prediction
        predicted = int(np.argmax(probabilities, axis=1)[0])
        confidence = float(probabilities[0][predicted])

        # Format results
        predicted_class = self.class_names[predicted]
        all_probabilities = {
            class_name: float(prob)
            for class_name, prob in zip(self.class_names, probabilities[0])
        }

        return {
            "image": str(image_path),
            "predicted_class": predicted_class,
            "confidence": confidence,
            "all_probabilities": all_probabilities,
        }

    def predict_batch(self, image_paths: list[Path]) -> list[dict]:
        """
        Predict weather classes for multiple images.

        Args:
            image_paths: List of image paths

        Returns:
            List of prediction dictionaries
        """
        return [self.predict(img_path) for img_path in image_paths]


def save_predictions(predictions: list[dict], output_path: Path) -> None:
    """
    Save predictions to JSON file.

    Args:
        predictions: List of prediction dictionaries
        output_path: Path to output JSON file
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w") as f:
        json.dump(predictions, f, indent=2)

    print(f"Predictions saved to {output_path}")


def print_predictions(predictions: list[dict]) -> None:
    """
    Print predictions in a readable format.

    Args:
        predictions: List of prediction dictionaries
    """
    for pred in predictions:
        print(f"\nImage: {pred['image']}")
        print(f"Predicted: {pred['predicted_class']} ({pred['confidence']:.2%})")
        print("All probabilities:")
        for class_name, prob in pred["all_probabilities"].items():
            print(f"  {class_name}: {prob:.2%}")

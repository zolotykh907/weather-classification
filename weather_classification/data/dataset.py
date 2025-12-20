"""Module containing class for weather dataset."""

from collections.abc import Callable
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset


class WeatherDataset(Dataset):
    """Weather classification dataset."""

    def __init__(
        self,
        data_dir: Path,
        classes: list[str],
        transform: Callable | None = None,
    ) -> None:
        """
        Initialize weather dataset.

        Args:
            data_dir: Path to data directory.
            classes: List of class names.
            transform: Optional transforms to apply to images.
        """
        self.data_dir = Path(data_dir)
        self.classes = classes
        self.transform = transform
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(classes)}

        self.samples: list[tuple[Path, int]] = []
        for class_name in classes:
            # Try lowercase first (preferred)
            class_dir = self.data_dir / class_name
            # Try capitalized (original Kaggle dataset naming)
            class_dir_capitalized = self.data_dir / class_name.capitalize()

            # Use whichever exists
            if class_dir.exists():
                active_class_dir = class_dir
            elif class_dir_capitalized.exists():
                active_class_dir = class_dir_capitalized
            else:
                continue

            for img_path in active_class_dir.glob("*"):
                if img_path.suffix.lower() in [".jpg", ".jpeg", ".png"]:
                    self.samples.append((img_path, self.class_to_idx[class_name]))

        if not self.samples:
            msg = f"No images found in {data_dir}"
            raise ValueError(msg)

    def __len__(self) -> int:
        """Return number of samples."""
        return len(self.samples)

    def __getitem__(self, idx: int):
        """
        Get sample by index.

        Args:
            idx: Sample index.

        Returns:
            Tuple of (image_tensor, label).
        """
        img_path, label = self.samples[idx]

        image = Image.open(img_path).convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        return image, label

    def get_class_name(self, idx: int) -> str:
        """
        Get class name by index.

        Args:
            idx: Class index.

        Returns:
            Class name.
        """
        return self.classes[idx]

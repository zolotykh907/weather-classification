"""Module containing PyTorch Lightning DataModule for weather dataset."""

import logging
from pathlib import Path

from omegaconf import DictConfig
import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader, Subset, random_split

from weather_classification.data.dataset import WeatherDataset
from weather_classification.data.download import ensure_data
from weather_classification.preprocessing.transforms import (
    get_train_transforms,
    get_val_transforms,
)

logger = logging.getLogger(__name__)


class WeatherDataModule(pl.LightningDataModule):
    """DataModule for weather classification."""

    def __init__(self, cfg: DictConfig) -> None:
        """
        Initialize WeatherDataModule.

        Args:
            cfg: Configuration object containing data, paths, and seed.
        """
        super().__init__()
        self.cfg = cfg
        self.data_dir = Path(cfg.paths.data_dir)
        self.classes = list(cfg.data.dataset.classes)

        # Data split ratios
        self.train_ratio = cfg.data.splits.train
        self.val_ratio = cfg.data.splits.val
        self.test_ratio = cfg.data.splits.test

        # DataLoader settings
        self.batch_size = cfg.data.batch_size
        self.num_workers = cfg.data.num_workers
        self.pin_memory = cfg.data.pin_memory

        # Transforms
        self.train_transform = get_train_transforms(
            image_size=cfg.data.image.size,
            mean=cfg.data.image.mean,
            std=cfg.data.image.std,
            augmentation=cfg.data.augmentation,
        )
        self.val_transform = get_val_transforms(
            image_size=cfg.data.image.size,
            mean=cfg.data.image.mean,
            std=cfg.data.image.std,
        )

        # Datasets will be created in setup()
        self.train_dataset: Subset | None = None
        self.val_dataset: Subset | None = None
        self.test_dataset: Subset | None = None

        # Store full dataset for reference
        self._full_dataset: WeatherDataset | None = None

    def prepare_data(self) -> None:
        """Download data if needed (called on single GPU/CPU)."""
        logger.info(f"Preparing data in {self.data_dir}")
        ensure_data(self.data_dir)

    def setup(self, stage: str | None = None) -> None:
        """
        Setup datasets for training/validation/testing.

        Args:
            stage: Stage (fit, test, or predict).
        """
        if stage == "fit" or stage is None:
            # Create datasets with transforms for train and val
            train_full_dataset = WeatherDataset(
                data_dir=self.data_dir,
                classes=self.classes,
                transform=self.train_transform,
            )

            val_test_full_dataset = WeatherDataset(
                data_dir=self.data_dir,
                classes=self.classes,
                transform=self.val_transform,
            )

            # Calculate split sizes
            total_size = len(train_full_dataset)
            train_size = int(self.train_ratio * total_size)
            val_size = int(self.val_ratio * total_size)
            test_size = total_size - train_size - val_size

            logger.info(
                f"Dataset splits: train={train_size}, val={val_size}, test={test_size}"
            )

            # Create generator for reproducible splits
            generator = torch.Generator().manual_seed(self.cfg.seed)

            # Split indices
            train_indices, val_indices, test_indices = random_split(
                range(total_size),
                [train_size, val_size, test_size],
                generator=generator,
            )

            # Create subsets with appropriate transforms
            # CRITICAL FIX: Use Subset instead of creating new datasets
            self.train_dataset = Subset(train_full_dataset, train_indices.indices)
            self.val_dataset = Subset(val_test_full_dataset, val_indices.indices)
            self.test_dataset = Subset(val_test_full_dataset, test_indices.indices)

            # Log dataset statistics
            if (
                self.train_dataset is not None
                and self.val_dataset is not None
                and self.test_dataset is not None
            ):
                logger.info(
                    f"Train dataset: {len(self.train_dataset)} samples, "
                    f"Val dataset: {len(self.val_dataset)} samples, "
                    f"Test dataset: {len(self.test_dataset)} samples"
                )

            # Verify class distribution (optional but useful for debugging)
            self._log_class_distribution()

    def _log_class_distribution(self) -> None:
        """Log class distribution in datasets."""
        if self.train_dataset is None:
            return

        try:
            # Count classes in train dataset
            train_labels = []
            for idx in range(min(len(self.train_dataset), 1000)):  # Sample first 1000
                _, label = self.train_dataset[idx]
                train_labels.append(label)

            class_counts = {}
            for label in train_labels:
                label_int = int(label)
                class_name = self.classes[label_int]
                class_counts[class_name] = class_counts.get(class_name, 0) + 1

            logger.info(f"Train class distribution (sample): {class_counts}")
        except Exception as e:
            logger.warning(f"Could not compute class distribution: {e}")

    def train_dataloader(self) -> DataLoader:
        """
        Get training dataloader.

        Returns:
            Training DataLoader object.
        """
        if self.train_dataset is None:
            msg = "Setup must be called before creating dataloaders"
            raise RuntimeError(msg)

        shuffle_train = getattr(self.cfg.data, "shuffle_train", True)
        drop_last = getattr(self.cfg.data, "drop_last", True)
        persistent_workers = getattr(
            self.cfg.data, "persistent_workers", self.num_workers > 0
        )

        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=shuffle_train,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=persistent_workers if self.num_workers > 0 else False,
            drop_last=drop_last,
        )

    def val_dataloader(self) -> DataLoader:
        """
        Get validation dataloader.

        Returns:
            Validation DataLoader
        """
        if self.val_dataset is None:
            msg = "Setup must be called before creating dataloaders"
            raise RuntimeError(msg)

        persistent_workers = getattr(
            self.cfg.data, "persistent_workers", self.num_workers > 0
        )

        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=persistent_workers if self.num_workers > 0 else False,
        )

    def test_dataloader(self) -> DataLoader:
        """
        Get test dataloader.

        Returns:
            Test DataLoader object.
        """
        if self.test_dataset is None:
            msg = "Setup must be called before creating dataloaders"
            raise RuntimeError(msg)

        persistent_workers = getattr(
            self.cfg.data, "persistent_workers", self.num_workers > 0
        )

        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=persistent_workers if self.num_workers > 0 else False,
        )

    def teardown(self) -> None:
        """
        Clean up after training/testing.
        """
        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None
        self._full_dataset = None

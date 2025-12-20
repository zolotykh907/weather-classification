"""Weather classification model using PyTorch Lightning."""

from omegaconf import DictConfig
import pytorch_lightning as pl
import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torchmetrics import Accuracy, F1Score, MetricCollection, Precision, Recall
from torchvision import models


class WeatherClassifier(pl.LightningModule):
    """Lightning module for weather classification."""

    def __init__(self, cfg: DictConfig) -> None:
        """
        Initialize weather classifier.

        Args:
            cfg: Configuration object
        """
        super().__init__()
        # Save only essential hyperparameters to avoid bloat
        self.save_hyperparameters(
            {
                "backbone": cfg.model.backbone,
                "num_classes": cfg.model.num_classes,
                "learning_rate": cfg.model.optimizer.learning_rate,
                "weight_decay": cfg.model.optimizer.weight_decay,
                "optimizer": cfg.model.optimizer.name,
                "scheduler": cfg.model.scheduler.name,
                "pretrained": cfg.model.pretrained,
            }
        )
        self.cfg = cfg

        # Model architecture
        self.num_classes = cfg.model.num_classes
        self.backbone_name = cfg.model.backbone
        self.learning_rate = cfg.model.optimizer.learning_rate

        # Build model
        self.model = self._build_model()

        # Loss function
        self.criterion = nn.CrossEntropyLoss()

        # Setup metrics using MetricCollection for better organization
        metrics = MetricCollection(
            {
                "accuracy": Accuracy(task="multiclass", num_classes=self.num_classes),
                "precision": Precision(
                    task="multiclass", num_classes=self.num_classes, average="macro"
                ),
                "recall": Recall(
                    task="multiclass", num_classes=self.num_classes, average="macro"
                ),
                "f1": F1Score(
                    task="multiclass", num_classes=self.num_classes, average="macro"
                ),
            }
        )

        self.train_metrics = metrics.clone(prefix="train_")
        self.val_metrics = metrics.clone(prefix="val_")
        self.test_metrics = metrics.clone(prefix="test_")

    def _build_model(self) -> nn.Module:
        """
        Build the model architecture.

        Returns:
            Configured model

        Raises:
            ValueError: If backbone is not supported
        """
        # Mapping of backbone names to model constructors
        backbone_registry = {
            "resnet18": (
                models.resnet18,
                models.ResNet18_Weights.DEFAULT if self.cfg.model.pretrained else None,
            ),
            "resnet34": (
                models.resnet34,
                models.ResNet34_Weights.DEFAULT if self.cfg.model.pretrained else None,
            ),
            "resnet50": (
                models.resnet50,
                models.ResNet50_Weights.DEFAULT if self.cfg.model.pretrained else None,
            ),
        }

        if self.backbone_name not in backbone_registry:
            supported = ", ".join(backbone_registry.keys())
            msg = f"Unknown backbone: {self.backbone_name}. Supported: {supported}"
            raise ValueError(msg)

        # Get model constructor and weights
        model_fn, weights = backbone_registry[self.backbone_name]
        backbone = model_fn(weights=weights)

        # Replace final layer
        num_features = backbone.fc.in_features
        backbone.fc = nn.Linear(num_features, self.num_classes)

        return backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor

        Returns:
            Model output logits
        """
        return self.model(x)

    def _shared_step(
        self, batch: tuple[torch.Tensor, torch.Tensor], stage: str
    ) -> torch.Tensor:
        """
        Shared step for train/val/test.

        Args:
            batch: Batch of data (images, labels)
            stage: Stage name ('train', 'val', or 'test')

        Returns:
            Loss value
        """
        images, labels = batch
        outputs = self(images)
        loss = self.criterion(outputs, labels)

        # Calculate predictions
        preds = torch.argmax(outputs, dim=1)

        # Update metrics
        if stage == "train":
            metrics = self.train_metrics(preds, labels)
        elif stage == "val":
            metrics = self.val_metrics(preds, labels)
        else:  # test
            metrics = self.test_metrics(preds, labels)

        # Log metrics
        self.log(f"{stage}_loss", loss, on_step=(stage == "train"), on_epoch=True)

        for metric_name, metric_value in metrics.items():
            prog_bar = metric_name.endswith("accuracy")
            self.log(
                metric_name,
                metric_value,
                on_step=(stage == "train"),
                on_epoch=True,
                prog_bar=prog_bar,
            )

        return loss

    def training_step(
        self, batch: tuple[torch.Tensor, torch.Tensor], _batch_idx: int
    ) -> torch.Tensor:
        """
        Training step.

        Args:
            batch: Batch of data
            _batch_idx: Batch index (unused)

        Returns:
            Loss value
        """
        return self._shared_step(batch, "train")

    def validation_step(
        self, batch: tuple[torch.Tensor, torch.Tensor], _batch_idx: int
    ) -> None:
        """
        Validation step.

        Args:
            batch: Batch of data
            _batch_idx: Batch index (unused)
        """
        self._shared_step(batch, "val")

    def test_step(
        self, batch: tuple[torch.Tensor, torch.Tensor], _batch_idx: int
    ) -> None:
        """
        Test step.

        Args:
            batch: Batch of data
            _batch_idx: Batch index (unused)
        """
        self._shared_step(batch, "test")

    def configure_optimizers(
        self,
    ) -> Optimizer | dict[str, Optimizer | LRScheduler | str]:
        """
        Configure optimizer and learning rate scheduler.

        Returns:
            Optimizer or dict with optimizer and scheduler config
        """
        # Optimizer
        optimizer_name = self.cfg.model.optimizer.name.lower()
        optimizer_params = {
            "lr": self.cfg.model.optimizer.learning_rate,
            "weight_decay": self.cfg.model.optimizer.weight_decay,
        }

        if optimizer_name == "adam":
            optimizer = torch.optim.Adam(self.parameters(), **optimizer_params)
        elif optimizer_name == "adamw":
            optimizer = torch.optim.AdamW(self.parameters(), **optimizer_params)
        elif optimizer_name == "sgd":
            optimizer = torch.optim.SGD(
                self.parameters(),
                momentum=self.cfg.model.optimizer.get("momentum", 0.9),
                **optimizer_params,
            )
        else:
            msg = f"Unknown optimizer: {optimizer_name}"
            raise ValueError(msg)

        # Learning rate scheduler
        scheduler_name = self.cfg.model.scheduler.name.lower()

        if scheduler_name == "none":
            return optimizer

        if scheduler_name == "reduce_on_plateau":
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode=self.cfg.model.scheduler.mode,
                factor=self.cfg.model.scheduler.factor,
                patience=self.cfg.model.scheduler.patience,
                min_lr=self.cfg.model.scheduler.min_lr,
            )
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "monitor": self.cfg.model.checkpoint.monitor,
                    "interval": "epoch",
                    "frequency": 1,
                },
            }
        elif scheduler_name == "cosine":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=self.cfg.training.max_epochs
            )
            return {"optimizer": optimizer, "lr_scheduler": scheduler}
        elif scheduler_name == "step":
            step_size = self.cfg.model.scheduler.get("step_size", 10)
            gamma = self.cfg.model.scheduler.get("gamma", 0.1)
            scheduler = torch.optim.lr_scheduler.StepLR(
                optimizer, step_size=step_size, gamma=gamma
            )
            return {"optimizer": optimizer, "lr_scheduler": scheduler}
        else:
            msg = f"Unknown scheduler: {scheduler_name}"
            raise ValueError(msg)

    def on_train_epoch_end(self) -> None:
        """Hook called at the end of training epoch."""
        # Metrics are automatically reset by MetricCollection
        pass

    def on_validation_epoch_end(self) -> None:
        """Hook called at the end of validation epoch."""
        # Metrics are automatically reset by MetricCollection
        pass

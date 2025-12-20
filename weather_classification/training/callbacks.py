"""Custom PyTorch Lightning callbacks for training."""

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import pytorch_lightning as pl

logger = logging.getLogger(__name__)


class PlotMetricsCallback(pl.Callback):
    """
    Callback to save training metrics plots.

    Saves plots for:
    - Training and validation loss
    - Training and validation accuracy
    - Learning rate schedule
    """

    def __init__(self, plots_dir: Path | str):
        """
        Initialize the callback.

        Args:
            plots_dir: Directory to save plots.
        """
        super().__init__()
        self.plots_dir = Path(plots_dir)
        self.plots_dir.mkdir(parents=True, exist_ok=True)

        # Storage for metrics
        self.train_loss: list[float] = []
        self.val_loss: list[float] = []
        self.train_acc: list[float] = []
        self.val_acc: list[float] = []
        self.learning_rates: list[float] = []
        self.epochs: list[int] = []

        logger.info(
            f"PlotMetricsCallback initialized. Plots will be saved to: {self.plots_dir}"
        )

    def on_train_epoch_end(
        self, trainer: pl.Trainer, _pl_module: pl.LightningModule
    ) -> None:
        """
        Called at the end of each training epoch.

        Args:
            trainer: PyTorch Lightning trainer.
            _pl_module: The LightningModule (unused).
        """
        # Get metrics from callback_metrics
        metrics = trainer.callback_metrics

        # Store training loss
        if "train_loss" in metrics:
            self.train_loss.append(metrics["train_loss"].item())

        # Store training accuracy
        if "train_acc" in metrics:
            self.train_acc.append(metrics["train_acc"].item())

        # Store validation loss
        if "val_loss" in metrics:
            self.val_loss.append(metrics["val_loss"].item())

        # Store validation accuracy
        if "val_acc" in metrics:
            self.val_acc.append(metrics["val_acc"].item())

        # Store learning rate
        if "lr" in metrics:
            self.learning_rates.append(metrics["lr"].item())
        else:
            # Try to get from optimizer
            optimizer = trainer.optimizers[0] if trainer.optimizers else None
            if optimizer:
                lr = optimizer.param_groups[0]["lr"]
                self.learning_rates.append(lr)

        # Store epoch number
        self.epochs.append(trainer.current_epoch)

    def on_train_end(
        self, _trainer: pl.Trainer, _pl_module: pl.LightningModule
    ) -> None:
        """
        Called at the end of training. Saves all plots.

        Args:
            _trainer: PyTorch Lightning trainer (unused).
            _pl_module: The LightningModule (unused).
        """
        logger.info("Saving training plots...")

        # Plot loss
        if self.train_loss or self.val_loss:
            self._plot_loss()

        # Plot accuracy
        if self.train_acc or self.val_acc:
            self._plot_accuracy()

        # Plot learning rate
        if self.learning_rates:
            self._plot_learning_rate()

        # Plot combined overview
        if self.train_loss or self.val_loss or self.train_acc or self.val_acc:
            self._plot_overview()

        logger.info(f"All plots saved to: {self.plots_dir}")

    def _plot_loss(self) -> None:
        """Plot training and validation loss."""
        plt.figure(figsize=(10, 6))

        if self.train_loss:
            plt.plot(
                self.epochs[: len(self.train_loss)],
                self.train_loss,
                label="Train Loss",
                marker="o",
                linewidth=2,
            )

        if self.val_loss:
            plt.plot(
                self.epochs[: len(self.val_loss)],
                self.val_loss,
                label="Validation Loss",
                marker="s",
                linewidth=2,
            )

        plt.xlabel("Epoch", fontsize=12)
        plt.ylabel("Loss", fontsize=12)
        plt.title("Training and Validation Loss", fontsize=14, fontweight="bold")
        plt.legend(fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        save_path = self.plots_dir / "loss.png"
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info(f"Loss plot saved: {save_path}")

    def _plot_accuracy(self) -> None:
        """Plot training and validation accuracy."""
        plt.figure(figsize=(10, 6))

        if self.train_acc:
            plt.plot(
                self.epochs[: len(self.train_acc)],
                self.train_acc,
                label="Train Accuracy",
                marker="o",
                linewidth=2,
            )

        if self.val_acc:
            plt.plot(
                self.epochs[: len(self.val_acc)],
                self.val_acc,
                label="Validation Accuracy",
                marker="s",
                linewidth=2,
            )

        plt.xlabel("Epoch", fontsize=12)
        plt.ylabel("Accuracy", fontsize=12)
        plt.title("Training and Validation Accuracy", fontsize=14, fontweight="bold")
        plt.legend(fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        save_path = self.plots_dir / "accuracy.png"
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info(f"Accuracy plot saved: {save_path}")

    def _plot_learning_rate(self) -> None:
        """Plot learning rate schedule."""
        plt.figure(figsize=(10, 6))

        plt.plot(
            self.epochs[: len(self.learning_rates)],
            self.learning_rates,
            marker="o",
            linewidth=2,
            color="purple",
        )

        plt.xlabel("Epoch", fontsize=12)
        plt.ylabel("Learning Rate", fontsize=12)
        plt.title("Learning Rate Schedule", fontsize=14, fontweight="bold")
        plt.grid(True, alpha=0.3)
        plt.yscale("log")
        plt.tight_layout()

        save_path = self.plots_dir / "learning_rate.png"
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info(f"Learning rate plot saved: {save_path}")

    def _plot_overview(self) -> None:
        """Plot all metrics in a single overview figure."""
        _, axes = plt.subplots(2, 2, figsize=(14, 10))

        # Loss plot
        ax = axes[0, 0]
        if self.train_loss:
            ax.plot(
                self.epochs[: len(self.train_loss)],
                self.train_loss,
                label="Train Loss",
                marker="o",
            )
        if self.val_loss:
            ax.plot(
                self.epochs[: len(self.val_loss)],
                self.val_loss,
                label="Val Loss",
                marker="s",
            )
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_title("Loss")
        ax.legend()
        ax.grid(True, alpha=0.3)

        # Accuracy plot
        ax = axes[0, 1]
        if self.train_acc:
            ax.plot(
                self.epochs[: len(self.train_acc)],
                self.train_acc,
                label="Train Acc",
                marker="o",
            )
        if self.val_acc:
            ax.plot(
                self.epochs[: len(self.val_acc)],
                self.val_acc,
                label="Val Acc",
                marker="s",
            )
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Accuracy")
        ax.set_title("Accuracy")
        ax.legend()
        ax.grid(True, alpha=0.3)

        # Learning rate plot
        ax = axes[1, 0]
        if self.learning_rates:
            ax.plot(
                self.epochs[: len(self.learning_rates)],
                self.learning_rates,
                marker="o",
                color="purple",
            )
            ax.set_yscale("log")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Learning Rate")
        ax.set_title("Learning Rate")
        ax.grid(True, alpha=0.3)

        # Loss comparison (train vs val)
        ax = axes[1, 1]
        if self.train_loss and self.val_loss:
            min_len = min(len(self.train_loss), len(self.val_loss))
            gap = [
                abs(t - v)
                for t, v in zip(self.train_loss[:min_len], self.val_loss[:min_len])
            ]
            ax.plot(self.epochs[:min_len], gap, marker="o", color="red")
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Loss Gap (|Train - Val|)")
            ax.set_title("Overfitting Indicator")
            ax.grid(True, alpha=0.3)

        plt.suptitle("Training Metrics Overview", fontsize=16, fontweight="bold")
        plt.tight_layout()

        save_path = self.plots_dir / "overview.png"
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info(f"Overview plot saved: {save_path}")

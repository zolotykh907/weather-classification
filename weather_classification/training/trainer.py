"""Module containing training utilities and MLflow integration."""

import logging
from pathlib import Path
import subprocess
from typing import Any

import mlflow
from omegaconf import DictConfig, OmegaConf
import pytorch_lightning as pl
from pytorch_lightning.callbacks import (
    EarlyStopping,
    LearningRateMonitor,
    ModelCheckpoint,
)
from pytorch_lightning.loggers import MLFlowLogger

from weather_classification.data.datamodule import WeatherDataModule
from weather_classification.models.classifier import WeatherClassifier
from weather_classification.training.callbacks import PlotMetricsCallback

logger = logging.getLogger(__name__)


def get_git_commit_id() -> str:
    """
    Get current git commit ID.

    Returns:
        Git commit hash or 'unknown' if not in a git repository.
    """
    try:
        commit_id = (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL
            )
            .decode("utf-8")
            .strip()
        )
        return commit_id
    except (subprocess.CalledProcessError, FileNotFoundError):
        logger.warning("Could not retrieve git commit ID")
        return "unknown"


def _flatten_dict(d: dict[str, Any], parent_key: str = "") -> dict[str, Any]:
    """
    Flatten nested dictionary for MLflow logging.

    Args:
        d: Dictionary to flatten
        parent_key: Parent key for nested items.

    Returns:
        Flattened dictionary.
    """
    items: list[tuple[str, Any]] = []
    for k, v in d.items():
        new_key = f"{parent_key}.{k}" if parent_key else k
        if isinstance(v, dict):
            items.extend(_flatten_dict(v, new_key).items())
        else:
            items.append((new_key, v))
    return dict(items)


def setup_callbacks(cfg: DictConfig, checkpoint_dir: Path) -> list[pl.Callback]:
    """
    Setup training callbacks.

    Args:
        cfg: Configuration object.
        checkpoint_dir: Directory to save checkpoints.

    Returns:
        List of callbacks.
    """
    callbacks: list[pl.Callback] = []

    # Model checkpoint
    if cfg.training.callbacks.model_checkpoint:
        checkpoint_callback = ModelCheckpoint(
            dirpath=checkpoint_dir,
            filename="weather-{epoch:02d}-{val_loss:.4f}",
            monitor=cfg.model.checkpoint.monitor,
            mode=cfg.model.checkpoint.mode,
            save_top_k=cfg.model.checkpoint.save_top_k,
            save_last=cfg.model.checkpoint.save_last,
            verbose=True,
        )
        callbacks.append(checkpoint_callback)
        logger.info(
            f"ModelCheckpoint: monitor={cfg.model.checkpoint.monitor}, "
            f"mode={cfg.model.checkpoint.mode}"
        )

    # Early stopping
    if cfg.training.callbacks.early_stopping and cfg.training.early_stopping.enabled:
        early_stop_callback = EarlyStopping(
            monitor=cfg.training.early_stopping.monitor,
            patience=cfg.training.early_stopping.patience,
            mode=cfg.training.early_stopping.mode,
            verbose=True,
        )
        callbacks.append(early_stop_callback)
        logger.info(
            f"EarlyStopping: monitor={cfg.training.early_stopping.monitor}, "
            f"patience={cfg.training.early_stopping.patience}"
        )

    # Lr monitoring
    if cfg.training.callbacks.learning_rate_monitor:
        lr_monitor = LearningRateMonitor(logging_interval="epoch")
        callbacks.append(lr_monitor)
        logger.info("LearningRateMonitor enabled")

    # Plot metrics callback
    plots_dir = Path(cfg.paths.plots_dir)
    plot_callback = PlotMetricsCallback(plots_dir=plots_dir)
    callbacks.append(plot_callback)
    logger.info(f"PlotMetricsCallback enabled, plots will be saved to: {plots_dir}")

    return callbacks


def log_hyperparameters(mlflow_logger: MLFlowLogger, cfg: DictConfig) -> None:
    """
    Log hyperparameters to MLflow.

    Args:
        mlflow_logger: MLflow logger instance.
        cfg: Configuration object.
    """
    commit_id = get_git_commit_id()
    mlflow_logger.experiment.log_param(mlflow_logger.run_id, "git_commit_id", commit_id)

    config_dict = OmegaConf.to_container(cfg, resolve=True)
    if not isinstance(config_dict, dict):
        logger.warning(
            f"Expected dict from OmegaConf.to_container, got {type(config_dict)}"
        )
        return

    # Cast to the expected type for type checker
    config_dict_typed: dict[str, Any] = config_dict  # type: ignore[assignment]
    flat_config = _flatten_dict(config_dict_typed)

    for key, value in flat_config.items():
        value_str = str(value)
        if len(value_str) > 500:
            value_str = value_str[:497] + "..."
        try:
            mlflow_logger.experiment.log_param(mlflow_logger.run_id, key, value_str)
        except Exception as e:
            logger.warning(f"Could not log parameter {key}: {e}")

    logger.info(f"Logged {len(flat_config)} hyperparameters to MLflow")


def validate_config(cfg: DictConfig) -> None:
    """
    Validate configuration before training.

    Args:
        cfg: Configuration object.

    Raises:
        ValueError: If configuration is invalid.
    """
    # Check required fields
    required_fields = [
        ("paths.data_dir", cfg.paths.data_dir),
        ("paths.models_dir", cfg.paths.models_dir),
        ("model.num_classes", cfg.model.num_classes),
        ("training.max_epochs", cfg.training.max_epochs),
    ]

    for field_name, field_value in required_fields:
        if field_value is None:
            msg = f"Required configuration field '{field_name}' is missing"
            raise ValueError(msg)

    # Validate numeric values
    if cfg.training.max_epochs <= 0:
        msg = f"max_epochs must be positive, got {cfg.training.max_epochs}"
        raise ValueError(msg)

    if cfg.data.batch_size <= 0:
        msg = f"batch_size must be positive, got {cfg.data.batch_size}"
        raise ValueError(msg)

    # Validate split ratios
    total_ratio = cfg.data.splits.train + cfg.data.splits.val + cfg.data.splits.test
    if not (0.99 <= total_ratio <= 1.01):  # Allow small floating point errors
        msg = (
            f"Split ratios must sum to 1.0, got {total_ratio} "
            f"(train={cfg.data.splits.train}, val={cfg.data.splits.val}, "
            f"test={cfg.data.splits.test})"
        )
        raise ValueError(msg)

    logger.info("Configuration validation passed")


def train_model(cfg: DictConfig) -> tuple[pl.Trainer, WeatherClassifier]:
    """
    Train the weather classification model.

    Args:
        cfg: Configuration object.

    Returns:
        Tuple of (trainer, model).

    Raises:
        ValueError: If configuration is invalid.
        RuntimeError: If training fails.
    """
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    logger.info("Starting training pipeline")
    logger.info(f"Using seed: {cfg.seed}")

    # Validate configuration
    validate_config(cfg)

    # Set seed for reproducibility
    pl.seed_everything(cfg.seed, workers=True)

    # Setup paths
    checkpoint_dir = Path(cfg.paths.models_dir) / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Checkpoint directory: {checkpoint_dir}")

    # Initialize MLflow
    try:
        mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
        mlflow.set_experiment(cfg.mlflow.experiment_name)
        logger.info(
            f"MLflow tracking URI: {cfg.mlflow.tracking_uri}, "
            f"experiment: {cfg.mlflow.experiment_name}"
        )
    except Exception as e:
        logger.error(f"Failed to initialize MLflow: {e}")
        raise

    # Create MLflow logger
    mlflow_logger = MLFlowLogger(
        experiment_name=cfg.mlflow.experiment_name,
        tracking_uri=cfg.mlflow.tracking_uri,
    )
    logger.info(f"MLflow run ID: {mlflow_logger.run_id}")

    # Log hyperparameters
    log_hyperparameters(mlflow_logger, cfg)

    # Setup callbacks
    callbacks = setup_callbacks(cfg, checkpoint_dir)

    # Create data module
    logger.info("Creating data module")
    data_module = WeatherDataModule(cfg)

    # Create model
    logger.info(f"Creating model: {cfg.model.backbone}")
    model = WeatherClassifier(cfg)

    # Create trainer
    logger.info(
        f"Creating trainer: max_epochs={cfg.training.max_epochs}, "
        f"accelerator={cfg.training.accelerator}"
    )
    trainer = pl.Trainer(
        max_epochs=cfg.training.max_epochs,
        accelerator=cfg.training.accelerator,
        devices=cfg.training.devices,
        precision=cfg.training.precision,
        callbacks=callbacks,
        logger=mlflow_logger,
        log_every_n_steps=cfg.training.log_every_n_steps,
        gradient_clip_val=cfg.training.gradient_clip_val,
        accumulate_grad_batches=cfg.training.accumulate_grad_batches,
        check_val_every_n_epoch=cfg.training.check_val_every_n_epoch,
        deterministic=cfg.training.deterministic,
        benchmark=cfg.training.benchmark,
    )

    # Train model
    try:
        logger.info("Starting model training")
        trainer.fit(model, data_module)
        logger.info("Training completed successfully")
    except Exception as e:
        logger.error(f"Training failed: {e}")
        raise RuntimeError(f"Training failed: {e}") from e

    # Test model
    try:
        logger.info("Running final test")
        trainer.test(model, data_module)
        logger.info("Testing completed successfully")
    except Exception as e:
        logger.warning(f"Testing failed: {e}")

    # Log best checkpoint path
    if hasattr(trainer, "checkpoint_callback") and trainer.checkpoint_callback:
        best_model_path = trainer.checkpoint_callback.best_model_path
        logger.info(f"Best model saved at: {best_model_path}")
        mlflow_logger.experiment.log_param(
            mlflow_logger.run_id, "best_model_path", best_model_path
        )

    # Properly close MLflow run
    try:
        mlflow.end_run()
        logger.info("MLflow run ended successfully")
    except Exception as e:
        logger.warning(f"Failed to end MLflow run cleanly: {e}")

    return trainer, model

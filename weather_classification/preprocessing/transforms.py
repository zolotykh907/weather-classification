"""Image preprocessing and augmentation transforms."""

from typing import Any

from torchvision import transforms


def get_train_transforms(
    image_size: int,
    mean: list[float],
    std: list[float],
    augmentation: dict[str, Any],
) -> transforms.Compose:
    """
    Get training transforms with data augmentation.

    Args:
        image_size: Target image size.
        mean: Normalization mean values.
        std: Normalization std values.
        augmentation: Augmentation configuration.

    Returns:
        Composed transforms.
    """
    transform_list = [
        transforms.Resize((image_size, image_size)),
    ]

    # Add augmentation transforms
    if augmentation.get("random_horizontal_flip", False):
        transform_list.append(transforms.RandomHorizontalFlip())

    if rotation := augmentation.get("random_rotation"):
        transform_list.append(transforms.RandomRotation(rotation))

    if color_jitter := augmentation.get("color_jitter"):
        transform_list.append(
            transforms.ColorJitter(
                brightness=color_jitter.get("brightness", 0),
                contrast=color_jitter.get("contrast", 0),
                saturation=color_jitter.get("saturation", 0),
                hue=color_jitter.get("hue", 0),
            )
        )

    # Add final transforms
    transform_list.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )

    return transforms.Compose(transform_list)


def get_val_transforms(
    image_size: int,
    mean: list[float],
    std: list[float],
) -> transforms.Compose:
    """
    Get validation/test transforms without augmentation.

    Args:
        image_size: Target image size.
        mean: Normalization mean values.
        std: Normalization std values.

    Returns:
        Composed transforms
    """
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


def get_inference_transforms(
    image_size: int = 224,
    mean: list[float] | None = None,
    std: list[float] | None = None,
) -> transforms.Compose:
    """
    Get inference transforms.

    Args:
        image_size: Target image size.
        mean: Normalization mean values (ImageNet default if None).
        std: Normalization std values (ImageNet default if None).

    Returns:
        Composed transforms
    """
    if mean is None:
        mean = [0.485, 0.456, 0.406]
    if std is None:
        std = [0.229, 0.224, 0.225]

    return get_val_transforms(image_size, mean, std)

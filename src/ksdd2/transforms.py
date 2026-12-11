from __future__ import annotations

import albumentations as A
import cv2
import numpy as np
from albumentations.pytorch import ToTensorV2


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def apply_clahe_rgb(
    image: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Apply CLAHE only to LAB lightness, preserving colour channels."""
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    lightness, channel_a, channel_b = cv2.split(lab)
    clahe = cv2.createCLAHE(
        clipLimit=clip_limit,
        tileGridSize=tile_grid_size,
    )
    enhanced = clahe.apply(lightness)

    return cv2.cvtColor(
        cv2.merge((enhanced, channel_a, channel_b)),
        cv2.COLOR_LAB2RGB,
    )


def build_transform(config: dict, training: bool) -> A.Compose:
    height = int(config["height"])
    width = int(config["width"])
    operations: list[A.BasicTransform] = []

    # Keep augmentation configurable for controlled experiments.
    # Default values preserve the original augmentation settings.
    aug = config.get("augmentation_params", {})

    # Apply random augmentation only during training so that
    # validation and test images remain consistent.
    if training and config.get("standard_augmentation", False):
        operations.extend(
            [
                A.HorizontalFlip(
                    p=float(aug.get("horizontal_flip_p", 0.5))
                ),
                A.VerticalFlip(
                    p=float(aug.get("vertical_flip_p", 0.2))
                ),
                A.ShiftScaleRotate(
                    shift_limit=float(aug.get("shift_limit", 0.03)),
                    scale_limit=float(aug.get("scale_limit", 0.08)),
                    rotate_limit=float(aug.get("rotate_limit", 10)),
                    border_mode=cv2.BORDER_REFLECT_101,
                    mask_interpolation=cv2.INTER_NEAREST,
                    p=float(aug.get("affine_p", 0.7)),
                ),
                A.RandomBrightnessContrast(
                    brightness_limit=float(
                        aug.get("brightness_limit", 0.12)
                    ),
                    contrast_limit=float(
                        aug.get("contrast_limit", 0.12)
                    ),
                    p=float(aug.get("brightness_contrast_p", 0.4)),
                ),
            ]
        )

    # Resize to a common input shape and normalize using ImageNet
    # statistics to match the pretrained ResNet18 encoder.
    # Nearest-neighbor interpolation preserves mask labels.
    operations.extend(
        [
            A.Resize(
                height=height,
                width=width,
                interpolation=cv2.INTER_LINEAR,
                mask_interpolation=cv2.INTER_NEAREST,
            ),
            A.Normalize(
                mean=IMAGENET_MEAN,
                std=IMAGENET_STD,
                max_pixel_value=255.0,
            ),
            ToTensorV2(),
        ]
    )

    return A.Compose(operations)

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from .data import read_rgb


def red_overlay(image: np.ndarray, mask: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    output = image.astype(np.float32).copy()
    red = np.zeros_like(output)
    red[..., 0] = 255
    active = mask.astype(bool)
    output[active] = output[active] * (1.0 - alpha) + red[active] * alpha
    return np.clip(output, 0, 255).astype(np.uint8)


def save_prediction_panel(
    image_path: str,
    target: np.ndarray,
    probability: np.ndarray,
    threshold: float,
    output_path: str | Path,
) -> None:
    image = read_rgb(image_path)
    target_resized = cv2.resize(
        target.astype(np.uint8), (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST
    )
    probability_resized = cv2.resize(
        probability.astype(np.float32), (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR
    )
    prediction = probability_resized >= threshold

    figure, axes = plt.subplots(1, 5, figsize=(16, 5))
    axes[0].imshow(image)
    axes[0].set_title("Original")
    axes[1].imshow(target_resized, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title("Ground-truth mask")
    axes[2].imshow(probability_resized, cmap="magma", vmin=0, vmax=1)
    axes[2].set_title("Probability map")
    axes[3].imshow(prediction, cmap="gray", vmin=0, vmax=1)
    axes[3].set_title("Predicted mask")
    axes[4].imshow(red_overlay(image, prediction))
    axes[4].set_title("Red overlay")
    for axis in axes:
        axis.axis("off")
    figure.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


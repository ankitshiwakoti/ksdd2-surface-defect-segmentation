from __future__ import annotations

import random

import cv2
import numpy as np


def _defect_bounds(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def mask_guided_copy_paste(
    target_image: np.ndarray,
    target_mask: np.ndarray,
    donor_image: np.ndarray,
    donor_mask: np.ndarray,
    scale_range: tuple[float, float] = (0.8, 1.2),
    feather_pixels: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Paste a real masked defect into a target image and create its new label.

    The returned supervision mask remains binary. Feathering affects only image
    appearance and is intentionally mild so that artificial boundaries are not
    an easy shortcut for the network.
    """
    bounds = _defect_bounds(donor_mask)
    if bounds is None:
        return target_image, target_mask

    x1, y1, x2, y2 = bounds
    defect = donor_image[y1:y2, x1:x2].copy()
    defect_mask = (donor_mask[y1:y2, x1:x2] > 0).astype(np.uint8)
    if defect.size == 0:
        return target_image, target_mask

    if random.random() < 0.5:
        defect = cv2.flip(defect, 1)
        defect_mask = cv2.flip(defect_mask, 1)

    scale = random.uniform(*scale_range)
    new_width = max(1, int(defect.shape[1] * scale))
    new_height = max(1, int(defect.shape[0] * scale))
    defect = cv2.resize(defect, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
    defect_mask = cv2.resize(defect_mask, (new_width, new_height), interpolation=cv2.INTER_NEAREST)

    # Skip defects that disappear during downscaling.
    if not defect_mask.any():
        return target_image, target_mask

    target_height, target_width = target_mask.shape[:2]
    if new_width > target_width or new_height > target_height:
        return target_image, target_mask

    paste_x = random.randint(0, target_width - new_width)
    paste_y = random.randint(0, target_height - new_height)
    region = target_image[paste_y : paste_y + new_height, paste_x : paste_x + new_width]

    alpha = defect_mask.astype(np.float32)
    if feather_pixels > 0:
        kernel = feather_pixels * 2 + 1
        blurred_alpha = cv2.GaussianBlur(
            alpha, (kernel, kernel), 0
        )

        # Preserve defect visibility while softening boundaries.
        alpha = np.maximum(blurred_alpha, alpha * 0.75)
    alpha = np.clip(alpha[..., None], 0.0, 1.0)

    blended = region.astype(np.float32) * (1.0 - alpha) + defect.astype(np.float32) * alpha
    output_image = target_image.copy()
    output_image[paste_y : paste_y + new_height, paste_x : paste_x + new_width] = np.clip(
        blended, 0, 255
    ).astype(np.uint8)

    output_mask = (target_mask > 0).astype(np.uint8)
    destination = output_mask[paste_y : paste_y + new_height, paste_x : paste_x + new_width]
    output_mask[paste_y : paste_y + new_height, paste_x : paste_x + new_width] = np.maximum(
        destination, defect_mask
    )
    return output_image, output_mask


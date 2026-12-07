import random

import numpy as np

from ksdd2.copy_paste import mask_guided_copy_paste


def test_copy_paste_creates_positive_mask():
    random.seed(7)
    target_image = np.full((64, 64, 3), 100, dtype=np.uint8)
    target_mask = np.zeros((64, 64), dtype=np.uint8)
    donor_image = np.full((64, 64, 3), 100, dtype=np.uint8)
    donor_image[20:30, 20:30] = 220
    donor_mask = np.zeros((64, 64), dtype=np.uint8)
    donor_mask[20:30, 20:30] = 1
    output_image, output_mask = mask_guided_copy_paste(
        target_image, target_mask, donor_image, donor_mask, scale_range=(1.0, 1.0)
    )
    assert output_image.shape == target_image.shape
    assert output_mask.shape == target_mask.shape
    assert output_mask.sum() == 100


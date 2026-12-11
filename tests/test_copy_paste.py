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



def test_empty_donor_mask():
    target = np.full((32, 32, 3), 100, dtype=np.uint8)
    mask = np.zeros((32, 32), dtype=np.uint8)

    image, result = mask_guided_copy_paste(
        target, mask, target, mask
    )

    assert np.array_equal(image, target)
    assert np.array_equal(result, mask)


def test_copy_paste_mask_remains_binary():
    random.seed(42)
    target = np.full((64, 64, 3), 100, dtype=np.uint8)
    mask = np.zeros((64, 64), dtype=np.uint8)

    donor = target.copy()
    donor[10:20, 10:20] = 220
    donor_mask = mask.copy()
    donor_mask[10:20, 10:20] = 1

    for _ in range(20):
        _, result = mask_guided_copy_paste(
            target, mask, donor, donor_mask
        )

        assert set(np.unique(result)).issubset({0, 1})
        assert result.any()


def test_image_mask_alignment_without_feathering():
    random.seed(42)
    target = np.full((32, 32, 3), 100, dtype=np.uint8)
    mask = np.zeros((32, 32), dtype=np.uint8)

    donor = target.copy()
    donor[5:10, 5:10] = 220
    donor_mask = mask.copy()
    donor_mask[5:10, 5:10] = 1

    image, result = mask_guided_copy_paste(
        target, mask, donor, donor_mask,
        scale_range=(1.0, 1.0),
        feather_pixels=0
    )

    changed_pixels = np.any(image != target, axis=2)

    assert np.array_equal(changed_pixels, result > 0)


def test_oversized_defect_is_skipped():
    target = np.full((16, 16, 3), 100, dtype=np.uint8)
    mask = np.zeros((16, 16), dtype=np.uint8)

    donor = np.full((32, 32, 3), 220, dtype=np.uint8)
    donor_mask = np.ones((32, 32), dtype=np.uint8)

    image, result = mask_guided_copy_paste(
        target, mask, donor, donor_mask,
        scale_range=(1.0, 1.0)
    )

    assert np.array_equal(image, target)
    assert np.array_equal(result, mask)


def test_exact_fit_defect():
    target = np.full((16, 16, 3), 100, dtype=np.uint8)
    mask = np.zeros((16, 16), dtype=np.uint8)

    donor = np.full((16, 16, 3), 220, dtype=np.uint8)
    donor_mask = np.ones((16, 16), dtype=np.uint8)

    image, result = mask_guided_copy_paste(
        target, mask, donor, donor_mask,
        scale_range=(1.0, 1.0),
        feather_pixels=0
    )

    assert result.sum() == 256
    assert np.array_equal(image, donor)


def test_feathering_preserves_defect_visibility():
    random.seed(42)
    target = np.full((32, 32, 3), 100, dtype=np.uint8)
    mask = np.zeros((32, 32), dtype=np.uint8)

    donor = np.full((32, 32, 3), 220, dtype=np.uint8)
    donor_mask = mask.copy()

    for i in range(5, 15):
        donor_mask[i, i] = 1

    image, result = mask_guided_copy_paste(
        target, mask, donor, donor_mask,
        scale_range=(1.0, 1.0),
        feather_pixels=3
    )

    assert result.sum() == 10
    assert np.all(image[result > 0] >= 190)

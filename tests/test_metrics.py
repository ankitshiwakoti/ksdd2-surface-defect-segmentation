import numpy as np

from ksdd2.metrics import binary_overlap_metrics, has_large_component


def test_perfect_overlap():
    mask = np.zeros((16, 16), dtype=np.uint8)
    mask[3:6, 4:8] = 1
    metrics = binary_overlap_metrics(mask, mask)
    assert metrics["dice"] > 0.999
    assert metrics["iou"] > 0.999


def test_empty_masks_are_correct():
    mask = np.zeros((8, 8), dtype=np.uint8)
    metrics = binary_overlap_metrics(mask, mask)
    assert metrics["dice"] == 1.0
    assert metrics["iou"] == 1.0


def test_component_area_rule():
    mask = np.zeros((20, 20), dtype=np.uint8)
    mask[2:5, 2:5] = 1
    assert has_large_component(mask, 9) == 1
    assert has_large_component(mask, 10) == 0


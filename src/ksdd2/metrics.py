from __future__ import annotations

import cv2
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_fscore_support


EPSILON = 1e-7


def binary_overlap_metrics(prediction: np.ndarray, target: np.ndarray) -> dict[str, float]:
    prediction = prediction.astype(bool)
    target = target.astype(bool)
    tp = np.logical_and(prediction, target).sum()
    fp = np.logical_and(prediction, ~target).sum()
    fn = np.logical_and(~prediction, target).sum()

    # A correctly predicted empty mask is treated as a perfect match.
    if prediction.sum() == 0 and target.sum() == 0:
        return {"dice": 1.0, "iou": 1.0, "pixel_precision": 1.0, "pixel_recall": 1.0}

    dice = (2.0 * tp) / (2.0 * tp + fp + fn + EPSILON)
    iou = tp / (tp + fp + fn + EPSILON)
    precision = tp / (tp + fp + EPSILON)
    recall = tp / (tp + fn + EPSILON)
    return {
        "dice": float(dice),
        "iou": float(iou),
        "pixel_precision": float(precision),
        "pixel_recall": float(recall),
    }


def topk_image_score(probability: np.ndarray, ratio: float = 0.001) -> float:
    flattened = probability.reshape(-1)
    # Use the strongest pixel responses for image-level AP so that
    # small defects are not diluted by the normal background.
    k = max(1, int(round(flattened.size * ratio)))
    indices = np.argpartition(flattened, -k)[-k:]
    return float(flattened[indices].mean())


def has_large_component(binary_mask: np.ndarray, minimum_area: int) -> int:
    count, _, stats, _ = cv2.connectedComponentsWithStats(binary_mask.astype(np.uint8), connectivity=8)
    if count <= 1:
        return 0
    # Ignore the background component and reject small isolated
    # responses when making the image-level decision.
    largest = int(stats[1:, cv2.CC_STAT_AREA].max())
    return int(largest >= minimum_area)


def summarize_predictions(
    probabilities: list[np.ndarray],
    targets: list[np.ndarray],
    image_labels: list[int],
    probability_threshold: float,
    minimum_component_area: int,
    topk_ratio: float = 0.001,
) -> dict[str, float]:
    overlap_all: list[dict[str, float]] = []
    overlap_defective: list[dict[str, float]] = []
    image_predictions: list[int] = []
    image_scores: list[float] = []

    for probability, target, image_label in zip(probabilities, targets, image_labels):
        binary = probability >= probability_threshold
        metrics = binary_overlap_metrics(binary, target)
        overlap_all.append(metrics)
        # Report defective-only overlap separately because empty
        # normal masks can inflate the overall segmentation score.
        if image_label:
            overlap_defective.append(metrics)
        image_predictions.append(has_large_component(binary, minimum_component_area))
        image_scores.append(topk_image_score(probability, topk_ratio))

    labels = np.asarray(image_labels, dtype=np.int64)
    predictions = np.asarray(image_predictions, dtype=np.int64)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average="binary", zero_division=0
    )
    false_negatives = int(np.logical_and(labels == 1, predictions == 0).sum())
    positives = int((labels == 1).sum())
    fnr = false_negatives / positives if positives else 0.0
    ap = average_precision_score(labels, image_scores) if len(np.unique(labels)) > 1 else float("nan")

    def mean_metric(items: list[dict[str, float]], key: str) -> float:
        return float(np.mean([item[key] for item in items])) if items else float("nan")

    return {
        "average_precision": float(ap),
        "image_precision": float(precision),
        "image_recall": float(recall),
        "image_f1": float(f1),
        "false_negative_rate": float(fnr),
        "dice_all": mean_metric(overlap_all, "dice"),
        "iou_all": mean_metric(overlap_all, "iou"),
        "dice_defective": mean_metric(overlap_defective, "dice"),
        "iou_defective": mean_metric(overlap_defective, "iou"),
        "pixel_precision_defective": mean_metric(overlap_defective, "pixel_precision"),
        "pixel_recall_defective": mean_metric(overlap_defective, "pixel_recall"),
        "probability_threshold": float(probability_threshold),
        "minimum_component_area": int(minimum_component_area),
    }


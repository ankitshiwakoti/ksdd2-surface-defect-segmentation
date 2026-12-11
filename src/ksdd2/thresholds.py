from __future__ import annotations

import pandas as pd

from .metrics import summarize_predictions


def calibrate_thresholds(
    probabilities,
    targets,
    image_labels,
    config: dict,
) -> tuple[dict, pd.DataFrame]:
    rows: list[dict] = []
    fnr_weight = float(config.get("fnr_weight", 1.0))
    topk_ratio = float(config.get("topk_ratio", 0.001))

    # Search candidate probability and area thresholds using
    # validation predictions without consulting the test set.
    for threshold in config["probability_thresholds"]:
        for minimum_area in config["minimum_component_areas"]:
            metrics = summarize_predictions(
                probabilities,
                targets,
                image_labels,
                float(threshold),
                int(minimum_area),
                topk_ratio,
            )
            # Balance localization and image-level detection while
            # penalizing missed defective images.
            metrics["selection_score"] = (
                metrics["dice_defective"]
                + metrics["iou_defective"]
                + metrics["image_f1"]
                - fnr_weight * metrics["false_negative_rate"]
            )
            rows.append(metrics)

    table = pd.DataFrame(rows).sort_values(
        ["selection_score", "false_negative_rate", "dice_defective"],
        ascending=[False, True, False],
    )
    best = table.iloc[0].to_dict()
    return best, table


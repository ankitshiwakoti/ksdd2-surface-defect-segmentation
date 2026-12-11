#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from ksdd2.config import load_config
from ksdd2.data import build_loaders
from ksdd2.engine import collect_predictions, load_checkpoint
from ksdd2.losses import build_loss
from ksdd2.metrics import has_large_component, summarize_predictions, topk_image_score
from ksdd2.model import build_model
from ksdd2.thresholds import calibrate_thresholds
from ksdd2.utils import ensure_dir, resolve_device, save_json, seed_everything
from ksdd2.visualization import save_prediction_panel


def parse_args():
    parser = argparse.ArgumentParser(description="Calibrate on validation and evaluate the official test set.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--visual-count", type=int, default=12)
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)
    seed_everything(int(config["seed"]))
    device = resolve_device(config.get("device", "auto"))
    output_dir = ensure_dir(Path(config["output_root"]) / config["experiment_name"])
    checkpoint_path = Path(args.checkpoint) if args.checkpoint else output_dir / "best.pt"

    loaders, _ = build_loaders(config)
    model = build_model(config["model"]).to(device)
    load_checkpoint(checkpoint_path, model, device)
    criterion = build_loss(config["loss"]).to(device)

    # Determine the decision thresholds using validation data only.
    validation = collect_predictions(model, loaders["validation"], criterion, device)
    best, threshold_table = calibrate_thresholds(
        validation["probabilities"],
        validation["targets"],
        validation["image_labels"],
        config["threshold_calibration"],
    )
    threshold_table.to_csv(output_dir / "validation_threshold_sweep.csv", index=False)
    selected = {
        "probability_threshold": float(best["probability_threshold"]),
        "minimum_component_area": int(best["minimum_component_area"]),
        "selection_score": float(best["selection_score"]),
    }
    save_json(selected, output_dir / "selected_thresholds.json")

    # Evaluate unseen test images using the already selected thresholds.
    test = collect_predictions(model, loaders["test"], criterion, device)
    test_metrics = summarize_predictions(
        test["probabilities"],
        test["targets"],
        test["image_labels"],
        selected["probability_threshold"],
        selected["minimum_component_area"],
        float(config["evaluation"].get("topk_ratio", 0.001)),
    )
    test_metrics["test_loss"] = test["loss"]
    save_json(test_metrics, output_dir / "test_metrics.json")
    pd.DataFrame([{"experiment": config["experiment_name"], **test_metrics}]).to_csv(
        output_dir / "test_metrics.csv", index=False
    )

    per_image_rows = []
    image_scores = []
    for path, probability, target, label in zip(
        test["image_paths"], test["probabilities"], test["targets"], test["image_labels"]
    ):
        binary = probability >= selected["probability_threshold"]
        prediction = has_large_component(binary, selected["minimum_component_area"])
        score = topk_image_score(probability, float(config["evaluation"].get("topk_ratio", 0.001)))
        image_scores.append(score)
        outcome = "TP" if label == 1 and prediction == 1 else "TN" if label == 0 and prediction == 0 else "FP" if label == 0 else "FN"
        per_image_rows.append(
            {
                "image_path": path,
                "ground_truth_label": label,
                "predicted_label": prediction,
                "continuous_defect_score": score,
                "outcome": outcome,
                "ground_truth_defect_pixels": int(np.asarray(target).sum()),
                "predicted_defect_pixels": int(binary.sum()),
            }
        )
    pd.DataFrame(per_image_rows).to_csv(output_dir / "per_image_results.csv", index=False)

    precision, recall, _ = precision_recall_curve(test["image_labels"], image_scores)
    figure, axis = plt.subplots(figsize=(6, 5))
    axis.plot(recall, precision)
    axis.set_xlabel("Recall")
    axis.set_ylabel("Precision")
    axis.set_title(f"Test precision-recall curve (AP={test_metrics['average_precision']:.3f})")
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1.02)
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_dir / "precision_recall_curve.png", dpi=180, bbox_inches="tight")
    plt.close(figure)

    visual_dir = ensure_dir(output_dir / "prediction_panels")
    # Prioritize incorrect predictions for visual error analysis.
    outcome_priority = {"FN": 0, "FP": 1, "TP": 2, "TN": 3}
    order = sorted(range(len(per_image_rows)), key=lambda index: (outcome_priority[per_image_rows[index]["outcome"]], per_image_rows[index]["image_path"]))
    for index in order[: args.visual_count]:
        stem = Path(test["image_paths"][index]).stem
        save_prediction_panel(
            test["image_paths"][index],
            test["targets"][index],
            test["probabilities"][index],
            selected["probability_threshold"],
            visual_dir / f"{stem}.png",
        )
    print(test_metrics)


if __name__ == "__main__":
    main()


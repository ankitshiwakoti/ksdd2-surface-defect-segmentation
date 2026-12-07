#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


EXPERIMENTS = [
    "exp1_baseline_bce",
    "exp2_balanced_bce_dice",
    "exp3_clahe",
    "exp4_standard_augmentation",
    "exp5_mask_guided_copy_paste",
]


def main():
    rows = []
    for name in EXPERIMENTS:
        path = Path("outputs") / name / "test_metrics.json"
        if not path.exists():
            print(f"Skipping missing result: {path}")
            continue
        with path.open("r", encoding="utf-8") as handle:
            rows.append({"experiment": name, **json.load(handle)})
    if not rows:
        raise SystemExit("No completed test_metrics.json files were found.")

    table = pd.DataFrame(rows)
    Path("outputs").mkdir(exist_ok=True)
    table.to_csv("outputs/experiment_comparison.csv", index=False)

    metrics = ["average_precision", "image_f1", "image_recall", "dice_defective", "iou_defective"]
    axes = table.set_index("experiment")[metrics].plot.bar(figsize=(13, 6), ylim=(0, 1))
    axes.set_ylabel("Score")
    axes.set_title("KSDD2 controlled experiment comparison")
    axes.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig("outputs/experiment_comparison.png", dpi=180, bbox_inches="tight")
    print(table[["experiment", *metrics, "false_negative_rate"]].to_string(index=False))


if __name__ == "__main__":
    main()


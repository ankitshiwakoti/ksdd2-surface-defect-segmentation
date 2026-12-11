#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from itertools import islice
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from ksdd2.config import load_config
from ksdd2.data import build_loaders
from ksdd2.engine import collect_predictions, save_checkpoint, train_one_epoch
from ksdd2.losses import build_loss
from ksdd2.metrics import summarize_predictions
from ksdd2.model import build_model
from ksdd2.utils import ensure_dir, resolve_device, save_json, seed_everything


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train one controlled KSDD2 experiment."
    )
    parser.add_argument("--config", required=True, help="Path to experiment YAML.")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run at most two training and two validation batches.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)
    seed_everything(int(config["seed"]))
    device = resolve_device(config.get("device", "auto"))

    output_root = Path(config["output_root"])
    # Store smoke-test checkpoints separately from full experiments.
    if args.smoke_test:
        output_root = output_root / "smoke_tests"
    output_dir = ensure_dir(output_root / config["experiment_name"])
    save_json(config, output_dir / "resolved_config.json")

    loaders, splits = build_loaders(config)
    print({name: len(records) for name, records in splits.items()})
    print(f"Device: {device}")

    model = build_model(config["model"]).to(device)
    criterion = build_loss(config["loss"]).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["training"]["learning_rate"]),
        weight_decay=float(config["training"].get("weight_decay", 1e-4)),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    epochs = 1 if args.smoke_test else int(config["training"]["epochs"])
    history: list[dict] = []
    best_dice = -1.0

    for epoch in range(1, epochs + 1):
        train_batches = loaders["train"]
        validation_batches = loaders["validation"]

        if args.smoke_test:
            # Limit the batches processed without loading the whole split into memory.
            train_batches = islice(train_batches, 2)
            validation_batches = islice(validation_batches, 2)

        train_loss = train_one_epoch(
            model, train_batches, criterion, optimizer, device, scaler
        )
        validation = collect_predictions(
            model, validation_batches, criterion, device
        )

        default_threshold = float(
            config["evaluation"].get("default_probability_threshold", 0.5)
        )
        default_area = int(
            config["evaluation"].get("default_minimum_component_area", 5)
        )
        metrics = summarize_predictions(
            validation["probabilities"],
            validation["targets"],
            validation["image_labels"],
            default_threshold,
            default_area,
            float(config["evaluation"].get("topk_ratio", 0.001)),
        )
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": validation["loss"],
            **metrics,
        }
        history.append(row)
        print(json.dumps(row, indent=2))

        save_checkpoint(output_dir / "last.pt", model, optimizer, epoch, config, metrics)
        # Select the checkpoint with the best defective-only validation
        # Dice rather than relying on scores dominated by normal images.
        if metrics["dice_defective"] > best_dice:
            best_dice = metrics["dice_defective"]
            save_checkpoint(output_dir / "best.pt", model, optimizer, epoch, config, metrics)

    with (output_dir / "history.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)

    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    epoch_values = [row["epoch"] for row in history]

    axes[0].plot(epoch_values, [row["train_loss"] for row in history], label="Training")
    axes[0].plot(epoch_values, [row["validation_loss"] for row in history], label="Validation")
    axes[0].set_title("Loss by epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    axes[1].plot(epoch_values, [row["dice_defective"] for row in history], label="Dice")
    axes[1].plot(epoch_values, [row["iou_defective"] for row in history], label="IoU")
    axes[1].set_title("Validation localization")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_ylim(0, 1)
    axes[1].legend()

    figure.tight_layout()
    figure.savefig(output_dir / "training_curves.png", dpi=180, bbox_inches="tight")
    plt.close(figure)
    print(f"Saved experiment to {output_dir}")


if __name__ == "__main__":
    main()
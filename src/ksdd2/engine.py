from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm


def train_one_epoch(model, loader, criterion, optimizer, device, scaler) -> float:
    model.train()
    running_loss = 0.0
    sample_count = 0
    amp_enabled = device.type == "cuda"

    for batch in tqdm(loader, desc="Training", leave=False):
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        # Mixed precision reduces GPU memory usage during training.
        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            logits = model(images)
            loss = criterion(logits, masks)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        running_loss += float(loss.item()) * images.size(0)
        sample_count += images.size(0)
    return running_loss / max(sample_count, 1)


@torch.inference_mode()
def collect_predictions(model, loader, criterion, device) -> dict:
    model.eval()
    probabilities: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    labels: list[int] = []
    paths: list[str] = []
    running_loss = 0.0
    sample_count = 0

    for batch in tqdm(loader, desc="Evaluating", leave=False):
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)
        logits = model(images)
        loss = criterion(logits, masks)
        # Convert logits into probabilities before threshold calibration.
        batch_probabilities = torch.sigmoid(logits).cpu().numpy()[:, 0]
        batch_targets = masks.cpu().numpy()[:, 0].astype(np.uint8)
        probabilities.extend(batch_probabilities)
        targets.extend(batch_targets)
        labels.extend(batch["image_label"].cpu().numpy().astype(int).tolist())
        paths.extend(batch["image_path"])
        running_loss += float(loss.item()) * images.size(0)
        sample_count += images.size(0)

    return {
        "loss": running_loss / max(sample_count, 1),
        "probabilities": probabilities,
        "targets": targets,
        "image_labels": labels,
        "image_paths": paths,
    }


def save_checkpoint(path: str | Path, model, optimizer, epoch: int, config: dict, metrics: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "config": config,
            "metrics": metrics,
        },
        path,
    )


def load_checkpoint(path: str | Path, model, device):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    return checkpoint

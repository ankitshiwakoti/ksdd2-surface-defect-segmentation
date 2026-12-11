from __future__ import annotations

import random
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from .copy_paste import mask_guided_copy_paste
from .transforms import apply_clahe_rgb, build_transform
from .utils import load_json, save_json


@dataclass(frozen=True)
class SampleRecord:
    image_path: str
    mask_path: str
    defective: int


def read_rgb(path: str | Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def read_binary_mask(path: str | Path) -> np.ndarray:
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f"Could not read mask: {path}")
    return (mask > 0).astype(np.uint8)


def discover_records(folder: str | Path) -> list[SampleRecord]:
    folder = Path(folder)
    if not folder.exists():
        raise FileNotFoundError(f"Dataset folder not found: {folder}")
    records: list[SampleRecord] = []
    # Pair each input image with its corresponding ground-truth mask.
    for image_path in sorted(folder.glob("*.png")):
        if image_path.stem.endswith("_GT"):
            continue
        mask_path = image_path.with_name(f"{image_path.stem}_GT.png")
        if not mask_path.exists():
            raise FileNotFoundError(f"Missing ground-truth mask for {image_path.name}")
        mask = read_binary_mask(mask_path)
        records.append(SampleRecord(str(image_path), str(mask_path), int(mask.any())))
    if not records:
        raise RuntimeError(f"No image/mask pairs found in {folder}")
    return records


def create_or_load_splits(data_config: dict, seed: int) -> dict[str, list[SampleRecord]]:
    split_file = Path(data_config["split_file"])
    # Reuse the same split to ensure fair comparison across experiments.
    if split_file.exists():
        saved = load_json(split_file)
        return {
            name: [SampleRecord(**record) for record in records]
            for name, records in saved.items()
        }

    official_train = discover_records(data_config["train_dir"])
    official_test = discover_records(data_config["test_dir"])
    labels = [record.defective for record in official_train]
    train_records, val_records = train_test_split(
        official_train,
        test_size=float(data_config.get("validation_fraction", 0.2)),
        random_state=seed,
        # Preserve the proportion of defective and normal images.
        stratify=labels,
    )
    split = {"train": train_records, "validation": val_records, "test": official_test}
    save_json({name: [asdict(record) for record in records] for name, records in split.items()}, split_file)
    return split


class KSDD2Dataset(Dataset):
    def __init__(self, records: list[SampleRecord], preprocess: dict, training: bool):
        self.records = records
        self.preprocess = preprocess
        self.training = training
        self.transform = build_transform(preprocess, training=training)
        self.defective_records = [record for record in records if record.defective]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict:
        record = self.records[index]
        image = read_rgb(record.image_path)
        mask = read_binary_mask(record.mask_path)

        # Copy-Paste is restricted to normal training samples.
        # Donor defects also come from the training subset.
        copy_paste_cfg = self.preprocess.get("copy_paste", {})
        if (
            self.training
            and copy_paste_cfg.get("enabled", False)
            and not record.defective
            and self.defective_records
            and random.random() < float(copy_paste_cfg.get("probability", 0.5))
        ):
            donor = random.choice(self.defective_records)
            image, mask = mask_guided_copy_paste(
                image,
                mask,
                read_rgb(donor.image_path),
                read_binary_mask(donor.mask_path),
                scale_range=tuple(copy_paste_cfg.get("scale_range", [0.8, 1.2])),
                feather_pixels=int(copy_paste_cfg.get("feather_pixels", 3)),
            )

        clahe_cfg = self.preprocess.get("clahe", {})
        if clahe_cfg.get("enabled", False):
            image = apply_clahe_rgb(
                image,
                clip_limit=float(clahe_cfg.get("clip_limit", 2.0)),
                tile_grid_size=tuple(clahe_cfg.get("tile_grid_size", [8, 8])),
            )

        transformed = self.transform(image=image, mask=mask)
        image_tensor = transformed["image"].float()
        mask_tensor = transformed["mask"].float()
        if mask_tensor.ndim == 2:
            mask_tensor = mask_tensor.unsqueeze(0)
        # Preserve binary labels after spatial transformations.
        mask_tensor = (mask_tensor > 0.5).float()
        return {
            "image": image_tensor,
            "mask": mask_tensor,
            "image_label": torch.tensor(float(mask_tensor.any()), dtype=torch.float32),
            "image_path": record.image_path,
        }


def _balanced_sampler(records: list[SampleRecord]) -> WeightedRandomSampler:
    labels = np.asarray([record.defective for record in records], dtype=np.int64)
    counts = np.bincount(labels, minlength=2)
    if np.any(counts == 0):
        raise RuntimeError("Balanced sampling requires both normal and defective training images.")
    # Inverse class frequencies give minority samples a higher
    # probability of being selected during training.
    class_weights = 1.0 / counts
    sample_weights = torch.as_tensor(class_weights[labels], dtype=torch.double)
    return WeightedRandomSampler(sample_weights, num_samples=len(records), replacement=True)


def build_loaders(config: dict) -> tuple[dict[str, DataLoader], dict[str, list[SampleRecord]]]:
    seed = int(config["seed"])
    splits = create_or_load_splits(config["data"], seed)
    preprocess = config["preprocess"]
    datasets = {
        "train": KSDD2Dataset(splits["train"], preprocess, training=True),
        "validation": KSDD2Dataset(splits["validation"], preprocess, training=False),
        "test": KSDD2Dataset(splits["test"], preprocess, training=False),
    }
    loader_cfg = config["loader"]
    sampler = _balanced_sampler(splits["train"]) if loader_cfg.get("balanced_sampling", False) else None
    common = {
        "batch_size": int(loader_cfg["batch_size"]),
        "num_workers": int(loader_cfg.get("num_workers", 4)),
        "pin_memory": bool(loader_cfg.get("pin_memory", True)),
    }
    loaders = {
        "train": DataLoader(
            datasets["train"],
            shuffle=sampler is None,
            sampler=sampler,
            drop_last=False,
            **common,
        ),
        "validation": DataLoader(datasets["validation"], shuffle=False, **common),
        "test": DataLoader(datasets["test"], shuffle=False, **common),
    }
    return loaders, splits

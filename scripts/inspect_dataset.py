#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from ksdd2.data import discover_records, read_binary_mask, read_rgb
from ksdd2.visualization import red_overlay


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", required=True)
    parser.add_argument("--output", default="outputs/dataset_inspection.png")
    parser.add_argument("--count", type=int, default=6)
    args = parser.parse_args()

    records = discover_records(args.folder)
    defective = [record for record in records if record.defective]
    normal = [record for record in records if not record.defective]
    selected = (defective[: args.count // 2] + normal[: args.count - args.count // 2])
    figure, axes = plt.subplots(len(selected), 3, figsize=(10, 3 * len(selected)))
    for row, record in enumerate(selected):
        image = read_rgb(record.image_path)
        mask = read_binary_mask(record.mask_path)
        axes[row, 0].imshow(image)
        axes[row, 1].imshow(mask, cmap="gray", vmin=0, vmax=1)
        axes[row, 2].imshow(red_overlay(image, mask))
        axes[row, 0].set_ylabel(Path(record.image_path).name)
        for axis in axes[row]:
            axis.axis("off")
    axes[0, 0].set_title("Original")
    axes[0, 1].set_title("Ground-truth mask")
    axes[0, 2].set_title("Overlay")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(output, dpi=180, bbox_inches="tight")
    print(f"Total={len(records)}, defective={len(defective)}, normal={len(normal)}")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()

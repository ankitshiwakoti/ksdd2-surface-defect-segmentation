#!/usr/bin/env python3
from __future__ import annotations

import argparse
import shutil
import urllib.request
import zipfile
from pathlib import Path


DATASET_URL = "https://data.vicos.si/datasets/KSDD/KolektorSDD2.zip"


def main():
    parser = argparse.ArgumentParser(description="Download the official KSDD2 archive.")
    parser.add_argument("--accept-license", action="store_true")
    parser.add_argument("--destination", default="data")
    parser.add_argument("--keep-archive", action="store_true")
    args = parser.parse_args()
    if not args.accept_license:
        raise SystemExit(
            "KSDD2 is CC BY-NC-SA 4.0 for non-commercial use. Review the official "
            "dataset page, then rerun with --accept-license if you agree."
        )

    destination = Path(args.destination)
    destination.mkdir(parents=True, exist_ok=True)
    archive = destination / "KolektorSDD2.zip"
    print(f"Downloading approximately 853 MB to {archive} ...")
    urllib.request.urlretrieve(DATASET_URL, archive)
    print("Extracting archive ...")
    with zipfile.ZipFile(archive) as handle:
        handle.extractall(destination)

    # The official archive normally extracts train/ and test/ directly. If it
    # contains one wrapper folder, move those two folders to data/.
    if not (destination / "train").exists():
        candidates = list(destination.glob("*/train"))
        if len(candidates) == 1:
            wrapper = candidates[0].parent
            shutil.move(str(wrapper / "train"), str(destination / "train"))
            shutil.move(str(wrapper / "test"), str(destination / "test"))

    if not (destination / "train").exists() or not (destination / "test").exists():
        raise RuntimeError("Extraction completed, but train/ and test/ were not found.")
    if not args.keep_archive:
        archive.unlink()
    print("Dataset ready under data/train and data/test.")


if __name__ == "__main__":
    main()

